"""Domain-agnostic criteria parsing, full-corpus pre-filtering, and SRAG read-only SQLite Text-to-SQL."""

from __future__ import annotations

import re
from typing import Any

from src.indexer import normalize_abbreviations
from src.llm_client import LLMClient
from src.qa.guardrails import (
    MULTI_META_STOPWORDS,
    _extract_location_filter,
    _split_page_sentences,
    _term_in_text,
)
from src.qa.prompts import SRAG_SQL_SYSTEM_PROMPT
from src.retriever import ResumeIndex


def _extract_filter_criteria(question: str) -> dict[str, Any]:
    """Parse a multi-candidate or conjunctive JD question into AND-of-OR term groups + intent flags."""
    q_low = question.lower()
    is_cert_q = any(w in q_low for w in ("certification", "certifications", "certificate", "certified"))
    is_employer_q = any(w in q_low for w in ("worked", "interned", "employed", "employer"))
    is_edu_q = any(w in q_low for w in ("attended", "graduated", "university", "college", "degree"))

    groups: list[list[str]] = []

    # 1. Explicit slash-separated OR pairs (e.g., "PyTorch/TensorFlow", "Kubernetes/Docker")
    for m in re.finditer(r"\b([A-Za-z0-9+#.\-]{2,})/([A-Za-z0-9+#.\-]{2,})\b", question):
        a, b = m.group(1).lower(), m.group(2).lower()
        if a not in MULTI_META_STOPWORDS or b not in MULTI_META_STOPWORDS:
            groups.append([a, b])

    # 2. Parenthetical OR expressions (e.g., "(CKA or CKAD)")
    for m in re.finditer(r"\(([^)]{2,60})\)", question):
        inner = m.group(1)
        if re.search(r"\bor\b", inner, flags=re.I):
            alts = [p.strip().lower() for p in re.split(r"\bor\b|,", inner, flags=re.I) if p.strip()]
            if alts:
                groups.append(alts)

    # 2b. General English conjunctive "both <X> and <Y>" syntax (works for any domain: "both Rust and Kubernetes", "both worked at Google and graduated from Cornell")
    if not groups:
        both_m = re.search(r"\bboth\s+(.+?)\s+and\s+(.+?)(?:,\s*and\s+who|\?|$)", question, flags=re.I)
        if both_m:
            for clause in (both_m.group(1), both_m.group(2)):
                c_clean = re.sub(r"[?.,;:()\"']", " ", clause)
                c_toks = [
                    normalize_abbreviations(t).lower()
                    for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.\-]*", c_clean)
                    if normalize_abbreviations(t).lower() not in MULTI_META_STOPWORDS and len(t) >= 2
                ]
                if c_toks:
                    # Keep multi-word entity phrase if 2 consecutive non-stopwords, else individual tokens
                    groups.append([" ".join(c_toks)] if len(c_toks) <= 2 and len(" ".join(c_toks)) <= 24 else [c_toks[0]])

    # 3. If no slash/paren/both groups were found, extract phrase/keyword targets (100% domain-agnostic)
    if not groups:
        # Strip trailing ", and who are they?" clause before extracting targets
        q_core = re.sub(r",?\s*and\s+who\s+are\s+they\??$", "", question, flags=re.I)
        cleaned = re.sub(r"[?.,;:()\"']", " ", q_core)
        edu_phrase = re.search(
            r"(?:attended|graduated\s+from)\s+(?:the\s+)?([A-Z][A-Za-z,\s\-]+?)(?:\?|$)",
            q_core,
        )
        if is_edu_q and edu_phrase:
            inst = edu_phrase.group(1).strip()
            if "," in inst:
                after_comma = inst.split(",")[-1].strip().lower()
                if len(after_comma) >= 3 and after_comma not in MULTI_META_STOPWORDS:
                    groups.append([after_comma])
            if not groups:
                inst_tokens = [
                    t.lower()
                    for t in re.findall(r"[A-Za-z]+", inst)
                    if t.lower() not in {"the", "of", "university", "college", "institute", "school", "at"}
                ]
                if len(inst_tokens) >= 2:
                    groups.append([" ".join(inst_tokens)])
                elif inst_tokens:
                    groups.append(inst_tokens)
        else:
            branded_m = re.search(
                r"\b(?:with|using|in|on)\s+([A-Z][A-Za-z0-9+#.\-]+)\s+([A-Z][A-Za-z0-9+#.\-]{3,})\b",
                q_core,
            )
            if branded_m:
                w1, w2 = branded_m.group(1).lower(), branded_m.group(2).lower()
                generic_suffixes = {
                    "terminal", "studio", "platform", "suite", "desktop", "office",
                    "server", "engine", "workspace", "manager", "service", "services",
                    "cloud", "analytics", "modeling", "trials", "management",
                }
                if w2 in generic_suffixes and w1 not in MULTI_META_STOPWORDS:
                    groups.append([f"{w1} {w2}", w1])
                elif w2 not in MULTI_META_STOPWORDS:
                    groups.append([f"{w1} {w2}", w2])
            if not groups:
                raw_toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.\-]*", cleaned)
                keep = [
                    normalize_abbreviations(t).lower()
                    for t in raw_toks
                    if normalize_abbreviations(t).lower() not in MULTI_META_STOPWORDS and len(t) >= 2
                ]
                for t in dict.fromkeys(keep):
                    groups.append([t])

    # General certification expansion: if query is "<Topic> certification (X or Y)", also allow "certified <topic>"
    if is_cert_q and groups:
        topic_m = re.search(r"\b([A-Za-z0-9+#.\-]{3,})\s+(?:certification|certificate|license)", q_low)
        if topic_m:
            topic = topic_m.group(1).lower()
            if topic not in MULTI_META_STOPWORDS:
                expanded = list(groups[0])
                phrase = f"certified {topic}"
                if phrase not in expanded:
                    expanded.append(phrase)
                groups[0] = expanded

    return {
        "groups": groups,
        "is_cert_q": is_cert_q,
        "is_employer_q": is_employer_q,
        "is_edu_q": is_edu_q,
    }


def _find_evidence_line(page_text: str, terms: list[str]) -> str | None:
    """Return the most informative verbatim line on page_text matching any term."""
    best = None
    for line in page_text.splitlines():
        ln = line.strip()
        if len(ln) < 6:
            continue
        ln_low = ln.lower()
        if any(_term_in_text(t, ln_low) for t in terms):
            best = ln[:220]
            break
    return best


def _full_corpus_prefilter(
    question: str,
    index: ResumeIndex,
) -> list[dict[str, Any]]:
    """Structured-First Full-Corpus Pre-Filter scanning 100% of resumes (JSON + page text)."""
    criteria = _extract_filter_criteria(question)
    groups: list[list[str]] = criteria["groups"]
    if not groups:
        return []

    is_cert_q = criteria["is_cert_q"]
    is_employer_q = criteria["is_employer_q"]
    is_edu_q = criteria["is_edu_q"]
    loc_filter = _extract_location_filter(question, index)

    matches: list[dict[str, Any]] = []
    for rid, rec in sorted(index.catalog.items()):
        pages_map = index.pages_store.get(rid, {})
        full_text_low = "\n".join(pages_map.values()).lower()
        if loc_filter and loc_filter not in full_text_low:
            continue

        # Build structured field slices for precision filtering
        exp_companies = " ".join(str(e.get("company") or "") for e in (rec.get("experience") or [])).lower()
        edu_text = " ".join(
            f"{e.get('institution') or ''} {e.get('degree') or ''} {e.get('field') or ''}"
            for e in (rec.get("education") or [])
        ).lower()
        certs_text = " ".join(
            f"{c.get('name') or ''} {c.get('issuer') or ''}"
            for c in (rec.get("certifications") or [])
        ).lower()

        all_groups_ok = True
        matched_terms_for_rid: list[str] = []

        for grp in groups:
            grp_hit = False
            for term in grp:
                if is_cert_q:
                    # Must appear in structured certifications OR near a certification keyword on a page
                    if _term_in_text(term, certs_text):
                        grp_hit = True
                        matched_terms_for_rid.append(term)
                        break
                    for p_txt in pages_map.values():
                        for ln in p_txt.splitlines():
                            ln_low = ln.lower()
                            if _term_in_text(term, ln_low) and any(
                                kw in ln_low for kw in ("certif", "licens", "credential", "chartered", "associate", "professional", "specialty", "board")
                            ):
                                grp_hit = True
                                matched_terms_for_rid.append(term)
                                break
                        if grp_hit:
                            break
                elif is_employer_q:
                    # Must appear as an employer in experience JSON OR in a non-URL/non-tool page line
                    if _term_in_text(term, exp_companies):
                        grp_hit = True
                        matched_terms_for_rid.append(term)
                        break
                    for p_txt in pages_map.values():
                        for ln in p_txt.splitlines():
                            ln_low = ln.lower()
                            if _term_in_text(term, ln_low):
                                # Exclude pure URL/email/citation-link lines when asking about employers
                                if any(
                                    noise in ln_low
                                    for noise in ("http://", "https://", "www.", "@", "scholar")
                                ) and not any(role in ln_low for role in ("engineer", "intern", "analyst", "manager", "director", "specialist", "consultant", "associate", "lead", "developer")):
                                    continue
                                grp_hit = True
                                matched_terms_for_rid.append(term)
                                break
                        if grp_hit:
                            break
                elif is_edu_q:
                    if _term_in_text(term, edu_text) or _term_in_text(term, full_text_low):
                        grp_hit = True
                        matched_terms_for_rid.append(term)
                        break
                else:
                    if _term_in_text(term, full_text_low):
                        grp_hit = True
                        matched_terms_for_rid.append(term)
                        break
            if not grp_hit:
                all_groups_ok = False
                break

        if not all_groups_ok:
            continue

        # Locate best verbatim evidence page & quote line(s) — for multi-condition queries, include one line per matched term
        best_page = 1
        ev_lines: list[str] = []
        for term in matched_terms_for_rid[:2]:
            for p_str in sorted(pages_map.keys(), key=lambda x: int(x)):
                ev = _find_evidence_line(pages_map[p_str], [term])
                if ev:
                    if not ev_lines:
                        best_page = int(p_str)
                    if ev not in ev_lines:
                        ev_lines.append(ev[:180])
                    break
        best_quote = " | ".join(ev_lines) if ev_lines else ""
        if not best_quote and pages_map:
            first_p = sorted(pages_map.keys(), key=lambda x: int(x))[0]
            best_page = int(first_p)
            segs = _split_page_sentences(pages_map[first_p])
            best_quote = segs[0][:200] if segs else pages_map[first_p][:180]

        matches.append(
            {
                "resume_id": rid,
                "name": rec.get("name") or rid,
                "page": best_page,
                "quote": best_quote,
                "matched_terms": matched_terms_for_rid,
            }
        )

    return matches


def _srag_sqlite_prefilter(
    question: str,
    index: ResumeIndex,
    llm_client: LLMClient,
) -> tuple[list[dict[str, Any]], str | None]:
    """SRAG (ICLR 2026) Relational Text-to-SQL over catalog.db with automatic fallback to full-corpus scan."""
    sql_used: str | None = None
    sql_rids: list[str] = []
    try:
        resp, _ = llm_client.chat_json(
            system_prompt=SRAG_SQL_SYSTEM_PROMPT,
            user_prompt=f"Generate a read-only SQLite SELECT query for this question:\n{question}",
            temperature=0.0,
            max_tokens=240,
        )
        sql = str(resp.get("sql") or "").strip()
        if sql:
            rows = index.execute_readonly_sql(sql)
            sql_used = sql
            for r in rows:
                rid = str(r.get("resume_id") or "").strip()
                if rid in index.catalog and rid not in sql_rids:
                    sql_rids.append(rid)
    except Exception:
        sql_rids = []

    # Always compute deterministic full-corpus prefilter as recall safety net & evidence finder
    det_matches = _full_corpus_prefilter(question, index)
    det_by_rid = {m["resume_id"]: m for m in det_matches}

    # Prefer SQLite results when non-empty and reasonable (<= 15 candidates); merge verbatim page quotes
    criteria = _extract_filter_criteria(question)
    flat_terms = [t for g in criteria["groups"] for t in g]
    is_multi_cond = len(criteria["groups"]) >= 2

    # For conjunctive multi-condition (e.g., "both X and Y") or targeted certification queries (e.g., CPA/CFA/CKA/CKAD),
    # prefer verified full-corpus deterministic matches if non-empty so loose 3B SQL never introduces false positives or drops matches;
    # for single-employer queries ("worked at Google"), SQLite experience.company gives cleaner precision!
    if (is_multi_cond or criteria["is_cert_q"]) and det_matches:
        return det_matches, sql_used

    if sql_rids and len(sql_rids) <= 15:
        selected_rids = list(sql_rids)
        if not criteria["is_employer_q"] and det_matches and len(det_matches) <= 12:
            for m in det_matches:
                if m["resume_id"] not in selected_rids:
                    selected_rids.append(m["resume_id"])

        matches: list[dict[str, Any]] = []
        seen_r: set[str] = set()
        for rid in selected_rids:
            if rid in seen_r:
                continue
            seen_r.add(rid)
            if rid in det_by_rid:
                matches.append(det_by_rid[rid])
            else:
                rec = index.catalog[rid]
                pages_map = index.pages_store.get(rid, {})
                best_page = 1
                best_quote = ""
                for p_str in sorted(pages_map.keys(), key=lambda x: int(x)):
                    ev = _find_evidence_line(pages_map[p_str], flat_terms) if flat_terms else None
                    if ev:
                        best_page = int(p_str)
                        best_quote = ev
                        break
                if not best_quote and pages_map:
                    fp = sorted(pages_map.keys(), key=lambda x: int(x))[0]
                    best_page = int(fp)
                    segs = _split_page_sentences(pages_map[fp])
                    best_quote = segs[0][:200] if segs else pages_map[fp][:180]
                matches.append(
                    {
                        "resume_id": rid,
                        "name": rec.get("name") or rid,
                        "page": best_page,
                        "quote": best_quote,
                        "matched_terms": flat_terms[:4],
                    }
                )
        return matches, sql_used

    return det_matches, sql_used
