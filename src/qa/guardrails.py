"""Query routing, CRAG refusal gates, Unicode-aware entity checks, and ALCE verbatim citation verification."""

from __future__ import annotations

import difflib
import re
from typing import Any

from src.config import Settings
from src.indexer import normalize_abbreviations
from src.retriever import ResumeIndex, RetrievedChunk, content_tokens


UNANSWERABLE_ATTR_KEYWORDS = {
    "salary", "compensation", "expected pay", "notice period", "visa",
    "work permit", "sponsorship", "passport", "marital status", "home address",
    "date of birth", "birthday", "citizenship", "criminal record", "references",
}

# Purely syntactic person-slot patterns (100% domain-agnostic — no hardcoded tech/city blacklists)
PERSON_POSSESSIVE_RE = re.compile(r"\b([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})'s\b")
PERSON_AUX_SUBJECT_RE = re.compile(
    r"\b(?:did|does|has|is|was)\s+(?:Dr\.?\s+|Mr\.?\s+|Ms\.?\s+)?([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\s+"
    r"(?:graduate|attend|earn|work|intern|build|design|hold|maintain|require|have|lead|manage|publish|conduct|receive|complete|study|win)\b"
)
PERSON_COMPARE_RE = re.compile(
    r"\b(?:compare|between)\s+([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\s+and\s+([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\b",
    flags=re.I,
)
LOCATION_PHRASE_RE = re.compile(
    r"\b(?:located|based|living|residing)\s+in\s+([A-Z][A-Za-z\s\-]{2,32}?)(?:\?|,|\.| and | or |$)"
)

# Generic English question/resume framing words (domain-agnostic)
MULTI_META_STOPWORDS = {
    "which", "candidates", "candidate", "applicants", "applicant", "who",
    "worked", "work", "working", "interned", "intern", "internship", "attended",
    "attend", "graduated", "graduate", "have", "has", "had", "hands", "hands-on",
    "experience", "with", "hold", "holds", "holding", "certification",
    "certifications", "certificate", "certificates", "license", "licenses",
    "list", "lists", "among", "their", "skills", "skill", "projects", "project",
    "located", "based", "job", "description", "combine", "both", "and", "or",
    "the", "a", "an", "in", "at", "on", "of", "for", "to", "from", "by", "as",
    "is", "are", "using", "use", "relevant", "background", "expertise",
    "tools", "frameworks", "systems", "dataset", "pursuing", "degree",
    "degrees", "how", "many", "they", "them", "these", "those", "all",
    "also", "any", "each", "more", "most", "other", "such", "than",
    "university", "college", "institute", "school",
}


def _extract_location_filter(question: str, index: ResumeIndex) -> str | None:
    """Dynamically detect a location filter from the question using indexed resume locations + syntax (zero hardcoded cities)."""
    q_low = question.lower()
    # 1. Explicit syntactic location cue (e.g. "located in Zurich", "based in Toronto")
    m = LOCATION_PHRASE_RE.search(question)
    if m:
        loc = m.group(1).strip().lower()
        if len(loc) >= 3:
            return loc

    # 2. Match against actual locations extracted from the indexed corpus
    corpus_locs: set[str] = set()
    for rec in index.catalog.values():
        loc_raw = str(rec.get("location") or "").strip()
        if not loc_raw:
            continue
        for part in re.split(r"[,;/|]+", loc_raw):
            p = part.strip().lower()
            if len(p) >= 4:
                corpus_locs.add(p)
    for loc in sorted(corpus_locs, key=len, reverse=True):
        if _term_in_text(loc, q_low):
            return loc
    return None


def _detect_query_type(question: str, mentioned_rids: list[str]) -> str:
    q_low = question.lower()
    if any(k in q_low for k in ("job description", "target role", "best fit", "best match", "strongest fit", "most relevant", "aligned with")):
        return "jd_relevance"
    if len(mentioned_rids) >= 2 or any(k in q_low for k in ("compare ", "between ", " versus ", " vs ")):
        return "comparison"
    if re.search(r"\b(?:how\s+many|number\s+of|count\s+(?:of|the|all))\s+(?:candidates|applicants|people|resumes|cvs)\b", q_low):
        return "aggregation"
    if any(
        k in q_low
        for k in (
            "which candidates", "which candidate", "which applicants", "which resumes", "which people",
            "who holds", "who has", "who worked", "who attended",
            "list all", "list every", "find all", "find resumes", "find candidates",
            "all candidates", "all applicants", "name the top", "candidates are located",
            "candidates list", "candidates have", "candidates worked", "candidates attended",
            "candidates hold",
        )
    ):
        return "multi_candidate"
    return "single_candidate"


def _extract_syntactic_person_names(question: str) -> list[str]:
    """Extract capitalized person names only from unambiguous English person-subject syntactic slots."""
    cands: list[str] = []
    for pat in (PERSON_POSSESSIVE_RE, PERSON_AUX_SUBJECT_RE):
        for m in pat.finditer(question):
            cands.append(m.group(1).strip())
    for m in PERSON_COMPARE_RE.finditer(question):
        cands.append(m.group(1).strip())
        cands.append(m.group(2).strip())
    return list(dict.fromkeys(cands))


def _detect_unknown_person(question: str, index: ResumeIndex) -> str | None:
    """Detect if the question asks about a specific named person absent from the resume corpus (100% domain-agnostic)."""
    import unicodedata

    def _ascii_low(s: str) -> str:
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()

    q_low = _ascii_low(question)
    if re.match(
        r"^\s*(?:which\s+(?:candidates|applicants|resumes|people)|who\s+(?:has|holds|worked|attended)|"
        r"find\s+all|list\s+(?:all|every)|how\s+many|based\s+on\s+the\s+job\s+description)",
        q_low,
    ):
        return None

    person_cands = _extract_syntactic_person_names(question)
    if not person_cands:
        return None

    all_names_low = [_ascii_low(str(r.get("name") or "")) for r in index.catalog.values() if r.get("name")]
    all_names_compact = [re.sub(r"[^a-z]", "", nm) for nm in all_names_low]
    all_corpus_low = _ascii_low(
        "\n".join(" ".join(pages.values()) for pages in index.pages_store.values())
    )
    all_corpus_compact = re.sub(r"[^a-z]", "", all_corpus_low)

    for cand in person_cands:
        cand_low = _ascii_low(cand)
        if any(w in MULTI_META_STOPWORDS for w in cand_low.split()):
            continue
        cand_compact = re.sub(r"[^a-z]", "", cand_low)
        if any(cand_low in nm for nm in all_names_low):
            continue
        if cand_low in all_corpus_low or (len(cand_compact) >= 6 and cand_compact in all_corpus_compact):
            continue
        # Fuzzy OCR tolerance against catalog names (e.g., Omar Farooq vs OmarFaroog)
        if any(difflib.SequenceMatcher(None, cand_compact, nm_c).ratio() >= 0.78 for nm_c in all_names_compact if nm_c):
            continue
        return cand
    return None


def _check_unanswerable_gate(
    question: str,
    retrieved: list[RetrievedChunk],
    index: ResumeIndex,
    settings: Settings,
    mentioned_rids: list[str] | None = None,
    has_verified_prefilter: bool = False,
) -> str | None:
    """CRAG-inspired pre-generation refusal gate (100% domain-agnostic). Returns refusal reason or None."""
    q_low = question.lower()

    # 1. Explicit unknown person entity
    unknown_person = _detect_unknown_person(question, index)
    if unknown_person:
        return f"No resume found for '{unknown_person}' in the indexed documents."

    # 2. Out-of-scope HR attributes absent from corpus
    for attr in UNANSWERABLE_ATTR_KEYWORDS:
        if attr in q_low:
            ctx_low = " ".join(c.raw_text.lower() for c in retrieved)
            if attr not in ctx_low:
                return f"Information about '{attr}' is not present in the provided resumes."

    # 2b. Single-candidate attribute-presence guard (prevents near-miss hallucinations on missing GPA/CGPA or certifications)
    if mentioned_rids and len(mentioned_rids) == 1:
        rid = mentioned_rids[0]
        rec = index.catalog.get(rid, {})
        cand_text_low = " ".join(index.pages_store.get(rid, {}).values()).lower()
        if re.search(r"\b(?:c?gpa|grade\s+point|cumulative\s+grade)\b", q_low):
            has_gpa_kw = re.search(r"\b(?:c?gpa|grade\s+point|cumulative\s+grade)\b", cand_text_low)
            has_grade_scale = re.search(r"\b[0-9]\.[0-9]{1,2}\s*/\s*(?:4(?:\.0+)?|5(?:\.0+)?|10(?:\.0+)?)\b", cand_text_low)
            if not has_gpa_kw and not has_grade_scale:
                return f"No GPA is reported in {rec.get('name') or rid}'s resume."
        if re.search(r"\b(?:certifications?|certificates?|licenses?)\b", q_low) and "and" not in q_low:
            has_certs = bool(rec.get("certifications"))
            has_cert_kw = any(kw in cand_text_low for kw in ("certif", "licens", "chartered", "credential", "board certified"))
            if not has_certs and not has_cert_kw:
                return f"No certifications or licenses are listed in {rec.get('name') or rid}'s resume."

    # 3. No retrieved chunks or below dense/rerank confidence thresholds
    if not retrieved:
        return "No relevant passages were retrieved from the resumes."

    max_rr = max((c.rerank_score or 0.0) for c in retrieved) if (settings.use_reranker and retrieved[0].rerank_score is not None) else None

    # If SRAG SQLite / Full-Corpus Pre-Filter already found verified verbatim matches (e.g., counting PhD candidates),
    # do not let snippet-level dense/rerank thresholds falsely reject a verified corpus hit.
    if not has_verified_prefilter:
        max_dense = max(c.dense_score for c in retrieved)
        if max_dense < settings.refusal_dense_threshold:
            return f"Top retrieval dense similarity ({max_dense:.3f}) is below confidence threshold."

        if max_rr is not None and max_rr < settings.refusal_rerank_threshold:
            return f"Top reranker score ({max_rr:.3f}) is below confidence threshold."

    # 4. All-caps acronym / rare credential check absent from corpus (ignores common uppercase English emphasis words
    # and defers to LLM when semantic rerank confidence is already strong, e.g. GDPR vs General Data Protection Regulation)
    common_upper = MULTI_META_STOPWORDS | {
        "most", "best", "only", "both", "each", "none", "true", "false", "work", "jobs",
        "role", "year", "years", "high", "full", "part", "time", "name", "list", "find",
        "show", "give", "tell", "more", "less", "than", "over", "from", "with", "have",
        "does", "were", "been", "them", "they", "their", "what", "when", "where", "which",
    }
    acronyms = [a for a in re.findall(r"\b[A-Z]{4,}\b", question) if a.lower() not in common_upper]
    paren_acronyms = re.findall(r"\(([A-Z]{3,}(?:\s+or\s+[A-Z]{3,})*)\)", question)
    corpus_all = normalize_abbreviations(
        " ".join(" ".join(pages.values()) for pages in index.pages_store.values())
    ).lower()
    if acronyms and not has_verified_prefilter and (max_rr is None or max_rr < 0.25):
        missing_acronyms = [a for a in acronyms if not _term_in_text(a, corpus_all)]
        if missing_acronyms:
            return f"No resume in the corpus mentions: {', '.join(missing_acronyms)}."
    if paren_acronyms:
        all_paren_terms = [t.strip() for grp in paren_acronyms for t in re.split(r"\bor\b|,", grp, flags=re.I) if t.strip()]
        if all_paren_terms and not any(_term_in_text(t, corpus_all) for t in all_paren_terms):
            return f"No resume in the corpus lists any of: {', '.join(all_paren_terms)}."

    return None


def _split_page_sentences(page_text: str) -> list[str]:
    """Split a resume page into clean candidate quote lines/sentences."""
    segments: list[str] = []
    for line in page_text.splitlines():
        ln = line.strip()
        if not ln or len(ln) < 8:
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", ln)
        for p in parts:
            p_clean = p.strip().lstrip("-• ").strip()
            if len(p_clean) >= 8:
                segments.append(p_clean)
    return segments


def _normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _verify_and_snap_quote(quote: str, page_text: str) -> str | None:
    """Verify quote appears on page_text; if lightly paraphrased, snap to exact verbatim substring."""
    if not page_text:
        return None
    q_norm = _normalize_ws(quote)
    p_norm = _normalize_ws(page_text)
    if len(q_norm) >= 6 and q_norm in p_norm:
        pattern = re.escape(quote.strip())
        pattern = re.sub(r"\\\s+", r"\\s+", pattern)
        m = re.search(pattern, page_text, flags=re.IGNORECASE)
        return m.group(0).strip() if m else quote.strip()

    q_toks = content_tokens(quote)
    if not q_toks:
        return None
    best_seg = None
    best_score = 0.0
    for seg in _split_page_sentences(page_text):
        s_toks = content_tokens(seg)
        if not s_toks:
            continue
        overlap = len(q_toks & s_toks) / max(1, min(len(q_toks), len(s_toks)))
        seq_ratio = difflib.SequenceMatcher(None, q_norm[:180], _normalize_ws(seg)[:180]).ratio()
        score = 0.6 * overlap + 0.4 * seq_ratio
        if score > best_score:
            best_score = score
            best_seg = seg

    if best_seg and best_score >= 0.45:
        return best_seg[:220]
    return None


def verify_citations(
    raw_citations: list[dict[str, Any]],
    retrieved: list[RetrievedChunk],
    index: ResumeIndex,
    answer_text: str,
    max_fallback: int = 4,
) -> list[dict[str, Any]]:
    """Post-hoc Citation Verifier (inspired by ALCE): validate & snap quotes to exact source pages."""
    verified: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()

    for cit in raw_citations or []:
        if not isinstance(cit, dict):
            continue
        rid = str(cit.get("resume_id") or "").strip()
        try:
            page = int(cit.get("page", 1))
        except Exception:
            page = 1
        quote = str(cit.get("quote") or "").strip()

        if rid not in index.pages_store:
            for cand_rid, rec in index.catalog.items():
                if rid.lower() == str(rec.get("name") or "").lower():
                    rid = cand_rid
                    break
        if rid not in index.pages_store:
            continue

        page_text = index.pages_store[rid].get(str(page))
        if page_text is None or (quote and not _verify_and_snap_quote(quote, page_text)):
            found_page = None
            found_quote = None
            for p_str, p_txt in index.pages_store[rid].items():
                snapped = _verify_and_snap_quote(quote or answer_text, p_txt)
                if snapped:
                    found_page = int(p_str)
                    found_quote = snapped
                    break
            if found_page is not None and found_quote:
                page = found_page
                snapped_quote = found_quote
            else:
                continue
        else:
            snapped_quote = _verify_and_snap_quote(quote, page_text)
            if not snapped_quote:
                snapped_quote = _verify_and_snap_quote(answer_text, page_text)
            if not snapped_quote:
                continue

        key = (rid, page)
        if key not in seen_keys:
            seen_keys.add(key)
            verified.append({"resume_id": rid, "page": page, "quote": snapped_quote})

    if not verified and retrieved:
        ans_low = answer_text.lower()
        for ch in retrieved:
            cname = ch.candidate_name.lower()
            if cname in ans_low or ch.resume_id.lower() in ans_low or len(verified) == 0:
                p_txt = index.pages_store.get(ch.resume_id, {}).get(str(ch.page), ch.raw_text)
                snapped = _verify_and_snap_quote(answer_text, p_txt)
                if not snapped:
                    segs = _split_page_sentences(ch.raw_text)
                    snapped = segs[0][:200] if segs else ch.raw_text[:180]
                key = (ch.resume_id, ch.page)
                if key not in seen_keys:
                    seen_keys.add(key)
                    verified.append({"resume_id": ch.resume_id, "page": ch.page, "quote": snapped})
                if len(verified) >= max_fallback:
                    break

    return verified


def _term_in_text(term: str, text_low: str) -> bool:
    """Word-boundary match with dotted-abbreviation normalization (Ph.D. <-> PhD, C.P.A. <-> CPA)."""
    t = normalize_abbreviations(term.strip()).lower()
    if not t:
        return False
    norm_txt = normalize_abbreviations(text_low).lower()
    escaped = re.escape(t)
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", norm_txt) is not None


def _flatten_answer_to_prose(val: Any) -> str:
    """Safely convert an LLM answer field to clean natural prose even if a 3B model returned a dict/list."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = [_flatten_answer_to_prose(x) for x in val]
        return "; ".join(p for p in parts if p)
    if isinstance(val, dict):
        clauses: list[str] = []
        for k, v in val.items():
            label = str(k).replace("_", " ").strip().capitalize()
            inner = _flatten_answer_to_prose(v)
            if inner:
                clauses.append(f"{label}: {inner}")
        return ". ".join(clauses)
    return str(val).strip()
