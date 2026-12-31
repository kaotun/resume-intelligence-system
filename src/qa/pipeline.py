"""Agentic QA orchestration: context assembly, StructGPT/PAL completeness verification, and JSONL batching."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from src.config import Settings
from src.llm_client import LLMClient
from src.qa.comparison import _answer_comparison_decomposed, _build_full_profile_chunks
from src.qa.guardrails import (
    _check_unanswerable_gate,
    _detect_query_type,
    _extract_location_filter,
    _flatten_answer_to_prose,
    verify_citations,
)
from src.qa.prefilter import _full_corpus_prefilter, _srag_sqlite_prefilter
from src.qa.prompts import JD_QA_SYSTEM_PROMPT, QA_SYSTEM_PROMPT
from src.retriever import ResumeIndex, RetrievedChunk, content_tokens


def _select_chunks_for_query(
    question: str,
    query_type: str,
    mentioned_rids: list[str],
    index: ResumeIndex,
    settings: Settings,
    llm_client: LLMClient | None = None,
) -> tuple[list[RetrievedChunk], str, list[dict[str, Any]]]:
    """Assemble targeted chunks + optional structured catalog / SRAG SQLite / JD summary for the LLM."""
    extra_notes = ""
    prefilter_matches: list[dict[str, Any]] = []
    qa_mode = getattr(settings, "qa_mode", "srag")
    decomposed = qa_mode in {"decomposed", "srag"}
    use_srag = qa_mode == "srag" and llm_client is not None

    if query_type == "jd_relevance":
        q_low = question.lower()
        # Conjunctive filter JD question (e.g. "which candidates combine both X/Y and Z/W?")
        if decomposed and any(k in q_low for k in ("which candidates", "combine both", "who combines")):
            if use_srag:
                prefilter_matches, _ = _srag_sqlite_prefilter(question, index, llm_client)
            else:
                prefilter_matches = _full_corpus_prefilter(question, index)
            if prefilter_matches:
                lines = ["=== VERIFIED FULL-CORPUS CANDIDATE MATCHES (INCLUDE ALL THAT SATISFY THE CRITERIA) ==="]
                chunks: list[RetrievedChunk] = []
                seen_cid: set[str] = set()
                for m in prefilter_matches:
                    lines.append(
                        f"- {m['name']} (resume_id={m['resume_id']}, page={m['page']}, "
                        f"matched={m['matched_terms']}): \"{m['quote']}\""
                    )
                    per_cand = index.retrieve(question, top_k=2, allowed_resume_ids={m["resume_id"]})
                    for ch in per_cand:
                        if ch.chunk_id not in seen_cid:
                            seen_cid.add(ch.chunk_id)
                            chunks.append(ch)
                return chunks, "\n".join(lines), prefilter_matches

        jd_text = ""
        if settings.job_description_path.exists():
            jd_text = settings.job_description_path.read_text(encoding="utf-8")
        loc_filter = _extract_location_filter(question, index)
        ranked_cands = index.score_candidates_for_jd(jd_text or question, location_filter=loc_filter)
        top_rids = [rid for rid, _, _ in ranked_cands[:4]]

        summary_lines = ["=== STRUCTURED CANDIDATE RANKING AGAINST JOB DESCRIPTION (SORTED BEST TO WORST) ==="]
        for rank_i, (rid, score, info) in enumerate(ranked_cands[:5], start=1):
            rec = index.catalog.get(rid, {})
            certs = ", ".join(c.get("name", "") for c in (rec.get("certifications") or [])) or "None"
            edu_brief = "; ".join(
                f"{e.get('degree') or ''} {e.get('institution') or ''}".strip()
                for e in (rec.get("education") or [])[:2]
            ) or "N/A"
            exp_brief = "; ".join(
                f"{e.get('title') or ''} @ {e.get('company') or ''}".strip()
                for e in (rec.get("experience") or [])[:3]
            ) or "N/A"
            summary_lines.append(
                f"Rank #{rank_i}: {info['name']} (resume_id={rid}, location={info['location']}, "
                f"jd_fit_score={score}, bm25={info.get('term_coverage')}, hyre={info.get('dense_similarity')}, "
                f"education=[{edu_brief}], experience=[{exp_brief}], "
                f"matched_terms={len(info['matched_jd_terms'])} [{', '.join(info['matched_jd_terms'][:14])}], "
                f"certifications={certs})"
            )
        extra_notes = f"=== JOB DESCRIPTION ===\n{jd_text[:1400]}\n\n" + "\n".join(summary_lines)

        chunks = []
        seen_cid = set()
        for rid in top_rids[:3]:
            per_cand = index.retrieve(
                f"{question} {jd_text[:400]}",
                top_k=2,
                allowed_resume_ids={rid},
            )
            for ch in per_cand:
                if ch.chunk_id not in seen_cid:
                    seen_cid.add(ch.chunk_id)
                    chunks.append(ch)
        return chunks, extra_notes, prefilter_matches

    if query_type == "comparison" and len(mentioned_rids) >= 2:
        chunks = []
        seen_cid = set()
        comp_lines = ["=== STRUCTURED COMPARISON PROFILES ==="]
        for rid in mentioned_rids[:3]:
            rec = index.catalog.get(rid, {})
            certs = ", ".join(c.get("name", "") for c in (rec.get("certifications") or [])) or "None"
            skills = ", ".join((rec.get("skills") or [])[:15])
            comp_lines.append(
                f"- {rec.get('name')} (resume_id={rid}): summary={rec.get('summary')}; "
                f"skills=[{skills}]; certifications=[{certs}]"
            )
            per_cand = index.retrieve(question, top_k=4, allowed_resume_ids={rid})
            for ch in per_cand:
                if ch.chunk_id not in seen_cid:
                    seen_cid.add(ch.chunk_id)
                    chunks.append(ch)
        extra_notes = "\n".join(comp_lines)
        return chunks, extra_notes, prefilter_matches

    if query_type in {"multi_candidate", "aggregation"}:
        if decomposed:
            if use_srag:
                prefilter_matches, sql_used = _srag_sqlite_prefilter(question, index, llm_client)
            else:
                prefilter_matches, sql_used = _full_corpus_prefilter(question, index), None
            chunks = []
            seen_cid = set()
            if prefilter_matches:
                n_m = len(prefilter_matches)
                header_tag = (
                    f"=== SRAG VERIFIED DISTINCT CANDIDATES (EXACT TOTAL COUNT = {n_m}) ===\n"
                    f"INSTRUCTION: State the exact count ({n_m}) and explicitly write EVERY full candidate name below without omitting, compressing, or duplicating any name."
                    if query_type == "aggregation"
                    else f"=== SRAG VERIFIED DISTINCT CANDIDATES (TOTAL = {n_m}) ===\n"
                    f"INSTRUCTION: Explicitly write out the FULL NAME of every matching candidate below (NEVER say 'All candidates' or refer to candidates by numbers) and cite each candidate."
                )
                lines = [header_tag]
                if sql_used:
                    lines.append(f"(Relational query on catalog.db: {sql_used})")
                for m in prefilter_matches:
                    lines.append(
                        f"- {m['name']} (resume_id={m['resume_id']}, page={m['page']}): \"{m['quote']}\""
                    )
                    # Build clean 1-line verified chunk per candidate (Levy et al. 2025: avoids multi-doc raw snippet fragmentation!)
                    chunks.append(
                        RetrievedChunk(
                            chunk_id=f"{m['resume_id']}_pf_p{m['page']}",
                            resume_id=m["resume_id"],
                            candidate_name=m["name"],
                            page=m["page"],
                            section="VERIFIED_EVIDENCE",
                            text=m["quote"],
                            raw_text=m["quote"],
                            dense_score=0.80,
                            rerank_score=0.60,
                            final_score=0.80,
                        )
                    )
                extra_notes = "\n".join(lines)
                return chunks, extra_notes, prefilter_matches

        # Standard / fallback path
        q_toks = content_tokens(question)
        loc_filter = _extract_location_filter(question, index)

        catalog_hits: list[str] = []
        for rid, rec in index.catalog.items():
            full_doc_low = " ".join(index.pages_store.get(rid, {}).values()).lower()
            if loc_filter and loc_filter in full_doc_low:
                catalog_hits.append(rid)
                continue
            specific = [
                t for t in q_toks
                if len(t) >= 3 and t not in {"hold", "holds", "list", "skills", "projects", "certification", "certifications", "located", "both", "among", "experience", "with", "their", "have"}
            ]
            if specific and all(t in full_doc_low for t in specific):
                catalog_hits.append(rid)

        chunks = []
        seen_cid = set()
        if catalog_hits:
            names = [f"{index.catalog[r].get('name')} ({r})" for r in catalog_hits]
            extra_notes = "=== CATALOG FILTER MATCHES ===\nCandidates matching query criteria: " + ", ".join(names)
            for rid in catalog_hits[:6]:
                per_cand = index.retrieve(question, top_k=2, allowed_resume_ids={rid})
                for ch in per_cand:
                    if ch.chunk_id not in seen_cid:
                        seen_cid.add(ch.chunk_id)
                        chunks.append(ch)

        global_hits = index.retrieve(question, top_k=max(6, settings.top_k_final))
        for ch in global_hits:
            if ch.chunk_id not in seen_cid and len(chunks) < 8:
                seen_cid.add(ch.chunk_id)
                chunks.append(ch)
        return chunks, extra_notes, prefilter_matches

    # Single-candidate query
    if len(mentioned_rids) == 1:
        if decomposed:
            full_chunks = _build_full_profile_chunks(mentioned_rids[0], question, index, max_pages=2)
            if full_chunks:
                return full_chunks, extra_notes, prefilter_matches
        chunks = index.retrieve(question, top_k=settings.top_k_final, allowed_resume_ids={mentioned_rids[0]})
        if chunks:
            return chunks, extra_notes, prefilter_matches

    return index.retrieve(question, top_k=settings.top_k_final), extra_notes, prefilter_matches


def _verify_and_complete_answer(
    answer_text: str,
    rationale_text: str,
    question: str,
    query_type: str,
    prefilter_matches: list[dict[str, Any]],
    extra_notes: str,
    index: ResumeIndex | None = None,
) -> str:
    """Neuro-Symbolic Completeness Verifier (StructGPT, EMNLP 2023; PAL, ICML 2023).

    Fixes 3B small-LM synthesis degenerations (anaphoric/index compression like 'All three candidates' or
    'Candidates 1, 2, and 4', aggregation name drops, and bare-name JD answers missing rationale) strictly
    from verified retrieved records while preserving valid LLM semantic filtering. 100% domain-agnostic.
    """
    import unicodedata

    def _norm(s: str) -> str:
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()

    ans_norm = _norm(answer_text)

    # 1. Verified SRAG / prefilter completeness check (multi_candidate, aggregation, conjunctive jd_relevance)
    if prefilter_matches:
        n_m = len(prefilter_matches)
        names = [str(m.get("name") or m.get("resume_id")) for m in prefilter_matches]

        def _is_named(nm: str) -> bool:
            nm_n = _norm(nm)
            if not nm_n:
                return False
            if nm_n in ans_norm:
                return True
            parts = [p for p in nm_n.split() if len(p) >= 3]
            return len(parts) >= 2 and parts[0] in ans_norm and parts[-1] in ans_norm

        named_count = sum(1 for nm in names if _is_named(nm))
        has_anaphoric_compression = bool(
            re.search(r"\bcandidates?\s+\d+", answer_text, flags=re.I)
            or re.search(
                r"\ball\s+(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:candidates?|applicants?|resumes?)\b",
                answer_text,
                flags=re.I,
            )
        )

        needs_completion = (
            named_count == 0
            or has_anaphoric_compression
            or (query_type == "aggregation" and n_m >= 2 and named_count < n_m)
            or (query_type == "jd_relevance" and n_m >= 2 and named_count < n_m)
        )
        if needs_completion:
            name_list = (
                names[0]
                if n_m == 1
                else (", ".join(names[:-1]) + f", and {names[-1]}")
            )
            ev_parts = []
            for m in prefilter_matches[:8]:
                q_snip = str(m.get("quote") or "").strip()[:120]
                if q_snip:
                    ev_parts.append(f"{m['name']} (p.{m.get('page', 1)}: \"{q_snip}\")")
            ev_str = (" Supporting evidence: " + "; ".join(ev_parts) + ".") if ev_parts else ""
            if query_type == "aggregation":
                return f"{n_m} candidates match the criteria: {name_list}.{ev_str}"
            if query_type == "jd_relevance":
                return f"{name_list} combine all the specified job description requirements.{ev_str}"
            return f"The matching candidates are {name_list}.{ev_str}"
        return answer_text

    # 2. Schema-guided JD rationale completion (prevents bare-name answers like "CHARLIE KELMECKIS" omitting "why?")
    if query_type == "jd_relevance" and len(answer_text.split()) < 14:
        combined = answer_text
        if rationale_text and _norm(rationale_text)[:40] not in _norm(combined):
            combined = f"{combined}: {rationale_text}" if combined else rationale_text
        if len(combined.split()) < 14 and extra_notes:
            rank_lines = [ln.strip() for ln in extra_notes.splitlines() if ln.strip().startswith("Rank #")]
            chosen_line = None
            for rl in rank_lines:
                m_nm = re.search(r"Rank #\d+:\s*([^(]+)\(", rl)
                if m_nm and _norm(m_nm.group(1).strip()) in _norm(combined):
                    chosen_line = rl
                    break
            if not chosen_line and rank_lines:
                chosen_line = rank_lines[0]
            if chosen_line:
                combined = f"{combined} — grounded in resume evidence: {chosen_line}"
        return combined

    return answer_text


def answer_question(
    question_id: str,
    question: str,
    index: ResumeIndex,
    settings: Settings,
    llm_client: LLMClient,
) -> dict[str, Any]:
    """Answer a single question with grounded citations and refusal handling."""
    t0 = time.perf_counter()
    mentioned_rids = index.find_mentioned_resumes(question)
    query_type = _detect_query_type(question, mentioned_rids)
    qa_mode = getattr(settings, "qa_mode", "srag")
    decomposed = qa_mode in {"decomposed", "srag"}

    # Entity-Isolated Map-Reduce Comparison (eliminates cross-entity bleed on 3B models)
    if decomposed and query_type == "comparison" and len(mentioned_rids) >= 2:
        probe_chunks = index.retrieve(question, top_k=4, allowed_resume_ids=set(mentioned_rids[:3]))
        refusal_reason = _check_unanswerable_gate(question, probe_chunks, index, settings, mentioned_rids=mentioned_rids)
        if refusal_reason:
            return {
                "id": question_id,
                "answer": f"I cannot find this information in the provided resumes. ({refusal_reason})",
                "citations": [],
                "answerable": False,
                "_debug": {
                    "query_type": query_type,
                    "refusal_gate": refusal_reason,
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "retrieved_sources": [],
                },
            }
        return _answer_comparison_decomposed(
            question_id=question_id,
            question=question,
            mentioned_rids=mentioned_rids,
            index=index,
            settings=settings,
            llm_client=llm_client,
            t0=t0,
        )

    retrieved, extra_notes, prefilter_matches = _select_chunks_for_query(
        question=question,
        query_type=query_type,
        mentioned_rids=mentioned_rids,
        index=index,
        settings=settings,
        llm_client=llm_client,
    )

    # Pre-generation CRAG refusal gate
    refusal_reason = _check_unanswerable_gate(
        question,
        retrieved,
        index,
        settings,
        mentioned_rids=mentioned_rids,
        has_verified_prefilter=bool(prefilter_matches),
    )
    if refusal_reason:
        return {
            "id": question_id,
            "answer": f"I cannot find this information in the provided resumes. ({refusal_reason})",
            "citations": [],
            "answerable": False,
            "_debug": {
                "query_type": query_type,
                "refusal_gate": refusal_reason,
                "latency_s": round(time.perf_counter() - t0, 3),
                "retrieved_sources": [{"resume_id": c.resume_id, "page": c.page, "score": round(c.final_score, 4)} for c in retrieved],
            },
        }

    # Build grounded prompt context (Levy et al. 2025: avoid duplicating raw fragmented snippets when clean numbered SRAG table is provided)
    ctx_blocks = []
    if extra_notes:
        ctx_blocks.append(extra_notes)
    if not (decomposed and prefilter_matches and query_type in {"multi_candidate", "aggregation"}):
        ctx_blocks.append("=== RESUME EVIDENCE EXCERPTS ===")
        for i, ch in enumerate(retrieved, start=1):
            ctx_blocks.append(
                f"[Excerpt {i} | resume_id={ch.resume_id} | candidate={ch.candidate_name} | page={ch.page}]\n"
                f"{ch.raw_text}"
            )
    user_prompt = "\n\n".join(ctx_blocks) + f"\n\n=== QUESTION ===\n{question}"

    sys_prompt = JD_QA_SYSTEM_PROMPT if (decomposed and query_type == "jd_relevance" and not prefilter_matches) else QA_SYSTEM_PROMPT
    try:
        raw_resp, _ = llm_client.chat_json(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=950,
        )
    except Exception:
        raw_resp = {
            "answer": "I cannot find this information in the provided resumes.",
            "answerable": False,
            "citations": [],
        }

    answer_text = _flatten_answer_to_prose(raw_resp.get("answer"))
    rationale_text = _flatten_answer_to_prose(raw_resp.get("rationale"))
    answerable = bool(raw_resp.get("answerable", True))
    raw_citations = raw_resp.get("citations") or []

    # Neuro-Symbolic Completeness Verifier (StructGPT, EMNLP 2023; PAL, ICML 2023):
    # Prevents 3B anaphoric compression ("All three candidates", "Candidates 1, 2, 4"), aggregation name drops,
    # and bare-name JD answers without rationale while preserving valid semantic filtering.
    if decomposed and answerable:
        answer_text = _verify_and_complete_answer(
            answer_text=answer_text,
            rationale_text=rationale_text,
            question=question,
            query_type=query_type,
            prefilter_matches=prefilter_matches,
            extra_notes=extra_notes,
            index=index,
        )

    # Check if the answer text itself indicates refusal
    ans_low = answer_text.lower()
    if any(
        phrase in ans_low
        for phrase in (
            "cannot find", "not mentioned", "not provided", "no information",
            "does not contain", "cannot be determined", "not available in the provided",
        )
    ) and not raw_citations:
        answerable = False

    if not answerable:
        return {
            "id": question_id,
            "answer": answer_text or "I cannot find this information in the provided resumes.",
            "citations": [],
            "answerable": False,
            "_debug": {
                "query_type": query_type,
                "refusal_gate": "llm_refusal",
                "latency_s": round(time.perf_counter() - t0, 3),
                "retrieved_sources": [{"resume_id": c.resume_id, "page": c.page, "score": round(c.final_score, 4)} for c in retrieved],
            },
        }

    # In decomposed pre-filter mode, augment raw_citations with verified prefilter evidence if LLM omitted some
    if decomposed and prefilter_matches:
        cited_rids = {str(c.get("resume_id") or "") for c in raw_citations if isinstance(c, dict)}
        for m in prefilter_matches:
            if m["name"].lower() in answer_text.lower() and m["resume_id"] not in cited_rids:
                raw_citations.append(
                    {"resume_id": m["resume_id"], "page": m["page"], "quote": m["quote"]}
                )

    verified_citations = verify_citations(
        raw_citations,
        retrieved,
        index,
        answer_text,
        max_fallback=max(2, len(prefilter_matches)),
    )
    if not verified_citations:
        return {
            "id": question_id,
            "answer": "I cannot find verified supporting evidence for this question in the provided resumes.",
            "citations": [],
            "answerable": False,
            "_debug": {
                "query_type": query_type,
                "refusal_gate": "citation_verification_failed",
                "latency_s": round(time.perf_counter() - t0, 3),
                "retrieved_sources": [{"resume_id": c.resume_id, "page": c.page, "score": round(c.final_score, 4)} for c in retrieved],
            },
        }

    return {
        "id": question_id,
        "answer": answer_text,
        "citations": verified_citations,
        "answerable": True,
        "_debug": {
            "query_type": query_type,
            "refusal_gate": None,
            "latency_s": round(time.perf_counter() - t0, 3),
            "retrieved_sources": [{"resume_id": c.resume_id, "page": c.page, "score": round(c.final_score, 4)} for c in retrieved],
        },
    }


def answer_questions_file(
    questions_path: Path,
    output_path: Path,
    settings: Settings,
    llm_client: LLMClient | None = None,
    include_debug: bool = False,
) -> dict[str, Any]:
    """Process a JSONL questions file and write mandatory JSONL answers to output_path."""
    t_start = time.perf_counter()
    client = llm_client or LLMClient(settings)
    index = ResumeIndex(settings, llm_client=client)

    questions = []
    with questions_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row.get("id") or f"q{line_no:02d}")
            qtext = str(row.get("question") or row.get("query") or "")
            questions.append((qid, qtext))

    # Batch-embed all queries + JD variants once before LLM generation to prevent VRAM model thrashing
    jd_text = (
        settings.job_description_path.read_text(encoding="utf-8")
        if settings.job_description_path.exists()
        else ""
    )
    pre_queries = [qtext for _, qtext in questions]
    for _, qtext in questions:
        if jd_text and any(k in qtext.lower() for k in ("job description", "target role", "best fit", "most relevant", "aligned with")):
            pre_queries.append(f"{qtext} {jd_text[:400]}")
            loc_f = _extract_location_filter(qtext, index)
            index.score_candidates_for_jd(jd_text, location_filter=loc_f)
    index.precompute_query_embeddings(pre_queries)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with output_path.open("w", encoding="utf-8") as out_f:
        for qid, qtext in questions:
            res = answer_question(qid, qtext, index, settings, client)
            results.append(res)
            public_row = {
                "id": res["id"],
                "answer": res["answer"],
                "citations": res["citations"],
                "answerable": res["answerable"],
            }
            if include_debug:
                public_row["_debug"] = res.get("_debug")
            out_f.write(json.dumps(public_row, ensure_ascii=False) + "\n")

    return {
        "num_questions": len(results),
        "total_latency_s": round(time.perf_counter() - t_start, 3),
        "avg_latency_s": round((time.perf_counter() - t_start) / max(1, len(results)), 3),
        "usage": client.usage.to_dict(settings),
        "results": results,
    }
