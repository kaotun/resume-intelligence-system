"""Whole-page profile assembly and zero-bleed entity-isolated Map-Reduce candidate comparison."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from src.config import Settings
from src.llm_client import LLMClient
from src.qa.guardrails import _flatten_answer_to_prose, verify_citations
from src.qa.prompts import COMPARE_REDUCE_SYSTEM_PROMPT, ISOLATED_FACT_SYSTEM_PROMPT
from src.retriever import ResumeIndex, RetrievedChunk


def _build_full_profile_chunks(
    rid: str,
    question: str,
    index: ResumeIndex,
    max_pages: int = 2,
) -> list[RetrievedChunk]:
    """Return whole-page RetrievedChunks for a single candidate so sections are never fragmented."""
    rec = index.catalog.get(rid, {})
    cname = str(rec.get("name") or rid)
    pages_map = index.pages_store.get(rid, {})
    if not pages_map:
        return index.retrieve(question, top_k=5, allowed_resume_ids={rid})

    # Determine page priority via retriever if multi-page
    ordered_pages = sorted([int(p) for p in pages_map.keys()])
    if len(ordered_pages) > max_pages:
        ranked_hits = index.retrieve(question, top_k=6, allowed_resume_ids={rid})
        top_pages: list[int] = []
        for h in ranked_hits:
            if h.page not in top_pages:
                top_pages.append(h.page)
            if len(top_pages) >= max_pages:
                break
        for p in ordered_pages:
            if len(top_pages) < max_pages and p not in top_pages:
                top_pages.append(p)
        selected_pages = sorted(top_pages)
    else:
        selected_pages = ordered_pages

    # Still fetch top retriever scores for gate calibration
    probe = index.retrieve(question, top_k=2, allowed_resume_ids={rid})
    ref_dense = max((c.dense_score for c in probe), default=0.75)
    ref_rerank = probe[0].rerank_score if (probe and probe[0].rerank_score is not None) else None

    out: list[RetrievedChunk] = []
    for p in selected_pages:
        p_txt = pages_map.get(str(p), "")
        if not p_txt.strip():
            continue
        out.append(
            RetrievedChunk(
                chunk_id=f"{rid}_fullpage_p{p}",
                resume_id=rid,
                candidate_name=cname,
                page=p,
                section="FULL_PAGE",
                text=f"[Candidate: {cname} | Resume: {rid} | Page: {p}]\n{p_txt[:5500]}",
                raw_text=p_txt[:5500],
                dense_score=ref_dense,
                bm25_score=1.0,
                rrf_score=1.0,
                rerank_score=ref_rerank,
                final_score=ref_rerank if ref_rerank is not None else ref_dense,
            )
        )
    return out


def _answer_comparison_decomposed(
    question_id: str,
    question: str,
    mentioned_rids: list[str],
    index: ResumeIndex,
    settings: Settings,
    llm_client: LLMClient,
    t0: float,
) -> dict[str, Any]:
    """Entity-Isolated Map-Reduce Comparison: isolate each candidate (parallelized if llm_concurrency > 1) before side-by-side synthesis."""
    target_rids = mentioned_rids[:3]

    def _extract_isolated(rid: str) -> tuple[str, str, str, list[dict[str, Any]], list[RetrievedChunk]]:
        rec = index.catalog.get(rid, {})
        cname = str(rec.get("name") or rid)
        cand_chunks = _build_full_profile_chunks(rid, question, index, max_pages=2)

        certs = ", ".join(c.get("name", "") for c in (rec.get("certifications") or [])) or "None"
        skills = ", ".join((rec.get("skills") or [])[:25]) or "None"
        edu_str = "; ".join(
            f"{e.get('degree') or ''} {e.get('field') or ''} at {e.get('institution') or ''}".strip()
            for e in (rec.get("education") or [])
        ) or "None"
        page_blocks = "\n\n".join(
            f"[resume_id={ch.resume_id} | candidate={cname} | page={ch.page}]\n{ch.raw_text}"
            for ch in cand_chunks
        )
        map_prompt = (
            f"=== SINGLE CANDIDATE PROFILE: {cname} (resume_id={rid}) ===\n"
            f"Structured summary: location={rec.get('location')}; education=[{edu_str}]; "
            f"certifications=[{certs}]; skills=[{skills}]\n\n"
            f"=== RESUME TEXT (ONLY {cname}) ===\n{page_blocks}\n\n"
            f"=== COMPARISON QUESTION ===\n{question}\n\n"
            f"Extract ONLY the verified facts about {cname} needed to answer EVERY dimension of this comparison "
            f"(explicitly include education/universities, companies/internships, projects, skills, certifications, or locations from the Structured summary and resume text whenever asked)."
        )
        try:
            res, _ = llm_client.chat_json(
                system_prompt=ISOLATED_FACT_SYSTEM_PROMPT,
                user_prompt=map_prompt,
                temperature=0.0,
                max_tokens=600,
            )
            facts = _flatten_answer_to_prose(res.get("facts"))
            raw_cits = res.get("citations") or []
        except Exception:
            facts = f"{cname}: skills=[{skills}]; education=[{edu_str}]; certifications=[{certs}]."
            raw_cits = []

        v_cits = verify_citations(raw_cits, cand_chunks, index, facts, max_fallback=2)
        return rid, cname, facts, v_cits, cand_chunks

    workers = min(max(1, getattr(settings, "llm_concurrency", 1)), max(1, len(target_rids)))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            mapped = list(ex.map(_extract_isolated, target_rids))
    else:
        mapped = [_extract_isolated(rid) for rid in target_rids]

    isolated_facts: list[tuple[str, str, str]] = []
    all_verified_cits: list[dict[str, Any]] = []
    all_retrieved: list[RetrievedChunk] = []
    for rid, cname, facts, v_cits, cand_chunks in mapped:
        isolated_facts.append((rid, cname, facts))
        all_verified_cits.extend(v_cits)
        all_retrieved.extend(cand_chunks)

    # Deduplicate combined citations
    dedup_cits: list[dict[str, Any]] = []
    seen_c: set[tuple[str, int]] = set()
    for c in all_verified_cits:
        k = (c["resume_id"], int(c["page"]))
        if k not in seen_c:
            seen_c.add(k)
            dedup_cits.append(c)

    # Reduce step: preserve verbatim per-candidate isolated facts (mathematically eliminates cross-entity bleed on 3B models)
    # and ask the Reduce step ONLY for a concise 1-sentence contrastive difference.
    isolated_summary = " ".join(f"{cname}: {facts}" for _, cname, facts in isolated_facts if facts)
    sheets = "\n\n".join(
        f"=== VERIFIED FACT SHEET [ONLY FOR {cname} | resume_id={rid} — DO NOT ATTRIBUTE TO ANY OTHER CANDIDATE] ===\n{facts}"
        for rid, cname, facts in isolated_facts
    )
    reduce_prompt = (
        f"{sheets}\n\n=== COMPARISON QUESTION ===\n{question}\n\n"
        "Write a concise 1-2 sentence contrastive summary highlighting the key differences or similarities strictly from the fact sheets above. "
        "NEVER attribute Candidate A's schools/companies/credentials to Candidate B."
    )
    diff_summary = ""
    try:
        comp_resp, _ = llm_client.chat_json(
            system_prompt=COMPARE_REDUCE_SYSTEM_PROMPT,
            user_prompt=reduce_prompt,
            temperature=0.0,
            max_tokens=300,
        )
        diff_summary = _flatten_answer_to_prose(comp_resp.get("answer"))
    except Exception:
        diff_summary = ""

    low_diff = diff_summary.lower()
    if (
        diff_summary
        and not any(
            bad in low_diff
            for bad in ("no overlapping information", "no comparison can be made", "cannot be compared", "cannot find")
        )
    ):
        final_answer = f"{isolated_summary} Comparison summary: {diff_summary}"
    else:
        final_answer = isolated_summary

    return {
        "id": question_id,
        "answer": final_answer,
        "citations": dedup_cits,
        "answerable": bool(dedup_cits),
        "_debug": {
            "query_type": "comparison_decomposed",
            "refusal_gate": None,
            "latency_s": round(time.perf_counter() - t0, 3),
            "retrieved_sources": [{"resume_id": c.resume_id, "page": c.page, "score": round(c.final_score, 4)} for c in all_retrieved],
        },
    }
