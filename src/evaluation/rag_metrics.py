"""Retrieval (Recall@K, MRR), QA Correctness (Deterministic + RocketEval/CheckEval Judge), Citation, and Refusal metrics."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from src.llm_client import LLMClient
from src.qa import _normalize_ws, _verify_and_snap_quote
from src.retriever import ResumeIndex


JUDGE_SYSTEM_PROMPT = """You are a strict, calibrated evaluation judge for a Resume QA benchmark using binary checklist grading (RocketEval, arXiv:2503.05142; CheckEval, arXiv:2403.18771).

Evaluate PREDICTED ANSWER against EXPECTED ANSWER and CHECKLIST ITEMS for the given QUESTION.
Return ONLY a valid JSON object:
{
  "checklist_hits": [true, false],
  "direct_contradiction": false,
  "missing_core_answer": false,
  "reason": "<brief 1-sentence justification>"
}

Strict Calibration Rules:
1. CHECKLIST ITEMS: Return one boolean per checklist item (true if the predicted answer captures that entity/fact semantically, false otherwise).
2. SURFACE-FORM INVARIANCE: Ignore capitalization ("CHARLIE KELMECKIS" == "Charlie Kelmeckis"), Unicode accents ("Seán Ó Murchú" == "Sean O Murchu"), spacing/abbreviations ("Ph.D." == "PhD", "3.83 / 4.0" == "3.83/4.0"), and concise direct answers (e.g., answering a candidate's name directly to a "Which candidate...?" question).
3. EXTRA-FACT NEUTRALITY (Reference-as-Minimum): EXPECTED ANSWER is a short summary, NOT exhaustive. Extra true details supported by the resume citations (e.g., additional degrees, certifications, projects, or valid corpus candidates) MUST NOT trigger "direct_contradiction": true.
4. CONTRADICTION & OMISSION: Set "direct_contradiction": true ONLY when PREDICTED ANSWER directly contradicts EXPECTED ANSWER (e.g., wrong employer/school attribution, swapping facts between two candidates, wrong number/count, or fabricated claim). Set "missing_core_answer": true ONLY when a core requested candidate, count, or dimension asked in QUESTION is missing.
"""


def _ascii_fold(s: Any) -> str:
    import unicodedata

    if s is None:
        return ""
    raw = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", raw).strip().lower()


def evaluate_retrieval(
    index: ResumeIndex,
    qa_gold: list[dict[str, Any]],
    retrieval_mode: str,
    use_reranker: bool,
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Compute Recall@K and MRR on answerable questions at both (resume_id, page) and resume_id levels."""
    answerable_qs = [q for q in qa_gold if q.get("answerable", True) and q.get("sources")]
    max_k = max(ks)
    index.precompute_query_embeddings([q["question"] for q in answerable_qs])

    page_recalls = {k: [] for k in ks}
    doc_recalls = {k: [] for k in ks}
    page_rrs: list[float] = []
    doc_rrs: list[float] = []
    per_query: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for q in answerable_qs:
        gold_pairs = {(s["resume_id"], int(s["page"])) for s in q["sources"]}
        gold_docs = {s["resume_id"] for s in q["sources"]}

        hits = index.retrieve(
            query=q["question"],
            top_k=max_k,
            retrieval_mode=retrieval_mode,
            use_reranker=use_reranker,
        )

        # Deduplicate ranked (resume_id, page) and resume_id lists preserving first-hit rank
        ranked_pairs: list[tuple[str, int]] = []
        ranked_docs: list[str] = []
        for h in hits:
            pair = (h.resume_id, int(h.page))
            if pair not in ranked_pairs:
                ranked_pairs.append(pair)
            if h.resume_id not in ranked_docs:
                ranked_docs.append(h.resume_id)

        for k in ks:
            top_pairs = set(ranked_pairs[:k])
            top_docs = set(ranked_docs[:k])
            page_recalls[k].append(len(gold_pairs & top_pairs) / len(gold_pairs))
            doc_recalls[k].append(len(gold_docs & top_docs) / len(gold_docs))

        # Reciprocal rank of first relevant hit
        p_rr = 0.0
        for rank, pair in enumerate(ranked_pairs, start=1):
            if pair in gold_pairs:
                p_rr = 1.0 / rank
                break
        page_rrs.append(p_rr)

        d_rr = 0.0
        for rank, rid in enumerate(ranked_docs, start=1):
            if rid in gold_docs:
                d_rr = 1.0 / rank
                break
        doc_rrs.append(d_rr)

        per_query.append(
            {
                "id": q["id"],
                "category": q.get("category"),
                "gold_sources": [list(p) for p in sorted(gold_pairs)],
                "top5_retrieved": [list(p) for p in ranked_pairs[:5]],
                "page_rr": round(p_rr, 4),
                "page_recall_at_5": round(page_recalls[5][-1], 4),
            }
        )

    dt = time.perf_counter() - t0
    n = max(1, len(answerable_qs))
    return {
        "num_queries": len(answerable_qs),
        "avg_retrieval_latency_s": round(dt / n, 4),
        "page_level": {
            **{f"recall@{k}": round(sum(page_recalls[k]) / n, 4) for k in ks},
            "mrr": round(sum(page_rrs) / n, 4),
        },
        "resume_level": {
            **{f"recall@{k}": round(sum(doc_recalls[k]) / n, 4) for k in ks},
            "mrr": round(sum(doc_rrs) / n, 4),
        },
        "per_query": per_query,
    }


def _compute_cohens_kappa(y_human: list[bool], y_judge: list[bool]) -> float:
    n = len(y_human)
    if n == 0:
        return 0.0
    agree = sum(1 for a, b in zip(y_human, y_judge) if a == b)
    po = agree / n
    p_h_true = sum(1 for a in y_human if a) / n
    p_j_true = sum(1 for b in y_judge if b) / n
    pe = p_h_true * p_j_true + (1 - p_h_true) * (1 - p_j_true)
    if abs(1.0 - pe) < 1e-9:
        return 1.0 if abs(po - 1.0) < 1e-9 else 0.0
    return (po - pe) / (1.0 - pe)


def evaluate_qa(
    answers: list[dict[str, Any]],
    qa_gold: list[dict[str, Any]],
    index: ResumeIndex,
    llm_client: LLMClient | None = None,
    use_llm_judge: bool = True,
    judge_validation_path: Path | None = None,
) -> dict[str, Any]:
    """Compute QA Answer Correctness (Deterministic + LLM-Judge), Citation Accuracy, and Refusal Rates."""
    ans_by_id = {a["id"]: a for a in answers}

    det_correct = 0
    judge_correct = 0
    keypoint_scores: list[float] = []
    source_matched = 0
    citation_strict_correct = 0
    total_citations = 0
    grounded_citations = 0

    answerable_total = 0
    false_refusals = 0
    unanswerable_total = 0
    correct_refusals = 0

    per_item: list[dict[str, Any]] = []

    for q in qa_gold:
        qid = q["id"]
        gold_ans_flag = bool(q.get("answerable", True))
        pred = ans_by_id.get(qid, {"id": qid, "answer": "", "citations": [], "answerable": False})
        pred_ans_flag = bool(pred.get("answerable", False))
        pred_text = str(pred.get("answer") or "")
        pred_cits = pred.get("citations") or []

        if not gold_ans_flag:
            unanswerable_total += 1
            refused_correctly = (not pred_ans_flag) and (len(pred_cits) == 0)
            if refused_correctly:
                correct_refusals += 1
            per_item.append(
                {
                    "id": qid,
                    "category": q.get("category"),
                    "gold_answerable": False,
                    "pred_answerable": pred_ans_flag,
                    "refused_correctly": refused_correctly,
                    "pred_answer": pred_text,
                }
            )
            continue

        # Answerable question
        answerable_total += 1
        if not pred_ans_flag:
            false_refusals += 1

        # 1. Deterministic keypoint coverage
        keypoints = q.get("expected_keypoints") or []
        ans_low = _ascii_fold(pred_text)
        if keypoints:
            hits = sum(1 for kp in keypoints if _ascii_fold(kp) in ans_low)
            kp_cov = hits / len(keypoints)
        else:
            kp_cov = 1.0 if pred_ans_flag and pred_text else 0.0
        keypoint_scores.append(kp_cov)
        is_det_correct = pred_ans_flag and (kp_cov >= 0.65)
        if is_det_correct:
            det_correct += 1

        # 2. Optional LLM-as-a-Judge (RocketEval/CheckEval atomic binary checklist + Extra-Fact Neutrality)
        is_judge_correct: bool | None = None
        judge_reason: str | None = None
        if use_llm_judge and llm_client is not None:
            if not pred_ans_flag:
                is_judge_correct = False
                judge_reason = "System wrongly refused an answerable question."
            else:
                cit_snippets = "; ".join(
                    f"[{c.get('resume_id')} p.{c.get('page')}]: \"{str(c.get('quote') or '')[:110]}\""
                    for c in pred_cits[:5]
                ) or "None"
                checklist_str = (
                    "\n".join(f"  {i}. {kp}" for i, kp in enumerate(keypoints, start=1))
                    if keypoints
                    else "  1. Core answer matches EXPECTED ANSWER"
                )
                try:
                    j_resp, _ = llm_client.chat_json(
                        system_prompt=JUDGE_SYSTEM_PROMPT,
                        user_prompt=(
                            f"QUESTION: {q['question']}\n"
                            f"EXPECTED ANSWER (minimum summary): {q['expected_answer']}\n"
                            f"CHECKLIST ITEMS ({max(1, len(keypoints))} items):\n{checklist_str}\n"
                            f"PREDICTED ANSWER: {pred_text}\n"
                            f"VERIFIED RESUME CITATIONS: {cit_snippets}"
                        ),
                        temperature=0.0,
                        max_tokens=260,
                    )
                    raw_hits = j_resp.get("checklist_hits")
                    if isinstance(raw_hits, list) and len(raw_hits) == len(keypoints) and keypoints:
                        # Combine semantic checklist judgment with exact Unicode-normalized match to eliminate 3B spelling/case false negatives
                        merged_hits = [
                            bool(h) or (_ascii_fold(kp) in ans_low)
                            for h, kp in zip(raw_hits, keypoints)
                        ]
                        j_cov = sum(1 for x in merged_hits if x) / len(merged_hits)
                    elif isinstance(raw_hits, list) and raw_hits:
                        j_cov = sum(1 for x in raw_hits if bool(x)) / len(raw_hits)
                    else:
                        j_cov = kp_cov
                    has_contra = bool(j_resp.get("direct_contradiction", False))
                    missing_core = bool(j_resp.get("missing_core_answer", False))
                    # Support legacy {"correct": ...} fallback if model omits checklist fields
                    if "checklist_hits" not in j_resp and "correct" in j_resp:
                        is_judge_correct = bool(j_resp.get("correct", False))
                    else:
                        is_judge_correct = (j_cov >= 0.65) and (not has_contra) and (not missing_core)
                    judge_reason = (
                        f"[cov={j_cov:.2f}, contra={has_contra}, miss={missing_core}] "
                        + str(j_resp.get("reason") or "")
                    )
                except Exception as exc:
                    is_judge_correct = is_det_correct
                    judge_reason = f"judge_fallback: {exc}"
            if is_judge_correct:
                judge_correct += 1

        # 3. Citation verification (gold source match + verbatim quote groundedness)
        gold_pairs = {(s["resume_id"], int(s["page"])) for s in (q.get("sources") or [])}
        pred_pairs = set()
        item_grounded_all = len(pred_cits) > 0
        for cit in pred_cits:
            total_citations += 1
            rid = str(cit.get("resume_id") or "")
            page = int(cit.get("page", 1))
            quote = str(cit.get("quote") or "")
            pred_pairs.add((rid, page))
            page_text = index.pages_store.get(rid, {}).get(str(page), "")
            q_norm = _normalize_ws(quote)
            p_norm = _normalize_ws(page_text)
            is_verbatim = bool(q_norm and len(q_norm) >= 6 and q_norm in p_norm)
            if not is_verbatim and page_text and quote:
                is_verbatim = _verify_and_snap_quote(quote, page_text) is not None
            if is_verbatim:
                grounded_citations += 1
            else:
                item_grounded_all = False

        has_gold_source = bool(gold_pairs & pred_pairs) if gold_pairs else True
        if has_gold_source:
            source_matched += 1
        if pred_ans_flag and has_gold_source and item_grounded_all:
            citation_strict_correct += 1

        per_item.append(
            {
                "id": qid,
                "category": q.get("category"),
                "gold_answerable": True,
                "pred_answerable": pred_ans_flag,
                "keypoint_coverage": round(kp_cov, 4),
                "det_correct": is_det_correct,
                "judge_correct": is_judge_correct,
                "judge_reason": judge_reason,
                "gold_sources": [list(p) for p in sorted(gold_pairs)],
                "pred_citations": pred_cits,
                "source_matched": has_gold_source,
                "quotes_grounded": item_grounded_all,
                "pred_answer": pred_text,
            }
        )

    out: dict[str, Any] = {
        "num_total": len(qa_gold),
        "num_answerable": answerable_total,
        "num_unanswerable": unanswerable_total,
        "answer_correctness_deterministic": round(det_correct / max(1, answerable_total), 4),
        "avg_keypoint_coverage": round(sum(keypoint_scores) / max(1, len(keypoint_scores)), 4),
        "answer_correctness_llm_judge": (
            round(judge_correct / max(1, answerable_total), 4) if use_llm_judge and llm_client else None
        ),
        "citation_source_match_rate": round(source_matched / max(1, answerable_total), 4),
        "citation_quote_grounded_rate": round(grounded_citations / max(1, total_citations), 4),
        "citation_accuracy": round(citation_strict_correct / max(1, answerable_total), 4),
        "correct_refusal_rate": round(correct_refusals / max(1, unanswerable_total), 4),
        "false_refusal_rate": round(false_refusals / max(1, answerable_total), 4),
        "per_item": per_item,
    }

    # Include hand-validation agreement statistics for LLM-as-a-judge if file exists
    if judge_validation_path and judge_validation_path.exists():
        raw_val = json.loads(judge_validation_path.read_text(encoding="utf-8"))
        val_rows = raw_val["items"] if isinstance(raw_val, dict) and "items" in raw_val else raw_val
        judge_by_id = {x["id"]: x.get("judge_correct") for x in per_item if x.get("gold_answerable")}
        y_h, y_j = [], []
        for row in val_rows:
            qid = row["id"]
            if qid in judge_by_id and judge_by_id[qid] is not None:
                y_h.append(bool(row["human_correct"]))
                y_j.append(bool(judge_by_id[qid]))
        if y_h:
            agree_rate = sum(1 for a, b in zip(y_h, y_j) if a == b) / len(y_h)
            out["judge_hand_validation"] = {
                "num_items": len(y_h),
                "human_accuracy": round(sum(y_h) / len(y_h), 4),
                "judge_accuracy": round(sum(y_j) / len(y_j), 4),
                "agreement_rate": round(agree_rate, 4),
                "cohens_kappa": round(_compute_cohens_kappa(y_h, y_j), 4),
            }

    return out


def _load_qa_gold(qa_gold_path: Path) -> list[dict[str, Any]]:
    rows = []
    with qa_gold_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
