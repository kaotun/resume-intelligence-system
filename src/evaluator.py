"""End-to-end Evaluation Suite for IE, Retrieval, QA, Citation Grounding, Refusal, and Task 2 Ablations."""

from __future__ import annotations

import difflib
import json
import re
import time
from pathlib import Path
from typing import Any

from src.config import ROOT_DIR, Settings
from src.extractor import extract_directory
from src.indexer import index_directory
from src.llm_client import LLMClient
from src.qa import _normalize_ws, _verify_and_snap_quote, answer_questions_file
from src.retriever import ResumeIndex


IE_FIELDS = [
    "name",
    "email",
    "phone",
    "education",
    "experience",
    "skills",
    "projects",
    "certifications",
]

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


def _norm_str(s: Any) -> str:
    if s is None:
        return ""
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _norm_alnum(s: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _norm_str(s)).strip()


def _norm_phone(s: Any) -> str:
    return re.sub(r"\D", "", str(s or ""))


def _str_sim(a: str, b: str) -> float:
    na, nb = _norm_alnum(a), _norm_alnum(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    seq = difflib.SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jacc = len(ta & tb) / max(1, len(ta | tb))
    return max(seq, jacc)


def _greedy_list_match(
    gold_items: list[str],
    pred_items: list[str],
    threshold: float = 0.75,
) -> tuple[int, int, int, list[str], list[str]]:
    """Greedy 1-to-1 bipartite matching returning (tp, fp, fn, missed_gold, extra_pred)."""
    used_pred: set[int] = set()
    tp = 0
    missed: list[str] = []

    for g in gold_items:
        best_j = -1
        best_sim = 0.0
        for j, p in enumerate(pred_items):
            if j in used_pred:
                continue
            sim = _str_sim(g, p)
            if sim > best_sim:
                best_sim = sim
                best_j = j
        if best_j != -1 and best_sim >= threshold:
            used_pred.add(best_j)
            tp += 1
        else:
            missed.append(g)

    extra = [pred_items[j] for j in range(len(pred_items)) if j not in used_pred]
    fp = len(extra)
    fn = len(missed)
    return tp, fp, fn, missed, extra


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def _edu_sig(item: dict[str, Any]) -> str:
    return " ".join(str(item.get(k) or "") for k in ("institution", "degree", "field")).strip()


def _exp_sig(item: dict[str, Any]) -> str:
    return " ".join(str(item.get(k) or "") for k in ("company", "title")).strip()


def _proj_sig(item: dict[str, Any]) -> str:
    return str(item.get("name") or "").strip()


def _cert_sig(item: dict[str, Any]) -> str:
    return str(item.get("name") or "").strip()


def evaluate_ie(
    extracted_dir: Path,
    ie_gold_path: Path,
) -> dict[str, Any]:
    """Compute field-level Precision, Recall, F1 + breakdowns by input_type and layout."""
    gold_data: dict[str, dict[str, Any]] = json.loads(ie_gold_path.read_text(encoding="utf-8"))

    field_counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in IE_FIELDS}
    by_format: dict[str, dict[str, int]] = {}
    by_layout: dict[str, dict[str, int]] = {}
    per_resume: list[dict[str, Any]] = []

    for rid, gold in sorted(gold_data.items()):
        pred_path = extracted_dir / f"{rid}.json"
        pred = json.loads(pred_path.read_text(encoding="utf-8")) if pred_path.exists() else {}

        fmt = str(gold.get("input_type", "unknown"))
        lay = str(gold.get("layout", "unknown"))
        by_format.setdefault(fmt, {"tp": 0, "fp": 0, "fn": 0})
        by_layout.setdefault(lay, {"tp": 0, "fp": 0, "fn": 0})

        r_tp = r_fp = r_fn = 0
        errors: list[dict[str, Any]] = []

        # 1. Scalar fields: name, email, phone
        for scalar_f in ("name", "email", "phone"):
            g_val = gold.get(scalar_f)
            p_val = pred.get(scalar_f)
            if not g_val and not p_val:
                continue
            if scalar_f == "email":
                match = _norm_str(g_val) == _norm_str(p_val)
            elif scalar_f == "phone":
                match = bool(_norm_phone(g_val)) and _norm_phone(g_val) == _norm_phone(p_val)
            else:
                match = _str_sim(str(g_val or ""), str(p_val or "")) >= 0.88

            if g_val and p_val and match:
                tp, fp, fn = 1, 0, 0
            elif g_val and p_val and not match:
                tp, fp, fn = 0, 1, 1
                errors.append({"field": scalar_f, "gold": g_val, "pred": p_val})
            elif g_val and not p_val:
                tp, fp, fn = 0, 0, 1
                errors.append({"field": scalar_f, "gold": g_val, "pred": None})
            else:
                tp, fp, fn = 0, 1, 0
                errors.append({"field": scalar_f, "gold": None, "pred": p_val})

            field_counts[scalar_f]["tp"] += tp
            field_counts[scalar_f]["fp"] += fp
            field_counts[scalar_f]["fn"] += fn
            r_tp += tp
            r_fp += fp
            r_fn += fn

        # 2. List fields
        list_specs = [
            ("education", [_edu_sig(x) for x in (gold.get("education") or [])], [_edu_sig(x) for x in (pred.get("education") or [])], 0.70),
            ("experience", [_exp_sig(x) for x in (gold.get("experience") or [])], [_exp_sig(x) for x in (pred.get("experience") or [])], 0.70),
            ("skills", [str(x) for x in (gold.get("skills") or [])], [str(x) for x in (pred.get("skills") or [])], 0.90),
            ("projects", [_proj_sig(x) for x in (gold.get("projects") or [])], [_proj_sig(x) for x in (pred.get("projects") or [])], 0.75),
            ("certifications", [_cert_sig(x) for x in (gold.get("certifications") or [])], [_cert_sig(x) for x in (pred.get("certifications") or [])], 0.75),
        ]
        for fname, g_list, p_list, thr in list_specs:
            tp, fp, fn, missed, extra = _greedy_list_match(g_list, p_list, threshold=thr)
            field_counts[fname]["tp"] += tp
            field_counts[fname]["fp"] += fp
            field_counts[fname]["fn"] += fn
            r_tp += tp
            r_fp += fp
            r_fn += fn
            if missed or extra:
                errors.append({"field": fname, "missed": missed, "extra": extra})

        by_format[fmt]["tp"] += r_tp
        by_format[fmt]["fp"] += r_fp
        by_format[fmt]["fn"] += r_fn
        by_layout[lay]["tp"] += r_tp
        by_layout[lay]["fp"] += r_fp
        by_layout[lay]["fn"] += r_fn

        per_resume.append(
            {
                "resume_id": rid,
                "input_type": fmt,
                "layout": lay,
                "metrics": _prf(r_tp, r_fp, r_fn),
                "errors": errors,
            }
        )

    per_field_metrics = {f: _prf(**field_counts[f]) for f in IE_FIELDS}
    macro_p = sum(m["precision"] for m in per_field_metrics.values()) / len(IE_FIELDS)
    macro_r = sum(m["recall"] for m in per_field_metrics.values()) / len(IE_FIELDS)
    macro_f1 = sum(m["f1"] for m in per_field_metrics.values()) / len(IE_FIELDS)

    tot_tp = sum(c["tp"] for c in field_counts.values())
    tot_fp = sum(c["fp"] for c in field_counts.values())
    tot_fn = sum(c["fn"] for c in field_counts.values())

    return {
        "num_gold_resumes": len(gold_data),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "micro": _prf(tot_tp, tot_fp, tot_fn),
        "per_field": per_field_metrics,
        "by_format": {k: _prf(**v) for k, v in sorted(by_format.items())},
        "by_layout": {k: _prf(**v) for k, v in sorted(by_layout.items())},
        "per_resume": per_resume,
    }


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


def _vision_model_available(settings: Settings) -> bool:
    """Check if configured Vision model is available locally in Ollama (or assume true for remote API)."""
    if "localhost" not in settings.vision_base_url and "127.0.0.1" not in settings.vision_base_url:
        return True
    try:
        import urllib.request

        base = settings.vision_base_url.replace("/v1", "").rstrip("/")
        with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        names = [m.get("name", "") for m in data.get("models", [])]
        return any(settings.vision_model in n or n.startswith(settings.vision_model) for n in names)
    except Exception:
        return False


def run_full_evaluation(
    labels_dir: Path,
    output_metrics_path: Path,
    data_dir: Path | None = None,
    settings: Settings | None = None,
    run_experiments: bool = True,
    reuse_extracted: bool = False,
) -> dict[str, Any]:
    """Reproduce all Task 1 metrics and Task 2 single-variable ablation experiments into metrics.json."""
    base_settings = settings or Settings.from_env()
    resumes_dir = data_dir or (ROOT_DIR / "data" / "resumes")
    ie_gold_path = labels_dir / "ie_gold.json"
    qa_gold_path = labels_dir / "qa_gold.jsonl"
    judge_val_path = labels_dir / "judge_validation.json"
    qa_gold = _load_qa_gold(qa_gold_path)

    work_dir = ROOT_DIR / "output" / "eval_runs"
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1. Baseline IE: RapidOCR + single_pass (shared by B0, E3, E4, E5, E6)
    rapid_sp_dir = work_dir / "extracted_rapidocr_single"
    rapid_sp_meta_path = work_dir / "extract_meta_rapidocr_single.json"
    rapid_sp_settings = base_settings.with_overrides(ocr_mode="rapidocr", ie_mode="single_pass")
    if reuse_extracted and rapid_sp_meta_path.exists() and any(rapid_sp_dir.glob("*.json")):
        print("[Eval] Step 1/6: Reusing cached RapidOCR + single_pass IE outputs...")
        rapid_sp_meta = json.loads(rapid_sp_meta_path.read_text(encoding="utf-8"))
    else:
        rapid_client = LLMClient(rapid_sp_settings)
        print("[Eval] Step 1/6: Running Baseline IE (RapidOCR + single_pass)...")
        rapid_sp_meta = extract_directory(resumes_dir, rapid_sp_dir, rapid_sp_settings, llm_client=rapid_client)
        rapid_sp_meta_path.write_text(json.dumps(rapid_sp_meta, indent=2), encoding="utf-8")
    rapid_sp_ie = evaluate_ie(rapid_sp_dir, ie_gold_path)

    # 2. Experiment E1: Selective Vision OCR + single_pass IE (only OCR changes vs B0)
    vision_available = run_experiments and _vision_model_available(base_settings)
    selvis_sp_dir = work_dir / "extracted_selvis_single"
    selvis_sp_meta_path = work_dir / "extract_meta_selvis_single.json"
    selvis_sp_meta = None
    selvis_sp_ie = None
    if vision_available:
        selvis_sp_settings = base_settings.with_overrides(ocr_mode="selective_vision", ie_mode="single_pass")
        if reuse_extracted and selvis_sp_meta_path.exists() and any(selvis_sp_dir.glob("*.json")):
            print("[Eval] Step 2/6: Reusing cached Selective Vision + single_pass IE outputs...")
            selvis_sp_meta = json.loads(selvis_sp_meta_path.read_text(encoding="utf-8"))
        else:
            selvis_client = LLMClient(selvis_sp_settings)
            print(f"[Eval] Step 2/6: Running E1 IE (Selective Vision {selvis_sp_settings.vision_model} + single_pass)...")
            selvis_sp_meta = extract_directory(resumes_dir, selvis_sp_dir, selvis_sp_settings, llm_client=selvis_client)
            selvis_sp_meta_path.write_text(json.dumps(selvis_sp_meta, indent=2), encoding="utf-8")
        selvis_sp_ie = evaluate_ie(selvis_sp_dir, ie_gold_path)
    else:
        print("[Eval] Step 2/6: Vision model not available locally; skipping E1 Selective Vision.")

    # 3. Experiment E2: RapidOCR + Page-Wise Map-Reduce IE (only IE changes vs B0; reuses RapidOCR parsed pages)
    rapid_mr_dir = work_dir / "extracted_rapidocr_mapreduce"
    rapid_mr_meta_path = work_dir / "extract_meta_rapidocr_mapreduce.json"
    rapid_mr_meta = None
    rapid_mr_ie = None
    if run_experiments:
        rapid_mr_settings = base_settings.with_overrides(ocr_mode="rapidocr", ie_mode="map_reduce")
        if reuse_extracted and rapid_mr_meta_path.exists() and any(rapid_mr_dir.glob("*.json")):
            print("[Eval] Step 3/6: Reusing cached RapidOCR + map_reduce IE outputs...")
            rapid_mr_meta = json.loads(rapid_mr_meta_path.read_text(encoding="utf-8"))
        else:
            mr_client = LLMClient(rapid_mr_settings)
            print("[Eval] Step 3/6: Running E2 IE (RapidOCR + Page-Wise Map-Reduce IE)...")
            rapid_mr_meta = extract_directory(
                resumes_dir,
                rapid_mr_dir,
                rapid_mr_settings,
                llm_client=mr_client,
                reuse_parsed_dir=rapid_sp_dir / "_parsed_pages",
            )
            rapid_mr_meta_path.write_text(json.dumps(rapid_mr_meta, indent=2), encoding="utf-8")
        rapid_mr_ie = evaluate_ie(rapid_mr_dir, ie_gold_path)

    # 4. Combined IE for Final: Selective Vision + Page-Wise Map-Reduce IE (reuses Selective Vision parsed pages)
    final_ext_dir = rapid_mr_dir if rapid_mr_ie else rapid_sp_dir
    final_ext_meta = rapid_mr_meta if rapid_mr_meta else rapid_sp_meta
    final_ie_metrics = rapid_mr_ie if rapid_mr_ie else rapid_sp_ie
    final_ocr_mode = "rapidocr"
    final_ie_mode = "map_reduce" if rapid_mr_ie else "single_pass"
    if run_experiments and vision_available and selvis_sp_meta:
        selvis_mr_dir = work_dir / "extracted_selvis_mapreduce"
        selvis_mr_meta_path = work_dir / "extract_meta_selvis_mapreduce.json"
        selvis_mr_settings = base_settings.with_overrides(ocr_mode="selective_vision", ie_mode="map_reduce")
        if reuse_extracted and selvis_mr_meta_path.exists() and any(selvis_mr_dir.glob("*.json")):
            print("[Eval] Step 4/6: Reusing cached Selective Vision + map_reduce IE outputs for Final...")
            selvis_mr_meta = json.loads(selvis_mr_meta_path.read_text(encoding="utf-8"))
        else:
            sv_mr_client = LLMClient(selvis_mr_settings)
            print("[Eval] Step 4/6: Running Combined IE for Final (Selective Vision + Map-Reduce IE)...")
            selvis_mr_meta = extract_directory(
                resumes_dir,
                selvis_mr_dir,
                selvis_mr_settings,
                llm_client=sv_mr_client,
                reuse_parsed_dir=selvis_sp_dir / "_parsed_pages",
            )
            selvis_mr_meta_path.write_text(json.dumps(selvis_mr_meta, indent=2), encoding="utf-8")
        selvis_mr_ie = evaluate_ie(selvis_mr_dir, ie_gold_path)
        if selvis_mr_ie["micro"]["f1"] >= final_ie_metrics["micro"]["f1"]:
            final_ext_dir = selvis_mr_dir
            final_ext_meta = selvis_mr_meta
            final_ie_metrics = selvis_mr_ie
            final_ocr_mode = "selective_vision"

    # Helper to run an index + retrieval + QA configuration cleanly
    def _eval_rag_config(
        exp_id: str,
        description: str,
        ocr_mode: str,
        ie_mode: str,
        chunking_mode: str,
        retrieval_mode: str,
        use_reranker: bool,
        qa_mode: str,
        ext_dir: Path,
        ext_meta: dict[str, Any],
        ie_metrics: dict[str, Any],
    ) -> dict[str, Any]:
        exp_index_dir = work_dir / f"index_{ocr_mode}_{ie_mode}_{chunking_mode}"
        exp_settings = base_settings.with_overrides(
            ocr_mode=ocr_mode,
            ie_mode=ie_mode,
            chunking_mode=chunking_mode,
            retrieval_mode=retrieval_mode,
            use_reranker=use_reranker,
            qa_mode=qa_mode,
            index_dir=exp_index_dir,
        )
        idx_client = LLMClient(exp_settings)
        if not (exp_index_dir / "index_meta.json").exists():
            idx_meta = index_directory(resumes_dir, exp_settings, extracted_dir=ext_dir, llm_client=idx_client)
        else:
            idx_meta = json.loads((exp_index_dir / "index_meta.json").read_text(encoding="utf-8"))

        ret_client = LLMClient(exp_settings)
        index = ResumeIndex(exp_settings, llm_client=ret_client)
        ret_metrics = evaluate_retrieval(
            index=index,
            qa_gold=qa_gold,
            retrieval_mode=retrieval_mode,
            use_reranker=use_reranker,
        )

        qa_client = LLMClient(exp_settings)
        ans_path = work_dir / f"answers_{exp_id}.jsonl"
        print(
            f"  [{exp_id}] IE Mac={ie_metrics['macro_f1']:.4f} Mic={ie_metrics['micro']['f1']:.4f} | "
            f"R@5={ret_metrics['page_level']['recall@5']:.4f}, MRR={ret_metrics['page_level']['mrr']:.4f}. Running QA + Judge..."
        )
        qa_run_meta = answer_questions_file(
            questions_path=qa_gold_path,
            output_path=ans_path,
            settings=exp_settings,
            llm_client=qa_client,
            include_debug=True,
        )
        judge_settings = exp_settings.with_overrides(
            llm_base_url=exp_settings.judge_base_url,
            llm_api_key=exp_settings.judge_api_key,
            llm_model=exp_settings.judge_model,
        )
        judge_client = LLMClient(judge_settings)
        qa_metrics = evaluate_qa(
            answers=qa_run_meta["results"],
            qa_gold=qa_gold,
            index=index,
            llm_client=judge_client,
            use_llm_judge=True,
            judge_validation_path=judge_val_path if exp_id == "Final" else None,
        )

        ie_avg_lat = round(ext_meta["total_latency_s"] / max(1, ext_meta["num_resumes"]), 3)
        qa_avg_lat = qa_run_meta["avg_latency_s"]
        total_cost = round(
            ext_meta["usage"]["total_cost_usd"]
            + idx_meta.get("usage", {}).get("total_cost_usd", 0.0)
            + qa_run_meta["usage"]["total_cost_usd"],
            6,
        )

        scan_f1 = ie_metrics["by_format"].get("scanned_pdf", {}).get("f1", 0.0)
        img_f1 = ie_metrics["by_format"].get("image", {}).get("f1", 0.0)
        summary_row = {
            "id": exp_id,
            "description": description,
            "ocr_mode": ocr_mode,
            "ie_mode": ie_mode,
            "chunking_mode": chunking_mode,
            "retrieval_mode": retrieval_mode,
            "use_reranker": use_reranker,
            "qa_mode": qa_mode,
            "ie_macro_f1": ie_metrics["macro_f1"],
            "ie_micro_f1": ie_metrics["micro"]["f1"],
            "ie_scanned_pdf_f1": scan_f1,
            "ie_image_f1": img_f1,
            "retrieval_page_recall@5": ret_metrics["page_level"]["recall@5"],
            "retrieval_page_mrr": ret_metrics["page_level"]["mrr"],
            "retrieval_doc_recall@5": ret_metrics["resume_level"]["recall@5"],
            "qa_correctness_det": qa_metrics["answer_correctness_deterministic"],
            "qa_correctness_judge": qa_metrics["answer_correctness_llm_judge"],
            "citation_accuracy": qa_metrics["citation_accuracy"],
            "refusal_rate": qa_metrics["correct_refusal_rate"],
            "false_refusal_rate": qa_metrics["false_refusal_rate"],
            "ie_avg_latency_s": ie_avg_lat,
            "qa_avg_latency_s": qa_avg_lat,
            "total_cost_usd": total_cost,
        }
        return {
            "summary": summary_row,
            "ie": ie_metrics,
            "index": idx_meta,
            "retrieval": ret_metrics,
            "qa": qa_metrics,
            "extract_timing": {
                "total_latency_s": ext_meta["total_latency_s"],
                "avg_latency_s": ie_avg_lat,
                "usage": ext_meta["usage"],
            },
            "qa_timing": {
                "total_latency_s": qa_run_meta["total_latency_s"],
                "avg_latency_s": qa_avg_lat,
                "usage": qa_run_meta["usage"],
            },
        }

    experiments: dict[str, Any] = {}
    comparison_table: list[dict[str, Any]] = []

    print("[Eval] Step 5/6: Evaluating Baseline B0 and Task 2 single-variable ablations (E1–E6)...")
    experiments["B0"] = _eval_rag_config(
        exp_id="B0",
        description="Baseline: RapidOCR + Single-Pass IE + Fixed chunking + Dense + No reranker + Standard QA",
        ocr_mode="rapidocr",
        ie_mode="single_pass",
        chunking_mode="fixed",
        retrieval_mode="dense",
        use_reranker=False,
        qa_mode="standard",
        ext_dir=rapid_sp_dir,
        ext_meta=rapid_sp_meta,
        ie_metrics=rapid_sp_ie,
    )
    comparison_table.append(experiments["B0"]["summary"])

    if run_experiments:
        if vision_available and selvis_sp_meta and selvis_sp_ie:
            experiments["E1_selective_vision"] = _eval_rag_config(
                exp_id="E1_selective_vision",
                description="B0 + Selective Vision OCR (Qwen2.5-VL 3B on single-page images/scans)",
                ocr_mode="selective_vision",
                ie_mode="single_pass",
                chunking_mode="fixed",
                retrieval_mode="dense",
                use_reranker=False,
                qa_mode="standard",
                ext_dir=selvis_sp_dir,
                ext_meta=selvis_sp_meta,
                ie_metrics=selvis_sp_ie,
            )
            comparison_table.append(experiments["E1_selective_vision"]["summary"])

        if rapid_mr_meta and rapid_mr_ie:
            experiments["E2_map_reduce_ie"] = _eval_rag_config(
                exp_id="E2_map_reduce_ie",
                description="B0 + Page-Wise Map-Reduce IE + skill splitting & deduplication",
                ocr_mode="rapidocr",
                ie_mode="map_reduce",
                chunking_mode="fixed",
                retrieval_mode="dense",
                use_reranker=False,
                qa_mode="standard",
                ext_dir=rapid_mr_dir,
                ext_meta=rapid_mr_meta,
                ie_metrics=rapid_mr_ie,
            )
            comparison_table.append(experiments["E2_map_reduce_ie"]["summary"])

        experiments["E3_section_chunking"] = _eval_rag_config(
            exp_id="E3_section_chunking",
            description="B0 + Section-aware chunking with candidate context header",
            ocr_mode="rapidocr",
            ie_mode="single_pass",
            chunking_mode="section",
            retrieval_mode="dense",
            use_reranker=False,
            qa_mode="standard",
            ext_dir=rapid_sp_dir,
            ext_meta=rapid_sp_meta,
            ie_metrics=rapid_sp_ie,
        )
        comparison_table.append(experiments["E3_section_chunking"]["summary"])

        experiments["E4_hybrid_rrf"] = _eval_rag_config(
            exp_id="E4_hybrid_rrf",
            description="B0 + Hybrid retrieval (BM25 + Dense via RRF)",
            ocr_mode="rapidocr",
            ie_mode="single_pass",
            chunking_mode="fixed",
            retrieval_mode="hybrid",
            use_reranker=False,
            qa_mode="standard",
            ext_dir=rapid_sp_dir,
            ext_meta=rapid_sp_meta,
            ie_metrics=rapid_sp_ie,
        )
        comparison_table.append(experiments["E4_hybrid_rrf"]["summary"])

        experiments["E5_reranker"] = _eval_rag_config(
            exp_id="E5_reranker",
            description="B0 + Cross-Encoder Reranker (ms-marco-MiniLM-L-12-v2)",
            ocr_mode="rapidocr",
            ie_mode="single_pass",
            chunking_mode="fixed",
            retrieval_mode="dense",
            use_reranker=True,
            qa_mode="standard",
            ext_dir=rapid_sp_dir,
            ext_meta=rapid_sp_meta,
            ie_metrics=rapid_sp_ie,
        )
        comparison_table.append(experiments["E5_reranker"]["summary"])

        experiments["E6_decomposed_qa"] = _eval_rag_config(
            exp_id="E6_decomposed_qa",
            description="B0 + Query-Decomposed Agentic QA (Full-Profile + Pre-Filter + Isolated Comparison)",
            ocr_mode="rapidocr",
            ie_mode="single_pass",
            chunking_mode="fixed",
            retrieval_mode="dense",
            use_reranker=False,
            qa_mode="decomposed",
            ext_dir=rapid_sp_dir,
            ext_meta=rapid_sp_meta,
            ie_metrics=rapid_sp_ie,
        )
        comparison_table.append(experiments["E6_decomposed_qa"]["summary"])

        experiments["E7_srag_sqlite"] = _eval_rag_config(
            exp_id="E7_srag_sqlite",
            description="B0 + SRAG Relational SQLite Text-to-SQL + Decomposed QA (ICLR 2026)",
            ocr_mode="rapidocr",
            ie_mode="single_pass",
            chunking_mode="fixed",
            retrieval_mode="dense",
            use_reranker=False,
            qa_mode="srag",
            ext_dir=rapid_sp_dir,
            ext_meta=rapid_sp_meta,
            ie_metrics=rapid_sp_ie,
        )
        comparison_table.append(experiments["E7_srag_sqlite"]["summary"])

        print("[Eval] Step 6/6: Evaluating Final combined V3 SRAG system...")
        experiments["Final"] = _eval_rag_config(
            exp_id="Final",
            description=(
                f"Combined V3: {final_ocr_mode} + {final_ie_mode} IE + Section chunking + "
                f"Hybrid RRF + Cross-Encoder Reranker + SRAG SQLite QA"
            ),
            ocr_mode=final_ocr_mode,
            ie_mode=final_ie_mode,
            chunking_mode="section",
            retrieval_mode="hybrid",
            use_reranker=True,
            qa_mode="srag",
            ext_dir=final_ext_dir,
            ext_meta=final_ext_meta,
            ie_metrics=final_ie_metrics,
        )
        comparison_table.append(experiments["Final"]["summary"])

    payload = {
        "models": {
            "llm_model": base_settings.llm_model,
            "vision_model": base_settings.vision_model if vision_available else None,
            "embedding_model": base_settings.embedding_model,
            "reranker_model": "ms-marco-MiniLM-L-12-v2",
        },
        "comparison_table": comparison_table,
        "experiments": experiments,
    }

    output_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    output_metrics_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
