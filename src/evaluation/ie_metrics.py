"""Information Extraction (IE) field-level Precision, Recall, and F1 evaluation across formats and layouts."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any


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
