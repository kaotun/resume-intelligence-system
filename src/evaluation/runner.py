"""End-to-end reproducible evaluation runner for Baseline B0, Task 2 ablations (E1-E7), and Final combined system."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.config import ROOT_DIR, Settings
from src.evaluation.ie_metrics import evaluate_ie
from src.evaluation.rag_metrics import _load_qa_gold, evaluate_qa, evaluate_retrieval
from src.extractor import extract_directory
from src.indexer import index_directory
from src.llm_client import LLMClient
from src.qa import answer_questions_file
from src.retriever import ResumeIndex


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
