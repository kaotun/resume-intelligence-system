"""Mandatory CLI interface for the Resume Intelligence System.

Usage:
  python run.py extract --input <dir> --output <dir>
  python run.py index --input <dir>
  python run.py ask --questions <file.jsonl> --output <answers.jsonl>
  python run.py eval --labels labels/ --output metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import Settings
from src.evaluation import run_full_evaluation
from src.extractor import extract_directory
from src.indexer import index_directory
from src.qa import answer_questions_file


def _parse_bool_arg(val: str) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"}


def cmd_extract(args: argparse.Namespace) -> None:
    settings = Settings.from_env()
    overrides = {}
    if args.ocr_mode:
        overrides["ocr_mode"] = args.ocr_mode
    if args.ie_mode:
        overrides["ie_mode"] = args.ie_mode
    if overrides:
        settings = settings.with_overrides(**overrides)
    meta = extract_directory(
        input_dir=Path(args.input),
        output_dir=Path(args.output),
        settings=settings,
    )
    print(
        f"Extracted {meta['num_resumes']} resumes to {args.output} "
        f"in {meta['total_latency_s']}s (cost=${meta['usage']['total_cost_usd']:.4f})."
    )


def cmd_index(args: argparse.Namespace) -> None:
    settings = Settings.from_env()
    overrides = {}
    if args.chunking_mode:
        overrides["chunking_mode"] = args.chunking_mode
    if args.ocr_mode:
        overrides["ocr_mode"] = args.ocr_mode
    if args.index_dir:
        overrides["index_dir"] = Path(args.index_dir)
    if overrides:
        settings = settings.with_overrides(**overrides)

    meta = index_directory(
        input_dir=Path(args.input),
        settings=settings,
        extracted_dir=Path(args.extracted) if args.extracted else None,
    )
    print(
        f"Indexed {meta['num_resumes']} resumes ({meta['num_chunks']} chunks, "
        f"chunking={meta['chunking_mode']}) into {settings.index_dir} in {meta['latency_s']}s."
    )


def cmd_ask(args: argparse.Namespace) -> None:
    settings = Settings.from_env()
    overrides = {}
    if args.index_dir:
        overrides["index_dir"] = Path(args.index_dir)
    if args.retrieval_mode:
        overrides["retrieval_mode"] = args.retrieval_mode
    if args.reranker is not None:
        overrides["use_reranker"] = _parse_bool_arg(args.reranker)
    if args.qa_mode:
        overrides["qa_mode"] = args.qa_mode
    if overrides:
        settings = settings.with_overrides(**overrides)

    meta = answer_questions_file(
        questions_path=Path(args.questions),
        output_path=Path(args.output),
        settings=settings,
    )
    print(
        f"Answered {meta['num_questions']} questions -> {args.output} "
        f"in {meta['total_latency_s']}s (avg {meta['avg_latency_s']}s/q, "
        f"cost=${meta['usage']['total_cost_usd']:.4f})."
    )


def cmd_eval(args: argparse.Namespace) -> None:
    settings = Settings.from_env()
    payload = run_full_evaluation(
        labels_dir=Path(args.labels),
        output_metrics_path=Path(args.output),
        data_dir=Path(args.data) if args.data else None,
        settings=settings,
        run_experiments=not args.baseline_only,
        reuse_extracted=args.reuse_extracted,
    )
    print(f"\nSaved full evaluation report to {args.output}")
    print("\n=== Experiment Comparison Summary ===")
    for row in payload["comparison_table"]:
        print(
            f"  {row['id']:20s} | IE F1={row['ie_macro_f1']:.4f} "
            f"(Scan={row['ie_scanned_pdf_f1']:.4f}, Img={row['ie_image_f1']:.4f}) | "
            f"R@5={row['retrieval_page_recall@5']:.4f} MRR={row['retrieval_page_mrr']:.4f} | "
            f"QA(det)={row['qa_correctness_det']:.4f} QA(judge)={row['qa_correctness_judge']} | "
            f"Cit={row['citation_accuracy']:.4f} Refusal={row['refusal_rate']:.4f} | "
            f"IE={row['ie_avg_latency_s']}s QA={row['qa_avg_latency_s']}s Cost=${row['total_cost_usd']:.4f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Resume Intelligence System CLI (extract, index, ask, eval)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract structured JSON per resume matching resume.schema.json")
    p_ext.add_argument("--input", required=True, help="Directory containing resume files (PDF/JPG/PNG)")
    p_ext.add_argument("--output", required=True, help="Output directory for extracted JSON files")
    p_ext.add_argument("--ocr-mode", choices=["rapidocr", "vision", "selective_vision"], default=None, help="Override OCR mode")
    p_ext.add_argument("--ie-mode", choices=["single_pass", "map_reduce"], default=None, help="Override IE mode")
    p_ext.set_defaults(func=cmd_extract)

    p_idx = sub.add_parser("index", help="Index extracted + raw documents into the Dual-Layer store")
    p_idx.add_argument("--input", required=True, help="Directory containing raw resumes and/or extracted JSONs")
    p_idx.add_argument("--extracted", default=None, help="Optional separate directory of extracted JSONs")
    p_idx.add_argument("--chunking-mode", choices=["fixed", "section"], default=None, help="Override chunking strategy")
    p_idx.add_argument("--ocr-mode", choices=["rapidocr", "vision", "selective_vision"], default=None, help="Override OCR mode")
    p_idx.add_argument("--index-dir", default=None, help="Override index output directory")
    p_idx.set_defaults(func=cmd_index)

    p_ask = sub.add_parser("ask", help="Answer questions from a JSONL file with verified citations")
    p_ask.add_argument("--questions", required=True, help="Input JSONL file of questions")
    p_ask.add_argument("--output", required=True, help="Output JSONL file of answers")
    p_ask.add_argument("--index-dir", default=None, help="Override index directory")
    p_ask.add_argument("--retrieval-mode", choices=["dense", "hybrid"], default=None, help="Override retrieval mode")
    p_ask.add_argument("--reranker", default=None, help="Override reranker (true|false)")
    p_ask.add_argument("--qa-mode", choices=["standard", "decomposed", "srag"], default=None, help="Override QA mode")
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="Reproduce all evaluation metrics and Task 2 experiments")
    p_eval.add_argument("--labels", required=True, help="Directory containing ie_gold.json and qa_gold.jsonl")
    p_eval.add_argument("--output", required=True, help="Output path for metrics.json")
    p_eval.add_argument("--data", default=None, help="Directory containing resumes (default: data/resumes)")
    p_eval.add_argument("--baseline-only", action="store_true", help="Run only Baseline B0 without Task 2 ablations")
    p_eval.add_argument("--reuse-extracted", action="store_true", help="Reuse cached extracted JSONs if present (for fast RAG re-evaluation)")
    p_eval.set_defaults(func=cmd_eval)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
