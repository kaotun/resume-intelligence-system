"""Agentic SRAG Question Answering package."""

from src.qa.comparison import _answer_comparison_decomposed, _build_full_profile_chunks
from src.qa.guardrails import (
    _check_unanswerable_gate,
    _detect_query_type,
    _detect_unknown_person,
    _extract_location_filter,
    _extract_syntactic_person_names,
    _flatten_answer_to_prose,
    _normalize_ws,
    _term_in_text,
    _verify_and_snap_quote,
    verify_citations,
)
from src.qa.pipeline import (
    _select_chunks_for_query,
    _verify_and_complete_answer,
    answer_question,
    answer_questions_file,
)
from src.qa.prefilter import (
    _extract_filter_criteria,
    _full_corpus_prefilter,
    _srag_sqlite_prefilter,
)

__all__ = [
    "answer_question",
    "answer_questions_file",
    "verify_citations",
    "_verify_and_snap_quote",
    "_normalize_ws",
    "_detect_query_type",
    "_extract_filter_criteria",
    "_extract_syntactic_person_names",
    "_flatten_answer_to_prose",
    "_term_in_text",
    "_verify_and_complete_answer",
    "_srag_sqlite_prefilter",
    "_full_corpus_prefilter",
]
