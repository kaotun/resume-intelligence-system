"""Configuration management via environment variables (.env) and experiment presets."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent.parent


def _parse_bool(val: str | None, default: bool) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # LLM (Extraction & QA)
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen2.5:3b"

    # Vision LLM (Task 2 E1)
    vision_base_url: str = "http://localhost:11434/v1"
    vision_api_key: str = "ollama"
    vision_model: str = "qwen2.5vl:3b"

    # Embedding model
    embedding_base_url: str = "http://localhost:11434/v1"
    embedding_api_key: str = "ollama"
    embedding_model: str = "nomic-embed-text"

    # Optional decoupled LLM-as-a-Judge (defaults to LLM_* if unset; set to >=7B or gpt-4o-mini to reduce self-bias)
    judge_base_url: str = "http://localhost:11434/v1"
    judge_api_key: str = "ollama"
    judge_model: str = "qwen2.5:3b"

    # Rate limit, concurrency & pricing (USD per 1M tokens)
    llm_rpm_limit: float = 0.0
    llm_concurrency: int = 1            # Set 4-8 for Cloud API / GPU server; 1 for 4GB local VRAM
    llm_input_cost_per_1m: float = 0.0
    llm_output_cost_per_1m: float = 0.0
    vision_input_cost_per_1m: float = 0.0
    vision_output_cost_per_1m: float = 0.0
    embedding_cost_per_1m: float = 0.0

    # Pipeline & experiment switches
    ocr_mode: str = "selective_vision"  # rapidocr | vision | selective_vision
    ie_mode: str = "map_reduce"         # single_pass | map_reduce
    chunking_mode: str = "section"      # fixed | section
    retrieval_mode: str = "hybrid"      # dense | hybrid
    use_reranker: bool = True
    qa_mode: str = "srag"               # standard | decomposed | srag

    # Paths & retrieval hyperparameters
    index_dir: Path = ROOT_DIR / ".index"
    job_description_path: Path = ROOT_DIR / "job_description.md"
    schema_path: Path = ROOT_DIR / "resume.schema.json"
    top_k_candidates: int = 20
    top_k_final: int = 5
    refusal_dense_threshold: float = 0.40
    refusal_rerank_threshold: float = 0.025

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        target_env = env_file or (ROOT_DIR / ".env")
        if target_env.exists():
            load_dotenv(target_env, override=False)

        def _resolve_path(env_key: str, default_rel: str) -> Path:
            raw = os.getenv(env_key, default_rel)
            p = Path(raw)
            return p if p.is_absolute() else (ROOT_DIR / p)

        return cls(
            llm_base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
            llm_api_key=os.getenv("LLM_API_KEY", "ollama"),
            llm_model=os.getenv("LLM_MODEL", "qwen2.5:3b"),
            vision_base_url=os.getenv("VISION_BASE_URL", os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")),
            vision_api_key=os.getenv("VISION_API_KEY", os.getenv("LLM_API_KEY", "ollama")),
            vision_model=os.getenv("VISION_MODEL", "qwen2.5vl:3b"),
            embedding_base_url=os.getenv("EMBEDDING_BASE_URL", os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")),
            embedding_api_key=os.getenv("EMBEDDING_API_KEY", os.getenv("LLM_API_KEY", "ollama")),
            embedding_model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
            judge_base_url=os.getenv("JUDGE_BASE_URL", os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")),
            judge_api_key=os.getenv("JUDGE_API_KEY", os.getenv("LLM_API_KEY", "ollama")),
            judge_model=os.getenv("JUDGE_MODEL", os.getenv("LLM_MODEL", "qwen2.5:3b")),
            llm_rpm_limit=float(os.getenv("LLM_RPM_LIMIT", "0")),
            llm_concurrency=max(1, int(os.getenv("LLM_CONCURRENCY", "1"))),
            llm_input_cost_per_1m=float(os.getenv("LLM_INPUT_COST_PER_1M", "0.0")),
            llm_output_cost_per_1m=float(os.getenv("LLM_OUTPUT_COST_PER_1M", "0.0")),
            vision_input_cost_per_1m=float(os.getenv("VISION_INPUT_COST_PER_1M", "0.0")),
            vision_output_cost_per_1m=float(os.getenv("VISION_OUTPUT_COST_PER_1M", "0.0")),
            embedding_cost_per_1m=float(os.getenv("EMBEDDING_COST_PER_1M", "0.0")),
            ocr_mode=os.getenv("OCR_MODE", "selective_vision").strip().lower(),
            ie_mode=os.getenv("IE_MODE", "map_reduce").strip().lower(),
            chunking_mode=os.getenv("CHUNKING_MODE", "section").strip().lower(),
            retrieval_mode=os.getenv("RETRIEVAL_MODE", "hybrid").strip().lower(),
            use_reranker=_parse_bool(os.getenv("USE_RERANKER"), True),
            qa_mode=os.getenv("QA_MODE", "srag").strip().lower(),
            index_dir=_resolve_path("INDEX_DIR", ".index"),
            job_description_path=_resolve_path("JOB_DESCRIPTION_PATH", "job_description.md"),
            schema_path=_resolve_path("SCHEMA_PATH", "resume.schema.json"),
        )

    def with_overrides(self, **kwargs) -> "Settings":
        return replace(self, **kwargs)
