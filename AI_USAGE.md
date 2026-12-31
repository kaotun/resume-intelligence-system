# AI Usage & Engineering Audit Log (`AI_USAGE.md`)

This document transparently records the AI development tools used to build this system, the key prompting patterns applied, and concrete instances where AI-generated code, dataset assumptions, or model outputs failed—along with how each issue was caught and fixed through human verification.

---

## 1. AI Development Tools & Ownership

*(Runtime inference models used inside the system—`qwen2.5:3b`, `qwen2.5vl:3b`, `nomic-embed-text`, and ONNX MiniLM—are documented separately in `README.md` and `REPORT.md`.)*

- **Antigravity (Google DeepMind coding agent):**
  - *Scope of assistance:* Repository scaffolding, modular refactoring (`src/qa/`, `src/evaluation/`), literature synthesis, unit-test drafting, log inspection scripts, and documentation formatting.
  - *Human engineering ownership:* Architecture & 4 GB VRAM trade-offs, domain-agnostic anti-overfitting audits, dataset PII inspection, manual labeling (`15 IE gold`, `40 QA gold`, `32 judge audits`), and final code/metric sign-off.

---

## 2. Human-in-the-Loop Engineering Workflow & Key Prompts

AI assistance followed a disciplined **Hypothesis → Implement → Dry-Run → Audit → Ablate** loop rather than blind code generation:

### 2.1 Architecture & Hardware-Aware Literature Grounding
- **Key prompt pattern:** *"Survey open-source resume RAG architectures and recent 2024–2026 papers on multi-page document IE, structured RAG, and small-LM (3B) faithfulness. Propose a modular 4-stage architecture that fits 4 GB VRAM with zero paid API dependency and clean `.env` portability."*
- **Human gate:** Rejected heavyweight GPU parsers (`Docling` / full-VLM on every page) after latency profiling; selected **2-Column `RapidOCR` + Selective 1-Page Vision + Page-Wise Map-Reduce IE + 6-Table Read-Only SQLite (`catalog.db`)**.

### 2.2 Dataset Ethics & Generalization Audits
- **Key prompt pattern:** *"Audit every file in `src/` for domain hardcoding, overfitting to IT keywords/cities/universities, or brittle query assumptions that could fail on unseen Finance, Healthcare, Legal, or Consulting resumes."*
- **Human gate:** Replaced synthetic-only resumes with **30 real open-source public templates (10×3×3 balanced)**, manually audited source PDFs/images for PII, and enforced cross-domain unit tests in `tests/test_smoke.py`.

### 2.3 Failure-Driven Iteration & Calibrated Evaluation
- **Key prompt pattern:** *"Inspect the exact failure logs on our 40-question benchmark, identify root causes without overfitting to individual questions, and propose paper-grounded general mechanisms (HYRE, anti-fragmentation, StructGPT/PAL completeness verification, RocketEval/CheckEval judging)."*
- **Human gate:** Verified every change via targeted live dry-runs before running full 9-architecture ablations (`B0`, `E1`–`E7`, `Final`), and manually audited all **32/32** answerable `Final` verdicts.

---

## 3. Concrete Cases Where AI Was Wrong — Detection & Resolution

### Case 1: Unconsented PII Inside an "MIT-Licensed" Hugging Face Dataset
- **What went wrong:** Initial data probing suggested `d4rk3r/resumes-raw-pdf` on Hugging Face based on its `license: mit` metadata tag.
- **How it was caught:** Manual inspection of extracted text from the first 16 PDFs revealed private personal Gmail addresses, home street addresses, and birthdates.
- **How it was fixed:** Deleted immediately and rebuilt the corpus strictly from **30 official public open-source template repositories** (GitHub, Typst Universe `@preview`, Overleaf Gallery) documented in `data/dataset_manifest.json`.

### Case 2: Truncated JSON Crash on Long Real Resumes
- **What went wrong:** Initial `LLMClient.chat_json` assumed structured JSON mode would never truncate mid-string.
- **How it was caught:** Live 30-resume extraction crashed (`JSONDecodeError: Unterminated string`) when `r12_jan_kuester.pdf` entered a 24-copy 3B repetition loop hitting `max_tokens`.
- **How it was fixed:** Implemented bracket-stack `_repair_truncated_json` (`src/llm_client.py`), experience deduplication (`src/extractor.py`), compact retry, and unit test `test_truncated_json_recovery` → **120/120 schema-valid JSONs**.

### Case 3: 60-Minute Redundant Vision OCR Cache Bug
- **What went wrong:** After adding `ocr_mode="selective_vision"`, `_discover_cached_pages` in `src/indexer.py` still checked only `"vision_llm"` vs `"rapidocr"`, rejecting all 19 cached Vision pages during indexing.
- **How it was caught:** Timestamp audit of `output/eval_runs/answers_*.jsonl` exposed two unexplained 30-minute indexing stalls before `E1` and `Final`.
- **How it was fixed:** Updated `_discover_cached_pages` with page-count compatibility rules for `selective_vision`, eliminating the 60-minute overhead.

### Case 4: Cross-Dataset Index Contamination & Dry-Run Ranking / Unicode Bugs
- **What went wrong:** (a) `index_directory` unioned `output/extracted/` into external directories; (b) top-35 IDF truncation dropped core repeated JD skills (`python`, `kubernetes`); (c) MS-MARCO QA Cross-Encoder skewed JD rankings; (d) ASCII-only name matching missed `Seán Ó Murchú` (`q19`); (e) 3B compressed lists into `"All three candidates"` / `"Candidates 1, 2, 4"` and bare names.
- **How it was caught:** Pre-submission code audit of `src/indexer.py` and targeted live dry-runs on hard and unseen phrasings.
- **How it was fixed:** Scoped `index_directory` strictly to `input_dir`'s raw files (verified via an independent 3-command private-test CLI simulation); switched JD scoring to pure **ConFit v2 HYRE + BM25 Length-Normalized TF-IDF**; added **Unicode NFKD** diacritic folding; and added the **StructGPT/PAL Neuro-Symbolic Completeness Verifier** + Schema-Guided JD Rationale.

### Case 5: `flashrank` Incompatibility & 3B Judge Verbosity Bias
- **What went wrong:** (a) `flashrank.Ranker` crashed under `tokenizers 1.0.1`; (b) holistic `qwen2.5:3b` LLM-as-a-judge produced **8 False Negatives** on accurate answers (e.g., penalizing uppercase `"CHARLIE KELMECKIS"` on `q17`, miscounting `"5 instead of 4"` on `q35`, and rejecting thorough comparisons `q19/q21/q22`).
- **How it was caught:** Runtime stack trace and **32/32 manual human audit** (`labels/judge_validation.json`).
- **How it was fixed:** Built a version-proof `OnnxCrossEncoderReranker` directly on `onnxruntime` + `tokenizers`, and upgraded `src/evaluation/rag_metrics.py` to **RocketEval/CheckEval Binary Checklist Judging** with Surface-Form Invariance, Extra-Fact Neutrality, and optional `JUDGE_MODEL` decoupling—lifting Judge–Human agreement from `75.0%` ($\kappa = 0.426$) to **`87.5%` ($\kappa = 0.526$)** with **`Human = Det = Judge = 84.38%`**.

---

## 4. Verification & Accountability

- Every line of source code (`run.py`, `src/`), schema (`resume.schema.json`), and unit test (`tests/test_smoke.py`) was reviewed, tested, and verified locally.
- All gold labels (`labels/ie_gold.json`, `labels/qa_gold.jsonl`, `labels/judge_validation.json`) were manually audited against the source PDFs/images.
- Every metric reported in `REPORT.md` and `README.md` is 100% reproducible via `python run.py eval --labels labels/ --output metrics.json` and independently verified with an isolated 3-command CLI run (`extract` → `index` → `ask`).
