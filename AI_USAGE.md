# AI Usage Log (`AI_USAGE.md`)

In accordance with Golden Owl Corporation's AI tools policy, this document records the AI tools, engineering workflows used during development, and concrete instances where AI-generated code, assumptions, or model outputs were wrong—and how we caught and fixed each one.

---

## 1. Tools Used

- **Antigravity (Google DeepMind coding agent):** Assisted with repository scaffolding, V1 & V2 pipeline implementation (`src/`), external open-source dataset sourcing/auditing (`scripts/`), evaluation harness (`src/evaluator.py`), and iterative error diagnosis.
- **Local Ollama Models (runtime system components):**
  - `qwen2.5:3b` for structured JSON information extraction, grounded QA, and LLM-as-a-judge.
  - `qwen2.5vl:3b` for Selective Vision-LLM OCR (single-page images & scans).
  - `nomic-embed-text` for dense chunk and query embeddings.

---

## 2. Key Engineering Workflow

1. **Requirement Translation & Literature Grounding:** Translated the assignment specification into a checklist, surveyed open-source resume RAG repositories (`Resume-Matcher`, `LLM_RESUME_PARSER`, `restruct-cv`) and foundational papers/frameworks (*LlamaExtract/Instructor, Qwen2.5-VL, Contextual Retrieval, RRF, Cross-Encoder, Decomposed Prompting, CRAG, ALCE*).
2. **Dataset Progression (Synthetic → Hybrid → 30-Resume 100% Real External):** Rejected an initial synthetic-only set as too clean, upgraded to a 21-resume Hybrid set, and finally curated **30 unique-persona 100% real open-source resumes (0% synthetic)** balanced 10×3×3 across formats and layouts, with **15 hand-verified IE gold resumes** and **30 QA questions**.
3. **Architecture Iteration (V1 → V2 → V3 → V3.1 Domain-Agnostic SRAG) Driven by Error Analysis:** After analyzing V1/V2 bottlenecks and auditing out all IT/city/university hardcoding, upgraded to **V3.1 SRAG Relational SQLite + Dual-Layer Agentic RAG** (`2-Col RapidOCR + Selective Vision + Page-Wise Map-Reduce IE + 6-Table SQLite catalog.db + ConFit v2 HYRE + BM25 Length-Norm JD Scoring + Levy et al. Anti-Fragmentation + Faithfulness-QA Zero-Bleed Comparison + Unicode NFKD Name Matching`), expanding the benchmark to **40 hard/diverse questions** (adding non-IT Philosophy/Physics/Consulting, Counting/Aggregation, Cross-Field Multi-Hop, and 3 adversarial near-miss/Finance traps) while preserving all 9 architectures (`B0`, `E1`–`E7`, `Final`) side-by-side.

---

## 3. Concrete Cases Where AI Was Wrong & How We Caught It

### Case 1: Unconsented PII Inside an "MIT-Licensed" Hugging Face Dataset
- **What happened:** Probed `d4rk3r/resumes-raw-pdf` on Hugging Face (tagged `license: mit`).
- **How we noticed:** Inspected extracted text of the first 16 PDFs and saw real individuals' personal Gmail addresses, birthdates, and street home addresses.
- **How we fixed it:** Deleted the probe directory immediately and sourced all 30 resumes exclusively from official public open-source template repositories (GitHub MIT/Apache/LPPL/AGPL/Unlicense, Typst Universe `@preview`, Overleaf public gallery).

### Case 2: Unhandled Truncated JSON Crash on Long Real Resumes
- **What the AI wrote:** Initial `LLMClient.chat_json` assumed JSON mode would never truncate mid-string.
- **How we noticed:** During the 30-resume run, `r12_jan_kuester.pdf` entered a 24-copy repetition loop hitting `max_tokens` mid-string (`JSONDecodeError: Unterminated string`).
- **How we fixed it:** Added bracket-stack `_repair_truncated_json` in `src/llm_client.py`, experience deduplication in `src/extractor.py`, compact-prompt retry, and unit test `test_truncated_json_recovery` — yielding **120/120 schema-valid JSONs** across all 4 extraction sets.

### Case 3: Cache-Key Mismatch in `src/indexer.py` Wasting 60 Minutes of Redundant Vision OCR
- **What the AI wrote:** After adding `ocr_mode="selective_vision"`, `_discover_cached_pages` in `src/indexer.py` still checked `expected = "vision_llm" if ocr_mode == "vision" else "rapidocr"`, rejecting all 19 cached Vision pages under `selective_vision` and re-running Vision OCR twice during indexing.
- **How we noticed:** Timestamp audit of `output/eval_runs/answers_*.jsonl` exposed two 30-minute indexing gaps right before `E1` and `Final`.
- **How we fixed it:** Updated `_discover_cached_pages` to handle `selective_vision` page-count compatibility cleanly, eliminating the 60-minute redundant OCR overhead.

### Case 4: Over-Aggressive Refusal Gate & Proper-Noun False Refusal (`Apache Kafka`)
- **What the AI wrote:** Initial `_check_unanswerable_gate` refused 19%–33% of valid queries on common English words, and a second iteration mistook `"Apache Kafka"` (`q18`) for an unlisted person name.
- **How we noticed:** Per-question error audits on both V1 and V2 runs surfaced every false refusal.
- **How we fixed it:** Narrowed missing-term rejection to all-caps acronyms (`\b[A-Z]{4,}\b`), skipped unknown-person matching on multi-candidate `"which candidates / with <Tech>"` queries, and calibrated `refusal_rerank_threshold = 0.025`, eliminating `q18`'s false refusal while keeping **100% refusal (5/5)** on unanswerables.

### Case 5: `flashrank` Breaking Under `tokenizers 1.0.1`, V3.1/V3.2 Bugs & 3B Judge False Negatives
- **What happened:** (a) Initial `src/retriever.py` imported `flashrank.Ranker`, crashing under `tokenizers 1.0.1`; (b) During dry-runs and strict pre-submission audits, we caught top-35 IDF truncation dropping core JD skills, MS-MARCO QA Cross-Encoder skewing JD rankings (`Seán Ó Murchú` over `Charlie Kelmeckis`), ASCII-only name matching missing `Seán Ó Murchú` (`q19`), a potential stale-JSON cross-contamination bug in `src/indexer.py` on external/private directories, and 3B anaphoric compression (`"All three candidates"`, `"Candidates 1, 2, 4"`, bare `"CHARLIE KELMECKIS"` omitting `"why?"`); (c) Hand-validation caught `qwen2.5:3b` LLM-as-a-judge producing 0 FPs but 8 FNs (rejecting uppercase `"CHARLIE KELMECKIS"` on `q17`, claiming `"5 instead of 4"` on `q35`, and verbosity bias on `q19/q21/q22`).
- **How we fixed it:** (a) Built a version-proof `OnnxCrossEncoderReranker` directly on `onnxruntime` + `tokenizers`; (b) Switched JD scoring to pure ConFit v2 HYRE + BM25 Length-Normalized TF-IDF, added Unicode NFKD diacritic normalization, isolated `index_directory` strictly to `input_dir`'s raw files so stale JSONs can never contaminate a private test set, implemented the *StructGPT/PAL* Neuro-Symbolic Completeness Verifier + Schema-Guided JD Rationale; (c) Upgraded `src/evaluator.py` to **RocketEval (`arXiv:2503.05142`) + CheckEval (`arXiv:2403.18771`) Binary Checklist Judging** with Surface-Form Invariance, Extra-Fact Neutrality, and optional `JUDGE_MODEL` decoupling—lifting Judge–Human agreement on the unchanged 32-item hand audit from `75.0%` ($\kappa = 0.426$, 8 FNs) to **`87.50%` ($\kappa = 0.5259$, 2 FP / 2 FN)** with **`human = det = judge = 84.38%`**.
