# Resume Intelligence System

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/Ollama-Qwen2.5%20%7C%20Qwen2.5--VL-0F172A?style=flat-square" alt="Ollama"/>
  <img src="https://img.shields.io/badge/OpenAI%20SDK-Compatible-412991?style=flat-square" alt="OpenAI SDK"/>
  <img src="https://img.shields.io/badge/PyMuPDF-PDF%20Parser-2563EB?style=flat-square" alt="PyMuPDF"/>
  <img src="https://img.shields.io/badge/RapidOCR-Layout%20OCR-0284C7?style=flat-square" alt="RapidOCR"/>
  <img src="https://img.shields.io/badge/ONNX%20Runtime-Cross--Encoder-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime"/>
  <img src="https://img.shields.io/badge/SQLite-SRAG%20Catalog-003B57?style=flat-square&logo=sqlite&logoColor=white" alt="SQLite"/>
  <img src="https://img.shields.io/badge/JSON%20Schema-Draft%202020--12-059669?style=flat-square" alt="JSON Schema"/>
</p>

An end-to-end **Document Information Extraction (IE)** and **100% Domain-Agnostic SRAG Relational + Neuro-Symbolic Hybrid-RAG** system for parsing, indexing, querying, and evaluating candidate resumes across **text-based PDFs**, **scanned PDFs**, and **images (JPG/PNG)** spanning **single-column**, **multi-column**, and **designed** layouts.

Runs on a local-first Ollama stack (fits 4 GB VRAM, **\$0.00 cost**, zero rate limits) with seamless 1-line `.env` switching to OpenAI, Google Gemini, or OpenRouter.

---

## Table of Contents

- [1. System Architecture](#1-system-architecture)
- [2. Verified Benchmark Results](#2-verified-benchmark-results)
- [3. Models & Expected Cost](#3-models--expected-cost)
- [4. Installation & Setup](#4-installation--setup)
- [5. CLI Reference (Mandatory Interface)](#5-cli-reference-mandatory-interface)
- [6. Configuration (`.env`)](#6-configuration-env)
- [7. Dataset & Evaluation Labels](#7-dataset--evaluation-labels)
- [8. Testing & Reproducibility](#8-testing--reproducibility)
- [9. Repository Structure](#9-repository-structure)
- [10. Documentation](#10-documentation)

---

## 1. System Architecture

```mermaid
flowchart LR
    A["Resumes<br/>PDF · Scan · JPG/PNG"] --> B["1. Layout Parser<br/>PyMuPDF · 2-Col RapidOCR<br/>Selective VLM"]
    B --> C["2. Map-Reduce IE<br/>Per-Page 3B → Merge<br/>Schema Guard"]
    B --> D["3A. Vector Index<br/>Dense + BM25 + RRF<br/>ONNX Reranker"]
    C --> E["3B. Relational Store<br/>JSON + 6-Table SQLite"]
    D & E --> F["4. SRAG QA Router<br/>SQL · HYRE JD · Neuro-Sym<br/>CRAG Gate · Citations"]
    F --> G["Grounded JSONL<br/>Answer + Exact Quotes"]
```

### Pipeline Stages & Key Design Choices

| Stage | Module | Core Mechanisms |
| :--- | :--- | :--- |
| **1. Layout-Aware & Selective Vision Parsing** | [`src/parser.py`](src/parser.py) | Automatic per-page digital vs. scan detection. Both `PyMuPDF` and `RapidOCR` apply geometric X–Y vertical-gutter sorting to preserve natural 2-column reading order (0 ms overhead). `selective_vision` routes 1-page images/scans to `qwen2.5vl:3b` (`repeat_penalty=1.15` + automatic `RapidOCR` fallback) while keeping dense multi-page scans on 2-column `RapidOCR`. |
| **2. Page-Wise Map-Reduce IE** | [`src/extractor.py`](src/extractor.py) | Extracts multi-page resumes **page-by-page (Map)** and merges deterministically **(Reduce)** to prevent long-context truncation (`certifications F1: 0.077 → 0.579`). Includes delimiter skill splitting, repetition-loop deduplication, regex contact anchors, bracket-stack truncated-JSON recovery, and strict `jsonschema` validation against [`resume.schema.json`](resume.schema.json). |
| **3A. Page-Aware Hybrid Vector Index** | [`src/indexer.py`](src/indexer.py), [`src/retriever.py`](src/retriever.py) | Section-aware chunks with `[Candidate \| Page \| Section]` contextual headers (supporting IT, Finance, Healthcare, Academia, Consulting, Marketing sections). Combines `nomic-embed-text` dense vectors and `BM25Okapi` via **Reciprocal Rank Fusion (RRF)**, followed by CPU ONNX Cross-Encoder reranking (`ms-marco-MiniLM-L-12-v2`, 0 MB VRAM). |
| **3B. Relational SRAG Catalog** | [`src/indexer.py`](src/indexer.py), [`src/retriever.py`](src/retriever.py) | Builds an isolated, read-only **6-table SQLite database** (`catalog.db`: `candidates`, `education`, `experience`, `skills`, `projects`, `certifications`; *SRAG, ICLR 2026*) with dotted-abbreviation normalization (`Ph.D.` → `PhD`, `C.P.A.` → `CPA`), Unicode NFKD international name matching (`Seán Ó Murchú` ↔ `Sean O Murchu`), and **ConFit v2 HYRE + BM25 Length-Normalized TF-IDF** JD scoring. |
| **4. Agentic QA & Grounding Guardrails** | [`src/qa/`](src/qa) | Domain-agnostic 6-intent query router (`single`, `multi_candidate`, `aggregation`, `multi_hop`, `comparison`, `jd_relevance`): *Levy et al.* anti-fragmentation evidence tables, *StructGPT/PAL* Neuro-Symbolic Completeness Verifier + Schema-Guided JD Rationale, *Faithfulness-QA* zero-bleed entity-isolated comparisons, CRAG refusal gates (unknown person, HR attributes, `GPA`/`CGPA`, confidence thresholds), and ALCE verbatim quote snapping. |
| **5. Calibrated Evaluation Suite** | [`src/evaluation/`](src/evaluation) | Computes IE field P/R/F1 (by format/layout), raw Retrieval `Recall@K` & `MRR`, Unicode-normalized Deterministic Keypoint Accuracy, **RocketEval/CheckEval Binary Checklist LLM-as-a-Judge** (with optional `JUDGE_MODEL` decoupling), Citation & Quote Groundedness, Refusal Rate, and hand-validation Cohen's κ across all 9 architectures (`B0`, `E1`–`E7`, `Final`). |

---

## 2. Verified Benchmark Results

Evaluated on **30 real external open-source resumes** (10×3×3 balanced across formats and layouts) and **40 hard/diverse questions** (32 answerable across IT & non-IT + 8 unanswerable including 3 adversarial traps). Every metric below is directly reproducible via `python run.py eval --labels labels/ --output metrics.json` and stored in [`metrics.json`](metrics.json) (full 9-experiment ablation table in [`REPORT.md`](REPORT.md); **bold** = best, <u>underlined</u> = second-best per column):

| Architecture | IE Macro F1 | IE Micro F1 | Page R@5 | MRR | QA (Det) | QA (Judge) | Citation | Refusal | False Refusal | QA Latency | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0` Baseline** (RapidOCR, 1-pass, Fixed, Dense) | `0.764` | `0.718` | `0.690` | `0.708` | `0.438` | `0.406` | `0.844` | `1.000` | `0.031` | <u>`3.99s`</u> | \$0.00 |
| **`E2` Map-Reduce IE** (2-Col RapidOCR + Per-Page IE) | **`0.818`** | <u>`0.770`</u> | `0.690` | `0.708` | `0.469` | `0.469` | `0.875` | `1.000` | `0.031` | **`3.83s`** | \$0.00 |
| **`E7` SRAG SQLite** (Relational SQL + HYRE + Verifier) | `0.764` | `0.718` | `0.690` | `0.708` | <u>`0.781`</u> | <u>`0.813`</u> | <u>`0.938`</u> | `1.000` | `0.031` | `7.75s` | \$0.00 |
| **`Final` (Combined System)** | <u>`0.797`</u> | **`0.777`** | **`0.872`** | **`0.875`** | **`0.844`** | **`0.844`** | **`1.000`** | `1.000` | **`0.000`** | `6.37s` | \$0.00 |

**Key Verified Highlights (`Final`):**
- **End-to-End Human Accuracy:** **84.4% (27/32)** on answerable questions and **87.5% (35/40)** across all 40 questions (including **100% [3/3]** on non-IT Philosophy/Physics/Consulting resumes and **100% [2/2]** on corpus-wide counting/aggregation).
- **Calibrated LLM-as-a-Judge:** **87.5% (28/32)** Judge–Human agreement (Cohen's κ = `0.5259`, balanced 2 FP / 2 FN) via RocketEval/CheckEval binary checklists.
- **Grounding & Safety:** **100.0% (32/32)** citation source accuracy, **100.0%** verbatim quote groundedness across all 9 runs, **100.0% (8/8)** unanswerable refusal rate, and **0.0% (0/32)** false refusals.

---

## 3. Models & Expected Cost

| Component | Default Local Stack (4 GB VRAM) | Actual Cost (30 CVs + 40 QA) | Cloud API Alternative (via `.env`) |
| :--- | :--- | :---: | :--- |
| **LLM (IE, Text-to-SQL & QA)** | `qwen2.5:3b` (Ollama, ~1.9 GB) | **\$0.00** | `gpt-4o-mini` (~\$0.11) / `gemini-2.5-flash` |
| **Selective Vision OCR** | `qwen2.5vl:3b` (Ollama, ~3.2 GB) | **\$0.00** | `gpt-4o-mini` (~\$0.08) / `gemini-2.5-flash` |
| **Embeddings** | `nomic-embed-text` (Ollama, ~274 MB) | **\$0.00** | `text-embedding-3-small` (<\$0.01) |
| **Reranker & Relational DB** | `ms-marco-MiniLM-L-12-v2` (ONNX CPU, ~21 MB) + `sqlite3` | **\$0.00** | Local ONNX + SQLite (0 MB VRAM) |
| **LLM-as-a-Judge** | `qwen2.5:3b` (configurable via `JUDGE_MODEL`) | **\$0.00** | `qwen2.5:7b` / `gpt-4o-mini` |
| **Total Expected Cost** | **100% Local** | **\$0.00** | **~\$0.20** (well under \$2.00 limit) |

---

## 4. Installation & Setup

### Prerequisites
- **Python 3.10+** (tested on Python 3.12)
- **[Ollama](https://ollama.com/)** running locally on `http://localhost:11434` (or any OpenAI-compatible API key configured in `.env`)

### Option A — Local Virtual Environment (Recommended)

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

**Pull Default Local Ollama Models** *(skip if using OpenAI / Gemini / OpenRouter in `.env`)*:
```bash
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
ollama pull qwen2.5vl:3b
```

### Option B — Docker

```bash
docker build -t resume-intelligence .

# Run against host Ollama (macOS / Windows Docker Desktop / Linux with host-gateway)
docker run --rm --env-file .env \
  -e LLM_BASE_URL=http://host.docker.internal:11434/v1 \
  -e VISION_BASE_URL=http://host.docker.internal:11434/v1 \
  -e EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1 \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/output:/app/output" \
  resume-intelligence extract --input data/resumes --output output/extracted
```

---

## 5. CLI Reference (Mandatory Interface)

All four required commands are exposed through [`run.py`](run.py):

```bash
# 1. Extract: one schema-valid JSON file per resume in --output
python run.py extract --input data/resumes --output output/extracted

# 2. Index: builds Dual-Store Index (page chunks + JSON catalog + SQLite catalog.db)
#    Strictly scoped to --input so external/private datasets are never contaminated
python run.py index --input data/resumes

# 3. Ask: answers questions in JSONL with verified citations and refusal handling
python run.py ask --questions labels/qa_gold.jsonl --output output/answers.jsonl

# 4. Eval: reproduces all 9 architectures (B0, E1-E7, Final) reported in REPORT.md
#    Runtime: ~2-2.5h full cold run on a 4 GB local GPU; ~5-8 min on gpt-4o-mini (LLM_CONCURRENCY=6)
python run.py eval --labels labels/ --output metrics.json
```

### Output Formats

**`extract` output (`<resume_id>.json`, validated against [`resume.schema.json`](resume.schema.json)):**
```json
{
  "name": "Debarghya Das",
  "email": "dd367@cornell.edu",
  "phone": "607.379.5733",
  "education": [{"institution": "Cornell University", "degree": "M.Eng.", "field": "Computer Science", "gpa": "3.83/4.0"}],
  "experience": [{"company": "Google", "title": "Software Engineering Intern", "highlights": ["..."]}],
  "skills": ["Java", "Python", "C++"],
  "projects": [{"name": "...", "description": "...", "technologies": ["..."]}],
  "certifications": []
}
```

**`ask` output (`answers.jsonl`, one JSON object per line):**
```json
{
  "id": "q03",
  "answer": "Debarghya Das earned a Cum. GPA of 3.83 / 4.0 at Cornell University. He worked on the YouTube Captions team at Google.",
  "citations": [
    {"resume_id": "r03_debarghya_das", "page": 1, "quote": "Cum. GPA: 3.83 / 4.0"}
  ],
  "answerable": true
}
```

<details>
<summary><b>Optional CLI Override Flags</b></summary>

- `extract --ocr-mode rapidocr|vision|selective_vision --ie-mode single_pass|map_reduce`
- `index --extracted <dir> --chunking-mode fixed|section --ocr-mode rapidocr|vision|selective_vision --index-dir <dir>`
- `ask --retrieval-mode dense|hybrid --reranker true|false --qa-mode standard|decomposed|srag --index-dir <dir>`
- `eval --data <resumes_dir> --baseline-only` *(runs `B0` only)* or `--reuse-extracted` *(reuses cached IE JSONs for fast RAG/QA re-evaluation)*

</details>

---

## 6. Configuration (`.env`)

All secrets and runtime switches are managed via `.env` (template in [`.env.example`](.env.example); `.env` is excluded by [`.gitignore`](.gitignore)):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | `http://localhost:11434/v1` / `ollama` / `qwen2.5:3b` | Primary OpenAI-compatible backend for IE, Text-to-SQL & QA |
| `VISION_BASE_URL` / `VISION_MODEL` | `http://localhost:11434/v1` / `qwen2.5vl:3b` | Vision LLM for `selective_vision` / `vision` OCR modes |
| `EMBEDDING_BASE_URL` / `EMBEDDING_MODEL` | `http://localhost:11434/v1` / `nomic-embed-text` | Dense embedding backend for chunk & HYRE vectors |
| `JUDGE_BASE_URL` / `JUDGE_MODEL` | Defaults to `LLM_*` | Optional decoupled LLM-as-a-Judge (e.g., `qwen2.5:7b` or `gpt-4o-mini`) |
| `OCR_MODE` / `IE_MODE` | `selective_vision` / `map_reduce` | Parsing (`rapidocr` \| `vision` \| `selective_vision`) & IE (`single_pass` \| `map_reduce`) |
| `CHUNKING_MODE` / `RETRIEVAL_MODE` / `USE_RERANKER` / `QA_MODE` | `section` / `hybrid` / `true` / `srag` | RAG pipeline switches |
| `LLM_CONCURRENCY` | `1` | Parallel worker threads for Map-Reduce & comparison (`1` for 4 GB local GPU; `4–8` for Cloud APIs) |

---

## 7. Dataset & Evaluation Labels

- **30 Real External Open-Source Resumes (`data/resumes/`, 0% synthetic, zero unconsented PII):** Sourced from 30 distinct public template repositories (17 GitHub, 9 Typst Universe `@preview`, 4 Overleaf), documented with full license and provenance in [`data/dataset_manifest.json`](data/dataset_manifest.json).
- **Exact 10×3×3 Balance:**
  - *Formats:* 10 `text_pdf`, 10 `scanned_pdf` (180 DPI degraded), 10 `image` (5 PNG, 5 JPG).
  - *Layouts:* 10 `single_column`, 10 `multi_column`, 10 `designed`.
  - *Domains:* Software/AI/Cloud Engineering + non-IT profiles (Philosophy, Physics, Executive, Academia, PwC Consulting).
- **Ground-Truth Labels (`labels/`):**
  - [`labels/ie_gold.json`](labels/ie_gold.json): **15 hand-verified real resumes** (5×3×3 across formats and layouts).
  - [`labels/qa_gold.jsonl`](labels/qa_gold.jsonl): **40 hard/diverse questions** (10 IT single, 3 non-IT single, 8 multi-candidate, 4 comparison, 3 JD-relevance against [`job_description.md`](job_description.md), 2 aggregation/counting, 2 cross-field multi-hop, and **8 unanswerable** incl. 3 adversarial traps).
  - [`labels/judge_validation.json`](labels/judge_validation.json): **32/32 manual human audit** validating the LLM-as-a-Judge.

---

## 8. Testing & Reproducibility

Run the unit test suite covering schema validation, page-preserving chunking, verbatim quote snapping, IE matching, truncated-JSON recovery, 2-column OCR sorting, cross-domain (Finance/Healthcare/Marketing) generalization, SRAG SQLite queries, and the Neuro-Symbolic Completeness Verifier:

```bash
python tests/test_smoke.py
```

Dataset fetch and rebuild scripts are included under `scripts/`:
- `scripts/fetch_30_external.py` — Fetches public GitHub & Overleaf template resumes
- `scripts/fetch_typst_and_hf.py` — Fetches Typst Universe `@preview` template resumes
- `scripts/build_30_real_dataset.py` — Assembles the balanced 30-resume dataset & base gold labels

---

## 9. Repository Structure

```text
resume-intelligence-system/
├── run.py                      # Mandatory CLI entrypoint (extract, index, ask, eval)
├── resume.schema.json          # JSON Schema (Draft 2020-12) for extracted resumes
├── job_description.md          # Target role JD for candidate-fit queries
├── .env.example                # OpenAI-compatible & experiment/concurrency configuration
├── Dockerfile                  # Containerized runtime
├── requirements.txt            # Explicit Python dependencies (incl. onnxruntime & tokenizers)
├── src/
│   ├── config.py               # Environment settings & experiment overrides
│   ├── llm_client.py           # OpenAI-compatible LLM / Vision / Embedding client + JSON repair
│   ├── parser.py               # PyMuPDF X-Y sort + 2-Col RapidOCR + Selective Vision LLM
│   ├── extractor.py            # Page-Wise Map-Reduce IE + skill split + dedup + schema guard
│   ├── indexer.py              # Section/Fixed chunking + isolated JSON Catalog + SQLite catalog.db
│   ├── retriever.py            # Dense, Hybrid RRF, ONNX Reranker, Read-Only SQLite, Pure HYRE JD
│   ├── qa/                     # Modular Agentic SRAG QA package
│   │   ├── prompts.py          # Grounded QA, JD Rationale, Isolated Compare & SRAG SQL prompts
│   │   ├── guardrails.py       # Query router, CRAG refusal gates & ALCE quote verifier
│   │   ├── prefilter.py        # Criteria parser, Full-Corpus & SRAG Text-to-SQL prefilter
│   │   ├── comparison.py       # Whole-page profile builder & Zero-Bleed Map-Reduce comparison
│   │   └── pipeline.py         # Context selector, StructGPT/PAL completeness verifier & runner
│   └── evaluation/             # Modular evaluation & ablation package
│       ├── ie_metrics.py       # Field-level P/R/F1 across formats and layouts
│       ├── rag_metrics.py      # Retrieval Recall@K/MRR, RocketEval/CheckEval Judge & Cohen's κ
│       └── runner.py           # Reproducible 9-architecture experiment runner (B0, E1-E7, Final)
├── scripts/                    # Reproducible open-source resume fetch & dataset build scripts
├── data/                       # 30 real external open-source resumes + dataset_manifest.json
├── labels/                     # ie_gold.json (15), qa_gold.jsonl (40), judge_validation.json (32)
├── tests/test_smoke.py         # Unit test suite (IE, RAG, SRAG SQLite, cross-domain & verifier)
├── metrics.json                # Full reproducible output of `python run.py eval` (B0, E1-E7, Final)
├── REPORT.md                   # Technical report (<= 4 pages)
└── AI_USAGE.md                 # AI tools, workflow, and concrete AI mistakes caught & fixed
```

---

## 10. Documentation

- **Technical Report (≤ 4 pages):** [`REPORT.md`](REPORT.md) — Architecture, labeling protocol, Task 1 & Task 2 ablations, Pareto trade-offs, 6 concrete failure examples, and limitations.
- **Reproducible Evaluation Output:** [`metrics.json`](metrics.json) — Complete per-field, per-format, per-layout, and per-question metrics for all 9 architectures.
- **AI Usage Log:** [`AI_USAGE.md`](AI_USAGE.md) — Tools used, engineering iterations, and real AI errors caught and resolved during development.
