# Resume Intelligence System

An end-to-end **Document Information Extraction (IE)** and **100% Domain-Agnostic SRAG Relational + Dual-Layer Agentic Hybrid-RAG** system for candidate resumes across text-based PDFs, scanned PDFs, and images (JPG/PNG), covering single-column, multi-column, and designed layouts across arbitrary industries.

Built for the **Golden Owl Corporation — AI Intern Assignment (v1.0)** using a 100% local-first **Ollama** stack (\$0 cost, zero rate limits, fits 4 GB VRAM) with an **OpenAI-compatible client** configurable via `.env` (supports Ollama, OpenAI, OpenRouter, or Google Gemini).

---

## Key Features (V3.1 SRAG Architecture — 100% Domain-Agnostic)

- **2-Column Layout-Aware & Selective Vision Parsing (`src/parser.py`):**
  - Born-digital PDFs (`PyMuPDF`) **and** OCR (`RapidOCR`) both apply geometric X–Y gutter detection to preserve natural two-column reading order (0 ms overhead, lifting `E2` Scanned PDF F1 to **`0.8050`**).
  - **Selective Vision Routing** (`ocr_mode=selective_vision`, default) routes single-page images & single-page scans to `qwen2.5vl:3b` (`repeat_penalty=1.15` + automatic `RapidOCR` fallback) while keeping dense multi-page scans on 2-column `RapidOCR` (Image F1 **`0.8118`**).
- **Page-Wise Map-Reduce Structured IE (`src/extractor.py`):**
  - Extracts multi-page resumes **page-by-page (Map)** and deterministically merges **(Reduce)** across pages (`certifications F1: 0.077 → 0.579`, `E2` Macro F1 **`0.8177`**), with delimiter skill splitting (`skills F1: 0.627 → 0.768`), repetition-loop deduplication, regex contact anchors, truncated-JSON recovery, and strict `jsonschema` validation against [`resume.schema.json`](resume.schema.json) (**120/120 valid JSONs**).
- **Dual-Store Hybrid RAG + SRAG SQLite + ConFit v2 HYRE (`src/indexer.py`, `src/retriever.py`):**
  - *Layer A (Page-Aware Chunk Index):* Section-aware chunks with `[Candidate | Page | Section]` headers (supporting IT, Finance, Healthcare, Academia, Consulting, Marketing sections), `nomic-embed-text` dense vectors, `BM25Okapi` fused via **Reciprocal Rank Fusion (RRF)**, and CPU ONNX Cross-Encoder reranking (`ms-marco-MiniLM-L-12-v2`) — achieving **`Page R@5 = 0.8719`** (`+18.2` pts) and **`MRR = 0.8750`** (`+16.7` pts) on the 40-question hard benchmark.
  - *Layer B (JSON Catalog + 6-Table Relational SQLite `catalog.db`, inspired by SRAG — ICLR 2026):* 0 MB VRAM, zero extra dependencies (`sqlite3`), dotted-abbreviation normalization (`Ph.D.` → `PhD`, `C.P.A.` → `CPA`), Unicode NFKD international name matching (`Seán Ó Murchú` ↔ `Sean O Murchu`), and **ConFit v2 HYRE (`arXiv:2502.12361`) + BM25 Length-Normalized TF-IDF JD Scoring** (zero hardcoded industry keywords).
- **Query-Decomposed Agentic QA, Anti-Fragmentation, CRAG Refusal & Citation Verifier (`src/qa.py`):**
  - *Zero Hardcoding:* Zero hardcoded IT skills, cities, universities, or certifications anywhere in `src/` (verified on Finance, Healthcare, and Marketing unit tests + **3/3 = 100%** on real Philosophy, Physics, and Consulting CVs + **2/2 = 100%** on conjunctive cross-field multi-hop queries).
  - *Anti-Fragmentation & Zero-Bleed Comparisons:* Clean numbered SRAG evidence tables (*Levy et al., arXiv:2503.04388*) and entity-isolated side-by-side comparison (*Faithfulness-QA, arXiv:2604.25313*) lift `Final` to **75.00% human accuracy (24/32)**, **71.88% det (+31.3 pts vs `B0`)**, **68.75% judge**, **100.0% citation accuracy (32/32)**, **100.0% refusal (8/8)**, and **0.00% false refusals (0/32)** at **5.20s/query**.
- **Lossless Latency Controls:** Ollama `keep_alive: "10m"` keeps models warm in VRAM, and `LLM_CONCURRENCY` in `.env` (`1` for 4 GB local GPU; `4–8` for Cloud APIs / GPU servers) parallelizes Map-Reduce pages and isolated comparison branches.
- **One-Command Reproducible Evaluation:** `python run.py eval --labels labels/ --output metrics.json` reproduces all **9 architectures (`B0`, `E1`–`E7`, `Final`)** reported in [`REPORT.md`](REPORT.md).

---

## Dataset & Hard Diverse Evaluation Benchmark (30 Real Resumes, 40 Questions)

- **100% Real External Public Resumes** (zero synthetic resumes, zero unconsented private PII), sourced from 30 distinct official open-source template repositories documented in [`data/dataset_manifest.json`](data/dataset_manifest.json):
  - **17 GitHub Templates**, **9 Typst Universe `@preview` Templates**, and **4 Overleaf Public Gallery Templates** — spanning Software/AI/Cloud **and** non-IT fields (Philosophy, Physics, Executive/Marketing, Academia, Consulting).
- **Exact 10×3×3 Distribution:** 10 `text_pdf`, 10 `scanned_pdf` (180 DPI image-only with rotation/blur/noise/JPEG degradation), 10 `image` (5 PNG, 5 JPG); 10 `single_column`, 10 `multi_column`, 10 `designed`.
- **Gold Labels:**
  - [`labels/ie_gold.json`](labels/ie_gold.json): **15 hand-verified real resumes** (balanced 5×3×3 across formats and layouts).
  - [`labels/qa_gold.jsonl`](labels/qa_gold.jsonl): **40 hard/diverse QA questions** (10 IT single, 3 non-IT single incl. Page 2, 8 multi-candidate, 4 comparison, 3 JD-relevance against [`job_description.md`](job_description.md), 2 aggregation/counting, 2 cross-field multi-hop, and **8 unanswerable** incl. 3 adversarial near-miss/Finance traps).
  - [`labels/judge_validation.json`](labels/judge_validation.json): **32/32 hand-validated** LLM-as-a-Judge verdicts (`human accuracy = 75.00%`, `judge = 68.75%`, `agreement = 75.00%`, Cohen's $\kappa = 0.3846$).

---

## Models & Expected Cost

| Component | Default Local Model (Ollama / ONNX / SQLite) | Cost (30 Resumes + 40 QA) | Cloud API Alternative (`.env`) |
| :--- | :--- | :---: | :--- |
| **LLM (IE, Text-to-SQL & QA)** | `qwen2.5:3b` (Ollama, ~1.9 GB) | **\$0.00** | `gpt-4o-mini` (~\$0.11) / `gemini-2.5-flash` |
| **Selective Vision OCR** | `qwen2.5vl:3b` (Ollama, ~3.2 GB) | **\$0.00** | `gpt-4o-mini` (~\$0.08) / `gemini-2.5-flash` |
| **Embeddings** | `nomic-embed-text` (Ollama, ~274 MB) | **\$0.00** | `text-embedding-3-small` (<\$0.01) |
| **Reranker & Relational DB** | `ms-marco-MiniLM-L-12-v2` (ONNX CPU, ~21 MB) + `sqlite3` | **\$0.00** | Local ONNX + SQLite (0 MB VRAM) |
| **Total Expected Cost** | **100% Local** | **\$0.00** | **~\$0.20** (well under USD 2.00 limit) |

---

## Setup Instructions

### Option A — Local Setup (One-Command Virtualenv)

**Prerequisites:** Python 3.10+ (tested on Python 3.12) and [Ollama](https://ollama.com/) running locally (or an OpenAI-compatible API key in `.env`).

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# On Windows PowerShell:
# python -m venv .venv; .\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Pull local Ollama models (skip if using a Cloud API in .env)
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
ollama pull qwen2.5vl:3b   # Used for Selective Vision OCR on single-page images & scans

# 3. Configure environment
cp .env.example .env
```

### Option B — Docker Setup

```bash
docker build -t resume-intelligence .

# Run against host Ollama (Linux/macOS/Windows Docker Desktop)
docker run --rm --env-file .env \
  -e LLM_BASE_URL=http://host.docker.internal:11434/v1 \
  -e VISION_BASE_URL=http://host.docker.internal:11434/v1 \
  -e EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1 \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/output:/app/output" \
  resume-intelligence extract --input data/resumes --output output/extracted
```

---

## Running the Mandatory CLI Interface

```bash
# 1. Extract: one schema-valid JSON file per resume in --output
python run.py extract --input data/resumes --output output/extracted

# 2. Index: builds the Dual-Store Index (page chunks + JSON catalog + SQLite catalog.db)
python run.py index --input data/resumes

# 3. Ask: answers questions in JSONL -> {"id", "answer", "citations": [{"resume_id", "page", "quote"}], "answerable"}
python run.py ask --questions labels/qa_gold.jsonl --output output/answers.jsonl

# 4. Eval: reproduces all 9 architectures (B0, E1-E7, Final) reported in REPORT.md
python run.py eval --labels labels/ --output metrics.json
```

**Optional CLI flags:**
- `extract --ocr-mode rapidocr|vision|selective_vision --ie-mode single_pass|map_reduce`
- `index --extracted <dir> --chunking-mode fixed|section --ocr-mode rapidocr|vision|selective_vision --index-dir <dir>`
- `ask --retrieval-mode dense|hybrid --reranker true|false --qa-mode standard|decomposed|srag --index-dir <dir>`
- `eval --data <resumes_dir> --baseline-only` (or `--reuse-extracted`)

### Tests & Dataset Rebuild Scripts

```bash
python tests/test_smoke.py                 # 12 unit tests: schema, chunking, citation, IE, JSON repair, 2-col OCR, cross-domain, SRAG SQLite, V3.1 upgrades
python scripts/fetch_30_external.py        # Fetch GitHub & Overleaf public template resumes
python scripts/fetch_typst_and_hf.py       # Fetch Typst Universe @preview public template resumes
python scripts/build_30_real_dataset.py    # Rebuild 30-resume dataset + 15 IE gold + base QA gold
```

---

## Repository Structure

```text
resume-intelligence-system/
├── run.py                      # Mandatory CLI entrypoint (extract, index, ask, eval)
├── resume.schema.json          # JSON Schema (Draft 2020-12) for extracted resumes
├── job_description.md          # Target role JD (Senior Software & AI/Cloud Systems Engineer)
├── .env.example                # OpenAI-compatible & V3 SRAG experiment/concurrency flag template
├── Dockerfile                  # Containerized runtime
├── requirements.txt            # Lean Python dependencies (PyMuPDF, RapidOCR, ONNX, OpenAI SDK)
├── src/
│   ├── config.py               # Environment & experiment switches (ocr/ie/chunking/retrieval/reranker/qa/concurrency)
│   ├── llm_client.py           # OpenAI-compatible LLM / Vision / Embedding client + keep_alive + JSON recovery
│   ├── parser.py               # PyMuPDF X-Y sort + 2-Col RapidOCR + Selective Vision LLM + fallback
│   ├── extractor.py            # Page-Wise Map-Reduce IE (parallelizable) + skill split + dedup + schema validator
│   ├── indexer.py              # Fixed vs Section-aware chunking + JSON Catalog + 6-table SQLite catalog.db
│   ├── retriever.py            # Dense, Hybrid (BM25 + RRF), ONNX Reranker, Read-Only SQLite, Dynamic Cross-Encoder JD scorer
│   ├── qa.py                   # SRAG Text-to-SQL + Decomposed Agentic QA + CRAG/Attribute Refusal + ALCE Verifier
│   └── evaluator.py            # IE P/R/F1, Recall@K, MRR, QA, Citation, Refusal, 9-run Task 2 suite (B0, E1-E7, Final)
├── scripts/
│   ├── fetch_30_external.py    # Fetches GitHub & Overleaf open-source template resumes
│   ├── fetch_typst_and_hf.py   # Fetches Typst Universe @preview template resumes
│   ├── build_30_real_dataset.py# Assembles 30-resume 100% real dataset + gold labels
│   └── generate_dataset.py     # Scan/photo degradation utilities
├── data/
│   ├── resumes/                # 30 real external open-source resumes (10 text_pdf, 10 scanned_pdf, 10 image)
│   └── dataset_manifest.json   # Full provenance, license, format, layout, and page metadata
├── labels/
│   ├── ie_gold.json            # 15 hand-verified real resumes (balanced 5x3x3)
│   ├── qa_gold.jsonl           # 40 hard/diverse QA questions (32 answerable + 8 unanswerable)
│   └── judge_validation.json   # Hand-validation of all 32 answerable LLM-as-a-Judge verdicts
├── tests/
│   └── test_smoke.py           # 12 unit tests covering V1, V2, V3/V3.1 SRAG & cross-domain generalization
├── metrics.json                # Full reproducible output of `python run.py eval` (B0, E1-E7, Final)
├── REPORT.md                   # Technical report (<= 4 pages)
└── AI_USAGE.md                 # AI tools, prompts, and concrete AI mistakes caught during development
```
