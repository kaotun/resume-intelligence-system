# Resume Intelligence System

<p align="left">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"/>
  <img src="https://img.shields.io/badge/Runtime-Ollama%20Local%20%7C%20OpenAI--Compatible-0F172A?style=flat-square" alt="Ollama / OpenAI-Compatible"/>
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white" alt="Docker Ready"/>
  <img src="https://img.shields.io/badge/Local%20Cost-%240.00-10B981?style=flat-square" alt="Cost $0.00"/>
  <img src="https://img.shields.io/badge/Tests-12%2F12%20Passing-22C55E?style=flat-square" alt="Tests Passing"/>
</p>

An end-to-end **Document Information Extraction (IE)** and **100% Domain-Agnostic SRAG Relational + Agentic Hybrid-RAG** system for resumes across text PDFs, scanned PDFs, and images (JPG/PNG), covering single-column, multi-column, and designed layouts across arbitrary industries.

Built for the **Golden Owl Corporation — AI Intern Assignment (v1.0)** on a local 4 GB VRAM GPU (**\$0.00 cost**, zero rate limits) with 1-line `.env` switching to OpenAI, Google Gemini, or OpenRouter.

---

## System Architecture (V3.2)

```mermaid
flowchart LR
    A["Resumes<br/>PDF · Scan · JPG/PNG"] --> B["1. Layout Parser<br/>PyMuPDF · 2-Col RapidOCR<br/>Selective VLM"]
    B --> C["2. Map-Reduce IE<br/>Per-Page 3B → Merge<br/>Schema Guard"]
    B --> D["3A. Vector Index<br/>Dense + BM25 + RRF<br/>ONNX Reranker"]
    C --> E["3B. Relational Store<br/>JSON + 6-Table SQLite"]
    D & E --> F["4. SRAG QA Router<br/>SQL · HYRE JD · Neuro-Sym<br/>CRAG Gate · Citations"]
    F --> G["Grounded JSONL<br/>Answer + Exact Quotes"]

    style A fill:#eff6ff,stroke:#3b82f6,color:#1e3a8a
    style B fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style C fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    style D fill:#ccfbf1,stroke:#0d9488,color:#115e59
    style E fill:#ccfbf1,stroke:#0d9488,color:#115e59
    style F fill:#d1fae5,stroke:#059669,color:#065f46
    style G fill:#0f172a,stroke:#334155,color:#f8fafc
```

---

## Verified Benchmark Highlights (30 Real Resumes, 40 Hard Questions)

All metrics are reproducible with one command (`python run.py eval --labels labels/ --output metrics.json`) and recorded in [`metrics.json`](metrics.json) and [`REPORT.md`](REPORT.md):

| Architecture | IE Macro F1 | IE Micro F1 | Page R@5 | MRR | QA (Det) | QA (Judge) | QA (Human) | Citation | Refusal | False Refusal | QA Latency | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0` Baseline** (RapidOCR, 1-pass, Fixed, Dense) | `0.764` | `0.718` | `0.690` | `0.708` | `0.438` | `0.406` | — | `0.844` | `1.000` | `0.031` | `3.99s` | **\$0.00** |
| **`E2` Map-Reduce IE** (2-Col RapidOCR + Per-Page IE) | **`0.818`** | `0.770` | `0.690` | `0.708` | `0.469` | `0.469` | — | `0.875` | `1.000` | `0.031` | `3.83s` | **\$0.00** |
| **`E7` SRAG SQLite** (Relational SQL + HYRE + Verifier) | `0.764` | `0.718` | `0.690` | `0.708` | `0.781` | `0.813` | — | `0.938` | `1.000` | `0.031` | `7.75s` | **\$0.00** |
| **`Final` (Combined System)** | `0.797` | **`0.777`** | **`0.872`** | **`0.875`** | **`0.844`** | **`0.844`** | **`0.844`** *(32Q)* | **`1.000`** | **`1.000`** | **`0.000`** | `6.37s` | **\$0.00** |

> **Zero Domain Hardcoding & Calibrated Evaluation:** `Final` achieves **84.4% (27/32)** across Human, Deterministic, and RocketEval/CheckEval Judge metrics (**87.5% [35/40]** overall incl. refusal; **87.5% Judge–Human agreement**, $\kappa = 0.5259$), **100% (3/3)** on non-IT resumes (Philosophy, Physics, PwC Consulting), **100% (2/2)** on aggregation/counting, **100% (32/32)** citation & quote groundedness, **100% (8/8)** unanswerable refusal, and **0.0%** false refusals.

---

## Core Design Highlights

- **Layout-Aware & Selective Vision Parsing ([`src/parser.py`](src/parser.py)):** Geometric X–Y gutter detection for 2-column reading order in both `PyMuPDF` and `RapidOCR` (`E2` Scan F1 **`0.8050`**); routes 1-page images/scans to `qwen2.5vl:3b` with automatic `RapidOCR` fallback (Image F1 **`0.8118`**).
- **Page-Wise Map-Reduce IE ([`src/extractor.py`](src/extractor.py)):** Extracts multi-page CVs page-by-page and merges deterministically (`certifications F1: 0.077 → 0.579`), with skill splitting, repetition deduplication, truncated-JSON recovery, and strict [`resume.schema.json`](resume.schema.json) validation (**120/120 valid JSONs**).
- **Dual-Store Hybrid + SRAG Index ([`src/indexer.py`](src/indexer.py), [`src/retriever.py`](src/retriever.py)):**
  - *Layer A:* Section-aware `[Candidate | Page | Section]` chunks + `nomic-embed-text` dense + `BM25Okapi` fused via **RRF** + CPU ONNX Cross-Encoder (`ms-marco-MiniLM-L-12-v2`).
  - *Layer B:* Read-only **6-table SQLite (`catalog.db`, 0 MB VRAM)** (*SRAG, ICLR 2026*) with dotted-abbreviation normalization (`Ph.D.` → `PhD`, `C.P.A.` → `CPA`), Unicode NFKD international name matching, and **ConFit v2 HYRE + BM25 Length-Norm** JD scoring.
- **Agentic QA & Guardrails ([`src/qa.py`](src/qa.py)):** Decomposed query router (single, multi-candidate, aggregation, multi-hop, comparison, JD fit), *Levy et al.* anti-fragmentation tables, *StructGPT/PAL* Neuro-Symbolic Completeness Verifier + Schema-Guided JD Rationale, *Faithfulness-QA* zero-bleed entity-isolated comparisons, CRAG refusal gates (incl. `CGPA`), and ALCE verbatim quote snapping.

---

## Quick Start

### Option A — Local Setup (Python 3.10+ & Ollama)

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# Windows PowerShell:
# python -m venv .venv; .\.venv\Scripts\pip.exe install -r requirements.txt

# 2. Pull local Ollama models (skip if using a Cloud API via .env)
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
ollama pull qwen2.5vl:3b

# 3. Configure environment (defaults to local Ollama; switch to OpenAI/Gemini via .env)
cp .env.example .env
```

### Option B — Docker

```bash
docker build -t resume-intelligence .

docker run --rm --env-file .env \
  -e LLM_BASE_URL=http://host.docker.internal:11434/v1 \
  -e VISION_BASE_URL=http://host.docker.internal:11434/v1 \
  -e EMBEDDING_BASE_URL=http://host.docker.internal:11434/v1 \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/output:/app/output" \
  resume-intelligence extract --input data/resumes --output output/extracted
```

---

## CLI Usage (Mandatory Interface)

```bash
# 1. Extract structured, schema-valid JSON for every resume
python run.py extract --input data/resumes --output output/extracted

# 2. Build the Dual-Store Index (page chunks + JSON catalog + SQLite catalog.db)
python run.py index --input data/resumes

# 3. Answer questions -> JSONL with {"id", "answer", "citations", "answerable"}
python run.py ask --questions labels/qa_gold.jsonl --output output/answers.jsonl

# 4. Reproduce all 9 ablation experiments (B0, E1-E7, Final) reported in REPORT.md
#    (Note: ~2-2.5h full cold run on a 4 GB local GPU; ~5-8 min on gpt-4o-mini with LLM_CONCURRENCY=6;
#     use --baseline-only or --reuse-extracted for faster runs)
python run.py eval --labels labels/ --output metrics.json
```

<details>
<summary><b>Optional CLI Flags & Unit Tests</b></summary>

- `extract --ocr-mode rapidocr|vision|selective_vision --ie-mode single_pass|map_reduce`
- `index --extracted <dir> --chunking-mode fixed|section --ocr-mode rapidocr|vision|selective_vision --index-dir <dir>`
- `ask --retrieval-mode dense|hybrid --reranker true|false --qa-mode standard|decomposed|srag --index-dir <dir>`
- `eval --data <resumes_dir> --baseline-only` (or `--reuse-extracted`)
- Run unit tests: `python tests/test_smoke.py` (12 tests: schema, chunking, citations, IE, JSON repair, 2-col OCR, cross-domain Finance/Medical/Marketing, SRAG SQLite, V3.1 upgrades)

</details>

---

## Dataset & Models

- **30 Real External Resumes (0% synthetic, zero unconsented PII):** 17 GitHub, 9 Typst Universe `@preview`, and 4 Overleaf public templates documented in [`data/dataset_manifest.json`](data/dataset_manifest.json), balanced **10×3×3** (`10 text_pdf / 10 scanned_pdf / 10 image`; `10 single_column / 10 multi_column / 10 designed`).
- **Gold Labels:** [`labels/ie_gold.json`](labels/ie_gold.json) (15 hand-verified CVs), [`labels/qa_gold.jsonl`](labels/qa_gold.jsonl) (40 hard/diverse questions: 32 answerable + 8 unanswerable), [`labels/judge_validation.json`](labels/judge_validation.json) (32/32 manual audit of LLM-as-a-judge).

| Component | Default Local Stack (4 GB VRAM) | Cost (30 CVs + 40 QA) | Cloud Alternative (`.env`) |
| :--- | :--- | :---: | :--- |
| **LLM (IE, SQL & QA)** | `qwen2.5:3b` (Ollama, ~1.9 GB) | **\$0.00** | `gpt-4o-mini` (~\$0.11) / `gemini-2.5-flash` |
| **Selective Vision OCR** | `qwen2.5vl:3b` (Ollama, ~3.2 GB) | **\$0.00** | `gpt-4o-mini` (~\$0.08) / `gemini-2.5-flash` |
| **Embeddings** | `nomic-embed-text` (Ollama, ~274 MB) | **\$0.00** | `text-embedding-3-small` (<\$0.01) |
| **Reranker & SQLite** | `ms-marco-MiniLM-L-12-v2` (ONNX CPU) + `sqlite3` | **\$0.00** | Local ONNX + SQLite (0 MB VRAM) |
| **Total Expected Cost** | **100% Local** | **\$0.00** | **~\$0.20** (< \$2.00 limit) |

---

## Repository Structure

```text
resume-intelligence-system/
├── run.py                      # Mandatory CLI entrypoint (extract, index, ask, eval)
├── resume.schema.json          # JSON Schema (Draft 2020-12) for extracted resumes
├── job_description.md          # Target role JD for relevance & ranking queries
├── .env.example                # OpenAI-compatible & experiment/concurrency flags
├── Dockerfile                  # Containerized runtime
├── requirements.txt            # Python dependencies
├── src/                        # Modular pipeline (parser, extractor, indexer, retriever, qa, evaluator)
├── scripts/                    # Reproducible open-source resume fetch & dataset build scripts
├── data/                       # 30 real external open-source resumes + dataset_manifest.json
├── labels/                     # ie_gold.json (15), qa_gold.jsonl (40), judge_validation.json (32)
├── tests/test_smoke.py         # 12 unit tests covering IE, RAG, SRAG SQLite & cross-domain checks
├── metrics.json                # Full reproducible output of `python run.py eval` (B0, E1-E7, Final)
├── REPORT.md                   # Technical report (<= 4 pages)
└── AI_USAGE.md                 # AI tools, workflow, and real mistakes caught & fixed
```
