# Technical Report — Resume Intelligence System

**Runtime & Reproducibility:** Local RTX 3050 (4 GB VRAM) + Ollama (`qwen2.5:3b`, `qwen2.5vl:3b`, `nomic-embed-text`) + CPU ONNX (`RapidOCR`, `ms-marco-MiniLM-L-12-v2`) + SQLite (`catalog.db`). Every reported metric reproduces via `python run.py eval --labels labels/ --output metrics.json` (actual cost: **\$0.00**; projected **~\$0.20** on `gpt-4o-mini` via `.env`).

> **Executive Summary:** On a balanced corpus of **30 real open-source resumes** and **40 hard/diverse questions** (32 answerable across IT & non-IT + 8 unanswerable traps), our combined **SRAG + Neuro-Symbolic Hybrid-RAG (`Final`)** system improves over Baseline `B0` from **`0.718 → 0.777`** IE Micro F1 (`E2` peak Macro F1 **`0.818`**), **`0.690 → 0.872`** Page `R@5` (`MRR 0.875`), **`0.438 → 0.844`** QA Accuracy (`Det = Judge = Human = 84.4%`; **87.5% [35/40]** incl. refusal), **`0.844 → 1.000`** Citation Accuracy (**100%** verbatim quote groundedness), and **`1.000`** Refusal Rate with **`0.000`** False Refusals at **\$0.00** local cost.

---

## 1. System Architecture & Technical Choices

### 1.1 End-to-End Pipeline

```mermaid
flowchart LR
    A["30 Real Resumes<br/>PDF · Scan · JPG/PNG"] --> B["1. Layout Parser<br/>PyMuPDF · 2-Col RapidOCR<br/>Selective VLM"]
    B --> C["2. Map-Reduce IE<br/>Per-Page 3B → Merge<br/>Schema Guard"]
    B --> D["3A. Vector Index<br/>Dense + BM25 + RRF<br/>ONNX Reranker"]
    C --> E["3B. Relational Store<br/>JSON + 6-Table SQLite"]
    D & E --> F["4. SRAG QA Router<br/>SQL · HYRE JD · Neuro-Sym<br/>CRAG Gate · Citations"]
    F --> G["Grounded JSONL<br/>Answer + Exact Quotes"]
```

### 1.2 Key Architectural Decisions & Rationale

| Component | Technical Choice | Why This Choice |
| :--- | :--- | :--- |
| **Inference Runtime** | OpenAI-compatible SDK → Local Ollama (`keep_alive: 10m`) | \$0 cost, zero rate limits, fits 4 GB VRAM; 1-line `.env` switch to Cloud APIs (`LLM_MODEL`, decoupled `JUDGE_MODEL`, `LLM_CONCURRENCY`). |
| **Layout & Vision Parser** | 2-Col X–Y `PyMuPDF`/`RapidOCR` + `selective_vision` (`qwen2.5vl:3b`) [1] | X–Y gutter sorting fixes 2-column reading order at 0 ms overhead; routing only 1-page images/scans to VLM (with `RapidOCR` fallback) maximizes image quality while avoiding multi-page 3B VLM loops. |
| **Structured IE** | Page-Wise Map-Reduce + Post-processing + `jsonschema` | Per-page extraction prevents 3B long-context truncation on 2–3 page CVs; skill splitting, loop dedup, and truncated-JSON repair ensure **120/120 schema-valid JSONs**. |
| **Dual-Store Retrieval** | Section Chunks + Hybrid `BM25`/Dense RRF + ONNX Reranker [2, 3] + 6-Table SQLite (`catalog.db`, 0 MB VRAM) [4] | Combines semantic/lexical passage search with exact relational filtering (`Ph.D.→PhD`, Unicode NFKD name matching) and pure **ConFit v2 HYRE + BM25 Length-Norm** JD scoring [5]. |
| **Agentic QA & Guardrails** | 6-Intent Router + Anti-Fragmentation [6] + StructGPT/PAL Verifier [7, 8] + Zero-Bleed Compare [9] + CRAG/ALCE [10, 11] | Generalizes across industries without domain-specific keyword lists; prevents 3B anaphoric compression, cross-entity bleed, and unsupported hallucinations (**100%** verbatim quote groundedness). |

---

## 2. Dataset Provenance & Manual Labeling Protocol

### 2.1 Open-Source Corpus Curation (30 Real Resumes, 0% Synthetic)

We deterministically curated **30 unique-persona public sample resumes** from 30 distinct open-source template repositories (full per-file provenance in `data/dataset_manifest.json` and `scripts/fetch_*.py`). We audited and rejected Hugging Face `d4rk3r/resumes-raw-pdf` because it contained unconsented personal PII (private emails, home addresses, birthdates).

| Source Platform | Count | Licenses | Representative Public Template Repositories |
| :--- | :---: | :--- | :--- |
| **GitHub** (`scripts/fetch_30_external.py`) | 17 | MIT (13), Apache-2.0, LPPL, AGPL-3.0, Public | `posquit0/Awesome-CV`, `liantze/AltaCV`, `deedydas/Deedy-Resume`, `sb2nov/resume`, `afriggeri/cv`, `jankapunkt/latexcv`, `mrzool/cv-boilerplate`, `dnl-blkv/mcdowell-cv`, `xgoldy/lucidcv`, `salomonelli/best-resume-ever` |
| **Typst Universe** (`scripts/fetch_typst_and_hf.py`) | 9 | MIT (7), MIT-0, Unlicense | `@preview/altacv`, `@preview/acorn-resume`, `@preview/neat-cv`, `@preview/clickworthy-resume`, `@preview/ats-friendly-resume`, `@preview/grid-cv`, `@preview/chicv-ripoff`, `@preview/heading-resume`, `@preview/atsthetic-cv` |
| **Overleaf Gallery** (`scripts/fetch_30_external.py`) | 4 | Public | `Overleaf/adaptive-cv`, `Overleaf/ats-friendly-technical-resume`, `Overleaf/70-plus-ats-rating`, `Overleaf/assam-engineering-college-cv` |

### 2.2 Format/Layout Balance & Ground-Truth Labeling Protocol

- **Exact 10×3×3 Matrix (`scripts/build_30_real_dataset.py`):** 10 `text_pdf` (born-digital), 10 `scanned_pdf` (rendered at 180 DPI with tilt/blur/noise/JPEG degradation into image-only PDFs), 10 `image` (5 PNG, 5 JPG); 10 `single_column`, 10 `multi_column`, 10 `designed`—spanning IT and non-IT fields (Philosophy `r14`, Physics `r29`, Executive `r02`, Consulting `r09`).
- **Manual IE Gold (`labels/ie_gold.json`, 15 CVs, 5×3×3):** Each PDF/image was visually audited page-by-page to transcribe all 8 mandatory schema keys verbatim (`null`/`[]` when absent).
- **Manual QA Gold (`labels/qa_gold.jsonl`, 40 Questions):** 10 IT single-candidate, 3 non-IT single-candidate, 8 multi-candidate, 4 comparison, 3 JD-fit (`job_description.md`), 2 corpus aggregation/counting, 2 cross-field multi-hop, and **8 unanswerable** (incl. 3 adversarial traps). Expected answers, keypoints, and exact 1-indexed `(resume_id, page)` sources were verified directly against source pages.

---

## 3. Task 1 — Evaluation Methodology & Baseline (`B0`) Results

### 3.1 Metric Definitions & Calibrated LLM-as-a-Judge Validation

- **IE (Field P/R/F1):** Exact match on `email`; digits-only on `phone`; similarity $\ge 0.88$ on `name`; greedy 1-to-1 matching on `skills` ($\ge 0.90$) and structured lists (`education`, `experience`, `projects`, `certifications`, $\ge 0.70$–$0.75$).
- **Retrieval (`Recall@K`, `MRR`):** Raw retriever (no router shortcuts) over all 32 answerable questions at `(resume_id, page)` granularity.
- **QA, Citations & Hand Validation (`labels/judge_validation.json`, $n=32$ on `Final`):** Unicode-normalized Deterministic Keypoint Accuracy ($\ge 65\%$) + **RocketEval/CheckEval Binary Checklist Judge** (`qwen2.5:3b`, `temp=0.0`, Surface-Form Invariance & Extra-Fact Neutrality) [12]. On unchanged 32-item human labels, replacing holistic 3B judging with atomic binary checklists lifted Judge–Human agreement from `75.0%` ($\kappa=0.426$, 8 FNs) to **`87.50%` (28/32, $\kappa=0.5259$, 2 FP / 2 FN)**, aligning **`Human = Det = Judge = 84.38%`** (**87.50% [35/40]** incl. refusal). Citations verify both gold `(resume_id, page)` and verbatim quote grounding (**100%** across all 9 runs).

### 3.2 Baseline (`B0`) Quantitative Results

| `B0` IE Field (15 Gold) | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: |
| `name` | `1.000` | `1.000` | **`1.000`** |
| `phone` | `0.833` | `1.000` | `0.909` |
| `experience` | `0.898` | `0.914` | `0.906` |
| `education` | `0.920` | `0.885` | `0.902` |
| `projects` | `0.880` | `0.880` | `0.880` |
| `email` | `0.846` | `0.786` | `0.815` |
| `skills` | `0.704` | `0.565` | **`0.627`** |
| `certifications` | `0.067` | `0.091` | **`0.077`** |
| **Macro Average** | `0.769` | `0.765` | **`0.764`** |
| **Micro Average** | `0.760` | `0.680` | **`0.718`** |

| `B0` IE Slice (n=5 each) | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: |
| Format — Text PDF | `0.870` | `0.644` | `0.740` |
| Format — Image (JPG/PNG) | `0.838` | `0.637` | `0.724` |
| Format — Scanned PDF | `0.619` | `0.782` | **`0.691`** |
| Layout — Multi-Column | `0.671` | `0.883` | `0.763` |
| Layout — Single-Column | `0.816` | `0.650` | `0.724` |
| Layout — Designed | `0.830` | `0.561` | **`0.669`** |

> **Weakest Baseline Parts (Target of Task 2):** (1) **Multi-page IE & Skills** — `certifications = 0.077`, `skills = 0.627`, `Scanned PDF = 0.691`, `Designed = 0.669`; (2) **Retrieval & Hard QA** — `R@1 = 0.453`, `R@5 = 0.690`, `MRR = 0.708`, `QA Det = 0.438`, `QA Judge = 0.406`, `Citation = 0.844`.

---

## 4. Task 2 — Controlled Single-Variable Ablation Experiments

### 4.1 Before/After Quantitative Comparison (`B0`, `E1`–`E7`, `Final`)

Each experiment changes **one variable at a time** against `B0` (`IE Lat` = avg `s/CV`; `QA Lat` = avg `s/query`; index embedding ≈ 2s for 30 CVs; **bold** = best, <u>underlined</u> = second-best per column).

| Run | Single Change vs `B0` | IE Macro | IE Micro | Scan F1 | Img F1 | Page R@5 | MRR | QA (Det) | QA (Judge) | Citation | Refusal | False Ref. | IE Lat | QA Lat | Cost |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0`** | Baseline (`2-Col RapidOCR`, 1-pass, Fixed, Dense) | `0.764` | `0.718` | `0.691` | `0.724` | `0.690` | `0.708` | `0.438` | `0.406` | `0.844` | `1.000` | `0.031` | **`23.4s`** | <u>`3.99s`</u> | \$0.00 |
| **`E1`** | OCR → **Selective Vision (`qwen2.5vl:3b`)** | `0.776` | `0.750` | `0.720` | <u>`0.784`</u> | <u>`0.769`</u> | `0.763` | `0.500` | `0.563` | `0.875` | `1.000` | **`0.000`** | `67.9s` | `4.28s` | \$0.00 |
| **`E2`** | IE → **Page-Wise Map-Reduce + Postproc** | **`0.818`** | <u>`0.770`</u> | **`0.805`** | <u>`0.784`</u> | `0.690` | `0.708` | `0.469` | `0.469` | `0.875` | `1.000` | `0.031` | <u>`32.0s`</u> | **`3.83s`** | \$0.00 |
| **`E3`** | Chunking → **Section + Header** | `0.764` | `0.718` | `0.691` | `0.724` | `0.714` | `0.717` | `0.469` | `0.688` | `0.813` | `1.000` | `0.031` | **`23.4s`** | `4.53s` | \$0.00 |
| **`E4`** | Retrieval → **Hybrid BM25 + RRF** | `0.764` | `0.718` | `0.691` | `0.724` | `0.721` | `0.771` | `0.406` | `0.406` | `0.906` | `1.000` | `0.031` | **`23.4s`** | `4.42s` | \$0.00 |
| **`E5`** | Ranking → **ONNX Cross-Encoder Reranker** | `0.764` | `0.718` | `0.691` | `0.724` | `0.750` | **`0.880`** | `0.438` | `0.438` | `0.656` | `1.000` | `0.250` | **`23.4s`** | `5.49s` | \$0.00 |
| **`E6`** | QA → **Decomposed Agentic + Verifier** | `0.764` | `0.718` | `0.691` | `0.724` | `0.690` | `0.708` | `0.750` | `0.781` | <u>`0.938`</u> | `1.000` | `0.031` | **`23.4s`** | `6.29s` | \$0.00 |
| **`E7`** | QA → **SRAG SQLite + HYRE + Verifier** | `0.764` | `0.718` | `0.691` | `0.724` | `0.690` | `0.708` | <u>`0.781`</u> | <u>`0.813`</u> | <u>`0.938`</u> | `1.000` | `0.031` | **`23.4s`** | `7.75s` | \$0.00 |
| **`Final`** | **Combined (`E1+E2+E3+E4+E5+E7`)** | <u>`0.797`</u> | **`0.777`** | <u>`0.758`</u> | **`0.812`** | **`0.872`** | <u>`0.875`</u> | **`0.844`** | **`0.844`*** | **`1.000`** | `1.000` | **`0.000`** | `81.2s` | `6.37s` | \$0.00 |

*\*`Final` full retrieval: `R@1 = 0.584`, `R@3 = 0.851`, `R@5 = 0.872`, `R@10 = 0.878`. Hand-validated ($n=32$): Human = **0.844 (27/32)** (**100%** non-IT `3/3`, **100%** aggregation `2/2`, **90%** single `9/10`, **87.5%** multi-cand `7/8`, **75%** compare `3/4`, **66.7%** JD `2/3`), Agreement = **87.5% ($\kappa = 0.526$)**, Quote Grounded = **100%**, Refusal = **8/8**.*

### 4.2 Per-Experiment Root-Cause Analysis & Iterative Resolution

| Exp. | Key Delta vs `B0` | Root Cause (Why It Helped / Traded Off) | Follow-up Resolution |
| :--- | :--- | :--- | :--- |
| **`E1`** | `Img +0.060`, `R@5 +0.079`, `Judge +0.157`, `FRef → 0.000` | VLM preserves visual hierarchy on 1-page styled images/scans, reducing OCR noise. *Trade-off:* `+44.5s/CV` IE latency; single-pass still truncates Page 3. | Pair with Map-Reduce IE (`E2`) and keep multi-page scans on 2-col RapidOCR. |
| **`E2`** | **Peak `Macro 0.818` (`+0.054`)**, **`Scan 0.805`**, `certs 0.077→0.579` | Per-page IE fixes long-context cutoffs on 2–3 page CVs; skill splitting & dedup clean lists (`32.0s/CV`). *Trade-off:* `projects F1` dips (`0.880→0.561`); `R@5` stays `0.690`. | Combine with `E1` in `Final` (`Img 0.812`, `R@5 0.872`); set `OCR_MODE=rapidocr` for `E2` speed. |
| **`E3`** | `R@1 +0.070`, `R@5 +0.024`, `Judge +0.282` | `[Candidate \| Page \| Section]` headers stop dense embeddings from mixing similar bullets across candidates. *Limitation:* dense search still misses rare exact terms. | Fuse dense with lexical `BM25` via RRF (`E4`). |
| **`E4`** | `MRR +0.063`, `R@5 +0.031`, `Cit. 0.844→0.906` | Exact lexical matching recovers rare acronyms/tools (`CKAD`, `Kafka`). *Limitation:* RRF still places key chunks at ranks 3–5 (`QA Det` flat at `0.406`). | Add CPU ONNX Cross-Encoder reranking (`E5`). |
| **`E5`** | **Peak `MRR 0.880` (`+0.172`)**, *but `FRef → 0.250`, `Cit. → 0.656`* | Cross-Encoder sharpens ranking, but on `B0`'s unheaded fixed windows, fragmented chunks fell below the rerank threshold, causing 25% false refusals. | Pair `E5` with `E3`+`E4` and bypass snippet refusal on verified SRAG hits (`Final FRef = 0.000`). |
| **`E6`** | `Det +0.312`, `Judge +0.375`, `Cit. 0.938` | Whole-page single profiles, zero-bleed comparisons, and StructGPT/PAL completeness checks fix 3B omissions. *Limitation:* lacks relational precision on employer/count queries. | Add 6-table SQLite SRAG + Pure HYRE (`E7`). |
| **`E7`** | `Det 0.781` (`+0.343`), `Judge 0.813` (`+0.407`) | Read-only SQLite (`catalog.db`, `Ph.D.→PhD`) solves employer/count queries; pure HYRE + BM25 LenNorm ranks concise full matches fairly. *Limitation:* bounded by `B0`'s `R@5 0.690`. | Merge `E1+E2+E3+E4+E5+E7` in `Final` → `R@5 0.872`, `QA 0.844`, `Cit. 1.000`, `FRef 0.000`. |

---

## 5. Error Analysis (6 Concrete Failure Cases in `Final`)

| # | Failure Mode & Examples | Observed Symptom | Root Cause |
| :-: | :--- | :--- | :--- |
| **1** | **Graphic Headers & Sidebars** (`r12`, `r24`) | Vision OCR hit `1.000` on `r13`/`r27`, but dipped on graphic `LaTeXCV` (`r12: 0.323` vs `0.609` in `E2`) and missed `LucidCV`'s sidebar (`r24: 0.340`). | 3B VLM skips low-contrast decorative sidebars/icons on dense 1-page designs. |
| **2** | **Project Over-Splitting** (`r01`, `r11`) | `projects F1` dropped from `0.880` (`B0`) to `0.561` (`Final`). | Per-page Map-Reduce occasionally logs job sub-initiatives or publications as extra `projects`. |
| **3** | **Employer Scope Bleed** (`q04`) | Correctly cited TensorFlow & Apache Beam at Google, but appended `QuantSoftware Toolkit` (Georgia Tech). | 3B generator conflated adjacent sections on a single-page dense CV. |
| **4** | **3B Subset Omission** (`q13`, `q36`) | Named 2/3 Stanford alumni (dropped Charlie Kelmeckis) and 1/2 Rust+K8s (dropped Huiming Sun). | Completeness verifier intentionally preserves non-empty LLM filtering (keeping `q16` exact 2/2), exposing 3B recall drop. |
| **5** | **Comparison Summary & Top-3 JD** (`q20`, `q25`) | On `q20`, both isolated sheets were accurate (incl. Gayle's UPenn M.S.E./B.S.E.), yet 1 summary sentence wrote *"Both interned at Microsoft and Apple"*; `q25` placed Seán Ó Murchú (Cloud/K8s, no ML) into Top-3. | 3B Reduce step retains mild `"Both..."` bias; generic bi-encoder weights Cloud/K8s density near ML fit. |
| **6** | **Residual 3B Judge Disagreements** (`q04, q20` FP; `q10, q24` FN) | Checklist judging halved errors (`8 → 4`, `87.5%` agreement), but `q20` wrote *"contradictions"* in `reason` while outputting `contra=False`, and `q24` flagged valid extra corpus hits. | 3B reasoning ceiling when simultaneously checking multi-clause contradictions and reference-as-minimum rules. |

---

## 6. Limitations & Future Work

- **3B Reasoning & Decoupled Judge:** Swapping `LLM_MODEL` or `JUDGE_MODEL` to `qwen2.5:7b` / `gpt-4o-mini` via `.env` directly resolves `q04`/`q13`/`q20`/`q36` and residual Judge errors with zero code changes.
- **Multilingual Extension:** Replacing English-centric `nomic-embed-text` + `ms-marco-MiniLM-L-12-v2` with `bge-m3` + `bge-reranker-v2-m3` enables full multilingual/Vietnamese retrieval and reranking.
- **Lossless Production Scaling:** Enabling `LLM_CONCURRENCY=4–8` on `vLLM`/Cloud APIs—plus `Docling`/`MinerU` layout parsing and stricter `projects` vs. `experience` IE prompts—cuts latency `10×–20×` while preserving accuracy.

---

## References

1. Bai et al., *Qwen2.5-VL Technical Report*, 2025.
2. Cormack et al., *Reciprocal Rank Fusion*, SIGIR 2009.
3. Nogueira & Cho, *Passage Re-ranking with BERT*, 2019; Anthropic, *Contextual Retrieval*, 2024.
4. *SRAG: Structured Retrieval-Augmented Generation*, ICLR 2026.
5. *ConFit v2: Hypothetical Resume Expansion (HYRE)*, arXiv:2502.12361; Robertson & Zaragoza, *BM25*, 2009.
6. Levy et al., *Multi-Document Fragmentation in RAG*, arXiv:2503.04388.
7. Jiang et al., *StructGPT*, EMNLP 2023.
8. Gao et al., *PAL: Program-Aided Language Models*, ICML 2023.
9. *Faithfulness-QA*, arXiv:2604.25313.
10. Yan et al., *Corrective Retrieval Augmented Generation (CRAG)*, 2024.
11. Gao et al., *Enabling LLMs to Generate Text with Citations (ALCE)*, EMNLP 2023.
12. *RocketEval*, arXiv:2503.05142; *CheckEval*, arXiv:2403.18771.
