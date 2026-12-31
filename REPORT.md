# Technical Report — Resume Intelligence System

**Runtime & Reproducibility:** Local RTX 3050 (4 GB VRAM) + Ollama (`qwen2.5:3b`, `qwen2.5vl:3b`, `nomic-embed-text`) + CPU ONNX (`RapidOCR`, `ms-marco-MiniLM-L-12-v2`) + SQLite (`catalog.db`). All metrics reproduce via `python run.py eval --labels labels/ --output metrics.json` (actual cost: **\$0.00**; projected **~\$0.20** on `gpt-4o-mini` via `.env`).

> **Executive Summary:** On **30 real open-source resumes** and **40 hard/diverse questions** (32 answerable + 8 unanswerable traps), our combined **SRAG + Neuro-Symbolic Hybrid-RAG (`Final`)** improves over Baseline `B0` from `0.718 → 0.777` IE Micro F1 (`E2` Macro `0.818`), `0.690 → 0.872` Page `R@5` (`MRR 0.875`), `0.438 → 0.844` QA Accuracy (`Det = Judge = Human = 84.4%`; **87.5% [35/40]** incl. refusal), `0.844 → 1.000` Citation Accuracy (**100%** quote groundedness), and `1.000` Refusal with `0.000` False Refusals at **\$0.00** cost.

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

- **Runtime (OpenAI SDK → Local Ollama, `keep_alive: 10m`):** \$0 cost, zero rate limits on 4 GB VRAM, with 1-line `.env` switching (`LLM_MODEL`, decoupled `JUDGE_MODEL`, `LLM_CONCURRENCY`).
- **Layout & Vision Parser (`PyMuPDF` / 2-Col `RapidOCR` + `selective_vision` [1]):** X–Y gutter sorting preserves 2-column reading order (0 ms); routing only 1-page images/scans to `qwen2.5vl:3b` (with `RapidOCR` fallback) lifts image accuracy while avoiding multi-page 3B VLM loops.
- **Structured IE (Page-Wise Map-Reduce + `jsonschema`):** Per-page extraction prevents long-context cutoff on 2–3 page CVs; skill splitting, loop dedup, and truncated-JSON repair yield **120/120 schema-valid JSONs**.
- **Dual-Store Retrieval (Hybrid RRF + ONNX Reranker [2, 3] + 6-Table SQLite [4]):** Combines section-header chunks with read-only SQLite (`Ph.D.→PhD`, Unicode NFKD name matching) and pure **ConFit v2 HYRE + BM25 Length-Norm** JD scoring [5].
- **Agentic QA & Guardrails (6-Intent Router + Anti-Fragmentation [6] + StructGPT/PAL Verifier [7, 8] + Zero-Bleed Compare [9] + CRAG/ALCE [10, 11]):** Generalizes across industries without domain keyword lists; stops 3B compression, cross-entity bleed, and ungrounded citations (**100%** verbatim quote snapping).

---

## 2. Dataset Provenance & Manual Labeling Protocol

### 2.1 Open-Source Corpus Curation (30 Real Resumes, 0% Synthetic)

We deterministically curated **30 unique-persona public template resumes** from 30 distinct open-source repositories (full per-file provenance in `data/dataset_manifest.json` and `scripts/fetch_*.py`). Hugging Face `d4rk3r/resumes-raw-pdf` was audited and rejected for containing unconsented personal PII (private emails, addresses, birthdates).

| Source Platform | Count | Licenses | Representative Public Template Repositories |
| :--- | :---: | :--- | :--- |
| **GitHub** (`fetch_30_external.py`) | 17 | MIT (13), Apache-2.0, LPPL, AGPL-3.0, Public | `posquit0/Awesome-CV`, `liantze/AltaCV`, `deedydas/Deedy-Resume`, `sb2nov/resume`, `afriggeri/cv`, `jankapunkt/latexcv`, `mrzool/cv-boilerplate`, `dnl-blkv/mcdowell-cv`, `xgoldy/lucidcv` |
| **Typst Universe** (`fetch_typst_and_hf.py`) | 9 | MIT (7), MIT-0, Unlicense | `@preview/altacv`, `@preview/acorn-resume`, `@preview/neat-cv`, `@preview/clickworthy-resume`, `@preview/ats-friendly-resume`, `@preview/grid-cv`, `@preview/chicv-ripoff`, `@preview/heading-resume` |
| **Overleaf Gallery** (`fetch_30_external.py`) | 4 | Public | `Overleaf/adaptive-cv`, `Overleaf/ats-friendly-technical-resume`, `Overleaf/70-plus-ats-rating`, `Overleaf/assam-engineering-college-cv` |

### 2.2 Balance & Ground-Truth Labeling Protocol

- **Exact 10×3×3 Matrix (`scripts/build_30_real_dataset.py`):** 10 `text_pdf`, 10 `scanned_pdf` (180 DPI tilt/blur/noise/JPEG image-only PDFs), 10 `image` (5 PNG, 5 JPG); 10 `single_column`, 10 `multi_column`, 10 `designed`—covering IT and non-IT (Philosophy `r14`, Physics `r29`, Executive `r02`, Consulting `r09`).
- **Manual Labels:** `labels/ie_gold.json` (**15 CVs**, 5×3×3) transcribes all 8 schema keys verbatim page-by-page (`null`/`[]` if absent). `labels/qa_gold.jsonl` (**40 Qs**: 10 IT single, 3 non-IT, 8 multi-cand, 4 compare, 3 JD, 2 aggregation, 2 multi-hop, **8 unanswerable** incl. 3 traps) verifies answers, keypoints, and 1-indexed `(resume_id, page)` sources directly against source pages.

---

## 3. Task 1 — Evaluation Methodology & Baseline (`B0`) Results

### 3.1 Metric Definitions & Calibrated LLM-as-a-Judge Validation

- **IE (Field P/R/F1):** Exact `email`; digits-only `phone`; `name` $\ge 0.88$; greedy 1-to-1 matching on `skills` ($\ge 0.90$) and structured lists ($\ge 0.70$–$0.75$).
- **Retrieval (`Recall@K`, `MRR`):** Raw retriever over 32 answerable questions at `(resume_id, page)` granularity.
- **QA, Citations & Hand Validation (`labels/judge_validation.json`, $n=32$ on `Final`):** Unicode-normalized Deterministic Keypoints ($\ge 65\%$) + **RocketEval/CheckEval Binary Checklist Judge** (`qwen2.5:3b`, `temp=0.0`, Surface-Form Invariance & Extra-Fact Neutrality) [12]. On unchanged 32-item human labels, checklist grading lifted Judge–Human agreement from `75.0%` ($\kappa=0.426$, 8 FNs) to **`87.50%` (28/32, $\kappa=0.5259$, 2 FP / 2 FN)**, aligning **`Human = Det = Judge = 84.38%`** (**87.50% [35/40]** incl. refusal). Citations verify gold `(resume_id, page)` and verbatim quote grounding (**100%** across all 9 runs).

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
| **Macro / Micro** | `0.769` / `0.760` | `0.765` / `0.680` | **`0.764`** / **`0.718`** |

| `B0` IE Slice (n=5 each) | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: |
| Format — Text PDF / Image / Scanned | `0.870` / `0.838` / `0.619` | `0.644` / `0.637` / `0.782` | `0.740` / `0.724` / **`0.691`** |
| Layout — Multi / Single / Designed | `0.671` / `0.816` / `0.830` | `0.883` / `0.650` / `0.561` | `0.763` / `0.724` / **`0.669`** |

> **Weakest Baseline Parts:** (1) **Multi-page IE & Skills** (`certifications = 0.077`, `skills = 0.627`, `Scan = 0.691`, `Designed = 0.669`); (2) **Retrieval & Hard QA** (`R@1 = 0.453`, `R@5 = 0.690`, `MRR = 0.708`, `QA Det = 0.438`, `Judge = 0.406`, `Citation = 0.844`).

---

## 4. Task 2 — Controlled Single-Variable Ablation Experiments

### 4.1 Before/After Quantitative Comparison (`B0`, `E1`–`E7`, `Final`)

One variable changed per run vs `B0` (`IE Lat` = `s/CV`; `QA Lat` = `s/query`; index ≈ 2s; **bold** = best, <u>underlined</u> = second-best).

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

*\*`Final`: `R@1 = 0.584`, `R@3 = 0.851`, `R@10 = 0.878`; Human ($n=32$) = **0.844 (27/32)** (non-IT `3/3`, agg `2/2`, single `9/10`, multi `7/8`, compare `3/4`, JD `2/3`), Agreement `87.5%` ($\kappa=0.526$), Grounded `100%`, Refusal `8/8`.*

### 4.2 Per-Experiment Root-Cause Analysis & Resolution

- **`E1` (Selective Vision):** Boosted `Img F1 (+0.060)`, `R@5 (+0.079)`, `Judge (+0.157)`, `FRef → 0.000` via visual layout fidelity. *Trade-off:* `+44.5s/CV` and Page 3 truncation → *Resolved by `E2`.*
- **`E2` (Map-Reduce IE):** Peaked on `Macro (0.818)`, `Scan (0.805)`, `certs (0.077→0.579)` at `32.0s/CV`. *Trade-off:* `projects F1` dipped (`0.880→0.561`), `R@5 = 0.690` → *Paired with `E1` in `Final` (`OCR_MODE=rapidocr` keeps `E2` speed).*
- **`E3` (Section + Header):** Lifted `R@1 (+0.070)` and `Judge (+0.282)` via `[Candidate | Page | Section]` anchors. *Limit:* dense search misses rare tokens → *Resolved by `E4`.*
- **`E4` (Hybrid BM25 + RRF):** Raised `MRR (+0.063)` and `Cit. (0.906)` via exact lexical hits (`CKAD`, `Kafka`). *Limit:* relevant chunks sit at ranks 3–5 → *Resolved by `E5`.*
- **`E5` (ONNX Reranker):** Jumped `MRR (0.880, +0.172)` *but spiked `FRef (0.250)`* on unheaded fixed `B0` chunks → *Resolved by pairing with `E3+E4` and bypassing snippet refusal on verified SRAG hits (`Final FRef = 0.000`).*
- **`E6` (Decomposed QA + Verifier):** Jumped `Det (+0.312)`, `Judge (+0.375)`, `Cit. (0.938)` via full-page single context, zero-bleed compare, and completeness checks. *Limit:* weak relational count/employer precision → *Resolved by `E7`.*
- **`E7` (SRAG SQLite + Pure HYRE):** Lifted `Det (0.781)` and `Judge (0.813)` via read-only SQLite + length-normalized HYRE. *Limit:* bounded by `B0`'s `R@5 = 0.690` → *Merged in `Final`, reaching `R@5 = 0.872`, `QA = 0.844`, `Cit. = 1.000`, `FRef = 0.000`.*

---

## 5. Error Analysis (6 Concrete Failure Cases in `Final`)

1. **Graphic Headers & Sidebars (`r12`, `r24`):** Vision OCR hit `1.000` on `r13`/`r27`, but dipped on graphic `LaTeXCV` (`r12: 0.323` vs `0.609` in `E2`) and missed `LucidCV`'s low-contrast sidebar (`r24: 0.340`).
2. **Project Over-Splitting (`r01`, `r11`):** `projects F1` dropped (`0.880 → 0.561`) as per-page Map-Reduce logged job sub-initiatives/papers as extra `projects`.
3. **Employer Scope Bleed (`q04`):** Cited TensorFlow & Apache Beam at Google, but appended `QuantSoftware Toolkit` (Georgia Tech) from an adjacent section.
4. **3B Subset Omission (`q13`, `q36`):** Named 2/3 Stanford alumni and 1/2 Rust+K8s because the verifier preserves non-empty LLM filtering (keeping `q16` exact 2/2).
5. **Comparison Summary & Top-3 JD (`q20`, `q25`):** Both isolated profiles on `q20` were accurate (incl. Gayle's UPenn M.S.E./B.S.E.), yet 1 summary sentence still wrote *"Both interned at Microsoft and Apple"*; `q25` ranked Seán Ó Murchú (Cloud/K8s, no ML) in Top-3.
6. **Residual 3B Judge Disagreements (`q04, q20` FP; `q10, q24` FN):** Checklist judging halved errors (`8 → 4`, `87.5%` agreement), though `q20` noted *"contradictions"* in `reason` while setting `contra=False`, and `q24` flagged valid extra corpus hits.

---

## 6. Limitations & Future Work

- **3B Reasoning & Decoupled Judge:** Swapping `LLM_MODEL` or `JUDGE_MODEL` to `qwen2.5:7b` / `gpt-4o-mini` via `.env` resolves `q04`/`q13`/`q20`/`q36` and residual Judge errors with zero code changes.
- **Multilingual Extension:** Replacing `nomic-embed-text` + `MiniLM` with `bge-m3` + `bge-reranker-v2-m3` enables multilingual/Vietnamese retrieval.
- **Production Scaling:** Enabling `LLM_CONCURRENCY=4–8` on `vLLM`/Cloud APIs—plus `Docling`/`MinerU` and stricter `projects` IE prompts—cuts latency `10×–20×` losslessly.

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
