"""Retrieval layer supporting Dense, Hybrid (BM25 + Dense via RRF), and Cross-Encoder Reranking."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import Settings
from src.llm_client import LLMClient


TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.\-/]*")
STOPWORDS = {
    "the", "a", "an", "and", "or", "for", "of", "in", "on", "to", "with", "at",
    "by", "from", "is", "are", "was", "were", "did", "does", "do", "what",
    "which", "who", "how", "many", "based", "most", "between", "compare",
    "candidate", "candidates", "resume", "resumes", "their", "his", "her",
    "have", "has", "had", "role", "job", "description", "about", "that", "this",
}

_ONNX_RERANKER = None


class OnnxCrossEncoderReranker:
    """Version-proof ONNX Cross-Encoder reranker (ms-marco-MiniLM-L-12-v2, Nogueira & Cho 2019)."""

    MODEL_NAME = "ms-marco-MiniLM-L-12-v2"
    ONNX_FILE = "flashrank-MiniLM-L-12-v2_Q.onnx"

    def __init__(self, max_length: int = 512) -> None:
        import onnxruntime as ort
        from flashrank import Config
        from tokenizers import Tokenizer

        self.max_length = max_length
        cache_dir = Path(Config.default_cache_dir)
        model_dir = cache_dir / self.MODEL_NAME
        onnx_path = model_dir / self.ONNX_FILE
        tok_path = model_dir / "tokenizer.json"

        if not onnx_path.exists() or not tok_path.exists():
            # Download & extract the 21MB ONNX bundle using FlashRank's official URL
            import urllib.request
            import zipfile

            cache_dir.mkdir(parents=True, exist_ok=True)
            zip_path = cache_dir / f"{self.MODEL_NAME}.zip"
            url = Config.model_url.format(self.MODEL_NAME)
            urllib.request.urlretrieve(url, str(zip_path))
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(str(cache_dir))

        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        raw_tok = Tokenizer.from_file(str(tok_path))
        self._compiled = raw_tok.compile() if hasattr(raw_tok, "compile") else raw_tok
        self.cls_id = self._compiled.token_to_id("[CLS]") or 101
        self.sep_id = self._compiled.token_to_id("[SEP]") or 102
        self.pad_id = self._compiled.token_to_id("[PAD]") or 0

    def _encode_single(self, text: str) -> list[int]:
        try:
            enc = self._compiled.encode(text, add_special_tokens=False)
            ids = list(enc.ids)
        except TypeError:
            enc = self._compiled.encode(text)
            ids = [i for i in enc.ids if i not in (self.cls_id, self.sep_id, self.pad_id)]
        return ids

    def score_pairs(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        q_ids = self._encode_single(query)[:128]
        input_ids_batch: list[list[int]] = []
        type_ids_batch: list[list[int]] = []
        mask_batch: list[list[int]] = []

        max_p = self.max_length - len(q_ids) - 3
        for p in passages:
            p_ids = self._encode_single(p)[:max_p]
            ids = [self.cls_id] + q_ids + [self.sep_id] + p_ids + [self.sep_id]
            tids = [0] * (len(q_ids) + 2) + [1] * (len(p_ids) + 1)
            mask = [1] * len(ids)
            input_ids_batch.append(ids)
            type_ids_batch.append(tids)
            mask_batch.append(mask)

        seq_len = max(len(x) for x in input_ids_batch)
        n = len(passages)
        ids_arr = np.full((n, seq_len), self.pad_id, dtype=np.int64)
        tids_arr = np.zeros((n, seq_len), dtype=np.int64)
        mask_arr = np.zeros((n, seq_len), dtype=np.int64)
        for i in range(n):
            L = len(input_ids_batch[i])
            ids_arr[i, :L] = input_ids_batch[i]
            tids_arr[i, :L] = type_ids_batch[i]
            mask_arr[i, :L] = mask_batch[i]

        logits = self.session.run(
            None,
            {
                "input_ids": ids_arr,
                "attention_mask": mask_arr,
                "token_type_ids": tids_arr,
            },
        )[0]
        logits = np.asarray(logits).reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return [float(x) for x in probs]


def _get_reranker() -> OnnxCrossEncoderReranker:
    global _ONNX_RERANKER
    if _ONNX_RERANKER is None:
        _ONNX_RERANKER = OnnxCrossEncoderReranker()
    return _ONNX_RERANKER


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize preserving tech terms like c++, next.js, 3.92, ci/cd."""
    tokens = TOKEN_RE.findall(text.lower())
    return [t.strip(".,;:/-") for t in tokens if t.strip(".,;:/-")]


def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize_for_bm25(text) if t not in STOPWORDS and len(t) > 1}


@dataclass
class RetrievedChunk:
    chunk_id: str
    resume_id: str
    candidate_name: str
    page: int
    section: str
    text: str
    raw_text: str
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0


JD_GENERIC_STOPWORDS = STOPWORDS | {
    "experience", "years", "year", "strong", "ability", "team", "teams", "work",
    "working", "skills", "skill", "required", "requirements", "preferred",
    "qualifications", "responsibilities", "degree", "bachelor", "master",
    "phd", "plus", "building", "build", "using", "use", "across", "including",
    "knowledge", "understanding", "excellent", "communication", "company",
    "position", "looking", "ideal", "must", "should", "will", "with", "within",
    "high", "level", "senior", "junior", "lead", "leading", "manage", "managing",
    "design", "develop", "developing", "development", "production", "systems",
    "solutions", "projects", "project", "proven", "track", "record", "hands-on",
    "hands", "collaborate", "cross-functional", "fast-paced", "environment",
    "summary", "overview", "description", "location", "remote", "hybrid",
    "full-time", "salary", "benefits", "apply", "equal", "opportunity",
    "proficiency", "proficient", "familiarity", "familiar", "solid", "deep",
    "good", "great", "best", "practices", "modern", "scalable", "reliable",
    "complex", "large", "scale", "end-to-end", "end", "support", "supporting",
    "ensure", "ensuring", "maintain", "maintaining", "deliver", "delivering",
    "ship", "shipping", "write", "writing", "clean", "code", "testing",
}


def extract_dynamic_jd_terms(jd_text: str, max_terms: int = 85) -> list[str]:
    """Extract domain-agnostic key terms dynamically from any Job Description (splits slash-joined terms like CPA/CFA, Python/Go/C++)."""
    raw_tokens = tokenize_for_bm25(jd_text)
    expanded: list[str] = []
    for tok in raw_tokens:
        if "/" in tok and tok not in {"ci/cd", "tcp/ip", "i/o"}:
            for part in tok.split("/"):
                p = part.strip(".,;:-")
                if p:
                    expanded.append(p)
        else:
            expanded.append(tok)

    counts: dict[str, int] = {}
    for tok in expanded:
        if tok in JD_GENERIC_STOPWORDS:
            continue
        if len(tok) < 2 and tok not in {"c", "r"}:
            continue
        if tok.isdigit():
            continue
        counts[tok] = counts.get(tok, 0) + 1
    ranked = sorted(counts.keys(), key=lambda t: (counts[t], len(t)), reverse=True)
    return ranked[:max_terms]


def _term_present_boundary(term: str, text_low: str) -> bool:
    escaped = re.escape(term.lower())
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", text_low) is not None


class ResumeIndex:
    """Loaded Dual-Layer Index supporting Dense, Hybrid RRF, Reranking, and Catalog queries."""

    def __init__(self, settings: Settings, llm_client: LLMClient | None = None) -> None:
        self.settings = settings
        self.llm_client = llm_client or LLMClient(settings)
        index_dir = settings.index_dir
        if not (index_dir / "chunks.json").exists():
            raise FileNotFoundError(
                f"Index not found at {index_dir}. Run `python run.py index --input <dir>` first."
            )

        self.chunks: list[dict[str, Any]] = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        self.pages_store: dict[str, dict[str, str]] = json.loads(
            (index_dir / "pages_store.json").read_text(encoding="utf-8")
        )
        self.catalog: dict[str, dict[str, Any]] = json.loads(
            (index_dir / "catalog.json").read_text(encoding="utf-8")
        )
        self.embeddings: np.ndarray = np.load(index_dir / "embeddings.npy")
        self.meta: dict[str, Any] = json.loads((index_dir / "index_meta.json").read_text(encoding="utf-8"))
        self.db_path: Path = index_dir / "catalog.db"
        if not self.db_path.exists():
            from src.indexer import build_sqlite_catalog

            build_sqlite_catalog(self.db_path, self.catalog, self.pages_store)

        # Build BM25 lexical index over chunk text
        self._bm25_corpus = [tokenize_for_bm25(c["text"]) for c in self.chunks]
        self._bm25 = BM25Okapi(self._bm25_corpus) if self._bm25_corpus else None
        self._query_vec_cache: dict[str, np.ndarray] = {}
        self._jd_rank_cache: dict[tuple[str, str | None], list[tuple[str, float, dict[str, Any]]]] = {}
        self._hyre_cache: dict[str, str] = {}

    def precompute_query_embeddings(self, queries: list[str]) -> None:
        """Batch-embed queries ahead of LLM generation to avoid GPU VRAM model-swap overhead."""
        missing = [q for q in dict.fromkeys(queries) if q not in self._query_vec_cache]
        if not missing:
            return
        vecs = self.llm_client.embed_texts(missing)
        for q, v in zip(missing, vecs):
            self._query_vec_cache[q] = v

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        allowed_resume_ids: set[str] | None = None,
        retrieval_mode: str | None = None,
        use_reranker: bool | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked chunks using Dense, Hybrid (BM25 + Dense RRF), and optional Cross-Encoder Reranker."""
        if not self.chunks:
            return []

        k_final = top_k or self.settings.top_k_final
        mode = retrieval_mode or self.settings.retrieval_mode
        rerank_flag = self.settings.use_reranker if use_reranker is None else use_reranker

        # Determine eligible indices
        eligible = [
            i for i, c in enumerate(self.chunks)
            if allowed_resume_ids is None or c["resume_id"] in allowed_resume_ids
        ]
        if not eligible:
            return []

        # 1. Dense cosine similarity (with in-memory query embedding cache)
        if query in self._query_vec_cache:
            q_vec = self._query_vec_cache[query]
        else:
            q_vec = self.llm_client.embed_texts([query])[0]
            self._query_vec_cache[query] = q_vec
        dense_all = self.embeddings @ q_vec
        dense_ranked = sorted(eligible, key=lambda idx: float(dense_all[idx]), reverse=True)

        # 2. BM25 lexical similarity
        q_tokens = tokenize_for_bm25(query)
        bm25_all = self._bm25.get_scores(q_tokens) if (self._bm25 and q_tokens) else np.zeros(len(self.chunks))
        bm25_ranked = sorted(eligible, key=lambda idx: float(bm25_all[idx]), reverse=True)

        pool_size = min(len(eligible), max(self.settings.top_k_candidates, k_final * 3))

        # 3. Combine scores
        rrf_scores: dict[int, float] = {}
        if mode == "hybrid":
            rrf_k = 60.0
            for rank, idx in enumerate(dense_ranked[:pool_size], start=1):
                rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            for rank, idx in enumerate(bm25_ranked[:pool_size], start=1):
                if float(bm25_all[idx]) > 0.0:
                    rrf_scores[idx] = rrf_scores.get(idx, 0.0) + 1.0 / (rrf_k + rank)
            candidate_indices = sorted(
                rrf_scores.keys(),
                key=lambda idx: (rrf_scores[idx], float(dense_all[idx])),
                reverse=True,
            )[:pool_size]
        else:
            candidate_indices = dense_ranked[:pool_size]
            for rank, idx in enumerate(candidate_indices, start=1):
                rrf_scores[idx] = float(dense_all[idx])

        # 4. Optional Cross-Encoder Reranker (Nogueira & Cho, 2019; ONNX MiniLM-L-12-v2)
        rerank_map: dict[int, float] = {}
        if rerank_flag and len(candidate_indices) > 1:
            ranker = _get_reranker()
            passages = [self.chunks[idx]["text"] for idx in candidate_indices]
            scores = ranker.score_pairs(query, passages)
            for idx, sc in zip(candidate_indices, scores):
                rerank_map[idx] = float(sc)
            ordered_indices = sorted(
                candidate_indices,
                key=lambda idx: rerank_map.get(idx, -1.0),
                reverse=True,
            )[:k_final]
        else:
            ordered_indices = candidate_indices[:k_final]

        results: list[RetrievedChunk] = []
        for idx in ordered_indices:
            c = self.chunks[idx]
            rr_score = rerank_map.get(idx)
            final_s = rr_score if rr_score is not None else rrf_scores.get(idx, float(dense_all[idx]))
            results.append(
                RetrievedChunk(
                    chunk_id=c["chunk_id"],
                    resume_id=c["resume_id"],
                    candidate_name=c["candidate_name"],
                    page=int(c["page"]),
                    section=c["section"],
                    text=c["text"],
                    raw_text=c.get("raw_text", c["text"]),
                    dense_score=float(dense_all[idx]),
                    bm25_score=float(bm25_all[idx]),
                    rrf_score=float(rrf_scores.get(idx, 0.0)),
                    rerank_score=rr_score,
                    final_score=float(final_s),
                )
            )
        return results

    def find_mentioned_resumes(self, query: str) -> list[str]:
        """Identify resume_ids whose candidate name appears in the query (Unicode diacritic + OCR typo tolerant)."""
        import difflib
        import unicodedata

        def _strip_accents(s: str) -> str:
            return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()

        q_low = _strip_accents(query)
        q_words = re.findall(r"[a-z]+", q_low)
        q_bigrams = [f"{q_words[i]}{q_words[i+1]}" for i in range(len(q_words) - 1)]
        q_trigrams = [f"{q_words[i]}{q_words[i+1]}{q_words[i+2]}" for i in range(len(q_words) - 2)]
        q_ngrams = q_bigrams + q_trigrams
        matched: list[str] = []
        for rid, rec in self.catalog.items():
            name = str(rec.get("name") or "").strip()
            if not name:
                continue
            name_low = _strip_accents(name)
            if name_low in q_low:
                matched.append(rid)
                continue
            parts = name_low.split()
            if len(parts) >= 2 and f"{parts[0]} {parts[-1]}" in q_low:
                matched.append(rid)
                continue
            # OCR tolerance: compare compact alphanumeric name against query n-grams (e.g., OmarFaroog ~ Omar Farooq)
            compact = re.sub(r"[^a-z]", "", name_low)
            if len(compact) >= 6 and any(
                difflib.SequenceMatcher(None, compact, ng).ratio() >= 0.80 for ng in q_ngrams
            ):
                matched.append(rid)
        return matched

    def execute_readonly_sql(self, sql: str) -> list[dict[str, Any]]:
        """Safely execute a read-only SELECT query against the SRAG SQLite relational catalog."""
        cleaned = sql.strip().rstrip(";").strip()
        if not re.match(r"^(?:SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
            raise ValueError("Only read-only SELECT/WITH queries are allowed")
        forbidden = re.compile(
            r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM)\b",
            flags=re.IGNORECASE,
        )
        if forbidden.search(cleaned) or ";" in cleaned:
            raise ValueError("Forbidden SQL statement detected")
        conn = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        try:
            cur = conn.execute(cleaned)
            return [dict(row) for row in cur.fetchmany(100)]
        finally:
            conn.close()

    def _generate_hypothetical_resume(self, jd_text: str) -> str:
        """ConFit v2 HYRE (arXiv:2502.12361): expand any JD into a domain-agnostic hypothetical ideal resume."""
        key = jd_text[:300]
        if key in self._hyre_cache:
            return self._hyre_cache[key]
        prompt = (
            "Convert the following Job Description into a concise Hypothetical Ideal Candidate Resume "
            "(120-160 words) with Education, Core Experience, Essential Skills/Tools, Projects, and Credentials. "
            "Include ONLY concrete skills, qualifications, and domain terms required or preferred by this JD. "
            'Return ONLY valid JSON: {"hypothetical_resume": "..."}'
        )
        try:
            resp, _ = self.llm_client.chat_json(
                system_prompt=prompt,
                user_prompt=jd_text[:2500],
                temperature=0.0,
                max_tokens=320,
            )
            hyre_text = str(resp.get("hypothetical_resume") or "").strip()
        except Exception:
            hyre_text = ""
        if not hyre_text:
            hyre_text = jd_text[:1500]
        self._hyre_cache[key] = hyre_text
        return hyre_text

    def score_candidates_for_jd(
        self,
        jd_text: str,
        location_filter: str | None = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """Rank candidates against ANY JD using ConFit v2 HYRE + BM25 Length-Normalized Top-IDF + Cross-Encoder (100% domain-agnostic)."""
        cache_key = (jd_text[:200], location_filter)
        if cache_key in self._jd_rank_cache:
            return self._jd_rank_cache[cache_key]

        raw_jd_terms = extract_dynamic_jd_terms(jd_text, max_terms=85)

        rids = []
        profile_texts = []
        concise_profiles = []
        doc_lows: list[str] = []
        doc_lengths: list[int] = []
        for rid, rec in self.catalog.items():
            full_doc = " ".join(self.pages_store.get(rid, {}).values())
            if location_filter and location_filter.lower() not in full_doc.lower():
                continue
            rids.append(rid)
            doc_lows.append(full_doc.lower())
            doc_lengths.append(max(50, len(full_doc.split())))
            edu_str = "; ".join(
                f"{e.get('degree') or ''} {e.get('field') or ''} ({e.get('institution') or ''})".strip()
                for e in (rec.get("education") or [])[:2]
            )
            exp_str = "; ".join(
                f"{e.get('title') or ''} at {e.get('company') or ''}".strip()
                for e in (rec.get("experience") or [])[:4]
            )
            proj_str = "; ".join(
                f"{p.get('name') or ''}: {(p.get('description') or '')[:80]}".strip()
                for p in (rec.get("projects") or [])[:3]
            )
            skills_str = ", ".join((rec.get("skills") or [])[:25])
            certs_str = ", ".join(c.get("name", "") for c in (rec.get("certifications") or [])[:6])
            concise = (
                f"{rec.get('name', '')}. Education: {edu_str}. Experience: {exp_str}. "
                f"Skills: {skills_str}. Projects: {proj_str}. Certifications: {certs_str}. "
                f"{full_doc[:900]}"
            )
            concise_profiles.append(concise)
            profile_texts.append(
                f"{rec.get('name', '')}. {rec.get('summary', '')}. "
                f"Skills: {skills_str}. Projects: {proj_str}. Certs: {certs_str}. {full_doc[:1800]}"
            )

        if not rids:
            return []

        # Standard TF-IDF term weighting across the corpus (100% domain-agnostic):
        # Drop overly generic terms present in >70% of corpus resumes, and weight each term by
        # jd_tf * idf so core repeated JD requirements outrank one-off prose words.
        n_docs = len(rids)
        jd_low = jd_text.lower()
        term_weight: dict[str, float] = {}
        active_jd_terms: list[str] = []
        for t in raw_jd_terms:
            df = sum(1 for d_low in doc_lows if _term_present_boundary(t, d_low))
            if df == 0 or (n_docs >= 5 and df > 0.70 * n_docs):
                continue
            tf_jd = len(re.findall(rf"(?<![a-z0-9]){re.escape(t)}(?![a-z0-9])", jd_low))
            idf = float(np.log((n_docs + 1.0) / (df + 1.0)) + 1.0)
            term_weight[t] = (1.0 + float(np.log(max(1, tf_jd)))) * idf
            active_jd_terms.append(t)
        if not active_jd_terms:
            active_jd_terms = raw_jd_terms[:40]
            for t in active_jd_terms:
                term_weight[t] = 1.0
        total_weight = sum(term_weight[t] for t in active_jd_terms) or 1.0
        avg_dl = sum(doc_lengths) / max(1, len(doc_lengths))

        # ConFit v2 HYRE: symmetric Resume-to-Hypothetical-Resume embedding (8192-token bi-encoder)
        hyre_text = self._generate_hypothetical_resume(jd_text)
        vecs = self.llm_client.embed_texts([hyre_text[:2500]] + profile_texts)
        hyre_vec = vecs[0]
        cand_vecs = vecs[1:]

        # Cross-Encoder scoring on CPU ONNX with compact query + compact profile (fits 512-token MiniLM window)
        top_weighted_terms = sorted(active_jd_terms, key=lambda t: term_weight[t], reverse=True)[:25]
        ce_query = f"{jd_text.splitlines()[0][:120]} | Key requirements: {', '.join(top_weighted_terms)}"
        ce_passages = [p[:900] for p in concise_profiles]
        try:
            ce_scores = _get_reranker().score_pairs(ce_query, ce_passages)
        except Exception:
            ce_scores = [0.5] * len(rids)
        ce_arr = np.asarray(ce_scores, dtype=np.float32)
        ce_min, ce_max = float(ce_arr.min()), float(ce_arr.max())
        ce_norm = ((ce_arr - ce_min) / (ce_max - ce_min)) if (ce_max - ce_min) > 0.25 else ce_arr

        jd_term_set = set(active_jd_terms)
        scored: list[tuple[str, float, dict[str, Any]]] = []
        b_len = 0.50  # Standard BM25 document-length normalization (Robertson & Zaragoza, 2009)
        for i, rid in enumerate(rids):
            rec = self.catalog[rid]
            full_doc_low = doc_lows[i]
            skills_low = " ".join(rec.get("skills") or []).lower()
            matched_terms = [
                t for t in active_jd_terms
                if _term_present_boundary(t, full_doc_low) or _term_present_boundary(t, skills_low)
            ]
            raw_cov = sum(term_weight[t] for t in matched_terms) / total_weight
            # BM25 length normalization prevents verbose 3-page resumes from dominating concise 1-page full matches
            len_norm = 1.0 - b_len + b_len * (doc_lengths[i] / max(1.0, avg_dl))
            bm25_cov = min(1.0, raw_cov / max(0.75, len_norm))
            hyre_sim = float(cand_vecs[i] @ hyre_vec)
            ce_sim = float(ce_norm[i])
            cert_tokens = set(
                tokenize_for_bm25(" ".join(c.get("name", "") for c in (rec.get("certifications") or [])))
            )
            cert_bonus = 0.02 if (cert_tokens & jd_term_set) else 0.0
            total = 0.55 * bm25_cov + 0.35 * hyre_sim + 0.08 * ce_sim + cert_bonus
            scored.append(
                (
                    rid,
                    round(total, 4),
                    {
                        "name": rec.get("name"),
                        "location": rec.get("location"),
                        "matched_jd_terms": matched_terms,
                        "term_coverage": round(bm25_cov, 3),
                        "dense_similarity": round(hyre_sim, 3),
                        "cross_encoder_score": round(ce_sim, 3),
                    },
                )
            )

        scored.sort(key=lambda x: x[1], reverse=True)
        self._jd_rank_cache[cache_key] = scored
        return scored
