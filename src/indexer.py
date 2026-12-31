"""Dual-Layer Indexing: Page-Aware Chunks (Fixed or Section-Aware) + Structured Candidate Catalog."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.config import Settings
from src.extractor import extract_resume
from src.llm_client import LLMClient
from src.parser import ParsedPage, ParsedResume, discover_resume_files, parse_resume_file


SECTION_PATTERNS = [
    ("summary", re.compile(r"^(?:profile\s+summary|professional\s+summary|executive\s+summary|summary|profile|objective|career\s+objective|about\s+me|about|interests|areas\s+of\s+interest)\s*:?$", re.I)),
    ("experience", re.compile(r"^(?:work\s+experience|professional\s+experience|relevant\s+experience|clinical\s+experience|teaching\s+experience|industry\s+experience|previous\s+experience|experience|employment|employment\s+history|work\s+history|career\s+history|research|volunteer\s+experience|leadership|experience\s+and\s+education)\s*:?$", re.I)),
    ("education", re.compile(r"^(?:education|academic\s+background|education\s+and\s+training|qualifications|coursework|training)\s*:?$", re.I)),
    ("skills", re.compile(r"^(?:core\s+skills|technical\s+skills|professional\s+skills|key\s+skills|skills\s+and\s+technologies|skills\s+and\s+awards|skills|skill|strengths|technical\s+strengths|languages\s+and\s+technologies|programming|competencies|core\s+competencies|areas\s+of\s+expertise|expertise|technologies|languages)\s*:?$", re.I)),
    ("projects", re.compile(r"^(?:selected\s+projects|key\s+projects|projects|personal\s+projects|portfolio|case\s+studies|technical\s+experience|applications|publications|selected\s+publications)\s*:?$", re.I)),
    ("certifications", re.compile(r"^(?:certifications|certificates|licenses|licenses\s*(?:&|and)\s*certifications|credentials|professional\s+certifications|honors\s*(?:&|/)\s*awards|awards|memberships|affiliations)\s*:?$", re.I)),
    ("contact", re.compile(r"^(?:contact|contact\s+information|details|links)\s*:?$", re.I)),
]


def _detect_section_header(line: str) -> str | None:
    clean = line.strip().strip("-•|")
    if not clean or len(clean) > 45:
        return None
    for sec_name, pat in SECTION_PATTERNS:
        if pat.match(clean):
            return sec_name
    return None


def chunk_page_fixed(
    resume_id: str,
    candidate_name: str,
    page_num: int,
    text: str,
    chunk_words: int = 120,
    overlap_words: int = 25,
) -> list[dict[str, Any]]:
    """Baseline B0: Fixed-size sliding-window word chunking within a single page."""
    words = text.split()
    if not words:
        return []
    chunks = []
    step = max(1, chunk_words - overlap_words)
    idx = 0
    chunk_seq = 0
    while idx < len(words):
        window = words[idx : idx + chunk_words]
        chunk_text = " ".join(window).strip()
        if chunk_text:
            chunks.append(
                {
                    "chunk_id": f"{resume_id}::p{page_num}::f{chunk_seq}",
                    "resume_id": resume_id,
                    "candidate_name": candidate_name,
                    "page": page_num,
                    "section": "full_page",
                    "text": chunk_text,
                    "raw_text": chunk_text,
                }
            )
            chunk_seq += 1
        if idx + chunk_words >= len(words):
            break
        idx += step
    return chunks


def chunk_page_section(
    resume_id: str,
    candidate_name: str,
    page_num: int,
    text: str,
    max_words: int = 175,
) -> list[dict[str, Any]]:
    """Experiment E2: Section-aware chunking with candidate & section context header."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []

    sections: list[tuple[str, list[str]]] = []
    current_sec = "header"
    current_lines: list[str] = []

    for ln in lines:
        detected = _detect_section_header(ln)
        if detected:
            if current_lines:
                sections.append((current_sec, current_lines))
            current_sec = detected
            current_lines = [ln]
        else:
            current_lines.append(ln)
    if current_lines:
        sections.append((current_sec, current_lines))

    chunks: list[dict[str, Any]] = []
    chunk_seq = 0
    for sec_name, sec_lines in sections:
        sec_text = "\n".join(sec_lines).strip()
        words = sec_text.split()
        if not words:
            continue
        # Sub-split very long sections while preserving context header
        start = 0
        while start < len(words):
            piece = " ".join(words[start : start + max_words]).strip()
            contextual_text = (
                f"[Candidate: {candidate_name} | Resume: {resume_id} | Page: {page_num} | Section: {sec_name}]\n"
                f"{piece}"
            )
            chunks.append(
                {
                    "chunk_id": f"{resume_id}::p{page_num}::s{chunk_seq}",
                    "resume_id": resume_id,
                    "candidate_name": candidate_name,
                    "page": page_num,
                    "section": sec_name,
                    "text": contextual_text,
                    "raw_text": piece,
                }
            )
            chunk_seq += 1
            if start + max_words >= len(words):
                break
            start += max(1, max_words - 30)

    return chunks


def _synthesize_text_from_json(extracted: dict[str, Any]) -> str:
    """Fallback text representation when indexing extracted JSONs without raw files."""
    parts = []
    if extracted.get("name"):
        parts.append(str(extracted["name"]))
    contact = " | ".join(str(extracted[k]) for k in ("email", "phone", "location") if extracted.get(k))
    if contact:
        parts.append(contact)
    if extracted.get("summary"):
        parts.append("SUMMARY\n" + str(extracted["summary"]))
    if extracted.get("experience"):
        exp_lines = ["EXPERIENCE"]
        for e in extracted["experience"]:
            exp_lines.append(f"{e.get('title') or ''} at {e.get('company') or ''} ({e.get('start_date') or ''} - {e.get('end_date') or ''})")
            for h in e.get("highlights") or []:
                exp_lines.append(f"- {h}")
        parts.append("\n".join(exp_lines))
    if extracted.get("education"):
        edu_lines = ["EDUCATION"]
        for ed in extracted["education"]:
            edu_lines.append(
                f"{ed.get('institution') or ''} - {ed.get('degree') or ''} {ed.get('field') or ''} "
                f"({ed.get('start_date') or ''}-{ed.get('end_date') or ''}) GPA: {ed.get('gpa') or ''}"
            )
        parts.append("\n".join(edu_lines))
    if extracted.get("skills"):
        parts.append("SKILLS\n" + ", ".join(extracted["skills"]))
    if extracted.get("projects"):
        proj_lines = ["PROJECTS"]
        for p in extracted["projects"]:
            tech = ", ".join(p.get("technologies") or [])
            proj_lines.append(f"{p.get('name') or ''}: {p.get('description') or ''} [{tech}]")
        parts.append("\n".join(proj_lines))
    if extracted.get("certifications"):
        cert_lines = ["CERTIFICATIONS"]
        for c in extracted["certifications"]:
            cert_lines.append(f"{c.get('name') or ''} - {c.get('issuer') or ''} ({c.get('date') or ''})")
        parts.append("\n".join(cert_lines))
    return "\n\n".join(parts)


def normalize_abbreviations(text: str) -> str:
    """Normalize dotted academic/credential abbreviations (Ph.D. -> PhD, M.B.A. -> MBA, C.P.A. -> CPA) without altering URLs/emails/decimals."""
    return re.sub(
        r"(?<![A-Za-z0-9@./])([A-Za-z]{1,2})\.([A-Za-z]{1,2})(?:\.([A-Za-z]{1,2}))?\.?(?=\s|$|[,;:\)\-])",
        lambda m: "".join(g for g in m.groups() if g),
        text,
    )


def build_sqlite_catalog(
    db_path: Path,
    catalog: dict[str, dict[str, Any]],
    pages_store: dict[str, dict[str, str]],
) -> None:
    """Build normalized 6-table relational SQLite catalog (SRAG — ICLR 2026, 0 MB VRAM, 100% domain-agnostic)."""
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE candidates (
            resume_id TEXT PRIMARY KEY,
            name TEXT,
            email TEXT,
            phone TEXT,
            location TEXT,
            summary TEXT,
            input_type TEXT,
            num_pages INTEGER,
            full_text TEXT
        );
        CREATE TABLE education (
            resume_id TEXT,
            institution TEXT,
            degree TEXT,
            field TEXT,
            start_date TEXT,
            end_date TEXT,
            gpa TEXT
        );
        CREATE TABLE experience (
            resume_id TEXT,
            company TEXT,
            title TEXT,
            start_date TEXT,
            end_date TEXT,
            location TEXT,
            highlights TEXT
        );
        CREATE TABLE skills (
            resume_id TEXT,
            skill TEXT
        );
        CREATE TABLE projects (
            resume_id TEXT,
            name TEXT,
            description TEXT,
            technologies TEXT
        );
        CREATE TABLE certifications (
            resume_id TEXT,
            name TEXT,
            issuer TEXT,
            date TEXT
        );
        """
    )

    for rid, rec in sorted(catalog.items()):
        pages_map = pages_store.get(rid, {})
        full_text_raw = "\n\n".join(
            pages_map[k] for k in sorted(pages_map.keys(), key=lambda x: int(x))
        )
        full_text = normalize_abbreviations(full_text_raw)
        cur.execute(
            "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rid,
                rec.get("name"),
                rec.get("email"),
                rec.get("phone"),
                rec.get("location"),
                rec.get("summary"),
                rec.get("input_type"),
                int(rec.get("num_pages") or len(pages_map) or 1),
                full_text,
            ),
        )
        for ed in rec.get("education") or []:
            if isinstance(ed, dict):
                cur.execute(
                    "INSERT INTO education VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        rid,
                        ed.get("institution"),
                        ed.get("degree"),
                        ed.get("field"),
                        ed.get("start_date"),
                        ed.get("end_date"),
                        ed.get("gpa"),
                    ),
                )
        for ex in rec.get("experience") or []:
            if isinstance(ex, dict):
                hl = " ; ".join(str(x) for x in (ex.get("highlights") or []))
                cur.execute(
                    "INSERT INTO experience VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        rid,
                        ex.get("company"),
                        ex.get("title"),
                        ex.get("start_date"),
                        ex.get("end_date"),
                        ex.get("location"),
                        hl,
                    ),
                )
        for sk in rec.get("skills") or []:
            if sk:
                cur.execute("INSERT INTO skills VALUES (?, ?)", (rid, str(sk)))
        for pr in rec.get("projects") or []:
            if isinstance(pr, dict):
                tech = ", ".join(str(x) for x in (pr.get("technologies") or []))
                cur.execute(
                    "INSERT INTO projects VALUES (?, ?, ?, ?)",
                    (rid, pr.get("name"), pr.get("description"), tech),
                )
        for ct in rec.get("certifications") or []:
            if isinstance(ct, dict):
                cur.execute(
                    "INSERT INTO certifications VALUES (?, ?, ?, ?)",
                    (rid, ct.get("name"), ct.get("issuer"), ct.get("date")),
                )

    conn.commit()
    conn.close()


def _discover_extracted_jsons(search_dirs: list[Path]) -> dict[str, dict[str, Any]]:
    """Find extracted resume JSON files matching our top-level schema keys."""
    required_keys = {"name", "email", "phone", "education", "experience", "skills", "projects", "certifications"}
    found: dict[str, dict[str, Any]] = {}
    for d in search_dirs:
        if not d or not d.exists():
            continue
        for p in sorted(d.glob("*.json")):
            if p.name.startswith("_") or p.name in {"dataset_manifest.json", "metrics.json", "ie_gold.json"}:
                continue
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict) and required_keys.issubset(data.keys()):
                rid = str(data.get("resume_id") or p.stem)
                found[rid] = data
    return found


def _discover_cached_pages(search_dirs: list[Path], ocr_mode: str) -> dict[str, ParsedResume]:
    """Load cached parsed pages when available and compatible with current ocr_mode."""
    found: dict[str, ParsedResume] = {}
    for d in search_dirs:
        if not d or not d.exists():
            continue
        cache_dir = d / "_parsed_pages" if (d / "_parsed_pages").exists() else d
        for p in sorted(cache_dir.glob("*.pages.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                parsed = ParsedResume.from_dict(data)
            except Exception:
                continue
            # Check OCR mode compatibility for scanned/image pages
            methods = {pg.parse_method for pg in parsed.pages}
            if parsed.input_type in {"scanned_pdf", "image"}:
                if ocr_mode == "rapidocr":
                    if "rapidocr" not in methods:
                        continue
                elif ocr_mode == "selective_vision":
                    # Single-page images/scans use vision_llm (or rapidocr fallback); multi-page scans use rapidocr
                    if len(parsed.pages) > 1 and "rapidocr" not in methods:
                        continue
                    if not (methods & {"vision_llm", "rapidocr"}):
                        continue
                else:  # vision (may fall back to rapidocr on VLM error)
                    if not (methods & {"vision_llm", "rapidocr"}):
                        continue
            found[parsed.resume_id] = parsed
    return found


def index_directory(
    input_dir: Path,
    settings: Settings,
    extracted_dir: Path | None = None,
    llm_client: LLMClient | None = None,
) -> dict[str, Any]:
    """Build Dual-Layer Index (Page-Aware Chunks + Dense Embeddings + Structured Candidate Catalog)."""
    t_start = time.perf_counter()
    client = llm_client or LLMClient(settings)
    index_dir = settings.index_dir
    index_dir.mkdir(parents=True, exist_ok=True)

    # Search for raw resumes and extracted JSONs strictly inside input_dir (and explicit extracted_dir if passed)
    candidate_dirs = [input_dir]
    if extracted_dir:
        candidate_dirs.append(extracted_dir)
    for sub in ("raw", "resumes", "extracted", "output"):
        if (input_dir / sub).is_dir():
            candidate_dirs.append(input_dir / sub)
    # Only reuse workspace output/extracted when indexing the default data/resumes corpus (never on external/private dirs)
    from src.config import ROOT_DIR

    default_resumes = (ROOT_DIR / "data" / "resumes").resolve()
    default_ext = ROOT_DIR / "output" / "extracted"
    if input_dir.resolve() == default_resumes and default_ext.is_dir() and default_ext not in candidate_dirs:
        candidate_dirs.append(default_ext)

    raw_files_map: dict[str, Path] = {}
    for d in candidate_dirs:
        if d.is_dir():
            for fp in discover_resume_files(d):
                raw_files_map.setdefault(fp.stem, fp)

    extracted_map = _discover_extracted_jsons(candidate_dirs)
    cached_pages_map = _discover_cached_pages(candidate_dirs, settings.ocr_mode)

    # When raw files are present, scope strictly to those resume_ids so stale JSONs never contaminate a private test set
    all_resume_ids = sorted(raw_files_map.keys()) if raw_files_map else sorted(extracted_map.keys())
    if not all_resume_ids:
        raise FileNotFoundError(f"No raw resumes or extracted JSON files found under {input_dir}")

    chunks: list[dict[str, Any]] = []
    pages_store: dict[str, dict[str, str]] = {}
    catalog: dict[str, dict[str, Any]] = {}

    for rid in all_resume_ids:
        # 1. Obtain page-aware text
        if rid in cached_pages_map:
            parsed = cached_pages_map[rid]
        elif rid in raw_files_map:
            parsed = parse_resume_file(raw_files_map[rid], settings, client)
        else:
            synth = _synthesize_text_from_json(extracted_map[rid])
            parsed = ParsedResume(
                resume_id=rid,
                source_file=str(extracted_map[rid].get("source_file") or f"{rid}.json"),
                input_type="json_only",
                pages=[ParsedPage(page=1, text=synth, parse_method="json_fallback", latency_s=0.0)],
            )

        # 2. Obtain structured JSON record
        if rid in extracted_map:
            record = extracted_map[rid]
        else:
            record = extract_resume(parsed, settings, client)
        record["resume_id"] = rid
        record["source_file"] = parsed.source_file
        record["num_pages"] = len(parsed.pages)
        record["input_type"] = parsed.input_type
        catalog[rid] = record

        candidate_name = str(record.get("name") or rid)
        pages_store[rid] = {}

        # 3. Chunk each page preserving exact 1-indexed page numbers
        for pg in parsed.pages:
            pages_store[rid][str(pg.page)] = pg.text
            if settings.chunking_mode == "section":
                page_chunks = chunk_page_section(rid, candidate_name, pg.page, pg.text)
            else:
                page_chunks = chunk_page_fixed(rid, candidate_name, pg.page, pg.text)
            chunks.extend(page_chunks)

    # 4. Embed all chunks with dense embedding model
    chunk_texts = [c["text"] for c in chunks]
    embeddings = client.embed_texts(chunk_texts)

    # 5. Persist index artifacts (including SRAG SQLite relational catalog)
    (index_dir / "chunks.json").write_text(json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
    (index_dir / "pages_store.json").write_text(json.dumps(pages_store, indent=2, ensure_ascii=False), encoding="utf-8")
    (index_dir / "catalog.json").write_text(json.dumps(catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    build_sqlite_catalog(index_dir / "catalog.db", catalog, pages_store)
    np.save(index_dir / "embeddings.npy", embeddings)

    meta = {
        "num_resumes": len(all_resume_ids),
        "num_chunks": len(chunks),
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 and embeddings.size > 0 else 0,
        "chunking_mode": settings.chunking_mode,
        "ocr_mode": settings.ocr_mode,
        "embedding_model": settings.embedding_model,
        "latency_s": round(time.perf_counter() - t_start, 3),
        "usage": client.usage.to_dict(settings),
    }
    (index_dir / "index_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta
