"""Page-aware document parser for text PDFs, scanned PDFs, and JPG/PNG resume images.

Supports:
  - Text PDFs: PyMuPDF block extraction with X-Y multi-column reading-order reconstruction.
  - Scanned PDFs & Images:
      * Baseline (ocr_mode="rapidocr"): RapidOCR ONNX (lightweight, CPU-fast).
      * Experiment E1 (ocr_mode="vision"): Vision LLM transcription (e.g., Qwen2.5-VL 3B).
"""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF
import numpy as np
from PIL import Image

from src.config import Settings
from src.llm_client import LLMClient


SUPPORTED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}

_RAPIDOCR_ENGINE = None


def _get_rapidocr():
    global _RAPIDOCR_ENGINE
    if _RAPIDOCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _RAPIDOCR_ENGINE = RapidOCR()
    return _RAPIDOCR_ENGINE


@dataclass
class ParsedPage:
    page: int
    text: str
    parse_method: str
    latency_s: float


@dataclass
class ParsedResume:
    resume_id: str
    source_file: str
    input_type: str  # text_pdf | scanned_pdf | image
    pages: list[ParsedPage] = field(default_factory=list)

    @property
    def full_text(self) -> str:
        if len(self.pages) == 1:
            return self.pages[0].text
        parts = []
        for p in self.pages:
            parts.append(f"--- PAGE {p.page} ---\n{p.text}")
        return "\n\n".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "resume_id": self.resume_id,
            "source_file": self.source_file,
            "input_type": self.input_type,
            "pages": [
                {
                    "page": p.page,
                    "text": p.text,
                    "parse_method": p.parse_method,
                    "latency_s": round(p.latency_s, 4),
                }
                for p in self.pages
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ParsedResume":
        return cls(
            resume_id=data["resume_id"],
            source_file=data["source_file"],
            input_type=data.get("input_type", "unknown"),
            pages=[
                ParsedPage(
                    page=int(p["page"]),
                    text=str(p["text"]),
                    parse_method=str(p.get("parse_method", "unknown")),
                    latency_s=float(p.get("latency_s", 0.0)),
                )
                for p in data.get("pages", [])
            ],
        )


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove Unicode soft hyphens, zero-width chars, and non-breaking spaces common in Word/LaTeX PDFs
    text = text.replace("\u00ad", "").replace("\u200b", "").replace("\u00a0", " ")
    # Remove FontAwesome / Private-Use-Area icon glyphs (U+E000-U+F8FF)
    text = re.sub(r"[\ue000-\uf8ff]", " ", text)
    # Normalize common LaTeX hyperref split artifacts (e.g., "t el:" or "m\nailto:")
    text = re.sub(r"\bt\s+el\s*:", "tel:", text, flags=re.I)
    text = re.sub(r"\bm\s*a\s*i\s*l\s*t\s*o\s*:", "mailto:", text, flags=re.I)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pymupdf_layout_aware(page: fitz.Page) -> str:
    """Extract text from a born-digital PDF page while preserving 2-column reading order."""
    page_w = float(page.rect.width)
    blocks = page.get_text("blocks")
    # Filter to non-empty text blocks (type == 0)
    text_blocks = [
        (float(b[0]), float(b[1]), float(b[2]), float(b[3]), str(b[4]).strip())
        for b in blocks
        if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
    ]
    if not text_blocks:
        return ""

    # Detect two-column layout: check if a vertical split near 30%-55% of width separates blocks cleanly
    best_split = None
    best_score = 0
    for ratio in (0.35, 0.40, 0.45, 0.50):
        split_x = page_w * ratio
        left_b = [b for b in text_blocks if b[2] <= split_x + 12]
        right_b = [b for b in text_blocks if b[0] >= split_x - 12]
        spanning_b = [b for b in text_blocks if b[0] < split_x - 12 and b[2] > split_x + 12]
        if len(left_b) >= 3 and len(right_b) >= 3 and len(spanning_b) <= 2:
            score = min(len(left_b), len(right_b)) * 10 - len(spanning_b) * 5
            if score > best_score:
                best_score = score
                best_split = split_x

    if best_split is not None:
        top_span = sorted(
            [b for b in text_blocks if b[0] < best_split - 12 and b[2] > best_split + 12 and b[1] < page.rect.height * 0.25],
            key=lambda b: (b[1], b[0]),
        )
        left_col = sorted(
            [b for b in text_blocks if b[2] <= best_split + 12],
            key=lambda b: (b[1], b[0]),
        )
        right_col = sorted(
            [b for b in text_blocks if b[0] >= best_split - 12],
            key=lambda b: (b[1], b[0]),
        )
        bottom_span = sorted(
            [b for b in text_blocks if b[0] < best_split - 12 and b[2] > best_split + 12 and b[1] >= page.rect.height * 0.25],
            key=lambda b: (b[1], b[0]),
        )
        ordered = top_span + left_col + right_col + bottom_span
    else:
        ordered = sorted(text_blocks, key=lambda b: (round(b[1] / 6.0), b[0]))

    return _clean_text("\n".join(b[4] for b in ordered))


def _group_ocr_lines(items: list[tuple[float, float, float, float, str]]) -> list[str]:
    """Group OCR boxes into horizontal lines (top-to-bottom, left-to-right)."""
    if not items:
        return []
    ordered = sorted(items, key=lambda b: (b[1], b[0]))
    lines: list[list[tuple[float, float, float, float, str]]] = []
    for item in ordered:
        if not lines:
            lines.append([item])
            continue
        prev = lines[-1][0]
        line_h = max(12.0, prev[3] - prev[1])
        if abs(item[1] - prev[1]) <= line_h * 0.65:
            lines[-1].append(item)
        else:
            lines.append([item])
    out_lines = []
    for line in lines:
        line.sort(key=lambda b: b[0])
        out_lines.append(" ".join(b[4] for b in line))
    return out_lines


def _sort_ocr_boxes_layout_aware(
    items: list[tuple[float, float, float, float, str]],
    img_w: float,
    img_h: float,
) -> list[str]:
    """Reconstruct natural 2-column reading order on OCR boxes via geometric gutter detection."""
    if not items or img_w <= 0:
        return []

    margin = img_w * 0.015
    best_split = None
    best_score = 0
    for ratio in (0.32, 0.36, 0.40, 0.45, 0.50):
        split_x = img_w * ratio
        left_b = [b for b in items if b[2] <= split_x + margin]
        right_b = [b for b in items if b[0] >= split_x - margin]
        spanning_b = [b for b in items if b[0] < split_x - margin and b[2] > split_x + margin]
        # Require substantial distinct boxes on both sides and very few crossing the vertical gutter
        if len(left_b) >= 4 and len(right_b) >= 4 and len(spanning_b) <= max(3, int(len(items) * 0.08)):
            score = min(len(left_b), len(right_b)) * 10 - len(spanning_b) * 8
            if score > best_score:
                best_score = score
                best_split = split_x

    if best_split is not None:
        top_span = [b for b in items if b[0] < best_split - margin and b[2] > best_split + margin and b[1] < img_h * 0.25]
        left_col = [b for b in items if b[2] <= best_split + margin]
        right_col = [b for b in items if b[0] >= best_split - margin]
        bottom_span = [b for b in items if b[0] < best_split - margin and b[2] > best_split + margin and b[1] >= img_h * 0.25]
        return (
            _group_ocr_lines(top_span)
            + _group_ocr_lines(left_col)
            + _group_ocr_lines(right_col)
            + _group_ocr_lines(bottom_span)
        )

    return _group_ocr_lines(items)


def _ocr_with_rapidocr(image_bytes: bytes) -> str:
    """Run RapidOCR ONNX on an image and assemble lines with 2-column X-Y layout awareness."""
    engine = _get_rapidocr()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img_w, img_h = float(img.size[0]), float(img.size[1])
    arr = np.array(img)
    result, _ = engine(arr)
    if not result:
        return ""

    # Each item: [box_4pts, text, confidence]
    items = []
    for box, text, _score in result:
        if not text or not str(text).strip():
            continue
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        items.append((min(xs), min(ys), max(xs), max(ys), str(text).strip()))

    out_lines = _sort_ocr_boxes_layout_aware(items, img_w, img_h)
    return _clean_text("\n".join(out_lines))


def _prepare_vision_image(image_bytes: bytes, max_side: int = 1024) -> bytes:
    """Resize image cleanly for fast, crisp Vision LLM inference on local 4GB GPU."""
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / float(max(w, h)))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _ocr_image(
    image_bytes: bytes,
    settings: Settings,
    llm_client: LLMClient | None,
    use_vision_override: bool | None = None,
) -> tuple[str, str]:
    """Dispatch image OCR to RapidOCR or Vision LLM with automatic fallback."""
    use_vision = (
        use_vision_override
        if use_vision_override is not None
        else settings.ocr_mode in {"vision", "selective_vision"}
    )
    if use_vision:
        if llm_client is None:
            raise ValueError("LLMClient is required when Vision OCR is enabled")
        try:
            resized = _prepare_vision_image(image_bytes)
            text = llm_client.vision_transcribe(resized, mime_type="image/jpeg")
            if text.strip():
                return _clean_text(text), "vision_llm"
        except Exception as exc:
            print(f"[Parser Warning] Vision OCR failed ({exc}); falling back to RapidOCR.")
    return _ocr_with_rapidocr(image_bytes), "rapidocr"


def parse_resume_file(
    file_path: Path,
    settings: Settings,
    llm_client: LLMClient | None = None,
) -> ParsedResume:
    """Parse a single PDF, PNG, or JPG resume into a page-aware ParsedResume."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {file_path.name}")

    resume_id = file_path.stem
    pages: list[ParsedPage] = []

    if ext in {".png", ".jpg", ".jpeg"}:
        t0 = time.perf_counter()
        raw_bytes = file_path.read_bytes()
        text, method = _ocr_image(raw_bytes, settings, llm_client)
        pages.append(ParsedPage(page=1, text=text, parse_method=method, latency_s=time.perf_counter() - t0))
        return ParsedResume(
            resume_id=resume_id,
            source_file=file_path.name,
            input_type="image",
            pages=pages,
        )

    # PDF file: detect per page whether born-digital text exists or page is scanned
    doc = fitz.open(file_path)
    num_pdf_pages = len(doc)
    # In selective_vision mode, route single-page scanned PDFs to Vision LLM (high gain, low latency)
    # while keeping dense multi-page scanned PDFs on RapidOCR to prevent 3B VLM repetition aborts.
    allow_vision_for_pdf = settings.ocr_mode == "vision" or (
        settings.ocr_mode == "selective_vision" and num_pdf_pages == 1
    )
    scanned_pages = 0
    for idx, page in enumerate(doc, start=1):
        t0 = time.perf_counter()
        digital_text = _extract_pymupdf_layout_aware(page)
        alpha_chars = sum(1 for ch in digital_text if ch.isalnum())
        if alpha_chars >= 50:
            pages.append(
                ParsedPage(
                    page=idx,
                    text=digital_text,
                    parse_method="pymupdf",
                    latency_s=time.perf_counter() - t0,
                )
            )
        else:
            scanned_pages += 1
            pix = page.get_pixmap(dpi=180)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=88)
            ocr_text, method = _ocr_image(
                buf.getvalue(),
                settings,
                llm_client,
                use_vision_override=allow_vision_for_pdf,
            )
            pages.append(
                ParsedPage(
                    page=idx,
                    text=ocr_text,
                    parse_method=method,
                    latency_s=time.perf_counter() - t0,
                )
            )
    doc.close()

    input_type = "scanned_pdf" if scanned_pages > 0 and scanned_pages == len(pages) else (
        "scanned_pdf" if scanned_pages > 0 else "text_pdf"
    )
    return ParsedResume(
        resume_id=resume_id,
        source_file=file_path.name,
        input_type=input_type,
        pages=pages,
    )


def discover_resume_files(input_dir: Path) -> list[Path]:
    """Return sorted list of supported resume files in input_dir."""
    files = [
        p for p in sorted(input_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return files
