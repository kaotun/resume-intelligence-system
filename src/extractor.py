"""Structured Information Extraction (IE) from parsed resumes to resume.schema.json.

Supports:
  - Baseline (ie_mode="single_pass"): Single-prompt extraction over full resume text.
  - V2 SOTA (ie_mode="map_reduce"): Page-wise Map-Reduce extraction + deterministic
    skill splitting, category-prefix stripping, contact hygiene, and repetition deduplication
    (inspired by LlamaExtract / Instructor).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
import time
from pathlib import Path
from typing import Any

from concurrent.futures import ThreadPoolExecutor
import jsonschema

from src.config import Settings
from src.llm_client import LLMClient
from src.parser import ParsedResume, discover_resume_files, parse_resume_file


EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(
    r"(?:\(?\+\d{1,3}\)?[\s.\-·]?)?(?:\(?\d{2,4}\)?[\s.\-·]+)\d{3,4}[\s.\-·]+\d{3,4}(?:[\s.\-·]?\d{2,4})?"
)

SKILL_CATEGORY_PREFIX_RE = re.compile(
    r"^(?:"
    r"programming\s*languages?|computer\s*languages?|languages?|"
    r"frameworks?(?:\s*/\s*libraries)?|libraries|web\s*technologies?|"
    r"technologies|tools?(?:\s*/\s*databases(?:\s*/\s*platforms)?)?|"
    r"devops\s*&?\s*tools?|databases?|protocols?\s*&?\s*apis?|"
    r"cloud(?:\s*&?\s*devops)?|platforms?|technical\s*skills?|skills?|other"
    r")\s*(?::|\-–|(?=[A-Z]))\s*",
    flags=re.IGNORECASE,
)

NON_CERT_RANK_RE = re.compile(r"^(?:top\s*)?\d+(?:st|nd|rd|th)?\s*/\s*\d+$", flags=re.IGNORECASE)

IE_SYSTEM_PROMPT = """You are a precise resume information extraction engine.
Extract structured data strictly from the provided resume text. NEVER invent or hallucinate information that is not in the text.
Return ONLY a single valid JSON object matching this exact structure:
{
  "name": "string or null",
  "email": "string or null",
  "phone": "string or null",
  "location": "string or null",
  "summary": "string or null",
  "education": [
    {
      "institution": "string or null",
      "degree": "string or null",
      "field": "string or null",
      "start_date": "string or null",
      "end_date": "string or null",
      "gpa": "string or null"
    }
  ],
  "experience": [
    {
      "company": "string or null",
      "title": "string or null",
      "start_date": "string or null",
      "end_date": "string or null",
      "location": "string or null",
      "highlights": ["string"]
    }
  ],
  "skills": ["string"],
  "projects": [
    {
      "name": "string or null",
      "description": "string or null",
      "technologies": ["string"],
      "url": "string or null"
    }
  ],
  "certifications": [
    {
      "name": "string or null",
      "issuer": "string or null",
      "date": "string or null"
    }
  ]
}
Rules:
- Use null for missing scalar strings and [] for missing lists.
- Split skills into individual concise skill items (not one long comma-separated string).
- Keep highlights concise (at most 2 short bullets per role) and descriptions under 25 words so the JSON stays compact and never truncates.
- Keep exact names, companies, dates, GPAs, projects, and certifications as written in the resume.
"""

IE_MAP_REDUCE_SYSTEM_PROMPT = (
    IE_SYSTEM_PROMPT
    + """- Extract ONLY facts explicitly written on this page (do not repeat roles).
- For skills: split EVERY individual skill/tool into its own array item (NEVER keep category headers like "Languages:" or semicolon/comma-joined strings). If this resume has no dedicated Skills section, extract concrete professional skills, tools, software, methodologies, or technical competencies explicitly used in Experience or Projects.
- For certifications: include ONLY official certifications, licenses, or professional credentials (e.g. CPA, PMP, AWS Certified, Medical License, PE). Do NOT put contest rankings (like "1st/50", "top 52/2500"), academic paper titles, or university awards under certifications.
- For email/phone: return a single primary email (not multiple comma-separated emails), and return null if phone is masked/placeholder (like "xxx-xxxx") or incomplete.
"""
)


def _load_schema(schema_path: Path) -> dict[str, Any]:
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _regex_extract_email(text: str) -> str | None:
    m = EMAIL_RE.search(text)
    return m.group(0).strip() if m else None


def _is_valid_phone(candidate: str | None) -> bool:
    if not candidate:
        return False
    low = candidate.lower()
    if "xxx" in low or "000-000" in low:
        return False
    digits = re.sub(r"\D", "", candidate)
    if len(digits) < 9 or len(digits) > 15:
        return False
    if re.fullmatch(r"(?:19|20)\d{2}[\s.-]+(?:19|20)\d{2}", candidate.strip()):
        return False
    return True


def _regex_extract_phone(text: str) -> str | None:
    for m in PHONE_RE.finditer(text):
        candidate = m.group(0).strip()
        if _is_valid_phone(candidate):
            return candidate
    return None


def _as_nullable_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"null", "none", "n/a", "unknown"}:
        return None
    return s


def _split_outside_parens(text: str) -> list[str]:
    """Split a skill string on ; | • · newline or comma outside parentheses."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif depth == 0 and ch in ";|•·\n,":
            token = "".join(buf).strip()
            if token:
                parts.append(token)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _split_and_clean_skills(val: Any) -> list[str]:
    """Deterministically split grouped skill strings, strip category prefixes, and deduplicate."""
    if val is None:
        return []
    raw_items: list[str] = []
    if isinstance(val, str):
        raw_items.append(val)
    elif isinstance(val, list):
        for x in val:
            if isinstance(x, str) and x.strip():
                raw_items.append(x.strip())
            elif isinstance(x, dict) and x.get("name"):
                raw_items.append(str(x["name"]).strip())

    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in raw_items:
        # First split on newlines / semicolons / pipes / bullets
        chunks = re.split(r"[;\n•·|]+", raw)
        for ch in chunks:
            ch = ch.strip()
            if not ch:
                continue
            # Strip category prefixes like "Languages: Python, Go" or "ComputerLanguages Prolog"
            ch = SKILL_CATEGORY_PREFIX_RE.sub("", ch).strip()
            if not ch:
                continue
            # Split comma-separated items outside parentheses
            sub_items = _split_outside_parens(ch) if "," in ch else [ch]
            for item in sub_items:
                item = SKILL_CATEGORY_PREFIX_RE.sub("", item).strip(" -–•·:;,.")
                if not item:
                    continue
                if len(item) == 1 and item.upper() not in {"C", "R"}:
                    continue
                if len(item) > 60:
                    continue
                key = item.lower()
                if key not in seen:
                    seen.add(key)
                    cleaned.append(item)
    return cleaned


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        items = [x.strip() for x in re.split(r"[,;\n•|]+", val) if x.strip()]
    elif isinstance(val, list):
        items = []
        for x in val:
            if isinstance(x, str):
                if "," in x and len(x) > 40:
                    items.extend(p.strip() for p in x.split(",") if p.strip())
                elif x.strip():
                    items.append(x.strip())
            elif isinstance(x, dict) and "name" in x and x["name"]:
                items.append(str(x["name"]).strip())
    else:
        return []

    seen: set[str] = set()
    deduped: list[str] = []
    for item in items:
        key = item.lower()
        if key not in seen:
            seen.add(key)
            deduped.append(item)
    return deduped


def _norm_key(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _dedup_education(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, Any]] = []
    for it in items:
        k = (_norm_key(it.get("institution")), _norm_key(it.get("degree")))
        if k == ("", "") or k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out


def _dedup_experience(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate repeated experience entries (also stops LLM repetition loops)."""
    by_key: dict[tuple[str, str], dict[str, Any]] = {}
    order: list[tuple[str, str]] = []
    for it in items:
        k = (_norm_key(it.get("company")), _norm_key(it.get("title")))
        if k == ("", ""):
            continue
        if k not in by_key:
            by_key[k] = dict(it)
            order.append(k)
        else:
            # Merge unique highlights if complementary
            existing_hl = by_key[k].get("highlights") or []
            seen_hl = {h.lower() for h in existing_hl}
            for h in it.get("highlights") or []:
                if h.lower() not in seen_hl and len(existing_hl) < 4:
                    existing_hl.append(h)
                    seen_hl.add(h.lower())
            by_key[k]["highlights"] = existing_hl
            if not by_key[k].get("start_date") and it.get("start_date"):
                by_key[k]["start_date"] = it["start_date"]
            if not by_key[k].get("end_date") and it.get("end_date"):
                by_key[k]["end_date"] = it["end_date"]
    return [by_key[k] for k in order]


def _dedup_projects(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for it in items:
        k = _norm_key(it.get("name"))
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out


def _dedup_certifications(items: list[dict[str, Any]], strict_filter: bool = False) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for it in items:
        name = str(it.get("name") or "").strip()
        if not name:
            continue
        if strict_filter:
            if NON_CERT_RANK_RE.match(name) or name.lower() in {"national", "international", "regional", "honors"}:
                continue
        k = _norm_key(name)
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out


def _sanitize_extracted(
    raw: dict[str, Any],
    parsed: ParsedResume,
    enhanced_postprocess: bool = False,
) -> dict[str, Any]:
    """Normalize LLM output to guarantee strict compliance with resume.schema.json."""
    full_text = parsed.full_text

    # Regex anchors for contact info
    email_llm = _as_nullable_str(raw.get("email"))
    if enhanced_postprocess and email_llm:
        # Keep only first valid email if LLM merged multiple emails
        m_first = EMAIL_RE.search(email_llm)
        email_llm = m_first.group(0).strip() if m_first else None
    email_rx = _regex_extract_email(full_text)
    if email_rx and (not email_llm or "@" not in email_llm):
        email_final = email_rx
    else:
        email_final = email_llm or email_rx

    phone_llm = _as_nullable_str(raw.get("phone"))
    phone_rx = _regex_extract_phone(full_text)
    if enhanced_postprocess:
        if not _is_valid_phone(phone_llm):
            phone_final = phone_rx
        else:
            phone_final = phone_llm
    else:
        if phone_rx and (not phone_llm or len(re.sub(r"\D", "", phone_llm)) < 8):
            phone_final = phone_rx
        else:
            phone_final = phone_llm or phone_rx

    # Education
    education_out = []
    for item in raw.get("education") or []:
        if isinstance(item, dict):
            inst = _as_nullable_str(item.get("institution"))
            deg = _as_nullable_str(item.get("degree"))
            if inst or deg:
                education_out.append(
                    {
                        "institution": inst,
                        "degree": deg,
                        "field": _as_nullable_str(item.get("field")),
                        "start_date": _as_nullable_str(item.get("start_date")),
                        "end_date": _as_nullable_str(item.get("end_date")),
                        "gpa": _as_nullable_str(item.get("gpa")),
                    }
                )

    # Experience
    experience_out = []
    for item in raw.get("experience") or []:
        if isinstance(item, dict):
            comp = _as_nullable_str(item.get("company"))
            title = _as_nullable_str(item.get("title"))
            if comp or title:
                experience_out.append(
                    {
                        "company": comp,
                        "title": title,
                        "start_date": _as_nullable_str(item.get("start_date")),
                        "end_date": _as_nullable_str(item.get("end_date")),
                        "location": _as_nullable_str(item.get("location")),
                        "highlights": _as_str_list(item.get("highlights")),
                    }
                )

    # Projects
    projects_out = []
    for item in raw.get("projects") or []:
        if isinstance(item, dict):
            pname = _as_nullable_str(item.get("name"))
            if pname:
                projects_out.append(
                    {
                        "name": pname,
                        "description": _as_nullable_str(item.get("description")),
                        "technologies": _as_str_list(item.get("technologies")),
                        "url": _as_nullable_str(item.get("url")),
                    }
                )
        elif isinstance(item, str) and item.strip():
            projects_out.append(
                {"name": item.strip(), "description": None, "technologies": [], "url": None}
            )

    # Certifications
    certs_out = []
    for item in raw.get("certifications") or []:
        if isinstance(item, dict):
            cname = _as_nullable_str(item.get("name"))
            if cname:
                certs_out.append(
                    {
                        "name": cname,
                        "issuer": _as_nullable_str(item.get("issuer")),
                        "date": _as_nullable_str(item.get("date")),
                    }
                )
        elif isinstance(item, str) and item.strip():
            certs_out.append({"name": item.strip(), "issuer": None, "date": None})

    skills_out = (
        _split_and_clean_skills(raw.get("skills"))
        if enhanced_postprocess
        else _as_str_list(raw.get("skills"))
    )
    if enhanced_postprocess:
        education_out = _dedup_education(education_out)
        experience_out = _dedup_experience(experience_out)
        projects_out = _dedup_projects(projects_out)
        certs_out = _dedup_certifications(certs_out, strict_filter=True)

    return {
        "resume_id": parsed.resume_id,
        "source_file": parsed.source_file,
        "name": _as_nullable_str(raw.get("name")),
        "email": email_final,
        "phone": phone_final,
        "location": _as_nullable_str(raw.get("location")),
        "summary": _as_nullable_str(raw.get("summary")),
        "education": education_out,
        "experience": experience_out,
        "skills": skills_out,
        "projects": projects_out,
        "certifications": certs_out,
    }


def _call_ie_llm(
    text: str,
    system_prompt: str,
    llm_client: LLMClient,
    resume_id: str,
) -> dict[str, Any]:
    """Invoke LLM JSON extraction with 1-shot compact repair fallback."""
    user_prompt = f"Extract structured JSON from this resume text:\n\n{text}"
    try:
        raw_json, _ = llm_client.chat_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=2200,
        )
        return raw_json
    except Exception as first_err:
        repair_prompt = (
            f"Your previous output could not be parsed as valid JSON ({first_err}). "
            f"Return a COMPACT valid JSON object (use highlights: [] to keep output short) "
            f"with keys: name, email, phone, location, summary, education, experience, skills, projects, certifications.\n\n"
            f"{text[:6000]}"
        )
        try:
            raw_json, _ = llm_client.chat_json(
                system_prompt=system_prompt,
                user_prompt=repair_prompt,
                temperature=0.0,
                max_tokens=1800,
            )
            return raw_json
        except Exception as second_err:
            print(f"[IE Warning] Extraction failed twice on {resume_id} ({second_err}); falling back to regex-anchored empty schema.")
            return {}


def _merge_page_extractions(page_dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Reduce step: deterministically merge per-page JSON dicts in page order."""
    merged: dict[str, Any] = {
        "name": None,
        "email": None,
        "phone": None,
        "location": None,
        "summary": None,
        "education": [],
        "experience": [],
        "skills": [],
        "projects": [],
        "certifications": [],
    }
    for d in page_dicts:
        for scalar in ("name", "email", "phone", "location", "summary"):
            if not merged[scalar] and _as_nullable_str(d.get(scalar)):
                merged[scalar] = _as_nullable_str(d.get(scalar))
        for list_f in ("education", "experience", "skills", "projects", "certifications"):
            vals = d.get(list_f)
            if isinstance(vals, list):
                merged[list_f].extend(vals)
            elif isinstance(vals, str) and list_f == "skills" and vals.strip():
                merged[list_f].append(vals)
    return merged


def extract_resume(
    parsed: ParsedResume,
    settings: Settings,
    llm_client: LLMClient,
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract a schema-valid JSON dictionary from a ParsedResume."""
    schema = schema or _load_schema(settings.schema_path)
    use_map_reduce = getattr(settings, "ie_mode", "map_reduce") == "map_reduce"

    if use_map_reduce:
        if len(parsed.pages) == 1:
            raw_json = _call_ie_llm(
                parsed.pages[0].text,
                IE_MAP_REDUCE_SYSTEM_PROMPT,
                llm_client,
                parsed.resume_id,
            )
        else:
            # Map step: extract every page independently (parallelized when llm_concurrency > 1)
            non_empty_pages = [p for p in parsed.pages if p.text.strip()]
            total_p = len(parsed.pages)

            def _extract_one_page(pg) -> dict[str, Any]:
                header = f"[Resume Page {pg.page} of {total_p}]\n"
                return _call_ie_llm(
                    header + pg.text,
                    IE_MAP_REDUCE_SYSTEM_PROMPT,
                    llm_client,
                    f"{parsed.resume_id}#p{pg.page}",
                )

            workers = min(max(1, getattr(settings, "llm_concurrency", 1)), max(1, len(non_empty_pages)))
            if workers > 1:
                with ThreadPoolExecutor(max_workers=workers) as ex:
                    page_dicts = list(ex.map(_extract_one_page, non_empty_pages))
            else:
                page_dicts = [_extract_one_page(p) for p in non_empty_pages]
            raw_json = _merge_page_extractions(page_dicts)
        cleaned = _sanitize_extracted(raw_json, parsed, enhanced_postprocess=True)
    else:
        raw_json = _call_ie_llm(
            parsed.full_text,
            IE_SYSTEM_PROMPT,
            llm_client,
            parsed.resume_id,
        )
        cleaned = _sanitize_extracted(raw_json, parsed, enhanced_postprocess=False)

    jsonschema.validate(instance=cleaned, schema=schema)
    return cleaned


def extract_directory(
    input_dir: Path,
    output_dir: Path,
    settings: Settings,
    llm_client: LLMClient | None = None,
    save_parsed_cache: bool = True,
    reuse_parsed_dir: Path | None = None,
) -> dict[str, Any]:
    """Run parsing + IE over all resume files in input_dir and write one JSON per resume to output_dir."""
    client = llm_client or LLMClient(settings)
    schema = _load_schema(settings.schema_path)
    output_dir.mkdir(parents=True, exist_ok=True)
    parsed_cache_dir = output_dir / "_parsed_pages"
    if save_parsed_cache:
        parsed_cache_dir.mkdir(parents=True, exist_ok=True)

    files = discover_resume_files(input_dir)
    if not files:
        raise FileNotFoundError(f"No supported resume files found in {input_dir}")

    t_start = time.perf_counter()
    results: dict[str, dict[str, Any]] = {}
    per_file_stats: list[dict[str, Any]] = []

    # Phase 1: Parse all files first (or reuse cached parsed pages for IE-only ablations)
    parsed_list: list[tuple[ParsedResume, float]] = []
    for fpath in files:
        cached_file = (reuse_parsed_dir / f"{fpath.stem}.pages.json") if reuse_parsed_dir else None
        if cached_file and cached_file.exists():
            parsed = ParsedResume.from_dict(json.loads(cached_file.read_text(encoding="utf-8")))
            parse_dt = sum(p.latency_s for p in parsed.pages)
        else:
            t0 = time.perf_counter()
            parsed = parse_resume_file(fpath, settings, client)
            parse_dt = time.perf_counter() - t0
        parsed_list.append((parsed, parse_dt))
        if save_parsed_cache:
            cache_path = parsed_cache_dir / f"{parsed.resume_id}.pages.json"
            cache_path.write_text(json.dumps(parsed.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    # Phase 2: Run LLM structured extraction on all parsed resumes back-to-back
    for parsed, parse_dt in parsed_list:
        t1 = time.perf_counter()
        extracted = extract_resume(parsed, settings, client, schema=schema)
        ie_dt = time.perf_counter() - t1

        out_path = output_dir / f"{parsed.resume_id}.json"
        out_path.write_text(json.dumps(extracted, indent=2, ensure_ascii=False), encoding="utf-8")

        results[parsed.resume_id] = extracted
        per_file_stats.append(
            {
                "resume_id": parsed.resume_id,
                "source_file": parsed.source_file,
                "input_type": parsed.input_type,
                "pages": len(parsed.pages),
                "parse_methods": [p.parse_method for p in parsed.pages],
                "parse_latency_s": round(parse_dt, 3),
                "ie_latency_s": round(ie_dt, 3),
                "latency_s": round(parse_dt + ie_dt, 3),
            }
        )

    total_parse_ie = sum(f["latency_s"] for f in per_file_stats)
    return {
        "num_resumes": len(results),
        "total_latency_s": round(total_parse_ie if reuse_parsed_dir else (time.perf_counter() - t_start), 3),
        "usage": client.usage.to_dict(settings),
        "files": per_file_stats,
    }
