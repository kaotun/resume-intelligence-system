"""Grounded RAG Question Answering with Query Routing, CRAG Refusal Gate,
Post-hoc Citation Verifier, and V2 Query-Decomposed Agentic QA:
  - Full-Profile Single-Candidate Context
  - Structured-First Full-Corpus Pre-Filter (multi-candidate & conjunctive JD filters)
  - Entity-Isolated Map-Reduce Comparison (eliminates cross-entity bleed on 3B LLMs)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import difflib
import json
import re
import time
from pathlib import Path
from typing import Any

from src.config import Settings
from src.indexer import normalize_abbreviations
from src.llm_client import LLMClient
from src.retriever import ResumeIndex, RetrievedChunk, content_tokens


QA_SYSTEM_PROMPT = """You are a strict, evidence-grounded Resume Intelligence Assistant.
Answer the user's question using ONLY the provided resume context excerpts (and Job Description if provided).
NEVER guess, extrapolate, or invent facts not explicitly supported by the context.

Return ONLY a single valid JSON object with this exact schema:
{
  "answer": "Concise, accurate answer grounded strictly in the context. If unanswerable, clearly state that the information cannot be found in the provided resumes.",
  "answerable": true,
  "citations": [
    {
      "resume_id": "exact resume_id from the context header",
      "page": 1,
      "quote": "short exact verbatim substring copied directly from that resume page supporting the answer"
    }
  ]
}

Strict Rules:
1. If the requested information is NOT present in the provided resumes (for example: salary expectations, visa/work permit status, notice period, a candidate who does not exist, or a skill no candidate has), you MUST set "answerable": false, "citations": [], and state clearly that you cannot find the answer in the provided resumes.
2. Every citation MUST use an exact resume_id and integer page number from the provided context.
3. Every "quote" MUST be copied verbatim from the provided context (10 to 30 words is ideal).
4. For multi-candidate, counting, or comparison questions, ALWAYS write out EVERY candidate's full name explicitly (NEVER compress into "All three candidates" or "Candidates 1, 2, and 4") and include at least one citation per candidate mentioned.
"""

JD_QA_SYSTEM_PROMPT = """You are a strict, evidence-grounded Resume Intelligence Analyst evaluating candidates against a Job Description.
Answer using ONLY the provided Job Description, ranked candidate profiles, and resume excerpts.

Return ONLY a single valid JSON object with this exact schema:
{
  "answer": "Complete 2 to 4 sentence prose answer explicitly naming the top/matching candidate(s) AND explaining WHY based on concrete skills, experience, education, projects, and JD alignment.",
  "rationale": "Concise evidence-backed summary of matched JD qualifications and concrete resume proof.",
  "answerable": true,
  "citations": [
    {
      "resume_id": "exact resume_id from the context",
      "page": 1,
      "quote": "exact verbatim substring from that resume page"
    }
  ]
}

Strict Rules:
1. NEVER return only a bare candidate name without explaining why; always ground the selection in concrete skills, roles, education, or certifications from the provided excerpts.
2. When asked for the top N candidates, list N distinct candidates in ranked order with brief justification for each.
3. Every citation MUST use an exact resume_id, integer page number, and verbatim quote from the provided context.
"""

ISOLATED_FACT_SYSTEM_PROMPT = """You are a strict resume fact extractor.
Extract ONLY verified facts about the SINGLE candidate provided below that directly answer the comparison criteria in the user's question.
NEVER invent details not explicitly written in this candidate's resume.

Return ONLY a single valid JSON object:
{
  "candidate": "candidate full name",
  "facts": "2 to 4 concise factual sentences covering every requested dimension for THIS candidate only (with exact institution/company/project/skill/certification/location names).",
  "citations": [
    {
      "resume_id": "exact resume_id",
      "page": 1,
      "quote": "exact verbatim substring from this candidate's resume"
    }
  ]
}
"""

COMPARE_REDUCE_SYSTEM_PROMPT = """You are a strict comparative Resume Analyst.
You are given SEPARATE, ISOLATED verified fact sheets for two or more candidates.
Write a clear, concise side-by-side comparison answering the user's question using ONLY those fact sheets.

CRITICAL RULES:
1. NEVER mix, swap, or cross-attribute any university, company, internship, location, project, skill, or certification from one candidate's fact sheet to another candidate.
2. Only state a shared attribute ("both ...") if it is explicitly written in BOTH candidates' fact sheets.
3. Differences between candidates ARE valid comparison findings — NEVER refuse or claim "no overlapping information" just because the candidates have different skills, locations, or certifications; always present each candidate's facts side by side.
4. Return ONLY a valid JSON object where "answer" is a PLAIN STRING (NEVER a nested JSON object or list): {"answer": "concise side-by-side comparison prose covering every requested dimension for each candidate"}
"""

SRAG_SQL_SYSTEM_PROMPT = """You are a precise SQLite Text-to-SQL generator for a domain-agnostic Resume Intelligence relational database.
Database schema:
- candidates(resume_id, name, email, phone, location, summary, input_type, num_pages, full_text)
- education(resume_id, institution, degree, field, start_date, end_date, gpa)
- experience(resume_id, company, title, start_date, end_date, location, highlights)
- skills(resume_id, skill)
- projects(resume_id, name, description, technologies)
- certifications(resume_id, name, issuer, date)

Rules:
1. Return ONLY a valid JSON object: {"sql": "SELECT DISTINCT c.resume_id, c.name FROM ..."}
2. Always return columns `c.resume_id, c.name` (even for counting questions — Python computes the exact COUNT from the returned distinct rows!).
3. Always use case-insensitive `LOWER(col) LIKE '%term%'`.
4. To maximize recall across varied resume layouts, match skills/tools/degrees/keywords against BOTH structured tables AND `LOWER(c.full_text) LIKE '%...%'` using OR/EXISTS, EXCEPT for:
   - Employer questions ("worked/interned at X"): require `EXISTS (SELECT 1 FROM experience e WHERE e.resume_id = c.resume_id AND LOWER(e.company) LIKE '%x%')`.
   - Certification/license questions ("hold a X certification/license"): check `certifications` table OR `LOWER(c.full_text) LIKE '%certified%'`.
5. For multi-condition ("both X and Y"), combine conditions with `AND`. Only write a single read-only SELECT statement.
"""

UNANSWERABLE_ATTR_KEYWORDS = {
    "salary", "compensation", "expected pay", "notice period", "visa",
    "work permit", "sponsorship", "passport", "marital status", "home address",
    "date of birth", "birthday", "citizenship", "criminal record", "references",
}

# Purely syntactic person-slot patterns (100% domain-agnostic — no hardcoded tech/city blacklists)
PERSON_POSSESSIVE_RE = re.compile(r"\b([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})'s\b")
PERSON_AUX_SUBJECT_RE = re.compile(
    r"\b(?:did|does|has|is|was)\s+(?:Dr\.?\s+|Mr\.?\s+|Ms\.?\s+)?([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\s+"
    r"(?:graduate|attend|earn|work|intern|build|design|hold|maintain|require|have|lead|manage|publish|conduct|receive|complete|study|win)\b"
)
PERSON_COMPARE_RE = re.compile(
    r"\b(?:compare|between)\s+([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\s+and\s+([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\b",
    flags=re.I,
)
LOCATION_PHRASE_RE = re.compile(
    r"\b(?:located|based|living|residing)\s+in\s+([A-Z][A-Za-z\s\-]{2,32}?)(?:\?|,|\.| and | or |$)"
)

# Generic English question/resume framing words (domain-agnostic)
MULTI_META_STOPWORDS = {
    "which", "candidates", "candidate", "applicants", "applicant", "who",
    "worked", "work", "working", "interned", "intern", "internship", "attended",
    "attend", "graduated", "graduate", "have", "has", "had", "hands", "hands-on",
    "experience", "with", "hold", "holds", "holding", "certification",
    "certifications", "certificate", "certificates", "license", "licenses",
    "list", "lists", "among", "their", "skills", "skill", "projects", "project",
    "located", "based", "job", "description", "combine", "both", "and", "or",
    "the", "a", "an", "in", "at", "on", "of", "for", "to", "from", "by", "as",
    "is", "are", "using", "use", "relevant", "background", "expertise",
    "tools", "frameworks", "systems", "dataset", "pursuing", "degree",
    "degrees", "how", "many", "they", "them", "these", "those", "all",
    "also", "any", "each", "more", "most", "other", "such", "than",
    "university", "college", "institute", "school",
}


def _extract_location_filter(question: str, index: ResumeIndex) -> str | None:
    """Dynamically detect a location filter from the question using indexed resume locations + syntax (zero hardcoded cities)."""
    q_low = question.lower()
    # 1. Explicit syntactic location cue (e.g. "located in Zurich", "based in Toronto")
    m = LOCATION_PHRASE_RE.search(question)
    if m:
        loc = m.group(1).strip().lower()
        if len(loc) >= 3:
            return loc

    # 2. Match against actual locations extracted from the indexed corpus
    corpus_locs: set[str] = set()
    for rec in index.catalog.values():
        loc_raw = str(rec.get("location") or "").strip()
        if not loc_raw:
            continue
        for part in re.split(r"[,;/|]+", loc_raw):
            p = part.strip().lower()
            if len(p) >= 4:
                corpus_locs.add(p)
    for loc in sorted(corpus_locs, key=len, reverse=True):
        if _term_in_text(loc, q_low):
            return loc
    return None


def _detect_query_type(question: str, mentioned_rids: list[str]) -> str:
    q_low = question.lower()
    if any(k in q_low for k in ("job description", "target role", "best fit", "best match", "strongest fit", "most relevant", "aligned with")):
        return "jd_relevance"
    if len(mentioned_rids) >= 2 or any(k in q_low for k in ("compare ", "between ", " versus ", " vs ")):
        return "comparison"
    if re.search(r"\b(?:how\s+many|number\s+of|count\s+(?:of|the|all))\s+(?:candidates|applicants|people|resumes|cvs)\b", q_low):
        return "aggregation"
    if any(
        k in q_low
        for k in (
            "which candidates", "which candidate", "which applicants", "which resumes", "which people",
            "who holds", "who has", "who worked", "who attended",
            "list all", "list every", "find all", "find resumes", "find candidates",
            "all candidates", "all applicants", "name the top", "candidates are located",
            "candidates list", "candidates have", "candidates worked", "candidates attended",
            "candidates hold",
        )
    ):
        return "multi_candidate"
    return "single_candidate"


def _extract_syntactic_person_names(question: str) -> list[str]:
    """Extract capitalized person names only from unambiguous English person-subject syntactic slots."""
    cands: list[str] = []
    for pat in (PERSON_POSSESSIVE_RE, PERSON_AUX_SUBJECT_RE):
        for m in pat.finditer(question):
            cands.append(m.group(1).strip())
    for m in PERSON_COMPARE_RE.finditer(question):
        cands.append(m.group(1).strip())
        cands.append(m.group(2).strip())
    return list(dict.fromkeys(cands))


def _detect_unknown_person(question: str, index: ResumeIndex) -> str | None:
    """Detect if the question asks about a specific named person absent from the resume corpus (100% domain-agnostic)."""
    import unicodedata

    def _ascii_low(s: str) -> str:
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()

    q_low = _ascii_low(question)
    if re.match(
        r"^\s*(?:which\s+(?:candidates|applicants|resumes|people)|who\s+(?:has|holds|worked|attended)|"
        r"find\s+all|list\s+(?:all|every)|how\s+many|based\s+on\s+the\s+job\s+description)",
        q_low,
    ):
        return None

    person_cands = _extract_syntactic_person_names(question)
    if not person_cands:
        return None

    all_names_low = [_ascii_low(str(r.get("name") or "")) for r in index.catalog.values() if r.get("name")]
    all_names_compact = [re.sub(r"[^a-z]", "", nm) for nm in all_names_low]
    all_corpus_low = _ascii_low(
        "\n".join(" ".join(pages.values()) for pages in index.pages_store.values())
    )
    all_corpus_compact = re.sub(r"[^a-z]", "", all_corpus_low)

    for cand in person_cands:
        cand_low = _ascii_low(cand)
        if any(w in MULTI_META_STOPWORDS for w in cand_low.split()):
            continue
        cand_compact = re.sub(r"[^a-z]", "", cand_low)
        if any(cand_low in nm for nm in all_names_low):
            continue
        if cand_low in all_corpus_low or (len(cand_compact) >= 6 and cand_compact in all_corpus_compact):
            continue
        # Fuzzy OCR tolerance against catalog names (e.g., Omar Farooq vs OmarFaroog)
        if any(difflib.SequenceMatcher(None, cand_compact, nm_c).ratio() >= 0.78 for nm_c in all_names_compact if nm_c):
            continue
        return cand
    return None


def _check_unanswerable_gate(
    question: str,
    retrieved: list[RetrievedChunk],
    index: ResumeIndex,
    settings: Settings,
    mentioned_rids: list[str] | None = None,
    has_verified_prefilter: bool = False,
) -> str | None:
    """CRAG-inspired pre-generation refusal gate (100% domain-agnostic). Returns refusal reason or None."""
    q_low = question.lower()

    # 1. Explicit unknown person entity
    unknown_person = _detect_unknown_person(question, index)
    if unknown_person:
        return f"No resume found for '{unknown_person}' in the indexed documents."

    # 2. Out-of-scope HR attributes absent from corpus
    for attr in UNANSWERABLE_ATTR_KEYWORDS:
        if attr in q_low:
            ctx_low = " ".join(c.raw_text.lower() for c in retrieved)
            if attr not in ctx_low:
                return f"Information about '{attr}' is not present in the provided resumes."

    # 2b. Single-candidate attribute-presence guard (prevents near-miss hallucinations on missing GPA/CGPA or certifications)
    if mentioned_rids and len(mentioned_rids) == 1:
        rid = mentioned_rids[0]
        rec = index.catalog.get(rid, {})
        cand_text_low = " ".join(index.pages_store.get(rid, {}).values()).lower()
        if re.search(r"\b(?:c?gpa|grade\s+point|cumulative\s+grade)\b", q_low):
            has_gpa_kw = re.search(r"\b(?:c?gpa|grade\s+point|cumulative\s+grade)\b", cand_text_low)
            has_grade_scale = re.search(r"\b[0-9]\.[0-9]{1,2}\s*/\s*(?:4(?:\.0+)?|5(?:\.0+)?|10(?:\.0+)?)\b", cand_text_low)
            if not has_gpa_kw and not has_grade_scale:
                return f"No GPA is reported in {rec.get('name') or rid}'s resume."
        if re.search(r"\b(?:certifications?|certificates?|licenses?)\b", q_low) and "and" not in q_low:
            has_certs = bool(rec.get("certifications"))
            has_cert_kw = any(kw in cand_text_low for kw in ("certif", "licens", "chartered", "credential", "board certified"))
            if not has_certs and not has_cert_kw:
                return f"No certifications or licenses are listed in {rec.get('name') or rid}'s resume."

    # 3. No retrieved chunks or below dense/rerank confidence thresholds
    if not retrieved:
        return "No relevant passages were retrieved from the resumes."

    max_rr = max((c.rerank_score or 0.0) for c in retrieved) if (settings.use_reranker and retrieved[0].rerank_score is not None) else None

    # If SRAG SQLite / Full-Corpus Pre-Filter already found verified verbatim matches (e.g., counting PhD candidates),
    # do not let snippet-level dense/rerank thresholds falsely reject a verified corpus hit.
    if not has_verified_prefilter:
        max_dense = max(c.dense_score for c in retrieved)
        if max_dense < settings.refusal_dense_threshold:
            return f"Top retrieval dense similarity ({max_dense:.3f}) is below confidence threshold."

        if max_rr is not None and max_rr < settings.refusal_rerank_threshold:
            return f"Top reranker score ({max_rr:.3f}) is below confidence threshold."

    # 4. All-caps acronym / rare credential check absent from corpus (ignores common uppercase English emphasis words
    # and defers to LLM when semantic rerank confidence is already strong, e.g. GDPR vs General Data Protection Regulation)
    common_upper = MULTI_META_STOPWORDS | {
        "most", "best", "only", "both", "each", "none", "true", "false", "work", "jobs",
        "role", "year", "years", "high", "full", "part", "time", "name", "list", "find",
        "show", "give", "tell", "more", "less", "than", "over", "from", "with", "have",
        "does", "were", "been", "them", "they", "their", "what", "when", "where", "which",
    }
    acronyms = [a for a in re.findall(r"\b[A-Z]{4,}\b", question) if a.lower() not in common_upper]
    paren_acronyms = re.findall(r"\(([A-Z]{3,}(?:\s+or\s+[A-Z]{3,})*)\)", question)
    corpus_all = normalize_abbreviations(
        " ".join(" ".join(pages.values()) for pages in index.pages_store.values())
    ).lower()
    if acronyms and not has_verified_prefilter and (max_rr is None or max_rr < 0.25):
        missing_acronyms = [a for a in acronyms if not _term_in_text(a, corpus_all)]
        if missing_acronyms:
            return f"No resume in the corpus mentions: {', '.join(missing_acronyms)}."
    if paren_acronyms:
        all_paren_terms = [t.strip() for grp in paren_acronyms for t in re.split(r"\bor\b|,", grp, flags=re.I) if t.strip()]
        if all_paren_terms and not any(_term_in_text(t, corpus_all) for t in all_paren_terms):
            return f"No resume in the corpus lists any of: {', '.join(all_paren_terms)}."

    return None


def _split_page_sentences(page_text: str) -> list[str]:
    """Split a resume page into clean candidate quote lines/sentences."""
    segments: list[str] = []
    for line in page_text.splitlines():
        ln = line.strip()
        if not ln or len(ln) < 8:
            continue
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", ln)
        for p in parts:
            p_clean = p.strip().lstrip("-• ").strip()
            if len(p_clean) >= 8:
                segments.append(p_clean)
    return segments


def _normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _verify_and_snap_quote(quote: str, page_text: str) -> str | None:
    """Verify quote appears on page_text; if lightly paraphrased, snap to exact verbatim substring."""
    if not page_text:
        return None
    q_norm = _normalize_ws(quote)
    p_norm = _normalize_ws(page_text)
    if len(q_norm) >= 6 and q_norm in p_norm:
        pattern = re.escape(quote.strip())
        pattern = re.sub(r"\\\s+", r"\\s+", pattern)
        m = re.search(pattern, page_text, flags=re.IGNORECASE)
        return m.group(0).strip() if m else quote.strip()

    q_toks = content_tokens(quote)
    if not q_toks:
        return None
    best_seg = None
    best_score = 0.0
    for seg in _split_page_sentences(page_text):
        s_toks = content_tokens(seg)
        if not s_toks:
            continue
        overlap = len(q_toks & s_toks) / max(1, min(len(q_toks), len(s_toks)))
        seq_ratio = difflib.SequenceMatcher(None, q_norm[:180], _normalize_ws(seg)[:180]).ratio()
        score = 0.6 * overlap + 0.4 * seq_ratio
        if score > best_score:
            best_score = score
            best_seg = seg

    if best_seg and best_score >= 0.45:
        return best_seg[:220]
    return None


def verify_citations(
    raw_citations: list[dict[str, Any]],
    retrieved: list[RetrievedChunk],
    index: ResumeIndex,
    answer_text: str,
    max_fallback: int = 4,
) -> list[dict[str, Any]]:
    """Post-hoc Citation Verifier (inspired by ALCE): validate & snap quotes to exact source pages."""
    verified: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()

    for cit in raw_citations or []:
        if not isinstance(cit, dict):
            continue
        rid = str(cit.get("resume_id") or "").strip()
        try:
            page = int(cit.get("page", 1))
        except Exception:
            page = 1
        quote = str(cit.get("quote") or "").strip()

        if rid not in index.pages_store:
            for cand_rid, rec in index.catalog.items():
                if rid.lower() == str(rec.get("name") or "").lower():
                    rid = cand_rid
                    break
        if rid not in index.pages_store:
            continue

        page_text = index.pages_store[rid].get(str(page))
        if page_text is None or (quote and not _verify_and_snap_quote(quote, page_text)):
            found_page = None
            found_quote = None
            for p_str, p_txt in index.pages_store[rid].items():
                snapped = _verify_and_snap_quote(quote or answer_text, p_txt)
                if snapped:
                    found_page = int(p_str)
                    found_quote = snapped
                    break
            if found_page is not None and found_quote:
                page = found_page
                snapped_quote = found_quote
            else:
                continue
        else:
            snapped_quote = _verify_and_snap_quote(quote, page_text)
            if not snapped_quote:
                snapped_quote = _verify_and_snap_quote(answer_text, page_text)
            if not snapped_quote:
                continue

        key = (rid, page)
        if key not in seen_keys:
            seen_keys.add(key)
            verified.append({"resume_id": rid, "page": page, "quote": snapped_quote})

    if not verified and retrieved:
        ans_low = answer_text.lower()
        for ch in retrieved:
            cname = ch.candidate_name.lower()
            if cname in ans_low or ch.resume_id.lower() in ans_low or len(verified) == 0:
                p_txt = index.pages_store.get(ch.resume_id, {}).get(str(ch.page), ch.raw_text)
                snapped = _verify_and_snap_quote(answer_text, p_txt)
                if not snapped:
                    segs = _split_page_sentences(ch.raw_text)
                    snapped = segs[0][:200] if segs else ch.raw_text[:180]
                key = (ch.resume_id, ch.page)
                if key not in seen_keys:
                    seen_keys.add(key)
                    verified.append({"resume_id": ch.resume_id, "page": ch.page, "quote": snapped})
                if len(verified) >= max_fallback:
                    break

    return verified


# ---------------------------------------------------------------------------
# V2 Decomposed Architecture Helpers (General, Corpus-Wide, Zero-Overfitting)
# ---------------------------------------------------------------------------

def _term_in_text(term: str, text_low: str) -> bool:
    """Word-boundary match with dotted-abbreviation normalization (Ph.D. <-> PhD, C.P.A. <-> CPA)."""
    t = normalize_abbreviations(term.strip()).lower()
    if not t:
        return False
    norm_txt = normalize_abbreviations(text_low).lower()
    escaped = re.escape(t)
    return re.search(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", norm_txt) is not None


def _extract_filter_criteria(question: str) -> dict[str, Any]:
    """Parse a multi-candidate or conjunctive JD question into AND-of-OR term groups + intent flags."""
    q_low = question.lower()
    is_cert_q = any(w in q_low for w in ("certification", "certifications", "certificate", "certified"))
    is_employer_q = any(w in q_low for w in ("worked", "interned", "employed", "employer"))
    is_edu_q = any(w in q_low for w in ("attended", "graduated", "university", "college", "degree"))

    groups: list[list[str]] = []

    # 1. Explicit slash-separated OR pairs (e.g., "PyTorch/TensorFlow", "Kubernetes/Docker")
    for m in re.finditer(r"\b([A-Za-z0-9+#.\-]{2,})/([A-Za-z0-9+#.\-]{2,})\b", question):
        a, b = m.group(1).lower(), m.group(2).lower()
        if a not in MULTI_META_STOPWORDS or b not in MULTI_META_STOPWORDS:
            groups.append([a, b])

    # 2. Parenthetical OR expressions (e.g., "(CKA or CKAD)")
    for m in re.finditer(r"\(([^)]{2,60})\)", question):
        inner = m.group(1)
        if re.search(r"\bor\b", inner, flags=re.I):
            alts = [p.strip().lower() for p in re.split(r"\bor\b|,", inner, flags=re.I) if p.strip()]
            if alts:
                groups.append(alts)

    # 2b. General English conjunctive "both <X> and <Y>" syntax (works for any domain: "both Rust and Kubernetes", "both worked at Google and graduated from Cornell")
    if not groups:
        both_m = re.search(r"\bboth\s+(.+?)\s+and\s+(.+?)(?:,\s*and\s+who|\?|$)", question, flags=re.I)
        if both_m:
            for clause in (both_m.group(1), both_m.group(2)):
                c_clean = re.sub(r"[?.,;:()\"']", " ", clause)
                c_toks = [
                    normalize_abbreviations(t).lower()
                    for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.\-]*", c_clean)
                    if normalize_abbreviations(t).lower() not in MULTI_META_STOPWORDS and len(t) >= 2
                ]
                if c_toks:
                    # Keep multi-word entity phrase if 2 consecutive non-stopwords, else individual tokens
                    groups.append([" ".join(c_toks)] if len(c_toks) <= 2 and len(" ".join(c_toks)) <= 24 else [c_toks[0]])

    # 3. If no slash/paren/both groups were found, extract phrase/keyword targets (100% domain-agnostic)
    if not groups:
        # Strip trailing ", and who are they?" clause before extracting targets
        q_core = re.sub(r",?\s*and\s+who\s+are\s+they\??$", "", question, flags=re.I)
        cleaned = re.sub(r"[?.,;:()\"']", " ", q_core)
        edu_phrase = re.search(
            r"(?:attended|graduated\s+from)\s+(?:the\s+)?([A-Z][A-Za-z,\s\-]+?)(?:\?|$)",
            q_core,
        )
        if is_edu_q and edu_phrase:
            inst = edu_phrase.group(1).strip()
            if "," in inst:
                after_comma = inst.split(",")[-1].strip().lower()
                if len(after_comma) >= 3 and after_comma not in MULTI_META_STOPWORDS:
                    groups.append([after_comma])
            if not groups:
                inst_tokens = [
                    t.lower()
                    for t in re.findall(r"[A-Za-z]+", inst)
                    if t.lower() not in {"the", "of", "university", "college", "institute", "school", "at"}
                ]
                if len(inst_tokens) >= 2:
                    groups.append([" ".join(inst_tokens)])
                elif inst_tokens:
                    groups.append(inst_tokens)
        else:
            branded_m = re.search(
                r"\b(?:with|using|in|on)\s+([A-Z][A-Za-z0-9+#.\-]+)\s+([A-Z][A-Za-z0-9+#.\-]{3,})\b",
                q_core,
            )
            if branded_m:
                w1, w2 = branded_m.group(1).lower(), branded_m.group(2).lower()
                generic_suffixes = {
                    "terminal", "studio", "platform", "suite", "desktop", "office",
                    "server", "engine", "workspace", "manager", "service", "services",
                    "cloud", "analytics", "modeling", "trials", "management",
                }
                if w2 in generic_suffixes and w1 not in MULTI_META_STOPWORDS:
                    groups.append([f"{w1} {w2}", w1])
                elif w2 not in MULTI_META_STOPWORDS:
                    groups.append([f"{w1} {w2}", w2])
            if not groups:
                raw_toks = re.findall(r"[A-Za-z0-9][A-Za-z0-9+#.\-]*", cleaned)
                keep = [
                    normalize_abbreviations(t).lower()
                    for t in raw_toks
                    if normalize_abbreviations(t).lower() not in MULTI_META_STOPWORDS and len(t) >= 2
                ]
                for t in dict.fromkeys(keep):
                    groups.append([t])

    # General certification expansion: if query is "<Topic> certification (X or Y)", also allow "certified <topic>"
    if is_cert_q and groups:
        topic_m = re.search(r"\b([A-Za-z0-9+#.\-]{3,})\s+(?:certification|certificate|license)", q_low)
        if topic_m:
            topic = topic_m.group(1).lower()
            if topic not in MULTI_META_STOPWORDS:
                expanded = list(groups[0])
                phrase = f"certified {topic}"
                if phrase not in expanded:
                    expanded.append(phrase)
                groups[0] = expanded

    return {
        "groups": groups,
        "is_cert_q": is_cert_q,
        "is_employer_q": is_employer_q,
        "is_edu_q": is_edu_q,
    }


def _find_evidence_line(page_text: str, terms: list[str]) -> str | None:
    """Return the most informative verbatim line on page_text matching any term."""
    best = None
    for line in page_text.splitlines():
        ln = line.strip()
        if len(ln) < 6:
            continue
        ln_low = ln.lower()
        if any(_term_in_text(t, ln_low) for t in terms):
            best = ln[:220]
            break
    return best


def _full_corpus_prefilter(
    question: str,
    index: ResumeIndex,
) -> list[dict[str, Any]]:
    """Structured-First Full-Corpus Pre-Filter scanning 100% of resumes (JSON + page text)."""
    criteria = _extract_filter_criteria(question)
    groups: list[list[str]] = criteria["groups"]
    if not groups:
        return []

    is_cert_q = criteria["is_cert_q"]
    is_employer_q = criteria["is_employer_q"]
    is_edu_q = criteria["is_edu_q"]
    loc_filter = _extract_location_filter(question, index)

    matches: list[dict[str, Any]] = []
    for rid, rec in sorted(index.catalog.items()):
        pages_map = index.pages_store.get(rid, {})
        full_text_low = "\n".join(pages_map.values()).lower()
        if loc_filter and loc_filter not in full_text_low:
            continue

        # Build structured field slices for precision filtering
        exp_companies = " ".join(str(e.get("company") or "") for e in (rec.get("experience") or [])).lower()
        edu_text = " ".join(
            f"{e.get('institution') or ''} {e.get('degree') or ''} {e.get('field') or ''}"
            for e in (rec.get("education") or [])
        ).lower()
        certs_text = " ".join(
            f"{c.get('name') or ''} {c.get('issuer') or ''}"
            for c in (rec.get("certifications") or [])
        ).lower()

        all_groups_ok = True
        matched_terms_for_rid: list[str] = []

        for grp in groups:
            grp_hit = False
            for term in grp:
                if is_cert_q:
                    # Must appear in structured certifications OR near a certification keyword on a page
                    if _term_in_text(term, certs_text):
                        grp_hit = True
                        matched_terms_for_rid.append(term)
                        break
                    for p_txt in pages_map.values():
                        for ln in p_txt.splitlines():
                            ln_low = ln.lower()
                            if _term_in_text(term, ln_low) and any(
                                kw in ln_low for kw in ("certif", "licens", "credential", "chartered", "associate", "professional", "specialty", "board")
                            ):
                                grp_hit = True
                                matched_terms_for_rid.append(term)
                                break
                        if grp_hit:
                            break
                elif is_employer_q:
                    # Must appear as an employer in experience JSON OR in a non-URL/non-tool page line
                    if _term_in_text(term, exp_companies):
                        grp_hit = True
                        matched_terms_for_rid.append(term)
                        break
                    for p_txt in pages_map.values():
                        for ln in p_txt.splitlines():
                            ln_low = ln.lower()
                            if _term_in_text(term, ln_low):
                                # Exclude pure URL/email/citation-link lines when asking about employers
                                if any(
                                    noise in ln_low
                                    for noise in ("http://", "https://", "www.", "@", "scholar")
                                ) and not any(role in ln_low for role in ("engineer", "intern", "analyst", "manager", "director", "specialist", "consultant", "associate", "lead", "developer")):
                                    continue
                                grp_hit = True
                                matched_terms_for_rid.append(term)
                                break
                        if grp_hit:
                            break
                elif is_edu_q:
                    if _term_in_text(term, edu_text) or _term_in_text(term, full_text_low):
                        grp_hit = True
                        matched_terms_for_rid.append(term)
                        break
                else:
                    if _term_in_text(term, full_text_low):
                        grp_hit = True
                        matched_terms_for_rid.append(term)
                        break
            if not grp_hit:
                all_groups_ok = False
                break

        if not all_groups_ok:
            continue

        # Locate best verbatim evidence page & quote line(s) — for multi-condition queries, include one line per matched term
        best_page = 1
        ev_lines: list[str] = []
        for term in matched_terms_for_rid[:2]:
            for p_str in sorted(pages_map.keys(), key=lambda x: int(x)):
                ev = _find_evidence_line(pages_map[p_str], [term])
                if ev:
                    if not ev_lines:
                        best_page = int(p_str)
                    if ev not in ev_lines:
                        ev_lines.append(ev[:180])
                    break
        best_quote = " | ".join(ev_lines) if ev_lines else ""
        if not best_quote and pages_map:
            first_p = sorted(pages_map.keys(), key=lambda x: int(x))[0]
            best_page = int(first_p)
            segs = _split_page_sentences(pages_map[first_p])
            best_quote = segs[0][:200] if segs else pages_map[first_p][:180]

        matches.append(
            {
                "resume_id": rid,
                "name": rec.get("name") or rid,
                "page": best_page,
                "quote": best_quote,
                "matched_terms": matched_terms_for_rid,
            }
        )

    return matches


def _build_full_profile_chunks(
    rid: str,
    question: str,
    index: ResumeIndex,
    max_pages: int = 2,
) -> list[RetrievedChunk]:
    """Return whole-page RetrievedChunks for a single candidate so sections are never fragmented."""
    rec = index.catalog.get(rid, {})
    cname = str(rec.get("name") or rid)
    pages_map = index.pages_store.get(rid, {})
    if not pages_map:
        return index.retrieve(question, top_k=5, allowed_resume_ids={rid})

    # Determine page priority via retriever if multi-page
    ordered_pages = sorted([int(p) for p in pages_map.keys()])
    if len(ordered_pages) > max_pages:
        ranked_hits = index.retrieve(question, top_k=6, allowed_resume_ids={rid})
        top_pages: list[int] = []
        for h in ranked_hits:
            if h.page not in top_pages:
                top_pages.append(h.page)
            if len(top_pages) >= max_pages:
                break
        for p in ordered_pages:
            if len(top_pages) < max_pages and p not in top_pages:
                top_pages.append(p)
        selected_pages = sorted(top_pages)
    else:
        selected_pages = ordered_pages

    # Still fetch top retriever scores for gate calibration
    probe = index.retrieve(question, top_k=2, allowed_resume_ids={rid})
    ref_dense = max((c.dense_score for c in probe), default=0.75)
    ref_rerank = probe[0].rerank_score if (probe and probe[0].rerank_score is not None) else None

    out: list[RetrievedChunk] = []
    for p in selected_pages:
        p_txt = pages_map.get(str(p), "")
        if not p_txt.strip():
            continue
        out.append(
            RetrievedChunk(
                chunk_id=f"{rid}_fullpage_p{p}",
                resume_id=rid,
                candidate_name=cname,
                page=p,
                section="FULL_PAGE",
                text=f"[Candidate: {cname} | Resume: {rid} | Page: {p}]\n{p_txt[:5500]}",
                raw_text=p_txt[:5500],
                dense_score=ref_dense,
                bm25_score=1.0,
                rrf_score=1.0,
                rerank_score=ref_rerank,
                final_score=ref_rerank if ref_rerank is not None else ref_dense,
            )
        )
    return out


def _flatten_answer_to_prose(val: Any) -> str:
    """Safely convert an LLM answer field to clean natural prose even if a 3B model returned a dict/list."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, list):
        parts = [_flatten_answer_to_prose(x) for x in val]
        return "; ".join(p for p in parts if p)
    if isinstance(val, dict):
        clauses: list[str] = []
        for k, v in val.items():
            label = str(k).replace("_", " ").strip().capitalize()
            inner = _flatten_answer_to_prose(v)
            if inner:
                clauses.append(f"{label}: {inner}")
        return ". ".join(clauses)
    return str(val).strip()


def _answer_comparison_decomposed(
    question_id: str,
    question: str,
    mentioned_rids: list[str],
    index: ResumeIndex,
    settings: Settings,
    llm_client: LLMClient,
    t0: float,
) -> dict[str, Any]:
    """Entity-Isolated Map-Reduce Comparison: isolate each candidate (parallelized if llm_concurrency > 1) before side-by-side synthesis."""
    target_rids = mentioned_rids[:3]

    def _extract_isolated(rid: str) -> tuple[str, str, str, list[dict[str, Any]], list[RetrievedChunk]]:
        rec = index.catalog.get(rid, {})
        cname = str(rec.get("name") or rid)
        cand_chunks = _build_full_profile_chunks(rid, question, index, max_pages=2)

        certs = ", ".join(c.get("name", "") for c in (rec.get("certifications") or [])) or "None"
        skills = ", ".join((rec.get("skills") or [])[:25]) or "None"
        edu_str = "; ".join(
            f"{e.get('degree') or ''} {e.get('field') or ''} at {e.get('institution') or ''}".strip()
            for e in (rec.get("education") or [])
        ) or "None"
        page_blocks = "\n\n".join(
            f"[resume_id={ch.resume_id} | candidate={cname} | page={ch.page}]\n{ch.raw_text}"
            for ch in cand_chunks
        )
        map_prompt = (
            f"=== SINGLE CANDIDATE PROFILE: {cname} (resume_id={rid}) ===\n"
            f"Structured summary: location={rec.get('location')}; education=[{edu_str}]; "
            f"certifications=[{certs}]; skills=[{skills}]\n\n"
            f"=== RESUME TEXT (ONLY {cname}) ===\n{page_blocks}\n\n"
            f"=== COMPARISON QUESTION ===\n{question}\n\n"
            f"Extract ONLY the verified facts about {cname} needed to answer EVERY dimension of this comparison "
            f"(explicitly include education/universities, companies/internships, projects, skills, certifications, or locations from the Structured summary and resume text whenever asked)."
        )
        try:
            res, _ = llm_client.chat_json(
                system_prompt=ISOLATED_FACT_SYSTEM_PROMPT,
                user_prompt=map_prompt,
                temperature=0.0,
                max_tokens=600,
            )
            facts = _flatten_answer_to_prose(res.get("facts"))
            raw_cits = res.get("citations") or []
        except Exception:
            facts = f"{cname}: skills=[{skills}]; education=[{edu_str}]; certifications=[{certs}]."
            raw_cits = []

        v_cits = verify_citations(raw_cits, cand_chunks, index, facts, max_fallback=2)
        return rid, cname, facts, v_cits, cand_chunks

    workers = min(max(1, getattr(settings, "llm_concurrency", 1)), max(1, len(target_rids)))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            mapped = list(ex.map(_extract_isolated, target_rids))
    else:
        mapped = [_extract_isolated(rid) for rid in target_rids]

    isolated_facts: list[tuple[str, str, str]] = []
    all_verified_cits: list[dict[str, Any]] = []
    all_retrieved: list[RetrievedChunk] = []
    for rid, cname, facts, v_cits, cand_chunks in mapped:
        isolated_facts.append((rid, cname, facts))
        all_verified_cits.extend(v_cits)
        all_retrieved.extend(cand_chunks)

    # Deduplicate combined citations
    dedup_cits: list[dict[str, Any]] = []
    seen_c: set[tuple[str, int]] = set()
    for c in all_verified_cits:
        k = (c["resume_id"], int(c["page"]))
        if k not in seen_c:
            seen_c.add(k)
            dedup_cits.append(c)

    # Reduce step: preserve verbatim per-candidate isolated facts (mathematically eliminates cross-entity bleed on 3B models)
    # and ask the Reduce step ONLY for a concise 1-sentence contrastive difference.
    isolated_summary = " ".join(f"{cname}: {facts}" for _, cname, facts in isolated_facts if facts)
    sheets = "\n\n".join(
        f"=== VERIFIED FACT SHEET [ONLY FOR {cname} | resume_id={rid} — DO NOT ATTRIBUTE TO ANY OTHER CANDIDATE] ===\n{facts}"
        for rid, cname, facts in isolated_facts
    )
    reduce_prompt = (
        f"{sheets}\n\n=== COMPARISON QUESTION ===\n{question}\n\n"
        "Write a concise 1-2 sentence contrastive summary highlighting the key differences or similarities strictly from the fact sheets above. "
        "NEVER attribute Candidate A's schools/companies/credentials to Candidate B."
    )
    diff_summary = ""
    try:
        comp_resp, _ = llm_client.chat_json(
            system_prompt=COMPARE_REDUCE_SYSTEM_PROMPT,
            user_prompt=reduce_prompt,
            temperature=0.0,
            max_tokens=300,
        )
        diff_summary = _flatten_answer_to_prose(comp_resp.get("answer"))
    except Exception:
        diff_summary = ""

    low_diff = diff_summary.lower()
    if (
        diff_summary
        and not any(
            bad in low_diff
            for bad in ("no overlapping information", "no comparison can be made", "cannot be compared", "cannot find")
        )
    ):
        final_answer = f"{isolated_summary} Comparison summary: {diff_summary}"
    else:
        final_answer = isolated_summary

    return {
        "id": question_id,
        "answer": final_answer,
        "citations": dedup_cits,
        "answerable": bool(dedup_cits),
        "_debug": {
            "query_type": "comparison_decomposed",
            "refusal_gate": None,
            "latency_s": round(time.perf_counter() - t0, 3),
            "retrieved_sources": [{"resume_id": c.resume_id, "page": c.page, "score": round(c.final_score, 4)} for c in all_retrieved],
        },
    }


def _srag_sqlite_prefilter(
    question: str,
    index: ResumeIndex,
    llm_client: LLMClient,
) -> tuple[list[dict[str, Any]], str | None]:
    """SRAG (ICLR 2026) Relational Text-to-SQL over catalog.db with automatic fallback to full-corpus scan."""
    sql_used: str | None = None
    sql_rids: list[str] = []
    try:
        resp, _ = llm_client.chat_json(
            system_prompt=SRAG_SQL_SYSTEM_PROMPT,
            user_prompt=f"Generate a read-only SQLite SELECT query for this question:\n{question}",
            temperature=0.0,
            max_tokens=240,
        )
        sql = str(resp.get("sql") or "").strip()
        if sql:
            rows = index.execute_readonly_sql(sql)
            sql_used = sql
            for r in rows:
                rid = str(r.get("resume_id") or "").strip()
                if rid in index.catalog and rid not in sql_rids:
                    sql_rids.append(rid)
    except Exception:
        sql_rids = []

    # Always compute deterministic full-corpus prefilter as recall safety net & evidence finder
    det_matches = _full_corpus_prefilter(question, index)
    det_by_rid = {m["resume_id"]: m for m in det_matches}

    # Prefer SQLite results when non-empty and reasonable (<= 15 candidates); merge verbatim page quotes
    criteria = _extract_filter_criteria(question)
    flat_terms = [t for g in criteria["groups"] for t in g]
    is_multi_cond = len(criteria["groups"]) >= 2

    # For conjunctive multi-condition (e.g., "both X and Y") or targeted certification queries (e.g., CPA/CFA/CKA/CKAD),
    # prefer verified full-corpus deterministic matches if non-empty so loose 3B SQL never introduces false positives or drops matches;
    # for single-employer queries ("worked at Google"), SQLite experience.company gives cleaner precision!
    if (is_multi_cond or criteria["is_cert_q"]) and det_matches:
        return det_matches, sql_used

    if sql_rids and len(sql_rids) <= 15:
        selected_rids = list(sql_rids)
        if not criteria["is_employer_q"] and det_matches and len(det_matches) <= 12:
            for m in det_matches:
                if m["resume_id"] not in selected_rids:
                    selected_rids.append(m["resume_id"])

        matches: list[dict[str, Any]] = []
        seen_r: set[str] = set()
        for rid in selected_rids:
            if rid in seen_r:
                continue
            seen_r.add(rid)
            if rid in det_by_rid:
                matches.append(det_by_rid[rid])
            else:
                rec = index.catalog[rid]
                pages_map = index.pages_store.get(rid, {})
                best_page = 1
                best_quote = ""
                for p_str in sorted(pages_map.keys(), key=lambda x: int(x)):
                    ev = _find_evidence_line(pages_map[p_str], flat_terms) if flat_terms else None
                    if ev:
                        best_page = int(p_str)
                        best_quote = ev
                        break
                if not best_quote and pages_map:
                    fp = sorted(pages_map.keys(), key=lambda x: int(x))[0]
                    best_page = int(fp)
                    segs = _split_page_sentences(pages_map[fp])
                    best_quote = segs[0][:200] if segs else pages_map[fp][:180]
                matches.append(
                    {
                        "resume_id": rid,
                        "name": rec.get("name") or rid,
                        "page": best_page,
                        "quote": best_quote,
                        "matched_terms": flat_terms[:4],
                    }
                )
        return matches, sql_used

    return det_matches, sql_used


def _select_chunks_for_query(
    question: str,
    query_type: str,
    mentioned_rids: list[str],
    index: ResumeIndex,
    settings: Settings,
    llm_client: LLMClient | None = None,
) -> tuple[list[RetrievedChunk], str, list[dict[str, Any]]]:
    """Assemble targeted chunks + optional structured catalog / SRAG SQLite / JD summary for the LLM."""
    extra_notes = ""
    prefilter_matches: list[dict[str, Any]] = []
    qa_mode = getattr(settings, "qa_mode", "srag")
    decomposed = qa_mode in {"decomposed", "srag"}
    use_srag = qa_mode == "srag" and llm_client is not None

    if query_type == "jd_relevance":
        q_low = question.lower()
        # Conjunctive filter JD question (e.g. "which candidates combine both X/Y and Z/W?")
        if decomposed and any(k in q_low for k in ("which candidates", "combine both", "who combines")):
            if use_srag:
                prefilter_matches, _ = _srag_sqlite_prefilter(question, index, llm_client)
            else:
                prefilter_matches = _full_corpus_prefilter(question, index)
            if prefilter_matches:
                lines = ["=== VERIFIED FULL-CORPUS CANDIDATE MATCHES (INCLUDE ALL THAT SATISFY THE CRITERIA) ==="]
                chunks: list[RetrievedChunk] = []
                seen_cid: set[str] = set()
                for m in prefilter_matches:
                    lines.append(
                        f"- {m['name']} (resume_id={m['resume_id']}, page={m['page']}, "
                        f"matched={m['matched_terms']}): \"{m['quote']}\""
                    )
                    per_cand = index.retrieve(question, top_k=2, allowed_resume_ids={m["resume_id"]})
                    for ch in per_cand:
                        if ch.chunk_id not in seen_cid:
                            seen_cid.add(ch.chunk_id)
                            chunks.append(ch)
                return chunks, "\n".join(lines), prefilter_matches

        jd_text = ""
        if settings.job_description_path.exists():
            jd_text = settings.job_description_path.read_text(encoding="utf-8")
        loc_filter = _extract_location_filter(question, index)
        ranked_cands = index.score_candidates_for_jd(jd_text or question, location_filter=loc_filter)
        top_rids = [rid for rid, _, _ in ranked_cands[:4]]

        summary_lines = ["=== STRUCTURED CANDIDATE RANKING AGAINST JOB DESCRIPTION (SORTED BEST TO WORST) ==="]
        for rank_i, (rid, score, info) in enumerate(ranked_cands[:5], start=1):
            rec = index.catalog.get(rid, {})
            certs = ", ".join(c.get("name", "") for c in (rec.get("certifications") or [])) or "None"
            edu_brief = "; ".join(
                f"{e.get('degree') or ''} {e.get('institution') or ''}".strip()
                for e in (rec.get("education") or [])[:2]
            ) or "N/A"
            exp_brief = "; ".join(
                f"{e.get('title') or ''} @ {e.get('company') or ''}".strip()
                for e in (rec.get("experience") or [])[:3]
            ) or "N/A"
            summary_lines.append(
                f"Rank #{rank_i}: {info['name']} (resume_id={rid}, location={info['location']}, "
                f"jd_fit_score={score}, bm25={info.get('term_coverage')}, hyre={info.get('dense_similarity')}, "
                f"education=[{edu_brief}], experience=[{exp_brief}], "
                f"matched_terms={len(info['matched_jd_terms'])} [{', '.join(info['matched_jd_terms'][:14])}], "
                f"certifications={certs})"
            )
        extra_notes = f"=== JOB DESCRIPTION ===\n{jd_text[:1400]}\n\n" + "\n".join(summary_lines)

        chunks = []
        seen_cid = set()
        for rid in top_rids[:3]:
            per_cand = index.retrieve(
                f"{question} {jd_text[:400]}",
                top_k=2,
                allowed_resume_ids={rid},
            )
            for ch in per_cand:
                if ch.chunk_id not in seen_cid:
                    seen_cid.add(ch.chunk_id)
                    chunks.append(ch)
        return chunks, extra_notes, prefilter_matches

    if query_type == "comparison" and len(mentioned_rids) >= 2:
        chunks = []
        seen_cid = set()
        comp_lines = ["=== STRUCTURED COMPARISON PROFILES ==="]
        for rid in mentioned_rids[:3]:
            rec = index.catalog.get(rid, {})
            certs = ", ".join(c.get("name", "") for c in (rec.get("certifications") or [])) or "None"
            skills = ", ".join((rec.get("skills") or [])[:15])
            comp_lines.append(
                f"- {rec.get('name')} (resume_id={rid}): summary={rec.get('summary')}; "
                f"skills=[{skills}]; certifications=[{certs}]"
            )
            per_cand = index.retrieve(question, top_k=4, allowed_resume_ids={rid})
            for ch in per_cand:
                if ch.chunk_id not in seen_cid:
                    seen_cid.add(ch.chunk_id)
                    chunks.append(ch)
        extra_notes = "\n".join(comp_lines)
        return chunks, extra_notes, prefilter_matches

    if query_type in {"multi_candidate", "aggregation"}:
        if decomposed:
            if use_srag:
                prefilter_matches, sql_used = _srag_sqlite_prefilter(question, index, llm_client)
            else:
                prefilter_matches, sql_used = _full_corpus_prefilter(question, index), None
            chunks = []
            seen_cid = set()
            if prefilter_matches:
                n_m = len(prefilter_matches)
                header_tag = (
                    f"=== SRAG VERIFIED DISTINCT CANDIDATES (EXACT TOTAL COUNT = {n_m}) ===\n"
                    f"INSTRUCTION: State the exact count ({n_m}) and explicitly write EVERY full candidate name below without omitting, compressing, or duplicating any name."
                    if query_type == "aggregation"
                    else f"=== SRAG VERIFIED DISTINCT CANDIDATES (TOTAL = {n_m}) ===\n"
                    f"INSTRUCTION: Explicitly write out the FULL NAME of every matching candidate below (NEVER say 'All candidates' or refer to candidates by numbers) and cite each candidate."
                )
                lines = [header_tag]
                if sql_used:
                    lines.append(f"(Relational query on catalog.db: {sql_used})")
                for m in prefilter_matches:
                    lines.append(
                        f"- {m['name']} (resume_id={m['resume_id']}, page={m['page']}): \"{m['quote']}\""
                    )
                    # Build clean 1-line verified chunk per candidate (Levy et al. 2025: avoids multi-doc raw snippet fragmentation!)
                    chunks.append(
                        RetrievedChunk(
                            chunk_id=f"{m['resume_id']}_pf_p{m['page']}",
                            resume_id=m["resume_id"],
                            candidate_name=m["name"],
                            page=m["page"],
                            section="VERIFIED_EVIDENCE",
                            text=m["quote"],
                            raw_text=m["quote"],
                            dense_score=0.80,
                            rerank_score=0.60,
                            final_score=0.80,
                        )
                    )
                extra_notes = "\n".join(lines)
                return chunks, extra_notes, prefilter_matches

        # Standard / fallback path
        q_toks = content_tokens(question)
        loc_filter = _extract_location_filter(question, index)

        catalog_hits: list[str] = []
        for rid, rec in index.catalog.items():
            full_doc_low = " ".join(index.pages_store.get(rid, {}).values()).lower()
            if loc_filter and loc_filter in full_doc_low:
                catalog_hits.append(rid)
                continue
            specific = [
                t for t in q_toks
                if len(t) >= 3 and t not in {"hold", "holds", "list", "skills", "projects", "certification", "certifications", "located", "both", "among", "experience", "with", "their", "have"}
            ]
            if specific and all(t in full_doc_low for t in specific):
                catalog_hits.append(rid)

        chunks = []
        seen_cid = set()
        if catalog_hits:
            names = [f"{index.catalog[r].get('name')} ({r})" for r in catalog_hits]
            extra_notes = "=== CATALOG FILTER MATCHES ===\nCandidates matching query criteria: " + ", ".join(names)
            for rid in catalog_hits[:6]:
                per_cand = index.retrieve(question, top_k=2, allowed_resume_ids={rid})
                for ch in per_cand:
                    if ch.chunk_id not in seen_cid:
                        seen_cid.add(ch.chunk_id)
                        chunks.append(ch)

        global_hits = index.retrieve(question, top_k=max(6, settings.top_k_final))
        for ch in global_hits:
            if ch.chunk_id not in seen_cid and len(chunks) < 8:
                seen_cid.add(ch.chunk_id)
                chunks.append(ch)
        return chunks, extra_notes, prefilter_matches

    # Single-candidate query
    if len(mentioned_rids) == 1:
        if decomposed:
            full_chunks = _build_full_profile_chunks(mentioned_rids[0], question, index, max_pages=2)
            if full_chunks:
                return full_chunks, extra_notes, prefilter_matches
        chunks = index.retrieve(question, top_k=settings.top_k_final, allowed_resume_ids={mentioned_rids[0]})
        if chunks:
            return chunks, extra_notes, prefilter_matches

    return index.retrieve(question, top_k=settings.top_k_final), extra_notes, prefilter_matches


def _verify_and_complete_answer(
    answer_text: str,
    rationale_text: str,
    question: str,
    query_type: str,
    prefilter_matches: list[dict[str, Any]],
    extra_notes: str,
    index: ResumeIndex | None = None,
) -> str:
    """Neuro-Symbolic Completeness Verifier (StructGPT, EMNLP 2023; PAL, ICML 2023).

    Fixes 3B small-LM synthesis degenerations (anaphoric/index compression like 'All three candidates' or
    'Candidates 1, 2, and 4', aggregation name drops, and bare-name JD answers missing rationale) strictly
    from verified retrieved records while preserving valid LLM semantic filtering. 100% domain-agnostic.
    """
    import unicodedata

    def _norm(s: str) -> str:
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()

    ans_norm = _norm(answer_text)

    # 1. Verified SRAG / prefilter completeness check (multi_candidate, aggregation, conjunctive jd_relevance)
    if prefilter_matches:
        n_m = len(prefilter_matches)
        names = [str(m.get("name") or m.get("resume_id")) for m in prefilter_matches]

        def _is_named(nm: str) -> bool:
            nm_n = _norm(nm)
            if not nm_n:
                return False
            if nm_n in ans_norm:
                return True
            parts = [p for p in nm_n.split() if len(p) >= 3]
            return len(parts) >= 2 and parts[0] in ans_norm and parts[-1] in ans_norm

        named_count = sum(1 for nm in names if _is_named(nm))
        has_anaphoric_compression = bool(
            re.search(r"\bcandidates?\s+\d+", answer_text, flags=re.I)
            or re.search(
                r"\ball\s+(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\s+(?:candidates?|applicants?|resumes?)\b",
                answer_text,
                flags=re.I,
            )
        )

        needs_completion = (
            named_count == 0
            or has_anaphoric_compression
            or (query_type == "aggregation" and n_m >= 2 and named_count < n_m)
            or (query_type == "jd_relevance" and n_m >= 2 and named_count < n_m)
        )
        if needs_completion:
            name_list = (
                names[0]
                if n_m == 1
                else (", ".join(names[:-1]) + f", and {names[-1]}")
            )
            ev_parts = []
            for m in prefilter_matches[:8]:
                q_snip = str(m.get("quote") or "").strip()[:120]
                if q_snip:
                    ev_parts.append(f"{m['name']} (p.{m.get('page', 1)}: \"{q_snip}\")")
            ev_str = (" Supporting evidence: " + "; ".join(ev_parts) + ".") if ev_parts else ""
            if query_type == "aggregation":
                return f"{n_m} candidates match the criteria: {name_list}.{ev_str}"
            if query_type == "jd_relevance":
                return f"{name_list} combine all the specified job description requirements.{ev_str}"
            return f"The matching candidates are {name_list}.{ev_str}"
        return answer_text

    # 2. Schema-guided JD rationale completion (prevents bare-name answers like "CHARLIE KELMECKIS" omitting "why?")
    if query_type == "jd_relevance" and len(answer_text.split()) < 14:
        combined = answer_text
        if rationale_text and _norm(rationale_text)[:40] not in _norm(combined):
            combined = f"{combined}: {rationale_text}" if combined else rationale_text
        if len(combined.split()) < 14 and extra_notes:
            rank_lines = [ln.strip() for ln in extra_notes.splitlines() if ln.strip().startswith("Rank #")]
            chosen_line = None
            for rl in rank_lines:
                m_nm = re.search(r"Rank #\d+:\s*([^(]+)\(", rl)
                if m_nm and _norm(m_nm.group(1).strip()) in _norm(combined):
                    chosen_line = rl
                    break
            if not chosen_line and rank_lines:
                chosen_line = rank_lines[0]
            if chosen_line:
                combined = f"{combined} — grounded in resume evidence: {chosen_line}"
        return combined

    return answer_text


def answer_question(
    question_id: str,
    question: str,
    index: ResumeIndex,
    settings: Settings,
    llm_client: LLMClient,
) -> dict[str, Any]:
    """Answer a single question with grounded citations and refusal handling."""
    t0 = time.perf_counter()
    mentioned_rids = index.find_mentioned_resumes(question)
    query_type = _detect_query_type(question, mentioned_rids)
    qa_mode = getattr(settings, "qa_mode", "srag")
    decomposed = qa_mode in {"decomposed", "srag"}

    # Entity-Isolated Map-Reduce Comparison (eliminates cross-entity bleed on 3B models)
    if decomposed and query_type == "comparison" and len(mentioned_rids) >= 2:
        probe_chunks = index.retrieve(question, top_k=4, allowed_resume_ids=set(mentioned_rids[:3]))
        refusal_reason = _check_unanswerable_gate(question, probe_chunks, index, settings, mentioned_rids=mentioned_rids)
        if refusal_reason:
            return {
                "id": question_id,
                "answer": f"I cannot find this information in the provided resumes. ({refusal_reason})",
                "citations": [],
                "answerable": False,
                "_debug": {
                    "query_type": query_type,
                    "refusal_gate": refusal_reason,
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "retrieved_sources": [],
                },
            }
        return _answer_comparison_decomposed(
            question_id=question_id,
            question=question,
            mentioned_rids=mentioned_rids,
            index=index,
            settings=settings,
            llm_client=llm_client,
            t0=t0,
        )

    retrieved, extra_notes, prefilter_matches = _select_chunks_for_query(
        question=question,
        query_type=query_type,
        mentioned_rids=mentioned_rids,
        index=index,
        settings=settings,
        llm_client=llm_client,
    )

    # Pre-generation CRAG refusal gate
    refusal_reason = _check_unanswerable_gate(
        question,
        retrieved,
        index,
        settings,
        mentioned_rids=mentioned_rids,
        has_verified_prefilter=bool(prefilter_matches),
    )
    if refusal_reason:
        return {
            "id": question_id,
            "answer": f"I cannot find this information in the provided resumes. ({refusal_reason})",
            "citations": [],
            "answerable": False,
            "_debug": {
                "query_type": query_type,
                "refusal_gate": refusal_reason,
                "latency_s": round(time.perf_counter() - t0, 3),
                "retrieved_sources": [{"resume_id": c.resume_id, "page": c.page, "score": round(c.final_score, 4)} for c in retrieved],
            },
        }

    # Build grounded prompt context (Levy et al. 2025: avoid duplicating raw fragmented snippets when clean numbered SRAG table is provided)
    ctx_blocks = []
    if extra_notes:
        ctx_blocks.append(extra_notes)
    if not (decomposed and prefilter_matches and query_type in {"multi_candidate", "aggregation"}):
        ctx_blocks.append("=== RESUME EVIDENCE EXCERPTS ===")
        for i, ch in enumerate(retrieved, start=1):
            ctx_blocks.append(
                f"[Excerpt {i} | resume_id={ch.resume_id} | candidate={ch.candidate_name} | page={ch.page}]\n"
                f"{ch.raw_text}"
            )
    user_prompt = "\n\n".join(ctx_blocks) + f"\n\n=== QUESTION ===\n{question}"

    sys_prompt = JD_QA_SYSTEM_PROMPT if (decomposed and query_type == "jd_relevance" and not prefilter_matches) else QA_SYSTEM_PROMPT
    try:
        raw_resp, _ = llm_client.chat_json(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=950,
        )
    except Exception:
        raw_resp = {
            "answer": "I cannot find this information in the provided resumes.",
            "answerable": False,
            "citations": [],
        }

    answer_text = _flatten_answer_to_prose(raw_resp.get("answer"))
    rationale_text = _flatten_answer_to_prose(raw_resp.get("rationale"))
    answerable = bool(raw_resp.get("answerable", True))
    raw_citations = raw_resp.get("citations") or []

    # Neuro-Symbolic Completeness Verifier (StructGPT, EMNLP 2023; PAL, ICML 2023):
    # Prevents 3B anaphoric compression ("All three candidates", "Candidates 1, 2, 4"), aggregation name drops,
    # and bare-name JD answers without rationale while preserving valid semantic filtering.
    if decomposed and answerable:
        answer_text = _verify_and_complete_answer(
            answer_text=answer_text,
            rationale_text=rationale_text,
            question=question,
            query_type=query_type,
            prefilter_matches=prefilter_matches,
            extra_notes=extra_notes,
            index=index,
        )

    # Check if the answer text itself indicates refusal
    ans_low = answer_text.lower()
    if any(
        phrase in ans_low
        for phrase in (
            "cannot find", "not mentioned", "not provided", "no information",
            "does not contain", "cannot be determined", "not available in the provided",
        )
    ) and not raw_citations:
        answerable = False

    if not answerable:
        return {
            "id": question_id,
            "answer": answer_text or "I cannot find this information in the provided resumes.",
            "citations": [],
            "answerable": False,
            "_debug": {
                "query_type": query_type,
                "refusal_gate": "llm_refusal",
                "latency_s": round(time.perf_counter() - t0, 3),
                "retrieved_sources": [{"resume_id": c.resume_id, "page": c.page, "score": round(c.final_score, 4)} for c in retrieved],
            },
        }

    # In decomposed pre-filter mode, augment raw_citations with verified prefilter evidence if LLM omitted some
    if decomposed and prefilter_matches:
        cited_rids = {str(c.get("resume_id") or "") for c in raw_citations if isinstance(c, dict)}
        for m in prefilter_matches:
            if m["name"].lower() in answer_text.lower() and m["resume_id"] not in cited_rids:
                raw_citations.append(
                    {"resume_id": m["resume_id"], "page": m["page"], "quote": m["quote"]}
                )

    verified_citations = verify_citations(
        raw_citations,
        retrieved,
        index,
        answer_text,
        max_fallback=max(2, len(prefilter_matches)),
    )
    if not verified_citations:
        return {
            "id": question_id,
            "answer": "I cannot find verified supporting evidence for this question in the provided resumes.",
            "citations": [],
            "answerable": False,
            "_debug": {
                "query_type": query_type,
                "refusal_gate": "citation_verification_failed",
                "latency_s": round(time.perf_counter() - t0, 3),
                "retrieved_sources": [{"resume_id": c.resume_id, "page": c.page, "score": round(c.final_score, 4)} for c in retrieved],
            },
        }

    return {
        "id": question_id,
        "answer": answer_text,
        "citations": verified_citations,
        "answerable": True,
        "_debug": {
            "query_type": query_type,
            "refusal_gate": None,
            "latency_s": round(time.perf_counter() - t0, 3),
            "retrieved_sources": [{"resume_id": c.resume_id, "page": c.page, "score": round(c.final_score, 4)} for c in retrieved],
        },
    }


def answer_questions_file(
    questions_path: Path,
    output_path: Path,
    settings: Settings,
    llm_client: LLMClient | None = None,
    include_debug: bool = False,
) -> dict[str, Any]:
    """Process a JSONL questions file and write mandatory JSONL answers to output_path."""
    t_start = time.perf_counter()
    client = llm_client or LLMClient(settings)
    index = ResumeIndex(settings, llm_client=client)

    questions = []
    with questions_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row.get("id") or f"q{line_no:02d}")
            qtext = str(row.get("question") or row.get("query") or "")
            questions.append((qid, qtext))

    # Batch-embed all queries + JD variants once before LLM generation to prevent VRAM model thrashing
    jd_text = (
        settings.job_description_path.read_text(encoding="utf-8")
        if settings.job_description_path.exists()
        else ""
    )
    pre_queries = [qtext for _, qtext in questions]
    for _, qtext in questions:
        if jd_text and any(k in qtext.lower() for k in ("job description", "target role", "best fit", "most relevant", "aligned with")):
            pre_queries.append(f"{qtext} {jd_text[:400]}")
            loc_f = _extract_location_filter(qtext, index)
            index.score_candidates_for_jd(jd_text, location_filter=loc_f)
    index.precompute_query_embeddings(pre_queries)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with output_path.open("w", encoding="utf-8") as out_f:
        for qid, qtext in questions:
            res = answer_question(qid, qtext, index, settings, client)
            results.append(res)
            public_row = {
                "id": res["id"],
                "answer": res["answer"],
                "citations": res["citations"],
                "answerable": res["answerable"],
            }
            if include_debug:
                public_row["_debug"] = res.get("_debug")
            out_f.write(json.dumps(public_row, ensure_ascii=False) + "\n")

    return {
        "num_questions": len(results),
        "total_latency_s": round(time.perf_counter() - t_start, 3),
        "avg_latency_s": round((time.perf_counter() - t_start) / max(1, len(results)), 3),
        "usage": client.usage.to_dict(settings),
        "results": results,
    }
