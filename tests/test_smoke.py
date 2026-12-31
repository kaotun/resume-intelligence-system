"""Unit tests for schema validation, chunking, citation verification, IE metrics, and V2 mechanisms."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jsonschema

from src.evaluation import _greedy_list_match, _norm_phone, _prf
from src.extractor import _dedup_experience, _merge_page_extractions, _split_and_clean_skills
from src.indexer import build_sqlite_catalog, chunk_page_fixed, chunk_page_section, normalize_abbreviations
from src.llm_client import extract_json_object
from src.parser import _sort_ocr_boxes_layout_aware
from src.qa import (
    _detect_query_type,
    _extract_filter_criteria,
    _extract_syntactic_person_names,
    _flatten_answer_to_prose,
    _term_in_text,
    _verify_and_complete_answer,
    _verify_and_snap_quote,
)
from src.retriever import extract_dynamic_jd_terms


def test_schema_valid() -> None:
    schema = json.loads((ROOT / "resume.schema.json").read_text(encoding="utf-8"))
    sample = {
        "name": "Alice Chen",
        "email": "alice@example.com",
        "phone": "+1-415-890-2314",
        "education": [{"institution": "UC Berkeley", "degree": "M.S.", "field": "CS"}],
        "experience": [{"company": "DocuMind", "title": "AI Engineer", "highlights": ["Built RAG"]}],
        "skills": ["Python", "FastAPI"],
        "projects": [{"name": "CiteGuard", "description": "RAG bench", "technologies": ["Python"]}],
        "certifications": [{"name": "AWS SAA", "issuer": "AWS", "date": "2023"}],
    }
    jsonschema.validate(instance=sample, schema=schema)


def test_chunking_preserves_page() -> None:
    text = "SUMMARY\nExperienced AI engineer.\n\nSKILLS\nPython, FastAPI, Docker, FAISS.\n\nEXPERIENCE\nBuilt RAG systems."
    fixed = chunk_page_fixed("r1", "Alice", 2, text)
    sec = chunk_page_section("r1", "Alice", 2, text)
    assert fixed and all(c["page"] == 2 for c in fixed)
    assert len(sec) >= 3 and all(c["page"] == 2 for c in sec)
    assert any("[Candidate: Alice" in c["text"] for c in sec)


def test_quote_verification_and_snapping() -> None:
    page_text = (
        "DocuMind Labs - Senior AI & Backend Engineer\n"
        "- Architected a hybrid RAG platform serving 120,000 legal and HR PDFs with 94% citation accuracy.\n"
        "- Built FastAPI microservices deployed on AWS ECS and Docker."
    )
    exact = _verify_and_snap_quote("serving 120,000 legal and HR PDFs with 94% citation accuracy", page_text)
    assert exact is not None and "120,000" in exact

    paraphrased = _verify_and_snap_quote("Built hybrid RAG platform for 120,000 legal HR PDFs with 94% accuracy", page_text)
    assert paraphrased is not None and "Architected a hybrid RAG platform" in paraphrased

    fabricated = _verify_and_snap_quote("Won Nobel Prize in Physics in 1998 for quantum gravity", page_text)
    assert fabricated is None


def test_ie_matching_helpers() -> None:
    assert _norm_phone("+1 (415) 890-2314") == "14158902314"
    tp, fp, fn, missed, extra = _greedy_list_match(["Python", "FastAPI", "Docker"], ["Python", "FastAPI", "Rust"], threshold=0.9)
    assert (tp, fp, fn) == (2, 1, 1)
    assert missed == ["Docker"] and extra == ["Rust"]
    m = _prf(2, 1, 1)
    assert abs(m["f1"] - 0.6667) < 0.001


def test_truncated_json_recovery() -> None:
    trunc = '{"name": "Alex", "skills": ["Python", "Docker", "Kubern'
    obj = extract_json_object(trunc)
    assert obj["name"] == "Alex"
    assert "Python" in obj["skills"]


def test_v2_map_reduce_ie_helpers() -> None:
    # Semicolon splitting, category prefix stripping, and parenthetical preservation
    skills = _split_and_clean_skills([
        "ProgrammingLanguages: C++; C; Java; XML (XSD) Schema",
        "DevOps&Tools: Docker, Kubernetes",
    ])
    assert skills == ["C++", "C", "Java", "XML (XSD) Schema", "Docker", "Kubernetes"], skills

    # Repetition loop deduplication
    duped = [{"company": "UB", "title": "Student Assistant", "highlights": ["A"]}] * 15
    assert len(_dedup_experience(duped)) == 1

    # Page-wise merge preserves Page 1 contact + Page 3 certifications
    merged = _merge_page_extractions([
        {"name": "Byungjin Park", "email": "posquit0@gmail.com", "experience": [{"company": "A", "title": "SWE"}]},
        {"certifications": [{"name": "CKAD", "issuer": "CNCF", "date": "2023"}]},
    ])
    assert merged["name"] == "Byungjin Park"
    assert len(merged["experience"]) == 1
    assert len(merged["certifications"]) == 1


def test_v2_filter_criteria_parser() -> None:
    c1 = _extract_filter_criteria("Which candidates hold a Kubernetes certification (CKA or CKAD)?")
    assert c1["is_cert_q"] and any("cka" in g for g in c1["groups"])

    c2 = _extract_filter_criteria("Based on the job description, which candidates combine both PyTorch/TensorFlow ML experience and Kubernetes/Docker container orchestration?")
    assert len(c2["groups"]) == 2
    assert set(c2["groups"][0]) == {"pytorch", "tensorflow"}
    assert set(c2["groups"][1]) == {"kubernetes", "docker"}

    c3 = _extract_filter_criteria("Which candidates have experience with Apache Kafka?")
    assert c3["groups"] == [["apache kafka", "kafka"]]


def test_rapidocr_two_column_sorting() -> None:
    # Simulate a 1000x1400 2-column resume: full-width header, 4 left sidebar boxes, 4 right main boxes
    boxes = [
        (100, 40, 900, 90, "JANE DOE"),
        (50, 150, 300, 180, "SKILLS"),
        (50, 200, 300, 230, "Python"),
        (50, 250, 300, 280, "Docker"),
        (50, 300, 300, 330, "Kubernetes"),
        (420, 150, 920, 180, "EXPERIENCE"),
        (420, 200, 920, 230, "Senior Engineer at Acme"),
        (420, 250, 920, 280, "Built distributed RAG"),
        (420, 300, 920, 330, "Led 5 engineers"),
    ]
    ordered = _sort_ocr_boxes_layout_aware(boxes, 1000.0, 1400.0)
    assert ordered[0] == "JANE DOE"
    # Entire left column must precede right column (no horizontal mixing)
    assert ordered.index("Kubernetes") < ordered.index("EXPERIENCE")


def test_flatten_answer_to_prose() -> None:
    nested = {
        "graduate_degrees": {"charlie": "M.S. in CS at Stanford", "jordan": "M.S. in Computer Systems at CMU"},
        "projects": ["ML Pipeline Optimizer", "Lunar Navigation Bot"],
    }
    prose = _flatten_answer_to_prose(nested)
    assert isinstance(prose, str) and "{" not in prose
    assert "Stanford" in prose and "Lunar Navigation Bot" in prose


def test_cross_domain_generalization() -> None:
    """Verify zero IT hardcoding: Finance, Healthcare, and Marketing queries & JDs work identically."""
    # 1. Dynamic JD term extraction on Finance & Healthcare JDs
    finance_jd = "Senior Financial Analyst: IFRS reporting, CFA charterholder, Bloomberg Terminal, DCF valuation, SQL, SAP ERP."
    fin_terms = extract_dynamic_jd_terms(finance_jd)
    assert {"ifrs", "cfa", "bloomberg", "dcf", "sap"}.issubset(set(fin_terms)), fin_terms

    med_jd = "Clinical Nurse Specialist: ACLS, BLS, ICU triage, EHR charting, HIPAA compliance, oncology."
    med_terms = extract_dynamic_jd_terms(med_jd)
    assert {"acls", "bls", "icu", "ehr", "hipaa", "oncology"}.issubset(set(med_terms)), med_terms

    # 2. Cross-domain multi-candidate filter criteria (no hardcoded IT/university/city lists)
    c_fin = _extract_filter_criteria("Which candidates hold an accounting certification (CPA or CFA)?")
    assert c_fin["is_cert_q"] and "cpa" in c_fin["groups"][0] and "cfa" in c_fin["groups"][0]

    c_uni = _extract_filter_criteria("Which candidates attended the University of Texas, Austin?")
    assert c_uni["is_edu_q"] and c_uni["groups"] == [["austin"]]

    c_tool = _extract_filter_criteria("Which candidates have experience with Bloomberg Terminal?")
    assert c_tool["groups"] == [["bloomberg terminal", "bloomberg"]]

    c_excel = _extract_filter_criteria("Which candidates have experience with Microsoft Excel?")
    assert c_excel["groups"] == [["microsoft excel", "excel"]]

    c_mkt = _extract_filter_criteria("Which candidates combine both HubSpot/Marketo automation and SEO/SEM analytics?")
    assert len(c_mkt["groups"]) == 2
    assert set(c_mkt["groups"][0]) == {"hubspot", "marketo"}
    assert set(c_mkt["groups"][1]) == {"seo", "sem"}

    # 3. Syntactic person extraction never confuses domain phrases for unknown people
    assert _extract_syntactic_person_names("Which candidates have experience with Financial Modeling?") == []
    assert _extract_syntactic_person_names("Which candidates ran Clinical Trials?") == []
    assert _extract_syntactic_person_names("What university did Helena Vance graduate from?") == ["Helena Vance"]
    assert _extract_syntactic_person_names("What is Marcus Sterling's expected salary?") == ["Marcus Sterling"]


def test_srag_sqlite_catalog() -> None:
    import sqlite3
    import tempfile

    catalog = {
        "fin_01": {
            "name": "Elena Rostova",
            "location": "Zurich, Switzerland",
            "education": [{"institution": "ETH Zurich", "degree": "M.Sc.", "field": "Finance", "gpa": "3.9"}],
            "experience": [{"company": "UBS", "title": "Financial Analyst", "highlights": ["IFRS reporting"]}],
            "skills": ["IFRS", "Bloomberg Terminal", "DCF"],
            "projects": [],
            "certifications": [{"name": "CFA Level III", "issuer": "CFA Institute", "date": "2024"}],
        },
        "med_01": {
            "name": "Dr. Marcus Cole",
            "location": "Toronto, Canada",
            "education": [{"institution": "University of Toronto", "degree": "MD", "field": "Medicine"}],
            "experience": [{"company": "Toronto General Hospital", "title": "ICU Physician", "highlights": ["ACLS"]}],
            "skills": ["ICU Triage", "EHR"],
            "projects": [],
            "certifications": [{"name": "ACLS Certification", "issuer": "AHA", "date": "2023"}],
        },
    }
    pages = {
        "fin_01": {"1": "Elena Rostova Zurich UBS IFRS CFA Level III Bloomberg Terminal"},
        "med_01": {"1": "Dr. Marcus Cole Toronto General Hospital MD ICU ACLS EHR"},
    }
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / "catalog.db"
        build_sqlite_catalog(db_path, catalog, pages)
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = conn.execute(
            "SELECT DISTINCT c.resume_id FROM candidates c JOIN certifications ct ON c.resume_id = ct.resume_id WHERE LOWER(ct.name) LIKE '%cfa%'"
        ).fetchall()
        conn.close()
        assert rows == [("fin_01",)], rows


def test_v31_zero_hardcode_upgrades() -> None:
    # 1. General dotted-abbreviation normalization (safe against emails, decimals, URLs, extensions)
    assert "PhD" in normalize_abbreviations("Pursuing Ph.D. in Computer Science")
    assert "MBA" in normalize_abbreviations("Earned M.B.A. and C.P.A. credentials")
    assert "3.83" in normalize_abbreviations("GPA: 3.83 / 4.00")
    assert "alice@example.com" in normalize_abbreviations("Email: alice@example.com")
    assert "Node.js" in normalize_abbreviations("Skills: Node.js, React")
    assert _term_in_text("phd", "Candidate is pursuing a Ph.D. in Artificial Intelligence.")

    # 2. General English conjunctive "both <X> and <Y>" parsing (IT + Finance + Education)
    c_rust_k8s = _extract_filter_criteria("Which candidates have both Rust and Kubernetes experience?")
    assert len(c_rust_k8s["groups"]) == 2, c_rust_k8s
    assert c_rust_k8s["groups"][0] == ["rust"] and c_rust_k8s["groups"][1] == ["kubernetes"]

    c_gc = _extract_filter_criteria("Which candidates both worked at Google and graduated from Cornell University?")
    assert len(c_gc["groups"]) == 2, c_gc
    assert "google" in c_gc["groups"][0] and "cornell" in c_gc["groups"][1]

    c_fin_both = _extract_filter_criteria("Which candidates have both CFA and Bloomberg experience?")
    assert len(c_fin_both["groups"]) == 2, c_fin_both
    assert "cfa" in c_fin_both["groups"][0] and "bloomberg" in c_fin_both["groups"][1]

    c_phd = _extract_filter_criteria("How many candidates hold or are pursuing a PhD degree, and who are they?")
    assert c_phd["groups"] == [["phd"]], c_phd

    # 3. Unseen natural English phrasings route cleanly (no overfitting to fixed templates)
    assert _detect_query_type("Find all applicants with Bloomberg experience?", []) == "multi_candidate"
    assert _detect_query_type("List every resume mentioning SAP ERP.", []) == "multi_candidate"
    assert _detect_query_type("Count the resumes that list clinical trials.", []) == "aggregation"
    assert _detect_query_type("How many people hold a Master's degree?", []) == "aggregation"
    assert _detect_query_type("Who is the best match for the role?", []) == "jd_relevance"

    # 4. Neuro-Symbolic Completeness Verifier (StructGPT/PAL — domain-agnostic Finance + IT checks)
    fin_matches = [
        {"resume_id": "f1", "name": "Elena Rostova", "page": 1, "quote": "CFA Level III, Bloomberg Terminal"},
        {"resume_id": "f2", "name": "Marcus Vance", "page": 1, "quote": "CFA Charterholder, IFRS"},
        {"resume_id": "f3", "name": "Sophia Lin", "page": 2, "quote": "CFA Level II, DCF valuation"},
    ]
    # Anaphoric compression -> expanded with full names
    fixed_anaph = _verify_and_complete_answer("All three candidates hold a CFA.", "", "Which candidates hold a CFA?", "multi_candidate", fin_matches, "")
    assert "Elena Rostova" in fixed_anaph and "Marcus Vance" in fixed_anaph and "Sophia Lin" in fixed_anaph, fixed_anaph
    # Index compression -> expanded with full names
    fixed_idx = _verify_and_complete_answer("Candidates 1 and 2 hold a CFA.", "", "Which candidates hold a CFA?", "multi_candidate", fin_matches, "")
    assert "Elena Rostova" in fixed_idx and "Marcus Vance" in fixed_idx, fixed_idx
    # Aggregation count-name mismatch -> all 3 named with exact count
    fixed_agg = _verify_and_complete_answer("3 candidates hold a CFA: Elena Rostova and Marcus Vance.", "", "How many candidates hold a CFA, and who are they?", "aggregation", fin_matches, "")
    assert fixed_agg.startswith("3 candidates") and "Sophia Lin" in fixed_agg, fixed_agg
    # Valid semantic filtering preserved (when LLM explicitly named subset without index compression)
    kept = _verify_and_complete_answer("Elena Rostova and Marcus Vance hold active CFA charters.", "", "Which candidates hold CFA?", "multi_candidate", fin_matches, "")
    assert kept == "Elena Rostova and Marcus Vance hold active CFA charters.", kept
    # Bare-name JD answer -> enriched with rationale
    fixed_jd = _verify_and_complete_answer("Elena Rostova", "Strongest alignment with IFRS reporting, CFA Level III, and UBS financial modeling experience.", "Who is the best fit and why?", "jd_relevance", [], "")
    assert "Elena Rostova" in fixed_jd and "IFRS" in fixed_jd, fixed_jd


if __name__ == "__main__":
    test_schema_valid()
    test_chunking_preserves_page()
    test_quote_verification_and_snapping()
    test_ie_matching_helpers()
    test_truncated_json_recovery()
    test_v2_map_reduce_ie_helpers()
    test_v2_filter_criteria_parser()
    test_rapidocr_two_column_sorting()
    test_flatten_answer_to_prose()
    test_cross_domain_generalization()
    test_srag_sqlite_catalog()
    test_v31_zero_hardcode_upgrades()
    print("All smoke unit tests passed!")
