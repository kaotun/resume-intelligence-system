"""
Synthetic Resume Dataset & Gold Label Generator.

Generates 24 realistic, diverse synthetic resumes covering:
  - Input formats: 10 text PDFs, 7 scanned PDFs (image-only PDFs with realistic scan artifacts),
    7 image resumes (4 PNG, 3 JPG with realistic rendering/photo artifacts).
  - Layouts: 8 single-column, 8 multi-column (2-column sidebar), 8 designed (colored headers,
    accent dividers, pill skill badges, multi-page).
  - Page counts: mix of 1-page and 2-page resumes so page-level citations (page 1 & page 2)
    are genuinely tested.

Also generates:
  - data/dataset_manifest.json
  - labels/ie_gold.json (12 balanced resumes: 4 text_pdf, 4 scanned_pdf, 4 image;
    4 single_column, 4 multi_column, 4 designed)
  - labels/qa_gold.jsonl (25 diverse questions: 8 single-candidate, 6 multi-candidate,
    4 comparison, 3 JD-relevance, 4 unanswerable)

All candidate profiles are 100% synthetic (no real people's resumes).
"""

from __future__ import annotations

import io
import json
import math
import random
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "resumes"
LABELS_DIR = ROOT_DIR / "labels"


def build_candidates() -> list[dict[str, Any]]:
    """Return 24 rich, realistic, fully synthetic candidate profiles."""
    return [
        # --- 1. TOP JD MATCH #1 (Text PDF, Single-Column, 2 pages, IE GOLD) ---
        {
            "resume_id": "resume_01_alice_chen",
            "input_type": "text_pdf",
            "layout": "single_column",
            "ie_gold": True,
            "force_two_pages": True,
            "profile": {
                "name": "Alice Chen",
                "email": "alice.chen.ai@example.com",
                "phone": "+1-415-890-2314",
                "location": "San Francisco, CA",
                "summary": (
                    "Applied AI and Backend Engineer with 4 years of production experience building "
                    "document intelligence, OCR-to-JSON extraction, and citation-grounded RAG pipelines "
                    "using Python, FastAPI, FAISS, Docker, and AWS."
                ),
                "education": [
                    {
                        "institution": "University of California, Berkeley",
                        "degree": "M.S.",
                        "field": "Computer Science",
                        "start_date": "2019",
                        "end_date": "2021",
                        "gpa": "3.92/4.0",
                    },
                    {
                        "institution": "University of Washington",
                        "degree": "B.S.",
                        "field": "Computer Engineering",
                        "start_date": "2015",
                        "end_date": "2019",
                        "gpa": "3.85/4.0",
                    },
                ],
                "experience": [
                    {
                        "company": "DocuMind Labs",
                        "title": "Senior AI & Backend Engineer",
                        "start_date": "2022-06",
                        "end_date": "Present",
                        "location": "San Francisco, CA",
                        "highlights": [
                            "Architected a hybrid RAG platform (BM25 + FAISS + cross-encoder reranker) serving 120,000 legal and HR PDFs with 94% citation accuracy.",
                            "Built FastAPI microservices in Python deployed on AWS ECS and Docker, reducing p95 query latency from 1.9s to 480ms.",
                            "Developed multi-column PDF and scanned document extraction pipelines using PyMuPDF, PaddleOCR, and structured LLM JSON decoding.",
                            "Created an automated offline evaluation suite tracking field-level F1, Recall@5, MRR, and refusal rate on unanswerable queries.",
                        ],
                    },
                    {
                        "company": "CloudScale Analytics",
                        "title": "Machine Learning Engineer",
                        "start_date": "2021-07",
                        "end_date": "2022-05",
                        "location": "Seattle, WA",
                        "highlights": [
                            "Fine-tuned Hugging Face Transformer models in PyTorch for named entity recognition across financial filings, improving macro F1 by 11%.",
                            "Designed PostgreSQL and pgvector indexing pipelines handling 4M document chunks with CI/CD via GitHub Actions.",
                        ],
                    },
                ],
                "skills": [
                    "Python", "FastAPI", "PyTorch", "Hugging Face Transformers", "RAG",
                    "FAISS", "Qdrant", "BM25", "PyMuPDF", "PaddleOCR",
                    "PostgreSQL", "Docker", "Kubernetes", "AWS", "Git"
                ],
                "projects": [
                    {
                        "name": "CiteGuard RAG Evaluator",
                        "description": "Open-source benchmark harness for measuring Recall@K, MRR, and verbatim quote verification across enterprise PDFs.",
                        "technologies": ["Python", "FAISS", "FastAPI", "PyMuPDF"],
                        "url": "https://github.com/alicechen-demo/citeguard",
                    },
                    {
                        "name": "Scan2Schema",
                        "description": "Hybrid OCR and Vision-Language extraction pipeline turning multi-column scanned invoices into validated JSON.",
                        "technologies": ["Python", "PaddleOCR", "Docker", "Pydantic"],
                        "url": "https://github.com/alicechen-demo/scan2schema",
                    },
                ],
                "certifications": [
                    {
                        "name": "AWS Certified Solutions Architect - Associate",
                        "issuer": "Amazon Web Services",
                        "date": "2023-08",
                    },
                    {
                        "name": "AWS Certified Machine Learning - Specialty",
                        "issuer": "Amazon Web Services",
                        "date": "2024-04",
                    },
                ],
            },
        },
        # --- 2. STRONG JD RUNNER-UP #2 (Scanned PDF, Multi-Column, 2 pages, IE GOLD) ---
        {
            "resume_id": "resume_02_minh_nguyen",
            "input_type": "scanned_pdf",
            "layout": "multi_column",
            "ie_gold": True,
            "force_two_pages": True,
            "profile": {
                "name": "Minh Quang Nguyen",
                "email": "minh.nguyen.nlp@example.com",
                "phone": "+84-908-441-729",
                "location": "Ho Chi Minh City, Vietnam",
                "summary": (
                    "AI & Backend Developer with 3 years of experience shipping Python FastAPI services, "
                    "RAG search engines with Qdrant and BM25, and OCR document parsers in Docker."
                ),
                "education": [
                    {
                        "institution": "Ho Chi Minh City University of Technology",
                        "degree": "B.Eng.",
                        "field": "Computer Science",
                        "start_date": "2018",
                        "end_date": "2022",
                        "gpa": "3.78/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "SaigonAI Systems",
                        "title": "AI Backend Engineer",
                        "start_date": "2023-03",
                        "end_date": "Present",
                        "location": "Ho Chi Minh City, Vietnam",
                        "highlights": [
                            "Built a bilingual Vietnamese-English RAG chatbot over 35,000 internal policy PDFs using FastAPI, Qdrant, and cross-encoder reranking.",
                            "Implemented PDF and scanned image extraction using PyMuPDF and RapidOCR, lowering OCR compute costs by 65%.",
                            "Managed PostgreSQL databases and Docker containers on AWS EC2 with automated GitLab CI pipelines.",
                        ],
                    },
                    {
                        "company": "VietData Tech",
                        "title": "Junior Python Developer",
                        "start_date": "2022-05",
                        "end_date": "2023-02",
                        "location": "Ho Chi Minh City, Vietnam",
                        "highlights": [
                            "Developed RESTful APIs in FastAPI and Flask for automated resume screening and invoice validation.",
                            "Built PyTorch text classification baselines achieving 91% accuracy on customer support tickets.",
                        ],
                    },
                ],
                "skills": [
                    "Python", "FastAPI", "Flask", "PyTorch", "RAG", "Qdrant",
                    "FAISS", "BM25", "PyMuPDF", "RapidOCR", "PostgreSQL",
                    "Docker", "AWS", "Git"
                ],
                "projects": [
                    {
                        "name": "VietDoc Hybrid Search",
                        "description": "Hybrid BM25 + dense vector retrieval engine with reciprocal rank fusion for scanned Vietnamese contracts.",
                        "technologies": ["Python", "Qdrant", "RapidOCR", "FastAPI"],
                        "url": "https://github.com/minhnguyen-demo/vietdoc-search",
                    }
                ],
                "certifications": [
                    {
                        "name": "TensorFlow Developer Certificate",
                        "issuer": "Google",
                        "date": "2023-05",
                    }
                ],
            },
        },
        # --- 3. Text PDF, Multi-Column, 1 page, IE GOLD ---
        {
            "resume_id": "resume_03_david_kim",
            "input_type": "text_pdf",
            "layout": "multi_column",
            "ie_gold": True,
            "force_two_pages": False,
            "profile": {
                "name": "David Kim",
                "email": "david.kim.dev@example.com",
                "phone": "+1-206-555-0193",
                "location": "Seattle, WA",
                "summary": "Backend Systems Engineer specializing in distributed Go and Python services, Kubernetes orchestration, and high-throughput PostgreSQL databases.",
                "education": [
                    {
                        "institution": "Georgia Institute of Technology",
                        "degree": "B.S.",
                        "field": "Computer Science",
                        "start_date": "2016",
                        "end_date": "2020",
                        "gpa": "3.65/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "Nimbus Cloud Corp",
                        "title": "Backend Engineer",
                        "start_date": "2021-08",
                        "end_date": "Present",
                        "location": "Seattle, WA",
                        "highlights": [
                            "Built high-throughput Go and Python FastAPI microservices handling 18,000 requests per second on Kubernetes.",
                            "Optimized PostgreSQL partitioning and Redis caching, cutting database CPU utilization by 42%.",
                        ],
                    },
                    {
                        "company": "Cascade Payments",
                        "title": "Software Engineer",
                        "start_date": "2020-06",
                        "end_date": "2021-07",
                        "location": "Portland, OR",
                        "highlights": [
                            "Implemented payment ledger APIs in Django and PostgreSQL with 99.98% uptime.",
                        ],
                    },
                ],
                "skills": ["Go", "Python", "FastAPI", "Django", "PostgreSQL", "Redis", "Docker", "Kubernetes", "AWS", "Kafka"],
                "projects": [
                    {
                        "name": "KubeTrace",
                        "description": "Lightweight eBPF latency profiler for Kubernetes microservices.",
                        "technologies": ["Go", "Kubernetes", "Prometheus"],
                        "url": "https://github.com/davidkim-demo/kubetrace",
                    }
                ],
                "certifications": [
                    {
                        "name": "Certified Kubernetes Administrator (CKA)",
                        "issuer": "Cloud Native Computing Foundation",
                        "date": "2022-11",
                    }
                ],
            },
        },
        # --- 4. Image PNG, Designed, 1 page, IE GOLD ---
        {
            "resume_id": "resume_04_priya_patel",
            "input_type": "image",
            "image_ext": "png",
            "layout": "designed",
            "ie_gold": True,
            "force_two_pages": False,
            "profile": {
                "name": "Priya Patel",
                "email": "priya.patel.ml@example.com",
                "phone": "+1-617-402-8831",
                "location": "Boston, MA",
                "summary": "NLP Research Engineer focused on clinical text mining, retrieval-augmented generation, and PyTorch model optimization.",
                "education": [
                    {
                        "institution": "Northeastern University",
                        "degree": "M.S.",
                        "field": "Data Science",
                        "start_date": "2020",
                        "end_date": "2022",
                        "gpa": "3.91/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "MedInsight AI",
                        "title": "NLP Engineer",
                        "start_date": "2022-07",
                        "end_date": "Present",
                        "location": "Boston, MA",
                        "highlights": [
                            "Built a biomedical RAG assistant using FAISS, Hugging Face Transformers, and LangChain over 80,000 clinical trial abstracts.",
                            "Extracted structured dosage entities from scanned lab reports with Tesseract OCR achieving 88.5% F1.",
                        ],
                    }
                ],
                "skills": ["Python", "PyTorch", "Hugging Face Transformers", "RAG", "FAISS", "Tesseract", "spaCy", "FastAPI", "Docker"],
                "projects": [
                    {
                        "name": "BioCite QA",
                        "description": "Citation-verified question answering over PubMed abstracts using hybrid BM25 and BioBERT embeddings.",
                        "technologies": ["Python", "PyTorch", "FAISS", "BM25"],
                        "url": "https://github.com/priyapatel-demo/biocite",
                    }
                ],
                "certifications": [
                    {
                        "name": "Deep Learning Specialization",
                        "issuer": "DeepLearning.AI",
                        "date": "2021-09",
                    }
                ],
            },
        },
        # --- 5. Text PDF, Designed, 2 pages, IE GOLD ---
        {
            "resume_id": "resume_05_lucas_silva",
            "input_type": "text_pdf",
            "layout": "designed",
            "ie_gold": True,
            "force_two_pages": True,
            "profile": {
                "name": "Lucas Oliveira Silva",
                "email": "lucas.silva.data@example.com",
                "phone": "+55-11-98721-3304",
                "location": "Sao Paulo, Brazil",
                "summary": "Senior Data Engineer designing petabyte-scale Spark, Airflow, and Snowflake ETL pipelines on GCP and AWS.",
                "education": [
                    {
                        "institution": "University of Sao Paulo",
                        "degree": "B.S.",
                        "field": "Information Systems",
                        "start_date": "2015",
                        "end_date": "2019",
                        "gpa": "3.70/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "FinStream LatAm",
                        "title": "Senior Data Engineer",
                        "start_date": "2022-01",
                        "end_date": "Present",
                        "location": "Sao Paulo, Brazil",
                        "highlights": [
                            "Orchestrated 150+ daily Apache Airflow DAGs ingesting 4TB/day into Snowflake and BigQuery.",
                            "Reduced PySpark cluster costs by 37% through Parquet Z-ordering and spot instance autoscaling on GCP.",
                        ],
                    },
                    {
                        "company": "RetailPulse Analytics",
                        "title": "Data Engineer",
                        "start_date": "2019-08",
                        "end_date": "2021-12",
                        "location": "Sao Paulo, Brazil",
                        "highlights": [
                            "Built real-time Kafka and dbt streaming transformations feeding executive BI dashboards.",
                            "Maintained PostgreSQL data marts and automated data quality tests using Great Expectations.",
                        ],
                    },
                ],
                "skills": ["Python", "SQL", "Apache Spark", "Apache Airflow", "dbt", "Snowflake", "BigQuery", "Kafka", "PostgreSQL", "GCP", "Docker"],
                "projects": [
                    {
                        "name": "Lakehouse Quality Guard",
                        "description": "Automated schema drift and anomaly detector for Apache Iceberg tables.",
                        "technologies": ["Python", "Apache Spark", "Airflow"],
                        "url": "https://github.com/lucassilva-demo/lakehouse-guard",
                    }
                ],
                "certifications": [
                    {
                        "name": "Google Cloud Professional Data Engineer",
                        "issuer": "Google Cloud",
                        "date": "2023-02",
                    }
                ],
            },
        },
        # --- 6. Scanned PDF, Single-Column, 1 page, IE GOLD ---
        {
            "resume_id": "resume_06_hannah_mueller",
            "input_type": "scanned_pdf",
            "layout": "single_column",
            "ie_gold": True,
            "force_two_pages": False,
            "profile": {
                "name": "Hannah Mueller",
                "email": "hannah.mueller.cv@example.com",
                "phone": "+49-30-7742-9102",
                "location": "Berlin, Germany",
                "summary": "Computer Vision Engineer with 4 years of experience in OCR, document layout analysis, object detection, and ONNX edge deployment.",
                "education": [
                    {
                        "institution": "Technical University of Munich",
                        "degree": "M.Sc.",
                        "field": "Robotics, Cognition, Intelligence",
                        "start_date": "2018",
                        "end_date": "2020",
                        "gpa": "1.3/1.0",
                    }
                ],
                "experience": [
                    {
                        "company": "AutoScan Robotics GmbH",
                        "title": "Computer Vision Engineer",
                        "start_date": "2021-01",
                        "end_date": "Present",
                        "location": "Berlin, Germany",
                        "highlights": [
                            "Trained YOLO and PaddleOCR models for warehouse parcel label reading at 60 FPS using ONNX Runtime.",
                            "Built multi-column invoice layout segmentation pipelines achieving 95.2% table extraction recall.",
                        ],
                    }
                ],
                "skills": ["Python", "C++", "PyTorch", "OpenCV", "ONNX Runtime", "PaddleOCR", "YOLO", "Docker", "Linux"],
                "projects": [
                    {
                        "name": "FastSkewDeskew",
                        "description": "Sub-millisecond document skew detection and perspective correction library for mobile scans.",
                        "technologies": ["C++", "Python", "OpenCV"],
                        "url": "https://github.com/hannahmueller-demo/fastskew",
                    }
                ],
                "certifications": [
                    {
                        "name": "NVIDIA Deep Learning Institute: Computer Vision",
                        "issuer": "NVIDIA",
                        "date": "2022-06",
                    }
                ],
            },
        },
        # --- 7. Scanned PDF, Designed, 1 page, IE GOLD ---
        {
            "resume_id": "resume_07_omar_farooq",
            "input_type": "scanned_pdf",
            "layout": "designed",
            "ie_gold": True,
            "force_two_pages": False,
            "profile": {
                "name": "Omar Farooq",
                "email": "omar.farooq.sec@example.com",
                "phone": "+44-20-7946-0821",
                "location": "London, UK",
                "summary": "Cloud DevOps and Security Engineer with 5 years of experience managing AWS, Terraform, Kubernetes clusters, and zero-trust CI/CD pipelines.",
                "education": [
                    {
                        "institution": "University of Manchester",
                        "degree": "B.Sc.",
                        "field": "Computer Security",
                        "start_date": "2015",
                        "end_date": "2018",
                        "gpa": "First Class Honours",
                    }
                ],
                "experience": [
                    {
                        "company": "Thames FinTech Ltd",
                        "title": "Lead DevOps Engineer",
                        "start_date": "2021-04",
                        "end_date": "Present",
                        "location": "London, UK",
                        "highlights": [
                            "Managed 14 production Amazon EKS Kubernetes clusters across 3 AWS regions using Terraform and ArgoCD.",
                            "Reduced container image vulnerabilities by 89% via automated Trivy scanning in GitHub Actions.",
                        ],
                    }
                ],
                "skills": ["AWS", "Terraform", "Kubernetes", "Docker", "Linux", "Python", "Bash", "ArgoCD", "Prometheus", "GitHub Actions"],
                "projects": [
                    {
                        "name": "ZeroTrust Mesh Template",
                        "description": "Reusable Terraform modules for mTLS Istio service mesh on Amazon EKS.",
                        "technologies": ["Terraform", "Kubernetes", "AWS"],
                        "url": None,
                    }
                ],
                "certifications": [
                    {
                        "name": "AWS Certified Solutions Architect - Associate",
                        "issuer": "Amazon Web Services",
                        "date": "2022-03",
                    },
                    {
                        "name": "HashiCorp Certified: Terraform Associate",
                        "issuer": "HashiCorp",
                        "date": "2023-01",
                    },
                ],
            },
        },
        # --- 8. Image JPG, Single-Column, 1 page, IE GOLD ---
        {
            "resume_id": "resume_08_sofia_rodriguez",
            "input_type": "image",
            "image_ext": "jpg",
            "layout": "single_column",
            "ie_gold": True,
            "force_two_pages": False,
            "profile": {
                "name": "Sofia Rodriguez",
                "email": "sofia.rodriguez.fe@example.com",
                "phone": "+34-612-883-450",
                "location": "Madrid, Spain",
                "summary": "Frontend Engineer with 4 years of experience crafting accessible React, TypeScript, and Next.js web applications.",
                "education": [
                    {
                        "institution": "Universidad Politecnica de Madrid",
                        "degree": "B.S.",
                        "field": "Software Engineering",
                        "start_date": "2016",
                        "end_date": "2020",
                        "gpa": "8.7/10",
                    }
                ],
                "experience": [
                    {
                        "company": "Iberia Digital Studio",
                        "title": "Senior Frontend Engineer",
                        "start_date": "2022-02",
                        "end_date": "Present",
                        "location": "Madrid, Spain",
                        "highlights": [
                            "Led migration of an e-commerce storefront to Next.js 14 and TypeScript, improving Lighthouse performance score from 62 to 96.",
                            "Built a reusable WCAG 2.1 AA component library adopted by 5 product teams.",
                        ],
                    }
                ],
                "skills": ["TypeScript", "JavaScript", "React", "Next.js", "Tailwind CSS", "GraphQL", "Jest", "Playwright", "Git"],
                "projects": [
                    {
                        "name": "A11yKit UI",
                        "description": "Zero-dependency accessible React modal and combobox primitives.",
                        "technologies": ["TypeScript", "React", "Storybook"],
                        "url": "https://github.com/sofiarodriguez-demo/a11ykit",
                    }
                ],
                "certifications": [],
            },
        },
        # --- 9. Image PNG, Multi-Column, 1 page, IE GOLD ---
        {
            "resume_id": "resume_09_kenji_takahashi",
            "input_type": "image",
            "image_ext": "png",
            "layout": "multi_column",
            "ie_gold": True,
            "force_two_pages": False,
            "profile": {
                "name": "Kenji Takahashi",
                "email": "kenji.takahashi.rs@example.com",
                "phone": "+81-90-3321-7784",
                "location": "Tokyo, Japan",
                "summary": "Machine Learning Systems Engineer specializing in LLM quantization, vLLM serving, Rust search indices, and Python backend tooling.",
                "education": [
                    {
                        "institution": "University of Tokyo",
                        "degree": "M.Eng.",
                        "field": "Information Science and Technology",
                        "start_date": "2019",
                        "end_date": "2021",
                        "gpa": "3.88/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "Sakura Inference Labs",
                        "title": "ML Systems Engineer",
                        "start_date": "2021-04",
                        "end_date": "Present",
                        "location": "Tokyo, Japan",
                        "highlights": [
                            "Deployed quantized Qwen and Llama models via vLLM and Docker, achieving 3.1x throughput gain on L4 GPUs.",
                            "Implemented hybrid vector-BM25 retrieval APIs in Python FastAPI and Rust for Japanese enterprise search.",
                        ],
                    }
                ],
                "skills": ["Python", "Rust", "C++", "PyTorch", "vLLM", "FastAPI", "FAISS", "BM25", "Docker", "Kubernetes", "CUDA"],
                "projects": [
                    {
                        "name": "MiniHNSW-RS",
                        "description": "Memory-mapped HNSW approximate nearest neighbor index written in Rust with Python bindings.",
                        "technologies": ["Rust", "Python", "PyO3"],
                        "url": "https://github.com/kenjitakahashi-demo/minihnsw-rs",
                    }
                ],
                "certifications": [
                    {
                        "name": "AWS Certified Machine Learning - Specialty",
                        "issuer": "Amazon Web Services",
                        "date": "2024-01",
                    }
                ],
            },
        },
        # --- 10. Image JPG, Multi-Column, 1 page, IE GOLD ---
        {
            "resume_id": "resume_10_amara_okafor",
            "input_type": "image",
            "image_ext": "jpg",
            "layout": "multi_column",
            "ie_gold": True,
            "force_two_pages": False,
            "profile": {
                "name": "Amara Okafor",
                "email": "amara.okafor.qa@example.com",
                "phone": "+234-803-552-1940",
                "location": "Lagos, Nigeria",
                "summary": "QA Automation Engineer with 3.5 years of experience in end-to-end API testing, Playwright, Pytest, and CI/CD quality gates.",
                "education": [
                    {
                        "institution": "University of Lagos",
                        "degree": "B.Sc.",
                        "field": "Computer Science",
                        "start_date": "2016",
                        "end_date": "2020",
                        "gpa": "4.62/5.0",
                    }
                ],
                "experience": [
                    {
                        "company": "PayBridge Africa",
                        "title": "QA Automation Engineer",
                        "start_date": "2021-06",
                        "end_date": "Present",
                        "location": "Lagos, Nigeria",
                        "highlights": [
                            "Authored 650+ automated API and UI regression tests in Python Pytest and Playwright, cutting production bugs by 54%.",
                            "Integrated load testing with Locust into GitLab CI for checkout microservices.",
                        ],
                    }
                ],
                "skills": ["Python", "Pytest", "Playwright", "Selenium", "Postman", "Locust", "SQL", "Docker", "GitLab CI"],
                "projects": [
                    {
                        "name": "APIGuard Contract Tester",
                        "description": "OpenAPI schema regression testing CLI for REST backends.",
                        "technologies": ["Python", "Pytest", "JSON Schema"],
                        "url": None,
                    }
                ],
                "certifications": [
                    {
                        "name": "ISTQB Certified Tester Foundation Level",
                        "issuer": "ISTQB",
                        "date": "2022-05",
                    }
                ],
            },
        },
        # --- 11. Text PDF, Single-Column, 1 page, IE GOLD ---
        {
            "resume_id": "resume_11_linh_tran",
            "input_type": "text_pdf",
            "layout": "single_column",
            "ie_gold": True,
            "force_two_pages": False,
            "profile": {
                "name": "Linh Thi Tran",
                "email": "linh.tran.ds@example.com",
                "phone": "+84-912-308-654",
                "location": "Hanoi, Vietnam",
                "summary": "Data Scientist specializing in credit risk modeling, XGBoost, SQL analytics, and A/B experimentation in fintech.",
                "education": [
                    {
                        "institution": "Hanoi University of Science and Technology",
                        "degree": "B.S.",
                        "field": "Applied Mathematics and Informatics",
                        "start_date": "2017",
                        "end_date": "2021",
                        "gpa": "3.68/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "Mekong Credit Fintech",
                        "title": "Data Scientist",
                        "start_date": "2021-09",
                        "end_date": "Present",
                        "location": "Hanoi, Vietnam",
                        "highlights": [
                            "Developed gradient-boosted credit scoring models in XGBoost and LightGBM, increasing AUC from 0.78 to 0.85.",
                            "Built SQL and Python cohort retention dashboards in Tableau for 1.2M active borrowers.",
                        ],
                    }
                ],
                "skills": ["Python", "SQL", "XGBoost", "LightGBM", "Scikit-learn", "Pandas", "PostgreSQL", "Tableau", "Git"],
                "projects": [
                    {
                        "name": "FairScore Audit",
                        "description": "Bias and calibration auditing notebook suite for consumer lending models.",
                        "technologies": ["Python", "Scikit-learn", "SHAP"],
                        "url": "https://github.com/linhtran-demo/fairscore",
                    }
                ],
                "certifications": [
                    {
                        "name": "IBM Data Science Professional Certificate",
                        "issuer": "Coursera / IBM",
                        "date": "2021-07",
                    }
                ],
            },
        },
        # --- 12. Scanned PDF, Multi-Column, 1 page, IE GOLD ---
        {
            "resume_id": "resume_12_ethan_brooks",
            "input_type": "scanned_pdf",
            "layout": "multi_column",
            "ie_gold": True,
            "force_two_pages": False,
            "profile": {
                "name": "Ethan Brooks",
                "email": "ethan.brooks.mob@example.com",
                "phone": "+1-512-664-2098",
                "location": "Austin, TX",
                "summary": "Mobile Software Engineer building cross-platform Flutter and native iOS Swift applications with offline-first sync.",
                "education": [
                    {
                        "institution": "University of Texas at Austin",
                        "degree": "B.S.",
                        "field": "Computer Science",
                        "start_date": "2017",
                        "end_date": "2021",
                        "gpa": "3.54/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "LoneStar Health Apps",
                        "title": "Mobile Engineer",
                        "start_date": "2021-06",
                        "end_date": "Present",
                        "location": "Austin, TX",
                        "highlights": [
                            "Shipped a patient telehealth Flutter app with 4.8-star App Store rating and 250,000 monthly active users.",
                            "Built encrypted SQLite offline sync and Firebase push notifications in Dart and Swift.",
                        ],
                    }
                ],
                "skills": ["Flutter", "Dart", "Swift", "iOS", "Kotlin", "SQLite", "Firebase", "REST APIs", "Git"],
                "projects": [
                    {
                        "name": "PulseTrack Offline",
                        "description": "Bluetooth heart-rate logger with local SQLite sync for runners.",
                        "technologies": ["Flutter", "Dart", "SQLite"],
                        "url": None,
                    }
                ],
                "certifications": [],
            },
        },
        # --- 13. Text PDF, Single-Column, 2 pages ---
        {
            "resume_id": "resume_13_claire_dubois",
            "input_type": "text_pdf",
            "layout": "single_column",
            "ie_gold": False,
            "force_two_pages": True,
            "profile": {
                "name": "Claire Dubois",
                "email": "claire.dubois.ai@example.com",
                "phone": "+33-6-45-92-10-38",
                "location": "Paris, France",
                "summary": "Applied NLP Scientist working on multilingual summarization, retrieval-augmented generation, and evaluation metrics in Python and PyTorch.",
                "education": [
                    {
                        "institution": "Ecole Polytechnique",
                        "degree": "M.Sc.",
                        "field": "Data Science for Business",
                        "start_date": "2019",
                        "end_date": "2021",
                        "gpa": "17.4/20",
                    }
                ],
                "experience": [
                    {
                        "company": "Lumiere AI Paris",
                        "title": "Applied NLP Scientist",
                        "start_date": "2021-10",
                        "end_date": "Present",
                        "location": "Paris, France",
                        "highlights": [
                            "Designed citation-grounded French and English RAG systems using Pinecone, BM25, and FastAPI.",
                            "Published internal benchmark evaluating hallucination refusal across 1,500 compliance questions.",
                        ],
                    }
                ],
                "skills": ["Python", "PyTorch", "Hugging Face Transformers", "RAG", "Pinecone", "BM25", "FastAPI", "Docker", "PostgreSQL", "Git"],
                "projects": [
                    {
                        "name": "HalluCheck",
                        "description": "Natural language inference pipeline verifying sentence-level faithfulness in RAG answers.",
                        "technologies": ["Python", "PyTorch", "Hugging Face Transformers"],
                        "url": "https://github.com/clairedubois-demo/hallucheck",
                    }
                ],
                "certifications": [
                    {
                        "name": "Google Cloud Professional Machine Learning Engineer",
                        "issuer": "Google Cloud",
                        "date": "2023-11",
                    }
                ],
            },
        },
        # --- 14. Text PDF, Multi-Column, 1 page ---
        {
            "resume_id": "resume_14_raj_sharma",
            "input_type": "text_pdf",
            "layout": "multi_column",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Rajesh Sharma",
                "email": "rajesh.sharma.be@example.com",
                "phone": "+91-98201-44329",
                "location": "Bengaluru, India",
                "summary": "Full-Stack Java and Spring Boot Engineer with 5 years of experience in banking microservices and Angular frontends.",
                "education": [
                    {
                        "institution": "National Institute of Technology Karnataka",
                        "degree": "B.Tech.",
                        "field": "Computer Engineering",
                        "start_date": "2015",
                        "end_date": "2019",
                        "gpa": "8.9/10",
                    }
                ],
                "experience": [
                    {
                        "company": "Deccan FinServe",
                        "title": "Senior Software Engineer",
                        "start_date": "2021-03",
                        "end_date": "Present",
                        "location": "Bengaluru, India",
                        "highlights": [
                            "Built Java 17 Spring Boot loan origination microservices backed by Oracle DB and Kafka.",
                            "Maintained Angular 16 customer portal serving 400,000 retail banking users.",
                        ],
                    }
                ],
                "skills": ["Java", "Spring Boot", "Angular", "TypeScript", "Oracle DB", "PostgreSQL", "Kafka", "Docker", "Jenkins"],
                "projects": [
                    {
                        "name": "LoanFlow Engine",
                        "description": "Rule-based underwriting workflow engine in Spring Boot.",
                        "technologies": ["Java", "Spring Boot", "PostgreSQL"],
                        "url": None,
                    }
                ],
                "certifications": [
                    {
                        "name": "Oracle Certified Professional: Java SE 17 Developer",
                        "issuer": "Oracle",
                        "date": "2022-10",
                    }
                ],
            },
        },
        # --- 15. Text PDF, Designed, 1 page ---
        {
            "resume_id": "resume_15_emily_wright",
            "input_type": "text_pdf",
            "layout": "designed",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Emily Wright",
                "email": "emily.wright.pm@example.com",
                "phone": "+1-312-789-4102",
                "location": "Chicago, IL",
                "summary": "Technical Product Analyst with 3 years of experience in SQL funnel analytics, Experimentation, Python visualization, and Power BI.",
                "education": [
                    {
                        "institution": "University of Illinois Urbana-Champaign",
                        "degree": "B.S.",
                        "field": "Statistics",
                        "start_date": "2017",
                        "end_date": "2021",
                        "gpa": "3.74/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "Midwest Commerce Group",
                        "title": "Product Data Analyst",
                        "start_date": "2021-08",
                        "end_date": "Present",
                        "location": "Chicago, IL",
                        "highlights": [
                            "Designed 40+ A/B pricing experiments driving a 6.4% lift in checkout conversion.",
                            "Built automated Snowflake SQL and Power BI KPI scorecards for leadership.",
                        ],
                    }
                ],
                "skills": ["SQL", "Python", "Pandas", "Power BI", "Tableau", "Snowflake", "A/B Testing", "Excel"],
                "projects": [
                    {
                        "name": "ChurnPulse Dashboard",
                        "description": "Self-serve SaaS subscription cohort and churn simulator.",
                        "technologies": ["Python", "SQL", "Power BI"],
                        "url": None,
                    }
                ],
                "certifications": [
                    {
                        "name": "Microsoft Certified: Power BI Data Analyst Associate",
                        "issuer": "Microsoft",
                        "date": "2023-03",
                    }
                ],
            },
        },
        # --- 16. Text PDF, Multi-Column, 1 page ---
        {
            "resume_id": "resume_16_tuan_le",
            "input_type": "text_pdf",
            "layout": "multi_column",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Tuan Anh Le",
                "email": "tuan.le.fs@example.com",
                "phone": "+84-934-112-890",
                "location": "Da Nang, Vietnam",
                "summary": "Full-Stack Developer experienced with Node.js, NestJS, React, PostgreSQL, and Dockerized SaaS applications.",
                "education": [
                    {
                        "institution": "Da Nang University of Science and Technology",
                        "degree": "B.Eng.",
                        "field": "Software Engineering",
                        "start_date": "2018",
                        "end_date": "2022",
                        "gpa": "3.55/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "Central Coast Software",
                        "title": "Full-Stack Developer",
                        "start_date": "2022-07",
                        "end_date": "Present",
                        "location": "Da Nang, Vietnam",
                        "highlights": [
                            "Built multi-tenant HR SaaS backends in NestJS, TypeScript, and PostgreSQL.",
                            "Containerized frontend and backend services with Docker Compose on AWS Lightsail.",
                        ],
                    }
                ],
                "skills": ["TypeScript", "Node.js", "NestJS", "React", "PostgreSQL", "Redis", "Docker", "AWS", "Git"],
                "projects": [
                    {
                        "name": "ShiftSync Scheduler",
                        "description": "Real-time employee shift scheduling app with WebSocket notifications.",
                        "technologies": ["NestJS", "React", "PostgreSQL"],
                        "url": "https://github.com/tuanle-demo/shiftsync",
                    }
                ],
                "certifications": [],
            },
        },
        # --- 17. Text PDF, Designed, 1 page ---
        {
            "resume_id": "resume_17_noah_anderson",
            "input_type": "text_pdf",
            "layout": "designed",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Noah Anderson",
                "email": "noah.anderson.emb@example.com",
                "phone": "+1-303-555-7421",
                "location": "Denver, CO",
                "summary": "Embedded Firmware Engineer with 4 years of experience in C, C++, FreeRTOS, STM32 microcontrollers, and BLE IoT sensors.",
                "education": [
                    {
                        "institution": "University of Colorado Boulder",
                        "degree": "B.S.",
                        "field": "Electrical Engineering",
                        "start_date": "2016",
                        "end_date": "2020",
                        "gpa": "3.61/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "PeakIoT Hardware",
                        "title": "Embedded Systems Engineer",
                        "start_date": "2020-07",
                        "end_date": "Present",
                        "location": "Denver, CO",
                        "highlights": [
                            "Developed ultra-low-power C/C++ firmware on STM32 extending battery life from 4 months to 14 months.",
                            "Implemented OTA firmware updates over Bluetooth Low Energy and MQTT.",
                        ],
                    }
                ],
                "skills": ["C", "C++", "FreeRTOS", "STM32", "ARM Cortex-M", "BLE", "MQTT", "Python", "Git"],
                "projects": [
                    {
                        "name": "TinyCAN Logger",
                        "description": "Open-hardware CAN bus telemetry recorder for electric bikes.",
                        "technologies": ["C", "STM32", "Python"],
                        "url": None,
                    }
                ],
                "certifications": [],
            },
        },
        # --- 18. Text PDF, Single-Column, 1 page ---
        {
            "resume_id": "resume_18_mei_wong",
            "input_type": "text_pdf",
            "layout": "single_column",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Mei Ling Wong",
                "email": "mei.wong.ai@example.com",
                "phone": "+65-9123-8840",
                "location": "Singapore",
                "summary": "Junior AI Engineer (1.5 years experience) building document parsing prototypes, FastAPI backends, and RAG demos with LangChain and FAISS.",
                "education": [
                    {
                        "institution": "National University of Singapore",
                        "degree": "B.Comp.",
                        "field": "Computer Science",
                        "start_date": "2019",
                        "end_date": "2023",
                        "gpa": "4.45/5.0",
                    }
                ],
                "experience": [
                    {
                        "company": "LionCity FinAI",
                        "title": "Junior AI Engineer",
                        "start_date": "2023-07",
                        "end_date": "Present",
                        "location": "Singapore",
                        "highlights": [
                            "Built internal RAG FAQ assistant over compliance PDFs using Python, FastAPI, PyMuPDF, and FAISS.",
                            "Maintained Dockerized FastAPI endpoints and PostgreSQL metadata tables.",
                        ],
                    }
                ],
                "skills": ["Python", "FastAPI", "RAG", "FAISS", "PyMuPDF", "LangChain", "PostgreSQL", "Docker", "Git"],
                "projects": [
                    {
                        "name": "SG-GrantBot",
                        "description": "RAG chatbot answering SME government grant eligibility questions with PDF page links.",
                        "technologies": ["Python", "FastAPI", "FAISS", "PyMuPDF"],
                        "url": "https://github.com/meiwong-demo/sg-grantbot",
                    }
                ],
                "certifications": [
                    {
                        "name": "AWS Certified Cloud Practitioner",
                        "issuer": "Amazon Web Services",
                        "date": "2024-02",
                    }
                ],
            },
        },
        # --- 19. Scanned PDF, Single-Column, 1 page ---
        {
            "resume_id": "resume_19_carlos_mendez",
            "input_type": "scanned_pdf",
            "layout": "single_column",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Carlos Mendez",
                "email": "carlos.mendez.be@example.com",
                "phone": "+52-55-4190-6218",
                "location": "Mexico City, Mexico",
                "summary": "Python Backend Engineer with 4 years of experience in Django, Celery, PostgreSQL, and AWS serverless APIs.",
                "education": [
                    {
                        "institution": "Tecnologico de Monterrey",
                        "degree": "B.S.",
                        "field": "Computer Science and Technology",
                        "start_date": "2016",
                        "end_date": "2020",
                        "gpa": "92/100",
                    }
                ],
                "experience": [
                    {
                        "company": "Azteca Logistics Tech",
                        "title": "Backend Python Engineer",
                        "start_date": "2021-02",
                        "end_date": "Present",
                        "location": "Mexico City, Mexico",
                        "highlights": [
                            "Designed Django REST Framework and Celery shipment tracking APIs processing 90,000 daily webhooks.",
                            "Deployed containerized Python services on AWS ECS with PostgreSQL RDS.",
                        ],
                    }
                ],
                "skills": ["Python", "Django", "FastAPI", "Celery", "PostgreSQL", "Redis", "Docker", "AWS", "Git"],
                "projects": [
                    {
                        "name": "RouteOpt API",
                        "description": "Delivery route batching API using OR-Tools and FastAPI.",
                        "technologies": ["Python", "FastAPI", "PostgreSQL"],
                        "url": None,
                    }
                ],
                "certifications": [
                    {
                        "name": "AWS Certified Developer - Associate",
                        "issuer": "Amazon Web Services",
                        "date": "2023-06",
                    }
                ],
            },
        },
        # --- 20. Scanned PDF, Multi-Column, 1 page ---
        {
            "resume_id": "resume_20_elena_petrova",
            "input_type": "scanned_pdf",
            "layout": "multi_column",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Elena Petrova",
                "email": "elena.petrova.ml@example.com",
                "phone": "+31-6-2948-1103",
                "location": "Amsterdam, Netherlands",
                "summary": "Machine Learning Engineer focused on recommendation systems, PyTorch deep ranking models, and feature stores.",
                "education": [
                    {
                        "institution": "University of Amsterdam",
                        "degree": "M.Sc.",
                        "field": "Artificial Intelligence",
                        "start_date": "2019",
                        "end_date": "2021",
                        "gpa": "8.5/10",
                    }
                ],
                "experience": [
                    {
                        "company": "CanalStream Media",
                        "title": "Machine Learning Engineer",
                        "start_date": "2021-09",
                        "end_date": "Present",
                        "location": "Amsterdam, Netherlands",
                        "highlights": [
                            "Trained two-tower PyTorch retrieval and ranking models lifting click-through rate by 9.2%.",
                            "Served online embeddings with Redis and Feast feature store on Kubernetes.",
                        ],
                    }
                ],
                "skills": ["Python", "PyTorch", "Scikit-learn", "SQL", "Spark", "Redis", "Docker", "Kubernetes", "MLflow"],
                "projects": [
                    {
                        "name": "RecEval Bench",
                        "description": "Offline NDCG@10 and Recall@20 benchmark suite for session-based recommenders.",
                        "technologies": ["Python", "PyTorch", "NumPy"],
                        "url": "https://github.com/elenapetrova-demo/receval",
                    }
                ],
                "certifications": [],
            },
        },
        # --- 21. Scanned PDF, Designed, 1 page ---
        {
            "resume_id": "resume_21_daniel_cho",
            "input_type": "scanned_pdf",
            "layout": "designed",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Daniel Cho",
                "email": "daniel.cho.ux@example.com",
                "phone": "+1-213-609-3317",
                "location": "Los Angeles, CA",
                "summary": "Product Designer & Frontend Prototyper crafting design systems in Figma, React, and CSS.",
                "education": [
                    {
                        "institution": "University of California, Los Angeles",
                        "degree": "B.A.",
                        "field": "Design Media Arts",
                        "start_date": "2016",
                        "end_date": "2020",
                        "gpa": "3.80/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "Pacific Creative Labs",
                        "title": "Senior Product Designer",
                        "start_date": "2021-05",
                        "end_date": "Present",
                        "location": "Los Angeles, CA",
                        "highlights": [
                            "Created a multi-brand Figma token system synced automatically to React Tailwind components.",
                            "Conducted 60+ user interviews improving onboarding completion by 24%.",
                        ],
                    }
                ],
                "skills": ["Figma", "Design Systems", "HTML", "CSS", "React", "TypeScript", "User Research", "Prototyping"],
                "projects": [
                    {
                        "name": "TokenBridge",
                        "description": "Figma plugin exporting design tokens to CSS variables and JSON.",
                        "technologies": ["TypeScript", "Figma API", "CSS"],
                        "url": None,
                    }
                ],
                "certifications": [
                    {
                        "name": "Google UX Design Professional Certificate",
                        "issuer": "Google",
                        "date": "2021-02",
                    }
                ],
            },
        },
        # --- 22. Image PNG, Single-Column, 1 page ---
        {
            "resume_id": "resume_22_fatima_almansoor",
            "input_type": "image",
            "image_ext": "png",
            "layout": "single_column",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Fatima Al-Mansoor",
                "email": "fatima.almansoor.de@example.com",
                "phone": "+971-50-782-4419",
                "location": "Dubai, UAE",
                "summary": "Analytics & Data Platform Engineer building dbt, Snowflake, Python ETL, and Airflow pipelines for retail finance.",
                "education": [
                    {
                        "institution": "American University of Sharjah",
                        "degree": "B.S.",
                        "field": "Computer Engineering",
                        "start_date": "2017",
                        "end_date": "2021",
                        "gpa": "3.72/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "GulfPay Digital",
                        "title": "Data Platform Engineer",
                        "start_date": "2021-09",
                        "end_date": "Present",
                        "location": "Dubai, UAE",
                        "highlights": [
                            "Built modular dbt models and Airflow pipelines unifying 12 payment gateway feeds into Snowflake.",
                            "Automated PII masking and row-level security policies across PostgreSQL and Snowflake.",
                        ],
                    }
                ],
                "skills": ["Python", "SQL", "dbt", "Snowflake", "Apache Airflow", "PostgreSQL", "Docker", "AWS", "Git"],
                "projects": [
                    {
                        "name": "FinMetrics Warehouse",
                        "description": "Star-schema financial reporting templates in dbt with automated reconciliation tests.",
                        "technologies": ["SQL", "dbt", "Snowflake"],
                        "url": None,
                    }
                ],
                "certifications": [
                    {
                        "name": "SnowPro Core Certification",
                        "issuer": "Snowflake",
                        "date": "2023-09",
                    }
                ],
            },
        },
        # --- 23. Image JPG, Designed, 1 page ---
        {
            "resume_id": "resume_23_marcus_johnson",
            "input_type": "image",
            "image_ext": "jpg",
            "layout": "designed",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Marcus Johnson",
                "email": "marcus.johnson.sec@example.com",
                "phone": "+1-404-912-5580",
                "location": "Atlanta, GA",
                "summary": "Application Security Engineer experienced in penetration testing, OWASP audits, Python security automation, and cloud IAM.",
                "education": [
                    {
                        "institution": "Virginia Tech",
                        "degree": "B.S.",
                        "field": "Cybersecurity",
                        "start_date": "2016",
                        "end_date": "2020",
                        "gpa": "3.67/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "ShieldGrid Security",
                        "title": "Application Security Engineer",
                        "start_date": "2020-08",
                        "end_date": "Present",
                        "location": "Atlanta, GA",
                        "highlights": [
                            "Performed 35+ web and API penetration tests identifying critical OAuth and SQL injection flaws prior to release.",
                            "Automated SAST/DAST gates in GitHub Actions using Semgrep and Python triage scripts.",
                        ],
                    }
                ],
                "skills": ["Python", "Burp Suite", "OWASP", "Semgrep", "AWS IAM", "Linux", "Docker", "Bash", "Git"],
                "projects": [
                    {
                        "name": "PromptShield Fuzz",
                        "description": "Red-teaming probe generator for testing prompt injection resilience in RAG chatbots.",
                        "technologies": ["Python", "FastAPI", "Pytest"],
                        "url": "https://github.com/marcusjohnson-demo/promptshield",
                    }
                ],
                "certifications": [
                    {
                        "name": "Offensive Security Certified Professional (OSCP)",
                        "issuer": "OffSec",
                        "date": "2022-08",
                    }
                ],
            },
        },
        # --- 24. Image PNG, Designed, 1 page ---
        {
            "resume_id": "resume_24_khoa_pham",
            "input_type": "image",
            "image_ext": "png",
            "layout": "designed",
            "ie_gold": False,
            "force_two_pages": False,
            "profile": {
                "name": "Khoa Van Pham",
                "email": "khoa.pham.mlops@example.com",
                "phone": "+84-977-615-204",
                "location": "Ho Chi Minh City, Vietnam",
                "summary": "MLOps & Backend Engineer with 3 years of experience deploying PyTorch models, FastAPI services, Docker/Kubernetes pipelines, and MLflow registries.",
                "education": [
                    {
                        "institution": "University of Information Technology - VNUHCM",
                        "degree": "B.Eng.",
                        "field": "Computer Science",
                        "start_date": "2018",
                        "end_date": "2022",
                        "gpa": "3.64/4.0",
                    }
                ],
                "experience": [
                    {
                        "company": "LotusCloud AI",
                        "title": "MLOps Engineer",
                        "start_date": "2022-06",
                        "end_date": "Present",
                        "location": "Ho Chi Minh City, Vietnam",
                        "highlights": [
                            "Built Kubernetes GPU inference pipelines for Hugging Face embedding and reranker services using FastAPI and Triton.",
                            "Automated model registry, drift monitoring, and CI/CD deployments with MLflow, Docker, and GitHub Actions.",
                        ],
                    }
                ],
                "skills": ["Python", "FastAPI", "PyTorch", "Hugging Face Transformers", "MLflow", "Docker", "Kubernetes", "PostgreSQL", "AWS", "Git"],
                "projects": [
                    {
                        "name": "KubeServe-LLM",
                        "description": "Helm charts and latency load-testing harness for local Ollama and vLLM containers.",
                        "technologies": ["Docker", "Kubernetes", "Python", "FastAPI"],
                        "url": "https://github.com/khoapham-demo/kubeserve-llm",
                    }
                ],
                "certifications": [
                    {
                        "name": "Certified Kubernetes Administrator (CKA)",
                        "issuer": "Cloud Native Computing Foundation",
                        "date": "2024-03",
                    }
                ],
            },
        },
    ]


# ---------------------------------------------------------------------------
# PDF Rendering Helpers (3 distinct visual layouts: single, multi, designed)
# ---------------------------------------------------------------------------

def _draw_wrapped_text(
    c: canvas.Canvas,
    text: str,
    x: float,
    y: float,
    max_width: float,
    font_name: str = "Helvetica",
    font_size: float = 9.5,
    leading: float = 13.0,
    color=colors.black,
) -> float:
    """Draw wrapped paragraph text using ReportLab Paragraph and return new y."""
    style = ParagraphStyle(
        name="custom",
        fontName=font_name,
        fontSize=font_size,
        leading=leading,
        textColor=color,
    )
    safe_text = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    p = Paragraph(safe_text, style)
    _, h = p.wrap(max_width, 1000)
    p.drawOn(c, x, y - h)
    return y - h


def _render_single_column_pdf(profile: dict[str, Any], force_two_pages: bool) -> bytes:
    """Classic minimalist single-column resume layout."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=LETTER)
    width, height = LETTER
    margin = 0.72 * inch
    max_w = width - 2 * margin
    y = height - 0.7 * inch

    def check_page(needed: float = 90) -> None:
        nonlocal y
        if y < needed:
            c.showPage()
            y = height - 0.7 * inch

    # Header
    c.setFont("Helvetica-Bold", 19)
    c.drawString(margin, y, profile["name"])
    y -= 18
    c.setFont("Helvetica", 9.5)
    c.setFillColor(colors.HexColor("#333333"))
    contact = f"{profile['email']}  |  {profile['phone']}  |  {profile['location']}"
    c.drawString(margin, y, contact)
    y -= 10
    c.setStrokeColor(colors.HexColor("#444444"))
    c.setLineWidth(1.0)
    c.line(margin, y, width - margin, y)
    y -= 16

    def section_header(title: str) -> None:
        nonlocal y
        check_page(95)
        c.setFillColor(colors.HexColor("#111111"))
        c.setFont("Helvetica-Bold", 11.5)
        c.drawString(margin, y, title.upper())
        y -= 4
        c.setStrokeColor(colors.HexColor("#CCCCCC"))
        c.setLineWidth(0.6)
        c.line(margin, y, width - margin, y)
        y -= 13

    # Summary
    section_header("Summary")
    y = _draw_wrapped_text(c, profile["summary"], margin, y, max_w, font_size=9.5, leading=13.5)
    y -= 12

    # Experience
    section_header("Experience")
    for exp in profile["experience"]:
        check_page(100)
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 10.2)
        c.drawString(margin, y, f"{exp['title']} — {exp['company']}")
        c.setFont("Helvetica-Oblique", 9.0)
        date_str = f"{exp['start_date']} to {exp['end_date']}"
        c.drawRightString(width - margin, y, date_str)
        y -= 13
        if exp.get("location"):
            c.setFillColor(colors.HexColor("#555555"))
            c.setFont("Helvetica", 8.8)
            c.drawString(margin, y, exp["location"])
            y -= 12
        for h in exp.get("highlights", []):
            check_page(60)
            y = _draw_wrapped_text(c, f"- {h}", margin + 10, y, max_w - 10, font_size=9.3, leading=13.0)
            y -= 3
        y -= 8

    # Education
    section_header("Education")
    for edu in profile["education"]:
        check_page(65)
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 10.0)
        deg = f"{edu['degree']} in {edu['field']}" if edu.get("field") else edu["degree"]
        c.drawString(margin, y, f"{edu['institution']} — {deg}")
        c.setFont("Helvetica", 9.0)
        c.drawRightString(width - margin, y, f"{edu['start_date']} - {edu['end_date']}")
        y -= 13
        if edu.get("gpa"):
            c.setFillColor(colors.HexColor("#444444"))
            c.setFont("Helvetica", 9.0)
            c.drawString(margin, y, f"GPA: {edu['gpa']}")
            y -= 13
        y -= 4

    # Force Page 2 cleanly when requested (for multi-page citation coverage)
    if force_two_pages and c.getPageNumber() == 1:
        c.showPage()
        y = height - 0.75 * inch
        c.setFillColor(colors.HexColor("#666666"))
        c.setFont("Helvetica-Oblique", 8.5)
        c.drawString(margin, y, f"{profile['name']} — Resume (Page 2)")
        y -= 20

    # Skills
    section_header("Skills")
    y = _draw_wrapped_text(c, ", ".join(profile["skills"]), margin, y, max_w, font_size=9.5, leading=13.5)
    y -= 12

    # Projects
    if profile["projects"]:
        section_header("Projects")
        for proj in profile["projects"]:
            check_page(75)
            c.setFillColor(colors.black)
            c.setFont("Helvetica-Bold", 10.0)
            c.drawString(margin, y, proj["name"])
            if proj.get("technologies"):
                c.setFont("Helvetica-Oblique", 8.8)
                c.drawRightString(width - margin, y, ", ".join(proj["technologies"]))
            y -= 13
            y = _draw_wrapped_text(c, proj["description"], margin + 8, y, max_w - 8, font_size=9.3, leading=13.0)
            if proj.get("url"):
                y -= 2
                c.setFillColor(colors.HexColor("#1A4B8C"))
                c.setFont("Helvetica", 8.5)
                c.drawString(margin + 8, y, f"URL: {proj['url']}")
                y -= 11
            y -= 7

    # Certifications
    if profile["certifications"]:
        section_header("Certifications")
        for cert in profile["certifications"]:
            check_page(50)
            c.setFillColor(colors.black)
            c.setFont("Helvetica-Bold", 9.5)
            c.drawString(margin, y, f"- {cert['name']}")
            c.setFont("Helvetica", 9.0)
            c.drawRightString(width - margin, y, f"{cert['issuer']} ({cert['date']})")
            y -= 14

    c.save()
    return buf.getvalue()


def _render_multi_column_pdf(profile: dict[str, Any], force_two_pages: bool) -> bytes:
    """Two-column sidebar layout (left sidebar: Contact/Skills/Education/Certs; right main: Summary/Experience/Projects)."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=LETTER)
    width, height = LETTER

    sidebar_w = 2.55 * inch
    gap = 0.25 * inch
    left_x = 0.40 * inch
    left_w = sidebar_w - 0.55 * inch
    right_x = sidebar_w + gap
    right_w = width - right_x - 0.55 * inch

    def draw_sidebar_bg() -> None:
        c.setFillColor(colors.HexColor("#F1F4F8"))
        c.rect(0, 0, sidebar_w, height, stroke=0, fill=1)

    draw_sidebar_bg()

    # Left column (Sidebar)
    ly = height - 0.65 * inch
    c.setFillColor(colors.HexColor("#1B365D"))
    ly = _draw_wrapped_text(c, profile["name"], left_x, ly, left_w, font_name="Helvetica-Bold", font_size=15, leading=18, color=colors.HexColor("#1B365D"))
    ly -= 10

    def left_header(title: str) -> None:
        nonlocal ly
        c.setFillColor(colors.HexColor("#1B365D"))
        c.setFont("Helvetica-Bold", 10.0)
        c.drawString(left_x, ly, title.upper())
        ly -= 4
        c.setStrokeColor(colors.HexColor("#1B365D"))
        c.setLineWidth(0.8)
        c.line(left_x, ly, left_x + left_w, ly)
        ly -= 12

    left_header("Contact")
    for line in [profile["email"], profile["phone"], profile["location"]]:
        ly = _draw_wrapped_text(c, line, left_x, ly, left_w, font_size=7.9, leading=11.0, color=colors.HexColor("#222222"))
        ly -= 4
    ly -= 10

    left_header("Skills")
    for sk in profile["skills"]:
        ly = _draw_wrapped_text(c, f"- {sk}", left_x, ly, left_w, font_size=8.7, leading=11.5, color=colors.HexColor("#222222"))
        ly -= 2
    ly -= 10

    left_header("Education")
    for edu in profile["education"]:
        deg = f"{edu['degree']} {edu['field']}" if edu.get("field") else edu["degree"]
        ly = _draw_wrapped_text(c, edu["institution"], left_x, ly, left_w, font_name="Helvetica-Bold", font_size=8.8, leading=11.5)
        ly = _draw_wrapped_text(c, f"{deg} ({edu['start_date']}-{edu['end_date']})", left_x, ly - 1, left_w, font_size=8.4, leading=11.0, color=colors.HexColor("#444444"))
        if edu.get("gpa"):
            ly = _draw_wrapped_text(c, f"GPA: {edu['gpa']}", left_x, ly - 1, left_w, font_size=8.4, leading=11.0, color=colors.HexColor("#444444"))
        ly -= 8

    if profile["certifications"] and not force_two_pages:
        left_header("Certifications")
        for cert in profile["certifications"]:
            ly = _draw_wrapped_text(
                c,
                f"{cert['name']} — {cert['issuer']} ({cert['date']})",
                left_x,
                ly,
                left_w,
                font_size=8.4,
                leading=11.2,
            )
            ly -= 5

    # Right column (Main content)
    ry = height - 0.65 * inch

    def right_header(title: str) -> None:
        nonlocal ry
        c.setFillColor(colors.HexColor("#1B365D"))
        c.setFont("Helvetica-Bold", 11.5)
        c.drawString(right_x, ry, title.upper())
        ry -= 4
        c.setStrokeColor(colors.HexColor("#CCCCCC"))
        c.setLineWidth(0.7)
        c.line(right_x, ry, width - 0.55 * inch, ry)
        ry -= 14

    right_header("Profile Summary")
    ry = _draw_wrapped_text(c, profile["summary"], right_x, ry, right_w, font_size=9.4, leading=13.2)
    ry -= 14

    right_header("Work Experience")
    for exp in profile["experience"]:
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 10.2)
        c.drawString(right_x, ry, f"{exp['title']} | {exp['company']}")
        ry -= 12
        c.setFillColor(colors.HexColor("#555555"))
        c.setFont("Helvetica-Oblique", 8.8)
        loc_part = f" | {exp['location']}" if exp.get("location") else ""
        c.drawString(right_x, ry, f"{exp['start_date']} - {exp['end_date']}{loc_part}")
        ry -= 13
        for h in exp.get("highlights", []):
            ry = _draw_wrapped_text(c, f"- {h}", right_x + 6, ry, right_w - 6, font_size=9.2, leading=12.8)
            ry -= 3
        ry -= 9

    if not force_two_pages and profile["projects"]:
        right_header("Projects")
        for proj in profile["projects"]:
            c.setFillColor(colors.black)
            c.setFont("Helvetica-Bold", 9.8)
            c.drawString(right_x, ry, proj["name"])
            ry -= 12
            ry = _draw_wrapped_text(c, proj["description"], right_x + 6, ry, right_w - 6, font_size=9.1, leading=12.6)
            if proj.get("technologies"):
                ry = _draw_wrapped_text(c, "Tech: " + ", ".join(proj["technologies"]), right_x + 6, ry - 2, right_w - 6, font_name="Helvetica-Oblique", font_size=8.6, leading=11.5, color=colors.HexColor("#444444"))
            if proj.get("url"):
                ry = _draw_wrapped_text(c, proj["url"], right_x + 6, ry - 1, right_w - 6, font_size=8.4, leading=11.0, color=colors.HexColor("#1A4B8C"))
            ry -= 8

    # Optional Page 2 for multi-page multi-column resumes
    if force_two_pages:
        c.showPage()
        draw_sidebar_bg()
        ry = height - 0.7 * inch
        c.setFillColor(colors.HexColor("#1B365D"))
        c.setFont("Helvetica-Bold", 11.0)
        c.drawString(left_x, height - 0.7 * inch, profile["name"])
        c.setFont("Helvetica", 8.8)
        c.setFillColor(colors.HexColor("#444444"))
        c.drawString(left_x, height - 0.92 * inch, "Page 2")

        if profile["projects"]:
            right_header("Selected Projects")
            for proj in profile["projects"]:
                c.setFillColor(colors.black)
                c.setFont("Helvetica-Bold", 10.0)
                c.drawString(right_x, ry, proj["name"])
                ry -= 13
                ry = _draw_wrapped_text(c, proj["description"], right_x + 6, ry, right_w - 6, font_size=9.3, leading=13.0)
                if proj.get("technologies"):
                    ry = _draw_wrapped_text(c, "Technologies: " + ", ".join(proj["technologies"]), right_x + 6, ry - 2, right_w - 6, font_name="Helvetica-Oblique", font_size=8.8, leading=12.0)
                if proj.get("url"):
                    ry = _draw_wrapped_text(c, f"Repository: {proj['url']}", right_x + 6, ry - 2, right_w - 6, font_size=8.6, leading=11.5, color=colors.HexColor("#1A4B8C"))
                ry -= 10

        if profile["certifications"]:
            right_header("Certifications")
            for cert in profile["certifications"]:
                ry = _draw_wrapped_text(
                    c,
                    f"- {cert['name']} — {cert['issuer']} ({cert['date']})",
                    right_x + 6,
                    ry,
                    right_w - 6,
                    font_size=9.4,
                    leading=13.2,
                )
                ry -= 6

    c.save()
    return buf.getvalue()


def _render_designed_pdf(profile: dict[str, Any], force_two_pages: bool) -> bytes:
    """Modern designed resume with dark colored header banner, teal accent bars, skill badges, and cards."""
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=LETTER)
    width, height = LETTER
    margin = 0.65 * inch
    max_w = width - 2 * margin

    # Colored Header Banner
    banner_h = 1.25 * inch
    c.setFillColor(colors.HexColor("#0F2942"))
    c.rect(0, height - banner_h, width, banner_h, stroke=0, fill=1)
    c.setFillColor(colors.HexColor("#00A896"))
    c.rect(0, height - banner_h - 4, width, 4, stroke=0, fill=1)

    c.setFillColor(colors.white)
    c.setFont("Helvetica-Bold", 21)
    c.drawString(margin, height - 0.55 * inch, profile["name"])
    c.setFont("Helvetica", 9.6)
    c.setFillColor(colors.HexColor("#DCE8F2"))
    c.drawString(margin, height - 0.85 * inch, f"Email: {profile['email']}   |   Phone: {profile['phone']}")
    c.drawString(margin, height - 1.05 * inch, f"Location: {profile['location']}")

    y = height - banner_h - 24

    def section_badge(title: str) -> None:
        nonlocal y
        c.setFillColor(colors.HexColor("#00A896"))
        c.rect(margin, y - 2, 4, 13, stroke=0, fill=1)
        c.setFillColor(colors.HexColor("#0F2942"))
        c.setFont("Helvetica-Bold", 11.5)
        c.drawString(margin + 10, y, title.upper())
        y -= 15

    # Summary box
    c.setFillColor(colors.HexColor("#F5F9FC"))
    c.roundRect(margin, y - 46, max_w, 50, 6, stroke=0, fill=1)
    _draw_wrapped_text(c, profile["summary"], margin + 10, y - 5, max_w - 20, font_size=9.2, leading=12.8, color=colors.HexColor("#1E293B"))
    y -= 62

    # Skill pills
    section_badge("Core Skills")
    px = margin
    py = y
    c.setFont("Helvetica", 8.5)
    for sk in profile["skills"]:
        tw = c.stringWidth(sk, "Helvetica", 8.5) + 14
        if px + tw > width - margin:
            px = margin
            py -= 19
        c.setFillColor(colors.HexColor("#E2F3F1"))
        c.setStrokeColor(colors.HexColor("#00A896"))
        c.setLineWidth(0.5)
        c.roundRect(px, py - 4, tw, 15, 7, stroke=1, fill=1)
        c.setFillColor(colors.HexColor("#0F2942"))
        c.drawString(px + 7, py, sk)
        px += tw + 6
    y = py - 22

    # Experience
    section_badge("Work Experience")
    for exp in profile["experience"]:
        c.setFillColor(colors.HexColor("#0F2942"))
        c.setFont("Helvetica-Bold", 10.2)
        c.drawString(margin, y, f"{exp['title']} @ {exp['company']}")
        c.setFillColor(colors.HexColor("#008073"))
        c.setFont("Helvetica-Bold", 8.8)
        c.drawRightString(width - margin, y, f"{exp['start_date']} - {exp['end_date']}")
        y -= 13
        for h in exp.get("highlights", []):
            y = _draw_wrapped_text(c, f"- {h}", margin + 10, y, max_w - 10, font_size=9.1, leading=12.6)
            y -= 3
        y -= 8

    if force_two_pages:
        c.showPage()
        c.setFillColor(colors.HexColor("#0F2942"))
        c.rect(0, height - 0.45 * inch, width, 0.45 * inch, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont("Helvetica-Bold", 10.0)
        c.drawString(margin, height - 0.30 * inch, f"{profile['name']} — Continued (Page 2)")
        y = height - 0.75 * inch

    # Education
    section_badge("Education")
    for edu in profile["education"]:
        deg = f"{edu['degree']} in {edu['field']}" if edu.get("field") else edu["degree"]
        c.setFillColor(colors.black)
        c.setFont("Helvetica-Bold", 9.8)
        c.drawString(margin, y, f"{edu['institution']} — {deg}")
        c.setFont("Helvetica", 8.8)
        c.drawRightString(width - margin, y, f"{edu['start_date']} - {edu['end_date']}")
        y -= 12
        if edu.get("gpa"):
            c.setFillColor(colors.HexColor("#444444"))
            c.drawString(margin + 8, y, f"GPA: {edu['gpa']}")
            y -= 12
        y -= 4

    # Projects
    if profile["projects"]:
        section_badge("Projects")
        for proj in profile["projects"]:
            c.setFillColor(colors.HexColor("#0F2942"))
            c.setFont("Helvetica-Bold", 9.8)
            c.drawString(margin, y, proj["name"])
            if proj.get("technologies"):
                c.setFont("Helvetica-Oblique", 8.6)
                c.drawRightString(width - margin, y, ", ".join(proj["technologies"]))
            y -= 12
            y = _draw_wrapped_text(c, proj["description"], margin + 8, y, max_w - 8, font_size=9.1, leading=12.6)
            if proj.get("url"):
                y = _draw_wrapped_text(c, proj["url"], margin + 8, y - 2, max_w - 8, font_size=8.4, leading=11.0, color=colors.HexColor("#1A4B8C"))
                y -= 6
            y -= 10

    # Certifications
    if profile["certifications"]:
        section_badge("Certifications")
        for cert in profile["certifications"]:
            c.setFillColor(colors.black)
            c.setFont("Helvetica-Bold", 9.3)
            c.drawString(margin + 6, y, f"- {cert['name']}")
            c.setFont("Helvetica", 8.8)
            c.drawRightString(width - margin, y, f"{cert['issuer']} ({cert['date']})")
            y -= 13

    c.save()
    return buf.getvalue()


def _apply_scan_effect(img: Image.Image, seed: int, photo_style: bool = False) -> Image.Image:
    """Apply realistic scan or smartphone-photo artifacts (mild rotation, paper tint, noise, slight blur)."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    rgb = img.convert("RGB")

    # Slight rotation (0.5 to 1.8 degrees)
    angle = rng.uniform(0.5, 1.6) * rng.choice([-1, 1])
    bg_color = (246, 245, 240) if photo_style else (250, 250, 248)
    rgb = rgb.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=bg_color)

    # Paper tint / slight lighting gradient
    arr = np.array(rgb, dtype=np.float32)
    h, w, _ = arr.shape
    if photo_style:
        # Subtle diagonal illumination gradient
        gx = np.linspace(0.95, 1.03, w, dtype=np.float32)[None, :, None]
        gy = np.linspace(0.96, 1.02, h, dtype=np.float32)[:, None, None]
        arr = arr * gx * gy
        noise_std = 4.5
    else:
        # Scanner slight contrast boost + subtle speckle noise
        noise_std = 3.2

    noise = np_rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    out = Image.fromarray(arr)

    if photo_style:
        out = ImageEnhance.Contrast(out).enhance(0.94)
        out = ImageEnhance.Brightness(out).enhance(0.97)
    else:
        out = ImageEnhance.Contrast(out).enhance(1.06)
        out = out.filter(ImageFilter.GaussianBlur(radius=0.35))

    return out


def _pdf_bytes_to_scanned_pdf(pdf_bytes: bytes, seed: int, dpi: int = 175) -> bytes:
    """Render each page of a digital PDF to a scan-degraded JPEG image and pack into an image-only PDF."""
    src_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    out_doc = fitz.open()
    for page_idx, page in enumerate(src_doc):
        pix = page.get_pixmap(dpi=dpi)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        scanned = _apply_scan_effect(img, seed=seed * 31 + page_idx, photo_style=False)
        img_buf = io.BytesIO()
        scanned.save(img_buf, format="JPEG", quality=82)
        img_bytes = img_buf.getvalue()

        new_page = out_doc.new_page(width=page.rect.width, height=page.rect.height)
        new_page.insert_image(new_page.rect, stream=img_bytes)

    result = out_doc.tobytes()
    src_doc.close()
    out_doc.close()
    return result


def _pdf_bytes_to_image(pdf_bytes: bytes, seed: int, ext: str, dpi: int = 185) -> bytes:
    """Render first page of PDF to PNG or JPG image resume."""
    src_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = src_doc[0]
    pix = page.get_pixmap(dpi=dpi)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    src_doc.close()

    photo_style = ext.lower() == "jpg"
    img = _apply_scan_effect(img, seed=seed * 47, photo_style=photo_style)
    out_buf = io.BytesIO()
    if ext.lower() == "jpg":
        img.save(out_buf, format="JPEG", quality=85)
    else:
        img.save(out_buf, format="PNG")
    return out_buf.getvalue()


def build_qa_gold() -> list[dict[str, Any]]:
    """Build 25 gold QA questions covering single, multi, comparison, JD-fit, and unanswerable."""
    return [
        # --- Single-Candidate Questions (8) ---
        {
            "id": "q01",
            "category": "single_candidate",
            "question": "What master's degree and GPA did Alice Chen earn, and from which university?",
            "expected_answer": "Alice Chen earned an M.S. in Computer Science from the University of California, Berkeley with a GPA of 3.92/4.0.",
            "expected_keypoints": ["M.S.", "Computer Science", "Berkeley", "3.92"],
            "sources": [{"resume_id": "resume_01_alice_chen", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q02",
            "category": "single_candidate",
            "question": "What certifications does Alice Chen hold?",
            "expected_answer": "Alice Chen holds the AWS Certified Solutions Architect - Associate (2023-08) and AWS Certified Machine Learning - Specialty (2024-04).",
            "expected_keypoints": ["AWS Certified Solutions Architect", "AWS Certified Machine Learning"],
            "sources": [{"resume_id": "resume_01_alice_chen", "page": 2}],
            "answerable": True,
        },
        {
            "id": "q03",
            "category": "single_candidate",
            "question": "What project did Minh Quang Nguyen build for Vietnamese contracts, and which technologies did it use?",
            "expected_answer": "Minh Quang Nguyen built VietDoc Hybrid Search using Python, Qdrant, RapidOCR, and FastAPI.",
            "expected_keypoints": ["VietDoc Hybrid Search", "Qdrant", "RapidOCR", "FastAPI"],
            "sources": [{"resume_id": "resume_02_minh_nguyen", "page": 2}],
            "answerable": True,
        },
        {
            "id": "q04",
            "category": "single_candidate",
            "question": "What is Priya Patel's current role and how many clinical trial abstracts did her RAG assistant cover?",
            "expected_answer": "Priya Patel is an NLP Engineer at MedInsight AI, where she built a biomedical RAG assistant over 80,000 clinical trial abstracts.",
            "expected_keypoints": ["NLP Engineer", "MedInsight AI", "80,000"],
            "sources": [{"resume_id": "resume_04_priya_patel", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q05",
            "category": "single_candidate",
            "question": "Which university did Hannah Mueller attend and what frame rate did her YOLO and PaddleOCR models achieve?",
            "expected_answer": "Hannah Mueller attended the Technical University of Munich (M.Sc. in Robotics, Cognition, Intelligence) and achieved 60 FPS with YOLO and PaddleOCR models using ONNX Runtime.",
            "expected_keypoints": ["Technical University of Munich", "60 FPS", "ONNX Runtime"],
            "sources": [{"resume_id": "resume_06_hannah_mueller", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q06",
            "category": "single_candidate",
            "question": "What certification does Lucas Oliveira Silva hold and when was it issued?",
            "expected_answer": "Lucas Oliveira Silva holds the Google Cloud Professional Data Engineer certification issued in 2023-02.",
            "expected_keypoints": ["Google Cloud Professional Data Engineer", "2023-02"],
            "sources": [{"resume_id": "resume_05_lucas_silva", "page": 2}],
            "answerable": True,
        },
        {
            "id": "q07",
            "category": "single_candidate",
            "question": "What throughput gain did Kenji Takahashi achieve when deploying quantized LLMs via vLLM?",
            "expected_answer": "Kenji Takahashi achieved a 3.1x throughput gain deploying quantized Qwen and Llama models via vLLM and Docker on L4 GPUs.",
            "expected_keypoints": ["3.1x", "vLLM", "L4"],
            "sources": [{"resume_id": "resume_09_kenji_takahashi", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q08",
            "category": "single_candidate",
            "question": "How much did Sofia Rodriguez improve the Lighthouse performance score during her Next.js 14 migration?",
            "expected_answer": "Sofia Rodriguez improved the Lighthouse performance score from 62 to 96.",
            "expected_keypoints": ["62", "96", "Next.js 14"],
            "sources": [{"resume_id": "resume_08_sofia_rodriguez", "page": 1}],
            "answerable": True,
        },
        # --- Multi-Candidate Filtering Questions (6) ---
        {
            "id": "q09",
            "category": "multi_candidate",
            "question": "Which candidates hold the AWS Certified Machine Learning - Specialty certification?",
            "expected_answer": "Alice Chen and Kenji Takahashi hold the AWS Certified Machine Learning - Specialty certification.",
            "expected_keypoints": ["Alice Chen", "Kenji Takahashi"],
            "sources": [
                {"resume_id": "resume_01_alice_chen", "page": 2},
                {"resume_id": "resume_09_kenji_takahashi", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q10",
            "category": "multi_candidate",
            "question": "Which candidates hold the Certified Kubernetes Administrator (CKA) certification?",
            "expected_answer": "David Kim and Khoa Van Pham hold the Certified Kubernetes Administrator (CKA) certification.",
            "expected_keypoints": ["David Kim", "Khoa Van Pham"],
            "sources": [
                {"resume_id": "resume_03_david_kim", "page": 1},
                {"resume_id": "resume_24_khoa_pham", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q11",
            "category": "multi_candidate",
            "question": "Which candidates are located in Ho Chi Minh City, Vietnam?",
            "expected_answer": "Minh Quang Nguyen and Khoa Van Pham are located in Ho Chi Minh City, Vietnam.",
            "expected_keypoints": ["Minh Quang Nguyen", "Khoa Van Pham"],
            "sources": [
                {"resume_id": "resume_02_minh_nguyen", "page": 1},
                {"resume_id": "resume_24_khoa_pham", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q12",
            "category": "multi_candidate",
            "question": "Which candidates have experience with PaddleOCR?",
            "expected_answer": "Alice Chen and Hannah Mueller have experience with PaddleOCR.",
            "expected_keypoints": ["Alice Chen", "Hannah Mueller"],
            "sources": [
                {"resume_id": "resume_01_alice_chen", "page": 1},
                {"resume_id": "resume_06_hannah_mueller", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q13",
            "category": "multi_candidate",
            "question": "Which candidates have experience with both dbt and Snowflake?",
            "expected_answer": "Lucas Oliveira Silva and Fatima Al-Mansoor have experience with both dbt and Snowflake.",
            "expected_keypoints": ["Lucas Oliveira Silva", "Fatima Al-Mansoor"],
            "sources": [
                {"resume_id": "resume_05_lucas_silva", "page": 1},
                {"resume_id": "resume_22_fatima_almansoor", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q14",
            "category": "multi_candidate",
            "question": "Which candidates list Qdrant among their skills or projects?",
            "expected_answer": "Alice Chen and Minh Quang Nguyen list Qdrant among their skills or projects.",
            "expected_keypoints": ["Alice Chen", "Minh Quang Nguyen"],
            "sources": [
                {"resume_id": "resume_01_alice_chen", "page": 2},
                {"resume_id": "resume_02_minh_nguyen", "page": 1},
            ],
            "answerable": True,
        },
        # --- Cross-Candidate Comparison Questions (4) ---
        {
            "id": "q15",
            "category": "comparison",
            "question": "Compare Alice Chen and Minh Quang Nguyen in terms of RAG experience, OCR tools, and cloud certifications.",
            "expected_answer": "Alice Chen has 4 years of experience, built a hybrid RAG platform over 120,000 PDFs using FAISS/BM25 and PaddleOCR/PyMuPDF, and holds two AWS certifications (Solutions Architect Associate and ML Specialty). Minh Quang Nguyen has 3 years of experience, built a bilingual RAG chatbot over 35,000 PDFs using Qdrant and RapidOCR/PyMuPDF, and holds a Google TensorFlow Developer Certificate.",
            "expected_keypoints": ["Alice Chen", "Minh Quang Nguyen", "PaddleOCR", "RapidOCR", "AWS", "TensorFlow"],
            "sources": [
                {"resume_id": "resume_01_alice_chen", "page": 1},
                {"resume_id": "resume_02_minh_nguyen", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q16",
            "category": "comparison",
            "question": "Between David Kim and Omar Farooq, who manages more Kubernetes clusters and who has Go programming experience?",
            "expected_answer": "Omar Farooq managed 14 production Amazon EKS Kubernetes clusters across 3 AWS regions, while David Kim has Go programming experience building high-throughput microservices (18,000 req/s) on Kubernetes.",
            "expected_keypoints": ["Omar Farooq", "14", "David Kim", "Go"],
            "sources": [
                {"resume_id": "resume_03_david_kim", "page": 1},
                {"resume_id": "resume_07_omar_farooq", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q17",
            "category": "comparison",
            "question": "Compare Priya Patel and Claire Dubois on their RAG vector databases and target domains.",
            "expected_answer": "Priya Patel used FAISS for a biomedical/clinical trial RAG assistant (80,000 abstracts at MedInsight AI), whereas Claire Dubois used Pinecone and BM25 for multilingual French/English compliance RAG systems at Lumiere AI Paris.",
            "expected_keypoints": ["Priya Patel", "FAISS", "clinical", "Claire Dubois", "Pinecone", "compliance"],
            "sources": [
                {"resume_id": "resume_04_priya_patel", "page": 1},
                {"resume_id": "resume_13_claire_dubois", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q18",
            "category": "comparison",
            "question": "Who has more years of experience and stronger document OCR background: Alice Chen or Mei Ling Wong?",
            "expected_answer": "Alice Chen has more experience (4 years vs Mei Ling Wong's 1.5 years) and a stronger OCR background (PyMuPDF, PaddleOCR, and Scan2Schema for multi-column scanned documents, compared to Mei Ling Wong's PyMuPDF prototype work).",
            "expected_keypoints": ["Alice Chen", "4 years", "Mei Ling Wong", "1.5 years", "PaddleOCR"],
            "sources": [
                {"resume_id": "resume_01_alice_chen", "page": 1},
                {"resume_id": "resume_18_mei_wong", "page": 1},
            ],
            "answerable": True,
        },
        # --- Job Description Relevance Questions (3) ---
        {
            "id": "q19",
            "category": "jd_relevance",
            "question": "Based on the job description, who is the single most relevant candidate for the AI & Backend Engineer role and why?",
            "expected_answer": "Alice Chen is the most relevant candidate because she matches every required and preferred qualification: 4 years experience, Python/FastAPI, production hybrid RAG (BM25 + FAISS + reranker), PDF/OCR extraction (PyMuPDF, PaddleOCR), PostgreSQL, Docker/Kubernetes, offline RAG evaluation metrics, and two AWS certifications.",
            "expected_keypoints": ["Alice Chen", "FastAPI", "RAG", "FAISS", "Docker", "AWS"],
            "sources": [
                {"resume_id": "resume_01_alice_chen", "page": 1},
                {"resume_id": "resume_01_alice_chen", "page": 2},
            ],
            "answerable": True,
        },
        {
            "id": "q20",
            "category": "jd_relevance",
            "question": "Based on the job description, which candidate located in Ho Chi Minh City is the best fit for the AI & Backend Engineer role?",
            "expected_answer": "Minh Quang Nguyen is the best fit located in Ho Chi Minh City because he has 3 years of experience with Python, FastAPI, RAG (Qdrant, BM25, reranking), PDF/OCR parsing (PyMuPDF, RapidOCR), PostgreSQL, Docker, and AWS.",
            "expected_keypoints": ["Minh Quang Nguyen", "Ho Chi Minh City", "FastAPI", "RAG", "Qdrant", "RapidOCR"],
            "sources": [
                {"resume_id": "resume_02_minh_nguyen", "page": 1},
                {"resume_id": "resume_02_minh_nguyen", "page": 2},
            ],
            "answerable": True,
        },
        {
            "id": "q21",
            "category": "jd_relevance",
            "question": "Name the top three candidates most aligned with the AI & Backend Engineer job description.",
            "expected_answer": "The top candidates aligned with the job description are Alice Chen, Minh Quang Nguyen, and Claire Dubois (with Priya Patel and Kenji Takahashi also strong AI contenders).",
            "expected_keypoints": ["Alice Chen", "Minh Quang Nguyen"],
            "sources": [
                {"resume_id": "resume_01_alice_chen", "page": 1},
                {"resume_id": "resume_02_minh_nguyen", "page": 1},
            ],
            "answerable": True,
        },
        # --- Unanswerable Questions (4) ---
        {
            "id": "q22",
            "category": "unanswerable",
            "question": "What is Alice Chen's expected annual salary and notice period?",
            "expected_answer": "Cannot be determined from the provided resumes.",
            "expected_keypoints": [],
            "sources": [],
            "answerable": False,
        },
        {
            "id": "q23",
            "category": "unanswerable",
            "question": "Which candidate has production experience with COBOL mainframe banking systems?",
            "expected_answer": "Cannot be determined; no candidate in the provided resumes lists COBOL mainframe experience.",
            "expected_keypoints": [],
            "sources": [],
            "answerable": False,
        },
        {
            "id": "q24",
            "category": "unanswerable",
            "question": "What university did Zoe Martinez graduate from?",
            "expected_answer": "Cannot be determined; there is no resume for Zoe Martinez in the dataset.",
            "expected_keypoints": [],
            "sources": [],
            "answerable": False,
        },
        {
            "id": "q25",
            "category": "unanswerable",
            "question": "Does Minh Quang Nguyen require visa sponsorship or hold a valid US work permit?",
            "expected_answer": "Cannot be determined from the provided resumes.",
            "expected_keypoints": [],
            "sources": [],
            "answerable": False,
        },
    ]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    candidates = build_candidates()
    manifest: list[dict[str, Any]] = []
    ie_gold: dict[str, Any] = {}

    for idx, item in enumerate(candidates, start=1):
        resume_id = item["resume_id"]
        input_type = item["input_type"]
        layout = item["layout"]
        force_two_pages = item["force_two_pages"]
        profile = item["profile"]

        # Render vector PDF first
        if layout == "single_column":
            raw_pdf = _render_single_column_pdf(profile, force_two_pages=force_two_pages)
        elif layout == "multi_column":
            raw_pdf = _render_multi_column_pdf(profile, force_two_pages=force_two_pages)
        elif layout == "designed":
            raw_pdf = _render_designed_pdf(profile, force_two_pages=force_two_pages)
        else:
            raise ValueError(f"Unknown layout: {layout}")

        # Convert to target input format
        if input_type == "text_pdf":
            filename = f"{resume_id}.pdf"
            out_path = DATA_DIR / filename
            out_path.write_bytes(raw_pdf)
            doc = fitz.open(stream=raw_pdf, filetype="pdf")
            num_pages = len(doc)
            doc.close()
        elif input_type == "scanned_pdf":
            filename = f"{resume_id}.pdf"
            out_path = DATA_DIR / filename
            scanned_bytes = _pdf_bytes_to_scanned_pdf(raw_pdf, seed=idx + 100)
            out_path.write_bytes(scanned_bytes)
            doc = fitz.open(stream=scanned_bytes, filetype="pdf")
            num_pages = len(doc)
            doc.close()
        elif input_type == "image":
            ext = item.get("image_ext", "png")
            filename = f"{resume_id}.{ext}"
            out_path = DATA_DIR / filename
            img_bytes = _pdf_bytes_to_image(raw_pdf, seed=idx + 200, ext=ext)
            out_path.write_bytes(img_bytes)
            num_pages = 1
        else:
            raise ValueError(f"Unknown input_type: {input_type}")

        manifest.append(
            {
                "resume_id": resume_id,
                "filename": filename,
                "input_type": input_type,
                "layout": layout,
                "pages": num_pages,
                "in_ie_gold": bool(item["ie_gold"]),
            }
        )

        if item["ie_gold"]:
            ie_gold[resume_id] = {
                "resume_id": resume_id,
                "source_file": filename,
                "input_type": input_type,
                "layout": layout,
                "name": profile["name"],
                "email": profile["email"],
                "phone": profile["phone"],
                "location": profile["location"],
                "summary": profile["summary"],
                "education": profile["education"],
                "experience": profile["experience"],
                "skills": profile["skills"],
                "projects": profile["projects"],
                "certifications": profile["certifications"],
            }

    manifest_path = ROOT_DIR / "data" / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    ie_gold_path = LABELS_DIR / "ie_gold.json"
    ie_gold_path.write_text(json.dumps(ie_gold, indent=2, ensure_ascii=False), encoding="utf-8")

    qa_gold = build_qa_gold()
    qa_gold_path = LABELS_DIR / "qa_gold.jsonl"
    with qa_gold_path.open("w", encoding="utf-8") as f:
        for row in qa_gold:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Print distribution summary
    by_type: dict[str, int] = {}
    by_layout: dict[str, int] = {}
    for m in manifest:
        by_type[m["input_type"]] = by_type.get(m["input_type"], 0) + 1
        by_layout[m["layout"]] = by_layout.get(m["layout"], 0) + 1
    print(f"Generated {len(manifest)} resumes in {DATA_DIR}")
    print(f"  By format: {by_type}")
    print(f"  By layout: {by_layout}")
    print(f"Generated {len(ie_gold)} IE gold labels in {ie_gold_path}")
    print(f"Generated {len(qa_gold)} QA gold questions in {qa_gold_path}")


if __name__ == "__main__":
    main()
