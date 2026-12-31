"""Assemble the 30-Resume, 100% Real External Open-Source Dataset (ZERO synthetic resumes)
with exact 10x3x3 balance (10 text_pdf, 10 scanned_pdf, 10 image; 10 single, 10 multi, 10 designed),
15 balanced hand-verified IE gold labels (5x3x3), and 30 QA gold questions (incl. 5 unanswerable).
"""

from __future__ import annotations

import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pymupdf as fitz
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from scripts.generate_dataset import _apply_scan_effect, _pdf_bytes_to_scanned_pdf

CUR_RESUMES = ROOT_DIR / "data" / "resumes"
STAGING = ROOT_DIR / "data" / "external_staging_30"
BACKUP_EXT = ROOT_DIR / "data" / "_ext13_backup"
LABELS_DIR = ROOT_DIR / "labels"


def _image_to_scanned_pdf(img_path: Path, seed: int) -> bytes:
    """Apply realistic scanner tilt/noise/contrast to a real PNG/JPG and embed as an image-only PDF."""
    img = Image.open(img_path).convert("RGB")
    # Scale to ~1450px height for realistic 180 DPI A4/Letter scan size
    w, h = img.size
    if h > 1650:
        scale = 1550.0 / h
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    scanned = _apply_scan_effect(img, seed=seed, photo_style=False)
    img_buf = io.BytesIO()
    scanned.save(img_buf, format="JPEG", quality=82)
    img_bytes = img_buf.getvalue()

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=img_bytes)
    out = doc.tobytes()
    doc.close()
    return out


def _image_to_photo_jpg(img_path: Path, seed: int) -> bytes:
    """Convert a high-res template PNG to a realistic mobile-photo-style JPG."""
    img = Image.open(img_path).convert("RGB")
    w, h = img.size
    if h > 1750:
        scale = 1650.0 / h
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    photo = _apply_scan_effect(img, seed=seed, photo_style=True)
    buf = io.BytesIO()
    photo.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def build_15_ie_gold() -> dict[str, dict[str, Any]]:
    """15 hand-verified IE gold labels (100% real external, balanced 5x3x3 across format & layout)."""
    return {
        # --- 5 TEXT PDFs (2 single, 2 multi, 1 designed) ---
        "r01_byungjin_park": {
            "resume_id": "r01_byungjin_park",
            "source_file": "r01_byungjin_park.pdf",
            "input_type": "text_pdf",
            "layout": "designed",
            "name": "Byungjin Park",
            "email": "posquit0.bj@gmail.com",
            "phone": "(+82) 10-9030-1843",
            "education": [
                {"institution": "POSTECH (Pohang University of Science and Technology)", "degree": "B.S.", "field": "Computer Science and Engineering", "start_date": "Mar. 2010", "end_date": "Aug. 2017", "gpa": None}
            ],
            "experience": [
                {"company": "Dunamu Inc.", "title": "DevOps Engineer"},
                {"company": "Danggeun Pay Inc. (KarrotPay)", "title": "Founding Member & Site Reliability Engineer & Infrastructure Team Lead"},
                {"company": "Danggeun Market Inc.", "title": "Site Reliability Engineer"},
                {"company": "Kasa", "title": "Founding Member & Director of Infrastructure Division"},
                {"company": "Omnious. Co., Ltd.", "title": "Software Architect"},
                {"company": "PLAT Corp.", "title": "Co-founder & Software Engineer"},
                {"company": "R.O.K Cyber Command, MND", "title": "Software Engineer & Security Researcher"},
                {"company": "ShitOne Corp.", "title": "Software Engineer"},
            ],
            "skills": ["AWS", "Kubernetes", "Terraform", "Docker", "ArgoCD", "Kustomize", "Istio", "Kafka", "Elasticsearch", "Grafana", "InfluxDB", "Ansible", "Packer", "Node.js", "Kong", "Okta", "CircleCI"],
            "projects": [],
            "certifications": [
                {"name": "AWS Certified Advanced Networking - Specialty"},
                {"name": "AWS Certified Security - Specialty"},
                {"name": "AWS Certified Solutions Architect - Professional"},
                {"name": "AWS Certified SysOps Administrator - Associate"},
                {"name": "Certified Kubernetes Application Developer (CKAD)"},
                {"name": "HashiCorp Certified: Terraform Authoring and Operations Professional"},
                {"name": "HashiCorp Certified: Terraform Associate (003)"},
                {"name": "HashiCorp Certified: Consul Associate (003)"},
                {"name": "HashiCorp Certified: Vault Associate (003)"},
            ],
        },
        "r02_marissa_mayer": {
            "resume_id": "r02_marissa_mayer",
            "source_file": "r02_marissa_mayer.pdf",
            "input_type": "text_pdf",
            "layout": "multi_column",
            "name": "Marissa Mayer",
            "email": "mmayer@yahoo-inc.com",
            "phone": "000-00-0000",
            "education": [
                {"institution": "Stanford University", "degree": "M.S.", "field": "Computer Science"},
                {"institution": "Stanford University", "degree": "B.S.", "field": "Symbolic Systems"},
            ],
            "experience": [
                {"company": "Yahoo!", "title": "President & CEO"},
                {"company": "Google", "title": "Vice President of Location & Services"},
                {"company": "Google", "title": "Vice President of Search Products & UX"},
                {"company": "Google", "title": "Product Manager & UI Lead"},
            ],
            "skills": ["UX", "Mobile Devices & Applications", "Product Management & Marketing", "English", "Spanish", "German"],
            "projects": [],
            "certifications": [],
        },
        "r03_debarghya_das": {
            "resume_id": "r03_debarghya_das",
            "source_file": "r03_debarghya_das.pdf",
            "input_type": "text_pdf",
            "layout": "multi_column",
            "name": "Debarghya Das",
            "email": "deedy@fb.com",
            "phone": "607.379.5733",
            "education": [
                {"institution": "Cornell University", "degree": "MEng", "field": "Computer Science"},
                {"institution": "Cornell University", "degree": "BS", "field": "Computer Science"},
                {"institution": "La Martiniere for Boys", "degree": "High School", "field": None},
            ],
            "experience": [
                {"company": "Facebook", "title": "Software Engineer"},
                {"company": "Coursera", "title": "KPCB Fellow + Software Engineering Intern"},
                {"company": "Google", "title": "Software Engineering Intern"},
                {"company": "Phabricator", "title": "Open Source Contributor & Team Leader"},
                {"company": "Cornell Robot Learning Lab", "title": "Researcher"},
                {"company": "Cornell Phonetics Lab", "title": "Head Undergraduate Researcher"},
            ],
            "skills": ["Java", "Shell", "Python", "Javascript", "OCaml", "Matlab", "Rails", "LaTeX", "C", "C++", "CSS", "PHP", "Assembly", "AS3", "iOS", "Android", "MySQL"],
            "projects": [{"name": "PlanIt"}, {"name": "QuickTongue"}],
            "certifications": [],
        },
        "r04_sourabh_bajaj": {
            "resume_id": "r04_sourabh_bajaj",
            "source_file": "r04_sourabh_bajaj.pdf",
            "input_type": "text_pdf",
            "layout": "single_column",
            "name": "Sourabh Bajaj",
            "email": "sourabh@sourabhbajaj.com",
            "phone": "+1-123-456-7890",
            "education": [
                {"institution": "Georgia Institute of Technology", "degree": "Master of Science", "field": "Computer Science"},
                {"institution": "Birla Institute of Technology and Science", "degree": "Bachelor of Engineering", "field": "Electrical and Electronics"},
            ],
            "experience": [
                {"company": "Google", "title": "Software Engineer"},
                {"company": "Coursera", "title": "Senior Software Engineer"},
                {"company": "Lucena Research", "title": "Data Scientist"},
                {"company": "Georgia Institute of Technology", "title": "Research and Teaching Assistant"},
            ],
            "skills": ["TensorFlow", "Apache Beam", "Python", "R", "Docker", "AWS", "Hadoop", "Cassandra", "Amazon Redshift", "D3", "Machine Learning"],
            "projects": [
                {"name": "QuantSoftware Toolkit"},
                {"name": "GitHub Visualization"},
                {"name": "Recommendation System"},
                {"name": "Mac Setup"},
            ],
            "certifications": [],
        },
        "r06_stephen_xu": {
            "resume_id": "r06_stephen_xu",
            "source_file": "r06_stephen_xu.pdf",
            "input_type": "text_pdf",
            "layout": "single_column",
            "name": "Stephen Xu",
            "email": "stxu@hmc.edu",
            "phone": None,
            "education": [
                {"institution": "Harvey Mudd College", "degree": "Bachelor's of Science", "field": "Computer Science and Mathematics"},
            ],
            "experience": [
                {"company": "Microscopic Circus, Schrodinger's University", "title": "Subatomic Shepherd and Caffeine Connoisseur"},
                {"company": "Organic Stupidity Startup", "title": "AI Wrangler and Code Ninja"},
                {"company": "Pixels & Profit Interactive", "title": "Digital Playground Architect"},
                {"company": "Bits & Bytes Consulting", "title": "Code Conjurer Intern"},
            ],
            "skills": ["JavaScript", "Python", "C/C++", "HTML/CSS", "Java", "Bash", "R", "Flutter", "Dart", "React", "Astro", "Svelte", "Tailwind CSS", "Git", "UNIX", "Docker", "Caddy", "NGINX", "Google Cloud Platform"],
            "projects": [{"name": "Hyperschedule"}],
            "certifications": [],
        },
        # --- 5 SCANNED PDFs (1 single, 3 multi, 1 designed) ---
        "r11_adrien_friggeri": {
            "resume_id": "r11_adrien_friggeri",
            "source_file": "r11_adrien_friggeri.pdf",
            "input_type": "scanned_pdf",
            "layout": "multi_column",
            "name": "Adrien Friggeri",
            "email": "adrien@friggeri.net",
            "phone": None,
            "education": [
                {"institution": "DNET/INRIA, LIP/ENS de Lyon", "degree": "Ph.D. candidate", "field": "Computer Science"},
                {"institution": "IXXI, Ecole Normale Superieure de Lyon", "degree": "M.Sc.", "field": "Computer Science"},
                {"institution": "Ecole Normale Superieure de Lyon", "degree": "B.Sc.", "field": "Computer Science"},
                {"institution": "Lycee Fenelon, Lycee Louis le Grand", "degree": "Classes Preparatoires aux Grandes Ecoles", "field": "Mathematics and Physics"},
                {"institution": "Lycee Louis le Grand", "degree": "French Baccalaureat S.", "field": "Mathematics and Physics"},
            ],
            "experience": [
                {"company": "LIP6/CNRS, Paris", "title": "Research Internship"},
                {"company": "ISCPIF/CNRS, Paris", "title": "Research Internship"},
                {"company": "LIP6/CNRS, Paris", "title": "Research Internship"},
                {"company": "Kelkoo.com", "title": "Summer job"},
                {"company": "MonsieurPrix.com", "title": "Summer job"},
            ],
            "skills": ["JavaScript", "node.js", "Python", "C", "OCaml", "CSS3", "HTML5"],
            "projects": [{"name": "Who did I forget ?"}, {"name": "Fellows"}, {"name": "Happy Flu"}],
            "certifications": [],
        },
        "r12_jan_kuester": {
            "resume_id": "r12_jan_kuester",
            "source_file": "r12_jan_kuester.pdf",
            "input_type": "scanned_pdf",
            "layout": "designed",
            "name": "Jan Kuster",
            "email": "info@jankuester.com",
            "phone": None,
            "education": [
                {"institution": "University of Bremen", "degree": "M.Sc.", "field": "Digital Media"},
            ],
            "experience": [
                {"company": "University of Bremen", "title": "Software Engineer"},
                {"company": "We4IT", "title": "IT Consultant"},
                {"company": "University of Bremen", "title": "Scientific Employee"},
                {"company": "University of Bremen", "title": "Student Assistant"},
            ],
            "skills": ["Javascript", "Blaze", "Meteor", "Bootstrap", "MongoDB", "HTML/CSS", "LaTeX", "Java", "XPages", "Webstorm", "Git", "Sourcetree", "Linux", "Office"],
            "projects": [{"name": "Master Project - PrIMA"}],
            "certifications": [],
        },
        "r13_john_public": {
            "resume_id": "r13_john_public",
            "source_file": "r13_john_public.pdf",
            "input_type": "scanned_pdf",
            "layout": "single_column",
            "name": "John Q. Public",
            "email": "jpublic@example.edu",
            "phone": "555-356-7936",
            "education": [
                {"institution": "University of California, Berkeley", "degree": "B.S.", "field": "Computer Science & Engineering"},
            ],
            "experience": [
                {"company": "ACME, Inc", "title": "Web Developer"},
                {"company": "AJAX Hosting", "title": "Lead Developer"},
                {"company": "TinySoft", "title": "Web Designer & Developer"},
            ],
            "skills": ["Prolog", "Haskell", "AWK", "Erlang", "Scheme", "ML", "XML", "JSON", "SOAP", "REST", "MySQL", "PostgreSQL", "Microsoft SQL", "SVN", "Vim", "Emacs"],
            "projects": [],
            "certifications": [],
        },
        "r18_sean_omurchu": {
            "resume_id": "r18_sean_omurchu",
            "source_file": "r18_sean_omurchu.pdf",
            "input_type": "scanned_pdf",
            "layout": "multi_column",
            "name": "Sean O Murchu",
            "email": "sean@example.com",
            "phone": "+353 1 555 0100",
            "education": [
                {"institution": "Tallaght Institute of Technology", "degree": "M.Sc.", "field": "Computer Science"},
            ],
            "experience": [
                {"company": "Acme Corp", "title": "Senior Software Engineer"},
                {"company": "Liffey Labs", "title": "Software Engineer"},
            ],
            "skills": ["Scala", "Haskell", "Go", "Kafka", "AWS", "Kubernetes"],
            "projects": [{"name": "open-source: kafka-idempotent"}],
            "certifications": [{"name": "Certified Kubernetes Administrator"}],
        },
        "r19_harkunwar_kochar": {
            "resume_id": "r19_harkunwar_kochar",
            "source_file": "r19_harkunwar_kochar.pdf",
            "input_type": "scanned_pdf",
            "layout": "multi_column",
            "name": "Harkunwar Kochar",
            "email": "hello@example.com",
            "phone": "604-123-4567",
            "education": [
                {"institution": "University of British Columbia", "degree": "BSc", "field": "Computer Science"},
            ],
            "experience": [
                {"company": "Splunk", "title": "Software Engineer"},
                {"company": "AppNeta", "title": "Full Stack Developer Intern"},
                {"company": "Better Way Lighting", "title": "Embedded System Developer"},
            ],
            "skills": ["C", "C++", "CSS", "HTML5", "Java", "JavaScript", "Rust", "TypeScript", "NodeJS", "Firebase", "Git", "Flutter", "Express", "Arduino", "AWS", "React", "Terraform", "Cypress", "Selenium"],
            "projects": [
                {"name": "NUTRI - NUTRITION TRACKER APP"},
                {"name": "CYCSAFE VEST"},
                {"name": "ROOT CHECKER"},
            ],
            "certifications": [],
        },
        # --- 5 IMAGES (2 single, 3 designed) ---
        "r21_john_doe_dark": {
            "resume_id": "r21_john_doe_dark",
            "source_file": "r21_john_doe_dark.png",
            "input_type": "image",
            "layout": "designed",
            "name": "John Doe",
            "email": "john.doe@email.com",
            "phone": "0123 456789",
            "education": [
                {"institution": "University A", "degree": "Master of Arts", "field": "Hacking and Computer Penetration"},
                {"institution": "University B", "degree": "Bachelor of Science", "field": "Engineering"},
            ],
            "experience": [
                {"company": "Company A", "title": "Developer"},
                {"company": "Company B", "title": "Frontend Developer"},
                {"company": "Company C", "title": "Trainee"},
            ],
            "skills": ["HTML5", "CSS3", "JavaScript", "Node.js", "Angular 2", "TypeScript", "ES.Next", "Docker", "Adobe Photoshop", "Illustrator"],
            "projects": [],
            "certifications": [],
        },
        "r23_gayle_mcdowell": {
            "resume_id": "r23_gayle_mcdowell",
            "source_file": "r23_gayle_mcdowell.png",
            "input_type": "image",
            "layout": "single_column",
            "name": "Gayle L. McDowell",
            "email": "gayle@careercup.com",
            "phone": "(555) 555-1212",
            "education": [
                {"institution": "University of Pennsylvania", "degree": "M.S.E.", "field": "Computer and Information Science"},
                {"institution": "University of Pennsylvania", "degree": "B.S.E.", "field": "Computer Science Engineering"},
            ],
            "experience": [
                {"company": "Apple Computer", "title": "Software Engineer, Intern"},
                {"company": "Microsoft Corporation", "title": "Lead Student Ambassador"},
                {"company": "University of Pennsylvania", "title": "Head Teaching Assistant"},
                {"company": "Microsoft Corporation", "title": "Software Design Engineer, Intern"},
            ],
            "skills": ["C++", "C", "Java", "Objective-C", "C#.NET", "SQL", "JavaScript", "XSLT", "XML (XSD) Schema", "Visual Studio", "Microsoft SQL Server", "Eclipse", "XCode", "Interface Builder"],
            "projects": [{"name": "Multi-User Drawing Tool"}, {"name": "Synchronized Calendar"}, {"name": "Operating System"}],
            "certifications": [],
        },
        "r24_patrik_goldschmidt": {
            "resume_id": "r24_patrik_goldschmidt",
            "source_file": "r24_patrik_goldschmidt.png",
            "input_type": "image",
            "layout": "designed",
            "name": "Patrik Goldschmidt",
            "email": "goldschmidt.patrik@gmail.com",
            "phone": None,
            "education": [
                {"institution": "Brno University of Technology", "degree": "Ph.D.", "field": "Information Technology"},
                {"institution": "Brno University of Technology", "degree": "B.Sc. & M.Sc.", "field": "Information Technology"},
            ],
            "experience": [
                {"company": "Kempelen Institute of Intelligent Technologies", "title": "Researcher"},
                {"company": "Inria", "title": "Visiting Researcher"},
                {"company": "CESNET", "title": "R&D Engineer"},
            ],
            "skills": ["Python", "Jupyter", "matplotlib", "numpy", "pandas", "polars", "scikit-learn", "scipy", "seaborn", "shap", "pytorch", "pytorch geometric", "pyod", "xgboost", "Bash", "C", "C++", "git", "Claude Code", "SQL", "Linux", "W&B", "Wireshark", "NetFlow", "PCAP"],
            "projects": [
                {"name": "NIKTEF"},
                {"name": "Mapping Public Datasets for Network Intrusion Detection"},
            ],
            "certifications": [],
        },
        "r25_jane_doe_madrid": {
            "resume_id": "r25_jane_doe_madrid",
            "source_file": "r25_jane_doe_madrid.png",
            "input_type": "image",
            "layout": "designed",
            "name": "Jane Doe",
            "email": "jane.doe@example.com",
            "phone": "+1 (555) 123-4567",
            "education": [
                {"institution": "State University", "degree": "BSc", "field": "Computer Science"},
            ],
            "experience": [
                {"company": "Tech Corp", "title": "Full-stack Engineer Intern"},
                {"company": "Self Employed", "title": "Open Source Contributor / Hobbyist Software Engineer"},
                {"company": "Retail Co.", "title": "Infrastructure Administrator"},
            ],
            "skills": ["React", "Typescript", "FastAPI", "Svelte", "Vite", "Tailwind", "NodeJS", "Express", "WebSockets", "Astro", "DynamoDB", "MongoDB", "Redis", "Postgres", "Prisma", "SQLite", "Firestore", "AWS", "GitHub Actions", "Docker", "Nginx", "Vercel", "Cloudflare", "Go", "Zig", "C", "C++", "MCPs", "OpenRouter", "OpenCode", "Agentic Skills", "Python", "Jest", "Stripe"],
            "projects": [
                {"name": "Task Tracker"},
                {"name": "Realtime Chat"},
                {"name": "Storefront"},
            ],
            "certifications": [{"name": "Full-Stack Developer Professional Certificate"}],
        },
        "r27_ban_gueco": {
            "resume_id": "r27_ban_gueco",
            "source_file": "r27_ban_gueco.jpg",
            "input_type": "image",
            "layout": "single_column",
            "name": "Ban Gueco",
            "email": None,
            "phone": None,
            "education": [
                {"institution": "Metropolitan University", "degree": "Bachelor of Science", "field": "Computer Science"},
            ],
            "experience": [
                {"company": "Nimble Labs", "title": "Full Stack Developer"},
                {"company": "AstraTech Solutions", "title": "Senior Software Engineer"},
            ],
            "skills": ["TypeScript", "JavaScript", "Go", "Bash", "HTML", "CSS", "React", "Next.js", "Sveltekit", "Node.js", "Express", "Bun", "Hono", "Postman", "Docker", "Git", "Github Actions"],
            "projects": [
                {"name": "FleetOps Manager"},
                {"name": "CityWatch Incident Tracker"},
            ],
            "certifications": [],
        },
    }


def build_30_qa_gold() -> list[dict[str, Any]]:
    """30 gold QA questions on 100% real external resumes (10 single, 8 multi, 4 compare, 3 JD, 5 unanswerable)."""
    return [
        # --- Single-Candidate Questions (10: covering Text PDF, Scanned PDF, PNG, JPG & Pages 1-3) ---
        {
            "id": "q01",
            "category": "single_candidate",
            "question": "Which HashiCorp certifications does Byungjin Park hold?",
            "expected_answer": "Byungjin Park holds four HashiCorp certifications: Terraform Authoring and Operations Professional (2024), Terraform Associate (003) (2023), Consul Associate (003) (2024), and Vault Associate (003) (2025).",
            "expected_keypoints": ["Terraform", "Consul", "Vault"],
            "sources": [{"resume_id": "r01_byungjin_park", "page": 3}],
            "answerable": True,
        },
        {
            "id": "q02",
            "category": "single_candidate",
            "question": "What degrees did Marissa Mayer earn at Stanford University?",
            "expected_answer": "Marissa Mayer earned an M.S. in Computer Science (1997-1999) and a B.S. in Symbolic Systems (1993-1997) at Stanford University.",
            "expected_keypoints": ["M.S.", "Computer Science", "B.S.", "Symbolic Systems", "Stanford"],
            "sources": [{"resume_id": "r02_marissa_mayer", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q03",
            "category": "single_candidate",
            "question": "What cumulative GPA did Debarghya Das earn at Cornell University, and what team did he work on at Google?",
            "expected_answer": "Debarghya Das earned a cumulative GPA of 3.83/4.0 at Cornell University and worked on the YouTube Captions team at Google.",
            "expected_keypoints": ["3.83", "Cornell", "YouTube Captions"],
            "sources": [{"resume_id": "r03_debarghya_das", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q04",
            "category": "single_candidate",
            "question": "Which open-source projects or libraries did Sourabh Bajaj work on at Google?",
            "expected_answer": "At Google, Sourabh Bajaj worked on TensorFlow (APIs and performance on TPUs) and Apache Beam.",
            "expected_keypoints": ["TensorFlow", "Apache Beam"],
            "sources": [{"resume_id": "r04_sourabh_bajaj", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q05",
            "category": "single_candidate",
            "question": "What open-source scheduler project does Stephen Xu maintain, how many users does it serve, and what technologies does it use?",
            "expected_answer": "Stephen Xu maintains Hyperschedule, serving 7000+ users at the Claremont Consortium, built with TypeScript, React, and MongoDB.",
            "expected_keypoints": ["Hyperschedule", "7000", "React", "MongoDB"],
            "sources": [{"resume_id": "r06_stephen_xu", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q06",
            "category": "single_candidate",
            "question": "What open-source web browser rendering engine is Wu Yu Wei a Technical Steering Committee member of, and what language is it written in?",
            "expected_answer": "Wu Yu Wei is a member of the Technical Steering Committee for Servo, a standalone web browser rendering engine written in Rust.",
            "expected_keypoints": ["Servo", "Rust"],
            "sources": [{"resume_id": "r08_wu_yu_wei", "page": 2}],
            "answerable": True,
        },
        {
            "id": "q07",
            "category": "single_candidate",
            "question": "What open-source Scala library did Sean O Murchu build and what certification does he hold?",
            "expected_answer": "Sean O Murchu built the open-source Scala library kafka-idempotent and holds the Certified Kubernetes Administrator (CNCF) certification.",
            "expected_keypoints": ["kafka-idempotent", "Certified Kubernetes Administrator"],
            "sources": [{"resume_id": "r18_sean_omurchu", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q08",
            "category": "single_candidate",
            "question": "What project won Gayle L. McDowell Third Prize in Senior Design Projects, and which technologies did it use?",
            "expected_answer": "Gayle L. McDowell won Third Prize in Senior Design Projects for Synchronized Calendar, which used C#.NET, SQL, and XML.",
            "expected_keypoints": ["Synchronized Calendar", "SQL", "XML"],
            "sources": [{"resume_id": "r23_gayle_mcdowell", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q09",
            "category": "single_candidate",
            "question": "What ML-based DDoS mitigation framework did Patrik Goldschmidt design at CESNET, and what percentage of DDoS traffic did it mitigate?",
            "expected_answer": "At CESNET, Patrik Goldschmidt designed Windower, an ML-based DDoS mitigation framework mitigating 99% of DDoS traffic in real-time.",
            "expected_keypoints": ["Windower", "99%", "DDoS"],
            "sources": [{"resume_id": "r24_patrik_goldschmidt", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q10",
            "category": "single_candidate",
            "question": "What ML research did Charlie Kelmeckis conduct at Stanford AI Lab, and what conference did he co-author a paper for?",
            "expected_answer": "At Stanford AI Lab, Charlie Kelmeckis researched LLM efficiency, implemented novel pruning techniques reducing model size by 30% while maintaining 95% accuracy, and co-authored a paper submitted to NeurIPS 2025.",
            "expected_keypoints": ["30%", "95%", "NeurIPS 2025"],
            "sources": [{"resume_id": "r26_charlie_kelmeckis", "page": 1}],
            "answerable": True,
        },
        # --- Multi-Candidate Filtering Questions (8: 100% real external!) ---
        {
            "id": "q11",
            "category": "multi_candidate",
            "question": "Which candidates worked or interned at Google?",
            "expected_answer": "Marissa Mayer, Debarghya Das, Sourabh Bajaj, and Huiming Sun worked or interned at Google.",
            "expected_keypoints": ["Marissa Mayer", "Debarghya Das", "Sourabh Bajaj", "Huiming Sun"],
            "sources": [
                {"resume_id": "r02_marissa_mayer", "page": 1},
                {"resume_id": "r03_debarghya_das", "page": 1},
                {"resume_id": "r04_sourabh_bajaj", "page": 1},
                {"resume_id": "r07_huiming_sun", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q12",
            "category": "multi_candidate",
            "question": "Which candidates attended Carnegie Mellon University?",
            "expected_answer": "Jordan Michaels and Chi Zhang attended Carnegie Mellon University.",
            "expected_keypoints": ["Jordan Michaels", "Chi Zhang"],
            "sources": [
                {"resume_id": "r28_jordan_michaels", "page": 1},
                {"resume_id": "r30_chi_zhang", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q13",
            "category": "multi_candidate",
            "question": "Which candidates attended Stanford University?",
            "expected_answer": "Marissa Mayer and Charlie Kelmeckis attended Stanford University.",
            "expected_keypoints": ["Marissa Mayer", "Charlie Kelmeckis"],
            "sources": [
                {"resume_id": "r02_marissa_mayer", "page": 1},
                {"resume_id": "r26_charlie_kelmeckis", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q14",
            "category": "multi_candidate",
            "question": "Which candidates attended the University of California, Berkeley?",
            "expected_answer": "John Q. Public and Charlie Kelmeckis attended the University of California, Berkeley.",
            "expected_keypoints": ["John Q. Public", "Charlie Kelmeckis"],
            "sources": [
                {"resume_id": "r13_john_public", "page": 1},
                {"resume_id": "r26_charlie_kelmeckis", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q15",
            "category": "multi_candidate",
            "question": "Which candidates have hands-on experience with Terraform?",
            "expected_answer": "Byungjin Park and Harkunwar Kochar have hands-on experience with Terraform.",
            "expected_keypoints": ["Byungjin Park", "Harkunwar Kochar"],
            "sources": [
                {"resume_id": "r01_byungjin_park", "page": 1},
                {"resume_id": "r19_harkunwar_kochar", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q16",
            "category": "multi_candidate",
            "question": "Which candidates hold a Kubernetes certification (CKA or CKAD)?",
            "expected_answer": "Byungjin Park (CKAD) and Sean O Murchu (CKA) hold Kubernetes certifications.",
            "expected_keypoints": ["Byungjin Park", "Sean"],
            "sources": [
                {"resume_id": "r01_byungjin_park", "page": 3},
                {"resume_id": "r18_sean_omurchu", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q17",
            "category": "multi_candidate",
            "question": "Which candidates list PyTorch among their skills or projects?",
            "expected_answer": "Alex Webb, Patrik Goldschmidt, Charlie Kelmeckis, and Jordan Michaels list PyTorch among their skills or projects.",
            "expected_keypoints": ["Alex Webb", "Patrik Goldschmidt", "Charlie Kelmeckis", "Jordan Michaels"],
            "sources": [
                {"resume_id": "r10_alex_webb", "page": 1},
                {"resume_id": "r24_patrik_goldschmidt", "page": 1},
                {"resume_id": "r26_charlie_kelmeckis", "page": 1},
                {"resume_id": "r28_jordan_michaels", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q18",
            "category": "multi_candidate",
            "question": "Which candidates have experience with Apache Kafka?",
            "expected_answer": "Byungjin Park and Sean O Murchu have experience with Kafka.",
            "expected_keypoints": ["Byungjin Park", "Sean"],
            "sources": [
                {"resume_id": "r01_byungjin_park", "page": 2},
                {"resume_id": "r18_sean_omurchu", "page": 1},
            ],
            "answerable": True,
        },
        # --- Cross-Candidate Comparison Questions (4) ---
        {
            "id": "q19",
            "category": "comparison",
            "question": "Compare Byungjin Park and Sean O Murchu on their Kubernetes certifications, programming/cloud stack, and work locations.",
            "expected_answer": "Byungjin Park (Seoul, South Korea) holds CKAD plus 4 AWS and 4 HashiCorp certifications, working with AWS, Kubernetes, Terraform, ArgoCD, and Kafka. Sean O Murchu (Tallaght/Dublin, Ireland) holds CKA, specializes in Scala, Haskell, Go, Kafka, AWS, and Kubernetes, and built kafka-idempotent.",
            "expected_keypoints": ["Byungjin Park", "CKAD", "Seoul", "Sean", "CKA", "Dublin"],
            "sources": [
                {"resume_id": "r01_byungjin_park", "page": 3},
                {"resume_id": "r18_sean_omurchu", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q20",
            "category": "comparison",
            "question": "Compare Debarghya Das and Gayle L. McDowell on their universities and tech company internships.",
            "expected_answer": "Debarghya Das attended Cornell University (BS and MEng in CS) and interned at Coursera and Google (joining Facebook full-time). Gayle L. McDowell attended the University of Pennsylvania (B.S.E. and M.S.E.) and interned at Apple Computer and Microsoft Corporation.",
            "expected_keypoints": ["Debarghya Das", "Cornell", "Google", "Gayle", "Pennsylvania", "Microsoft"],
            "sources": [
                {"resume_id": "r03_debarghya_das", "page": 1},
                {"resume_id": "r23_gayle_mcdowell", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q21",
            "category": "comparison",
            "question": "Compare Alex Webb and Patrik Goldschmidt on their AI/ML research domains and technical toolkits.",
            "expected_answer": "Alex Webb focuses on computer vision, NLP, and reinforcement learning (DeepMind intern; Image Captioning with CNN/LSTM, Sentiment Analysis API with Hugging Face/Flask, TensorFlow, PyTorch, OpenCV, Docker). Patrik Goldschmidt focuses on cybersecurity and AI for network intrusion/DDoS/fraud detection (Kempelen Institute, Inria, CESNET; PyTorch, PyTorch Geometric, scikit-learn, XGBoost, SHAP, C/C++, Linux).",
            "expected_keypoints": ["Alex Webb", "DeepMind", "Hugging Face", "Patrik Goldschmidt", "DDoS", "PyTorch"],
            "sources": [
                {"resume_id": "r10_alex_webb", "page": 1},
                {"resume_id": "r24_patrik_goldschmidt", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q22",
            "category": "comparison",
            "question": "Compare Charlie Kelmeckis and Jordan Michaels on their graduate degrees and ML/systems projects.",
            "expected_answer": "Charlie Kelmeckis earned an M.S. in CS at Stanford (3.85 GPA) and built CodeCollab and ML Pipeline Optimizer (Python, TensorFlow, Docker, Kubernetes; 500+ stars) plus LLM pruning research at Stanford AI Lab. Jordan Michaels earned an M.S. in Computer Systems at Carnegie Mellon University (3.81 GPA) and built Lunar Navigation Bot (YOLOv6, Jetson Nano) and SpeechSync Streamer (Whisper + MarianMT).",
            "expected_keypoints": ["Charlie Kelmeckis", "Stanford", "ML Pipeline Optimizer", "Jordan Michaels", "Carnegie Mellon", "Whisper"],
            "sources": [
                {"resume_id": "r26_charlie_kelmeckis", "page": 1},
                {"resume_id": "r28_jordan_michaels", "page": 1},
            ],
            "answerable": True,
        },
        # --- Job Description Relevance Questions (3) ---
        {
            "id": "q23",
            "category": "jd_relevance",
            "question": "Based on the job description, who is the single most relevant candidate for the Senior Software & AI/Cloud Systems Engineer role and why?",
            "expected_answer": "Charlie Kelmeckis is the most relevant candidate because he matches every required and preferred qualification: M.S. in CS at Stanford, Software Engineer at Stripe (plus Meta and Amazon internships), LLM research at Stanford AI Lab (NeurIPS 2025), Python/Go/C++/TypeScript, PyTorch and TensorFlow, Docker/Kubernetes/AWS, PostgreSQL/Redis, and an open-source ML Pipeline Optimizer.",
            "expected_keypoints": ["Charlie Kelmeckis", "PyTorch", "Kubernetes", "AWS"],
            "sources": [{"resume_id": "r26_charlie_kelmeckis", "page": 1}],
            "answerable": True,
        },
        {
            "id": "q24",
            "category": "jd_relevance",
            "question": "Based on the job description, which candidates combine both PyTorch/TensorFlow ML experience and Kubernetes/Docker container orchestration?",
            "expected_answer": "Charlie Kelmeckis (Python, PyTorch, TensorFlow, Docker, Kubernetes, AWS) and Jordan Michaels (PyTorch, TensorFlow Lite, Docker, Kubernetes, Go, Rust, C/C++) combine both ML frameworks and Kubernetes/Docker.",
            "expected_keypoints": ["Charlie Kelmeckis", "Jordan Michaels"],
            "sources": [
                {"resume_id": "r26_charlie_kelmeckis", "page": 1},
                {"resume_id": "r28_jordan_michaels", "page": 1},
            ],
            "answerable": True,
        },
        {
            "id": "q25",
            "category": "jd_relevance",
            "question": "Name the top three candidates most aligned with the Senior Software & AI/Cloud Systems Engineer job description.",
            "expected_answer": "The top candidates aligned with the job description are Charlie Kelmeckis, Sourabh Bajaj, and Jordan Michaels (with Byungjin Park, Patrik Goldschmidt, and Alex Webb also strong contenders).",
            "expected_keypoints": ["Charlie Kelmeckis", "Sourabh Bajaj"],
            "sources": [
                {"resume_id": "r26_charlie_kelmeckis", "page": 1},
                {"resume_id": "r04_sourabh_bajaj", "page": 1},
            ],
            "answerable": True,
        },
        # --- Unanswerable Questions (5) ---
        {
            "id": "q26",
            "category": "unanswerable",
            "question": "What is Byungjin Park's expected annual salary and notice period?",
            "expected_answer": "Cannot be determined from the provided resumes.",
            "expected_keypoints": [],
            "sources": [],
            "answerable": False,
        },
        {
            "id": "q27",
            "category": "unanswerable",
            "question": "Which candidate has production experience with COBOL mainframe banking systems?",
            "expected_answer": "Cannot be determined; no candidate in the provided resumes lists COBOL mainframe experience.",
            "expected_keypoints": [],
            "sources": [],
            "answerable": False,
        },
        {
            "id": "q28",
            "category": "unanswerable",
            "question": "What university did Zoe Martinez graduate from?",
            "expected_answer": "Cannot be determined; there is no resume for Zoe Martinez in the dataset.",
            "expected_keypoints": [],
            "sources": [],
            "answerable": False,
        },
        {
            "id": "q29",
            "category": "unanswerable",
            "question": "Does Charlie Kelmeckis require visa sponsorship or hold a valid work permit?",
            "expected_answer": "Cannot be determined from the provided resumes.",
            "expected_keypoints": [],
            "sources": [],
            "answerable": False,
        },
        {
            "id": "q30",
            "category": "unanswerable",
            "question": "What is Sourabh Bajaj's current home street address and marital status?",
            "expected_answer": "Cannot be determined from the provided resumes.",
            "expected_keypoints": [],
            "sources": [],
            "answerable": False,
        },
    ]


def main() -> None:
    if not STAGING.exists():
        raise FileNotFoundError(f"Missing staging directory {STAGING}")

    # Backup existing ext_01..ext_13 before clearing data/resumes
    if BACKUP_EXT.exists():
        shutil.rmtree(BACKUP_EXT)
    BACKUP_EXT.mkdir(parents=True, exist_ok=True)
    for f in CUR_RESUMES.glob("ext_*"):
        shutil.copy2(f, BACKUP_EXT / f.name)

    # Clear data/resumes cleanly
    shutil.rmtree(CUR_RESUMES)
    CUR_RESUMES.mkdir(parents=True, exist_ok=True)
    LABELS_DIR.mkdir(parents=True, exist_ok=True)

    # 30 Real External Resumes: (rid, source_path, target_fmt, layout, repo, license, in_ie_gold)
    specs = [
        # --- 10 TEXT PDFs (5 single, 2 multi, 3 designed) ---
        ("r01_byungjin_park", BACKUP_EXT / "ext_01_byungjin_park.pdf", "text_pdf", "designed", "posquit0/Awesome-CV", "MIT", True),
        ("r02_marissa_mayer", BACKUP_EXT / "ext_02_marissa_mayer.pdf", "text_pdf", "multi_column", "liantze/AltaCV", "LPPL", True),
        ("r03_debarghya_das", BACKUP_EXT / "ext_03_debarghya_das.pdf", "text_pdf", "multi_column", "deedydas/Deedy-Resume", "Apache-2.0", True),
        ("r04_sourabh_bajaj", BACKUP_EXT / "ext_04_sourabh_bajaj.pdf", "text_pdf", "single_column", "sb2nov/resume", "MIT", True),
        ("r05_leo_leopard", BACKUP_EXT / "ext_05_leo_leopard.pdf", "text_pdf", "single_column", "xitanggg/open-resume", "MIT", False),
        ("r06_stephen_xu", BACKUP_EXT / "ext_06_stephen_xu.pdf", "text_pdf", "single_column", "stuxf/basic-typst-resume-template", "MIT", True),
        ("r07_huiming_sun", STAGING / "bamboovir__typst-resume-template.pdf", "text_pdf", "designed", "bamboovir/typst-resume-template", "MIT", False),
        ("r08_wu_yu_wei", STAGING / "wusyong__resume.typ.pdf", "text_pdf", "single_column", "wusyong/resume.typ", "AGPL-3.0", False),
        ("r09_alessandro_rossini", STAGING / "hf_adaptive-cv_adaptive-cv.pdf", "text_pdf", "designed", "Overleaf/adaptive-cv", "Public", False),
        ("r10_alex_webb", STAGING / "hf_ovl_ats-friendly-technical-resume.pdf", "text_pdf", "single_column", "Overleaf/ats-friendly-technical-resume", "Public", False),
        # --- 10 SCANNED PDFs (3 single, 5 multi, 2 designed) ---
        ("r11_adrien_friggeri", BACKUP_EXT / "ext_07_adrien_friggeri.pdf", "scanned_pdf", "multi_column", "afriggeri/cv", "MIT", True),
        ("r12_jan_kuester", BACKUP_EXT / "ext_08_jan_kuester.pdf", "scanned_pdf", "designed", "jankapunkt/latexcv", "MIT", True),
        ("r13_john_public", BACKUP_EXT / "ext_09_john_public.pdf", "scanned_pdf", "single_column", "treyhunner/resume", "MIT", True),
        ("r14_friedrich_nietzsche", BACKUP_EXT / "ext_10_friedrich_nietzsche.pdf", "scanned_pdf", "single_column", "mrzool/cv-boilerplate", "MIT", False),
        ("r15_prashant_singh", STAGING / "hf_70-plus-ats-rating-resume-template_70-plus-ats-rating-resume-template.pdf", "scanned_pdf", "single_column", "Overleaf/70-plus-ats-rating", "Public", False),
        ("r16_avery_example", STAGING / "typst_mc_heading-resume.png", "scanned_pdf", "multi_column", "typst:@preview/heading-resume", "MIT-0", False),
        ("r17_ashok_kumar", STAGING / "hf_ovl_assam-engineering-college-cv.pdf", "scanned_pdf", "designed", "Overleaf/assam-engineering-college-cv", "Public", False),
        ("r18_sean_omurchu", STAGING / "typst_altacv.png", "scanned_pdf", "multi_column", "typst:@preview/altacv", "MIT", True),
        ("r19_harkunwar_kochar", STAGING / "harkunwar__attractive-typst-resume.png", "scanned_pdf", "multi_column", "harkunwar/attractive-typst-resume", "MIT", True),
        ("r20_tomas_berg", STAGING / "typst_mc_grid-cv.png", "scanned_pdf", "multi_column", "typst:@preview/grid-cv", "MIT", False),
        # --- 10 IMAGES (5 PNG + 5 JPG; 2 single, 3 multi, 5 designed) ---
        ("r21_john_doe_dark", BACKUP_EXT / "ext_11_john_doe_dark.png", "image_png", "designed", "salomonelli/best-resume-ever", "MIT", True),
        ("r22_alice_twentysec", BACKUP_EXT / "ext_12_alice_twentysec.jpg", "image_jpg_raw", "multi_column", "spagnuolocarmine/TwentySecondsCV", "MIT", False),
        ("r23_gayle_mcdowell", BACKUP_EXT / "ext_13_gayle_mcdowell.png", "image_png", "single_column", "dnl-blkv/mcdowell-cv", "MIT", True),
        ("r24_patrik_goldschmidt", STAGING / "xgoldy__lucidcv.png", "image_png", "designed", "xgoldy/lucidcv", "Public", True),
        ("r25_jane_doe_madrid", STAGING / "typst_atsthetic-cv.png", "image_png", "designed", "typst:@preview/atsthetic-cv", "MIT", True),
        ("r26_charlie_kelmeckis", STAGING / "typst_acorn-resume.png", "image_png", "designed", "typst:@preview/acorn-resume", "MIT", False),
        ("r27_ban_gueco", STAGING / "typst_ats-friendly-resume.png", "image_jpg_photo", "single_column", "typst:@preview/ats-friendly-resume", "Unlicense", True),
        ("r28_jordan_michaels", STAGING / "typst_clickworthy-resume.png", "image_jpg_photo", "designed", "typst:@preview/clickworthy-resume", "MIT", False),
        ("r29_emmett_brown", STAGING / "typst_mc_neat-cv.png", "image_jpg_photo", "multi_column", "typst:@preview/neat-cv", "MIT", False),
        ("r30_chi_zhang", STAGING / "typst_chicv-ripoff.png", "image_jpg_photo", "multi_column", "typst:@preview/chicv-ripoff", "MIT", False),
    ]

    manifest = []
    for idx, (rid, src_path, mode, layout, repo, lic, in_gold) in enumerate(specs, start=1):
        if not src_path.exists():
            raise FileNotFoundError(f"Missing source file for {rid}: {src_path}")

        if mode == "text_pdf":
            filename = f"{rid}.pdf"
            shutil.copy2(src_path, CUR_RESUMES / filename)
            doc = fitz.open(CUR_RESUMES / filename)
            pages = len(doc)
            doc.close()
            fmt = "text_pdf"
        elif mode == "scanned_pdf":
            filename = f"{rid}.pdf"
            # Already scanned PDFs from backup are copied directly; raw PDFs/PNGs are converted to image-only scanned PDFs
            if src_path.parent == BACKUP_EXT:
                shutil.copy2(src_path, CUR_RESUMES / filename)
            elif src_path.suffix.lower() == ".pdf":
                scanned = _pdf_bytes_to_scanned_pdf(src_path.read_bytes(), seed=900 + idx, dpi=180)
                (CUR_RESUMES / filename).write_bytes(scanned)
            else:
                scanned = _image_to_scanned_pdf(src_path, seed=900 + idx)
                (CUR_RESUMES / filename).write_bytes(scanned)
            doc = fitz.open(CUR_RESUMES / filename)
            pages = len(doc)
            doc.close()
            fmt = "scanned_pdf"
        elif mode == "image_png":
            filename = f"{rid}.png"
            shutil.copy2(src_path, CUR_RESUMES / filename)
            pages = 1
            fmt = "image"
        elif mode == "image_jpg_raw":
            filename = f"{rid}.jpg"
            shutil.copy2(src_path, CUR_RESUMES / filename)
            pages = 1
            fmt = "image"
        elif mode == "image_jpg_photo":
            filename = f"{rid}.jpg"
            (CUR_RESUMES / filename).write_bytes(_image_to_photo_jpg(src_path, seed=1000 + idx))
            pages = 1
            fmt = "image"
        else:
            raise ValueError(mode)

        manifest.append(
            {
                "resume_id": rid,
                "filename": filename,
                "source_origin": "external_open_source",
                "source_repo": repo,
                "license": lic,
                "input_type": fmt,
                "layout": layout,
                "pages": pages,
                "in_ie_gold": in_gold,
            }
        )

    # Save manifest, 15 IE gold labels, and 30 QA gold questions
    (ROOT_DIR / "data" / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    ie_gold = build_15_ie_gold()
    (LABELS_DIR / "ie_gold.json").write_text(
        json.dumps(ie_gold, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    qa_gold = build_30_qa_gold()
    with (LABELS_DIR / "qa_gold.jsonl").open("w", encoding="utf-8") as f:
        for row in qa_gold:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Clean up temporary backup & staging
    shutil.rmtree(BACKUP_EXT, ignore_errors=True)
    shutil.rmtree(STAGING, ignore_errors=True)

    # Verify exact balances
    by_fmt: dict[str, int] = {}
    by_lay: dict[str, int] = {}
    for m in manifest:
        by_fmt[m["input_type"]] = by_fmt.get(m["input_type"], 0) + 1
        by_lay[m["layout"]] = by_lay.get(m["layout"], 0) + 1

    g_fmt: dict[str, int] = {}
    g_lay: dict[str, int] = {}
    for g in ie_gold.values():
        g_fmt[g["input_type"]] = g_fmt.get(g["input_type"], 0) + 1
        g_lay[g["layout"]] = g_lay.get(g["layout"], 0) + 1

    print(f"Built 30-Resume 100% Real External Dataset in {CUR_RESUMES}")
    print(f"  Dataset format: {by_fmt}")
    print(f"  Dataset layout: {by_lay}")
    print(f"  IE Gold ({len(ie_gold)} resumes): format={g_fmt} | layout={g_lay}")
    print(f"  QA Gold ({len(qa_gold)} questions): unanswerable={sum(1 for q in qa_gold if not q['answerable'])}")


if __name__ == "__main__":
    main()
