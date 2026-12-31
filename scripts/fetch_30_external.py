"""Discover and download additional public open-source sample resumes (PDF/PNG/JPG) from GitHub
so we can assemble a 30-resume, 100% real external dataset (unique personas, diverse layouts).
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pymupdf as fitz
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
STAGING = ROOT / "data" / "external_staging_30"


def gh_json(url: str) -> dict | list:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (ResumeIntelligenceDatasetBuilder)",
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = resp.read()
        if len(data) < 3000:
            return False
        dest.write_bytes(data)
        return True
    except Exception:
        return False


def main() -> None:
    STAGING.mkdir(parents=True, exist_ok=True)

    # Curated list of well-known public open-source resume/CV repos on GitHub (MIT/Apache/public examples)
    candidate_repos = [
        "mintyfrankie/brilliant-CV",
        "skyzh/chicv",
        "jskherman/imprecv",
        "jitinnair1/autoCV",
        "DeveloperPaul123/modern-cv",
        "mattyHerzig/mattys_resume",
        "jakegut/resume",
        "arasgungore/CV",
        "billryan/resume",
        "fruggiero/typst-jsonresume-cv",
        "princeton-nlp/princeton-nlp.github.io",
        "bingcheng1998/resume",
        "mrzool/cv-boilerplate",
        "deedydas/Deedy-Resume",
        "posquit0/Awesome-CV",
        "liantze/AltaCV",
        "sb2nov/resume",
        "xitanggg/open-resume",
        "stuxf/basic-typst-resume-template",
        "afriggeri/cv",
        "jankapunkt/latexcv",
        "treyhunner/resume",
        "salomonelli/best-resume-ever",
        "dnl-blkv/mcdowell-cv",
        "spagnuolocarmine/TwentySecondsCurriculumVitae-LaTex",
        # Additional popular open-source resume / CV template repos
        "sethmorton/resume",
        "hieuhani/resume-template",
        "rohit-gohri/resume-template",
        "jessekelighine/resume",
        "chen-y-h/resume",
        "huynguyengl99/resume",
        "anandkumarkparmar/resume",
        "kushaldas/resume",
        "karan/resume",
        "mislav/resume",
        "rishi-jat/resume",
        "nikhil-ravi/resume",
        "gautamkrishnar/resume",
        "ankit-k/resume",
        "vishal-k/resume",
    ]

    # Also query GitHub Search API for popular public resume/CV repos (English, software/AI/data/design)
    search_queries = [
        "resume template pdf stars:>50",
        "latex cv example pdf stars:>80",
        "typst resume template stars:>30",
        "software engineer resume pdf stars:>20",
        "data scientist resume latex stars:>10",
    ]
    discovered_repos: list[str] = []
    seen = set()

    for q in search_queries:
        try:
            url = (
                "https://api.github.com/search/repositories?q="
                + urllib.parse.quote(q)
                + "&sort=stars&order=desc&per_page=15"
            )
            data = gh_json(url)
            for item in data.get("items", []):
                full_name = item.get("full_name")
                if full_name and full_name not in seen:
                    seen.add(full_name)
                    discovered_repos.append(full_name)
            time.sleep(1.0)
        except Exception as exc:
            print(f"Search skipped ({q}): {exc}")

    # Exclude repos already in ext_01..ext_13
    already_used = {
        "posquit0/Awesome-CV",
        "liantze/AltaCV",
        "deedydas/Deedy-Resume",
        "sb2nov/resume",
        "xitanggg/open-resume",
        "stuxf/basic-typst-resume-template",
        "afriggeri/cv",
        "jankapunkt/latexcv",
        "treyhunner/resume",
        "mrzool/cv-boilerplate",
        "salomonelli/best-resume-ever",
        "spagnuolocarmine/TwentySecondsCurriculumVitae-LaTex",
        "dnl-blkv/mcdowell-cv",
    }

    target_repos = [
        r for r in (discovered_repos + candidate_repos)
        if r not in already_used
    ]
    # Deduplicate preserving order
    target_repos = list(dict.fromkeys(target_repos))
    print(f"Checking {len(target_repos)} candidate GitHub repositories for public sample PDFs/images...")

    downloaded: list[dict] = []
    for repo in target_repos:
        if len(downloaded) >= 32:
            break
        try:
            meta = gh_json(f"https://api.github.com/repos/{repo}")
            default_branch = meta.get("default_branch", "main")
            lic = (meta.get("license") or {}).get("spdx_id") or "Public"
            tree_resp = gh_json(
                f"https://api.github.com/repos/{repo}/git/trees/{default_branch}?recursive=1"
            )
            tree = tree_resp.get("tree", [])
        except Exception:
            continue

        # Prefer compiled PDFs first, then full-page PNG/JPG resume previews
        pdf_candidates = [
            x["path"] for x in tree
            if x.get("type") == "blob"
            and x["path"].lower().endswith(".pdf")
            and any(k in x["path"].lower() for k in ("resume", "cv", "example", "sample", "main", "template", "output"))
            and not any(bad in x["path"].lower() for bad in ("cover", "letter", "chinese", "zh", "cn", "de.", "fr.", "ru.", "es.", "ko."))
        ]
        img_candidates = [
            x["path"] for x in tree
            if x.get("type") == "blob"
            and x["path"].lower().endswith((".png", ".jpg", ".jpeg"))
            and any(k in x["path"].lower() for k in ("resume", "cv", "example", "sample", "preview", "page"))
            and not any(bad in x["path"].lower() for bad in ("cover", "letter", "logo", "icon", "avatar", "photo", "banner", "badge", "zh", "cn", "chinese"))
        ]

        picked_path = pdf_candidates[0] if pdf_candidates else (img_candidates[0] if img_candidates else None)
        if not picked_path:
            continue

        ext = Path(picked_path).suffix.lower()
        safe_repo = repo.replace("/", "__").lower()
        dest = STAGING / f"{safe_repo}{ext}"
        raw_url = f"https://raw.githubusercontent.com/{repo}/{default_branch}/{urllib.parse.quote(picked_path)}"

        if not download_file(raw_url, dest):
            continue

        # Validate file readability & inspect summary
        try:
            if ext == ".pdf":
                doc = fitz.open(dest)
                pages = len(doc)
                if pages == 0 or pages > 4:
                    doc.close()
                    dest.unlink(missing_ok=True)
                    continue
                txt = doc[0].get_text("text").strip().replace("\n", " ")
                doc.close()
                # Require readable English-like text (Latin chars >= 70% of alpha)
                alpha = [c for c in txt if c.isalpha()]
                latin = [c for c in alpha if ord(c) < 256]
                if len(alpha) < 120 or (len(latin) / max(1, len(alpha))) < 0.80:
                    dest.unlink(missing_ok=True)
                    continue
                preview = txt[:130]
            else:
                im = Image.open(dest)
                w, h = im.size
                im.close()
                # Require portrait resume-like page image
                if w < 500 or h < 650 or w > h * 1.15:
                    dest.unlink(missing_ok=True)
                    continue
                pages = 1
                preview = f"IMAGE {w}x{h}"
        except Exception:
            dest.unlink(missing_ok=True)
            continue

        rec = {
            "file": dest.name,
            "repo": repo,
            "path": picked_path,
            "license": lic,
            "ext": ext,
            "pages": pages,
            "preview": preview,
        }
        downloaded.append(rec)
        print(f"OK [{len(downloaded):02d}] {dest.name:44s} | pg={pages} | lic={lic:10s} | {preview[:85]}")
        time.sleep(0.5)

    (STAGING / "_candidates.json").write_text(json.dumps(downloaded, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal validated external candidates fetched: {len(downloaded)}")


if __name__ == "__main__":
    main()
