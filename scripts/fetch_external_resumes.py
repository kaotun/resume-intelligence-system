"""Fetch public, open-licensed sample resumes and anonymized public PDFs for the Hybrid dataset.

Sources (all public sample templates or PII-anonymized public datasets, zero unconsented real PII):
  1. GitHub MIT/LPPL/Apache open-source resume template sample PDFs & PNGs:
     - posquit0/Awesome-CV (MIT)
     - liantze/AltaCV (LPPL)
     - deedydas/Deedy-Resume (Apache 2.0)
     - salomonelli/best-resume-ever (MIT)
     - rendercv/rendercv (MIT)
     - jankapunkt/latexcv (MIT)
  2. Hugging Face PII-anonymized public resume PDFs:
     - Divyaamith/Kaggle-Resume (LiveCareer anonymized PDFs across IT, Engineering, Designer, Finance)
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
STAGING = ROOT / "data" / "external_staging"


def fetch(url: str, dest: Path) -> bool:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        dest.write_bytes(data)
        print(f"OK   {dest.name:42s} ({len(data) // 1024} KB)")
        return True
    except Exception as exc:
        print(f"SKIP {dest.name:42s} -> {exc}")
        return False


def main() -> None:
    STAGING.mkdir(parents=True, exist_ok=True)

    direct_sources = [
        ("tpl_awesome_cv.pdf", "https://raw.githubusercontent.com/posquit0/Awesome-CV/master/examples/resume.pdf"),
        ("tpl_altacv_mmayer.pdf", "https://raw.githubusercontent.com/liantze/AltaCV/main/mmayer.pdf"),
        ("tpl_deedy_openfont.pdf", "https://raw.githubusercontent.com/deedydas/Deedy-Resume/master/OpenFonts/deedy_resume-openfont.pdf"),
        ("tpl_bre_material_dark.png", "https://raw.githubusercontent.com/salomonelli/best-resume-ever/master/src/assets/preview/resume-material-dark.png"),
        ("tpl_bre_cool.png", "https://raw.githubusercontent.com/salomonelli/best-resume-ever/master/src/assets/preview/resume-cool.png"),
        ("tpl_bre_creative.png", "https://raw.githubusercontent.com/salomonelli/best-resume-ever/master/src/assets/preview/resume-creative.png"),
        ("tpl_bre_left_right.png", "https://raw.githubusercontent.com/salomonelli/best-resume-ever/master/src/assets/preview/resume-left-right.png"),
        ("tpl_bre_oblique.png", "https://raw.githubusercontent.com/salomonelli/best-resume-ever/master/src/assets/preview/resume-oblique.png"),
        ("tpl_bre_purple.png", "https://raw.githubusercontent.com/salomonelli/best-resume-ever/master/src/assets/preview/resume-purple.png"),
        ("tpl_bre_side_bar.png", "https://raw.githubusercontent.com/salomonelli/best-resume-ever/master/src/assets/preview/resume-side-bar.png"),
    ]
    for name, url in direct_sources:
        fetch(url, STAGING / name)

    # RenderCV MIT sample PDFs
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/rendercv/rendercv/contents/examples",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        pdfs = [x for x in items if str(x.get("name", "")).endswith(".pdf")]
        print(f"Found {len(pdfs)} RenderCV example PDFs.")
        for item in pdfs[:6]:
            safe = item["name"].lower().replace(" ", "_")
            fetch(item["download_url"], STAGING / f"tpl_rendercv_{safe}")
    except Exception as exc:
        print(f"RenderCV API skipped: {exc}")

    # Hugging Face anonymized Kaggle-Resume PDFs (LiveCareer)
    for cat in ("INFORMATION-TECHNOLOGY", "ENGINEERING", "DESIGNER", "FINANCE"):
        try:
            api_url = f"https://huggingface.co/api/datasets/Divyaamith/Kaggle-Resume/tree/main/data/data/{cat}"
            req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                files = [x for x in json.loads(resp.read().decode("utf-8")) if str(x.get("path", "")).endswith(".pdf")]
            print(f"HF {cat}: {len(files)} PDFs available")
            for item in files[:4]:
                raw_url = f"https://huggingface.co/datasets/Divyaamith/Kaggle-Resume/resolve/main/{item['path']}"
                fname = f"hf_{cat.lower().replace('-', '_')}_{Path(item['path']).name}"
                fetch(raw_url, STAGING / fname)
        except Exception as exc:
            print(f"HF {cat} skipped: {exc}")


if __name__ == "__main__":
    main()
