"""Fetch public open-source CV/resume templates from Typst Universe (MIT/Apache/GPL)
and Hugging Face `bhanubathini2002/dataset_parsecdoc.ai` (CVs and resumes)."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from pathlib import Path

import pymupdf as fitz
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
STAGING = ROOT / "data" / "external_staging_30"


def fetch_bytes(url: str, timeout: int = 25) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except Exception:
        return None


def main() -> None:
    STAGING.mkdir(parents=True, exist_ok=True)
    added = []

    # 1. Hugging Face: bhanubathini2002/dataset_parsecdoc.ai -> CVs and resumes
    try:
        api_url = (
            "https://huggingface.co/api/datasets/bhanubathini2002/dataset_parsecdoc.ai"
            "/tree/main/" + urllib.parse.quote("CVs and resumes")
        )
        raw = fetch_bytes(api_url)
        if raw:
            items = json.loads(raw.decode("utf-8"))
            print(f"HF parsecdoc CVs and resumes: {len(items)} items")
            for item in items:
                path = item.get("path", "")
                if not path.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
                    continue
                fname = "hf_parsec_" + Path(path).name.lower().replace(" ", "_")
                dest = STAGING / fname
                url = (
                    "https://huggingface.co/datasets/bhanubathini2002/dataset_parsecdoc.ai/resolve/main/"
                    + urllib.parse.quote(path)
                )
                data = fetch_bytes(url)
                if not data or len(data) < 3000:
                    continue
                dest.write_bytes(data)
                if dest.suffix == ".pdf":
                    try:
                        doc = fitz.open(dest)
                        pg = len(doc)
                        txt = doc[0].get_text("text").strip().replace("\n", " ")
                        doc.close()
                        if pg == 0 or pg > 4 or len(txt) < 100:
                            dest.unlink(missing_ok=True)
                            continue
                        print(f"OK HF  {fname:44s} | pg={pg} | {txt[:95]}")
                        added.append({"file": fname, "source": f"hf:bhanubathini2002/{path}", "pages": pg, "preview": txt[:130]})
                    except Exception:
                        dest.unlink(missing_ok=True)
                else:
                    try:
                        im = Image.open(dest)
                        sz = im.size
                        im.close()
                        print(f"OK HF  {fname:44s} | IMG {sz}")
                        added.append({"file": fname, "source": f"hf:bhanubathini2002/{path}", "pages": 1, "preview": f"IMG {sz}"})
                    except Exception:
                        dest.unlink(missing_ok=True)
    except Exception as exc:
        print(f"HF parsecdoc error: {exc}")

    # 2. Typst Universe official package index (packages.typst.org/preview/index.json)
    try:
        idx_raw = fetch_bytes("https://packages.typst.org/preview/index.json", timeout=30)
        if idx_raw:
            pkgs = json.loads(idx_raw.decode("utf-8"))
            # Keep latest version per CV package
            cv_pkgs: dict[str, dict] = {}
            for p in pkgs:
                cats = p.get("categories") or []
                name = str(p.get("name", ""))
                if "cv" in cats and not any(bad in name for bad in ("zh", "cn", "jp", "ja", "nikudanngo", "korean", "french", "german", "chinese")):
                    cv_pkgs[name] = p
            print(f"\nTypst Universe CV packages found: {len(cv_pkgs)}")
            skip_names = {"basic-resume", "brilliant-cv", "modern-cv", "chicv", "vantage-typst"}
            count_typ = 0
            for name, p in sorted(cv_pkgs.items()):
                if name in skip_names or count_typ >= 18:
                    continue
                ver = p.get("version")
                lic = p.get("license", "MIT")
                tpl = p.get("template") or {}
                thumb = tpl.get("thumbnail") or "thumbnail.png"
                raw_url = f"https://raw.githubusercontent.com/typst/packages/main/packages/preview/{name}/{ver}/{thumb}"
                ext = Path(thumb).suffix.lower() or ".png"
                dest = STAGING / f"typst_{name}{ext}"
                data = fetch_bytes(raw_url)
                if not data or len(data) < 15000:
                    continue
                dest.write_bytes(data)
                try:
                    im = Image.open(dest)
                    w, h = im.size
                    im.close()
                    if w < 600 or h < 750 or w > h * 1.1:
                        dest.unlink(missing_ok=True)
                        continue
                    count_typ += 1
                    print(f"OK TYP {dest.name:40s} | {w}x{h} | lic={lic} | {p.get('description','')[:65]}")
                    added.append({"file": dest.name, "source": f"typst:@preview/{name}:{ver}", "license": lic, "pages": 1, "preview": f"IMG {w}x{h}"})
                except Exception:
                    dest.unlink(missing_ok=True)
    except Exception as exc:
        print(f"Typst index error: {exc}")

    (STAGING / "_extra_fetched.json").write_text(json.dumps(added, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal extra fetched: {len(added)}")


if __name__ == "__main__":
    main()
