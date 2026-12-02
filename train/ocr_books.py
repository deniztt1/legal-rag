"""OCR scanned prep books (PDF with no text layer) with the OCR engine built into Windows.

Step 1 of turning a scanned book into training pairs:
    ocr_books.py  ->  ocr_to_text.py  ->  parse_bank.py  ->  label_bank.py  ->  build_train_set.py

For each PDF, in batches of pages:
  1. render the page to PNG with PyMuPDF (long side ~3000 px),
  2. run train/ocr_windows.ps1 on the batch (Windows OCR, Turkish),
     which writes pNNNN.json next to each image: line text + line box,
  3. delete the PNGs (they are big; the JSON is all we keep).
Resumable: pages that already have a .json are skipped.

The books are licensed material: output stays in data/private/ocr/ (git-ignored).

    python train/ocr_books.py "C:/path/MEDENİ USUL-SB-2026.pdf" [more.pdf ...]
    -> data/private/ocr/MEDENI_USUL_SB_2026/p0001.json ...
"""
import argparse
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/private/ocr"
PS1 = ROOT / "train/ocr_windows.ps1"
LONG_SIDE = 3000   # px; Windows OCR is happy up to 10000, more px = slower, not better
BATCH = 40


def book_id(pdf: Path) -> str:
    """'MEDENİ USUL-SB-2026.pdf' -> 'MEDENI_USUL_SB_2026' (ASCII, safe folder name)."""
    s = unicodedata.normalize("NFKD", pdf.stem).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")


def ocr_pdf(pdf: Path, lang: str) -> None:
    out = OUT / book_id(pdf)
    out.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)
    todo = [i for i in range(doc.page_count) if not (out / f"p{i+1:04d}.json").exists()]
    print(f"{out.name}: {doc.page_count} pages, {len(todo)} to do", flush=True)
    t0 = time.time()
    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        for i in batch:
            page = doc[i]
            z = LONG_SIDE / max(page.rect.width, page.rect.height)
            page.get_pixmap(matrix=pymupdf.Matrix(z, z)).save(out / f"p{i+1:04d}.png")
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-File", str(PS1), str(out), lang],
                       check=True, stdout=subprocess.DEVNULL)
        for png in out.glob("p*.png"):
            if png.with_suffix(".json").exists():
                png.unlink()
        done = start + len(batch)
        rate = (time.time() - t0) / done
        print(f"  {done}/{len(todo)} pages, {rate:.1f}s/page, "
              f"~{rate * (len(todo) - done) / 60:.0f} min left", flush=True)
    missing = [i + 1 for i in range(doc.page_count) if not (out / f"p{i+1:04d}.json").exists()]
    if missing:
        sys.exit(f"{out.name}: OCR missing for pages {missing[:10]}...")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pdfs", nargs="+", type=Path)
    ap.add_argument("--lang", default="tr")
    args = ap.parse_args()
    for pdf in args.pdfs:
        ocr_pdf(pdf, args.lang)


if __name__ == "__main__":
    main()
