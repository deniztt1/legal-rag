"""Download, convert and parse every law in laws.py. Optionally load into the DB.

Usage:
    python ingest/ingest_all.py            # download (if missing) + parse, print checks
    python ingest/ingest_all.py --load     # ... and load into the database
    python ingest/ingest_all.py --refetch  # download again even if the file exists
"""

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

from html_to_text import html_to_text
from laws import LAWS, page_url, text_url
from parse_law import parse

ROOT = Path(__file__).resolve().parents[1]
RAW, PARSED = ROOT / "data" / "raw", ROOT / "data" / "parsed"


def download(url: str, dst: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        dst.write_bytes(r.read())


def gaps(numbers: list[str]) -> list[int]:
    """Missing numbers among the plain maddeler (1, 2, 3 ...)."""
    plain = sorted({int(n) for n in numbers if n.isdigit()})
    return sorted(set(range(1, plain[-1] + 1)) - set(plain)) if plain else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--load", action="store_true")
    ap.add_argument("--refetch", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: Turkish letters
    RAW.mkdir(parents=True, exist_ok=True)
    PARSED.mkdir(parents=True, exist_ok=True)

    for law in LAWS:
        code, no = law["code"], law["kanun_no"]
        html_path = RAW / f"{code}.html"
        if args.refetch or not html_path.exists():
            download(text_url(no), html_path)

        text = html_to_text(html_path.read_text(encoding="utf-8"))
        (RAW / f"{code}.txt").write_text(text, encoding="utf-8")
        maddeler = parse(text)

        jsonl = PARSED / f"{code}.jsonl"
        with open(jsonl, "w", encoding="utf-8") as f:
            for m in maddeler:
                f.write(json.dumps(m.to_dict(), ensure_ascii=False) + "\n")

        nums = [m.madde_no for m in maddeler]
        plain = [n for n in nums if n.isdigit()]
        other = [n for n in nums if not n.isdigit()]
        print(
            f"{code:8} {len(maddeler):4} madde | last plain: {plain[-1] if plain else '-'}"
            f" | missing: {gaps(nums) or 'none'} | geçici/ek/A: {len(other)}"
            f" | mülga: {sum(m.is_repealed for m in maddeler)}"
            f" | no heading: {sum(not m.heading for m in maddeler)}"
        )

        if args.load:
            subprocess.run(
                [sys.executable, str(ROOT / "ingest" / "load_db.py"), str(jsonl),
                 "--code", code, "--name", law["name"], "--kanun-no", no,
                 "--url", page_url(no)],
                check=True,
            )


if __name__ == "__main__":
    main()
