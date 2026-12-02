"""Turn the per-page OCR JSON of one book into plain text in reading order.

Step 2:  ocr_books.py  ->  ocr_to_text.py  ->  parse_ocr_bank.py  ->  label_bank.py

Windows OCR gives lines with boxes but not the page's column layout: on a
two-column page it returns lines top to bottom, mixing the columns.
Per page we:
  1. find gutters: vertical strips that (almost) no line box covers,
  2. cut the page into columns at the gutters,
  3. read full-width lines (headers) first, then each column top to bottom.
Columns are found per page, so pages with 1, 2 or 4 columns all work.

    python train/ocr_to_text.py data/private/ocr/MEDENI_USUL_SB_2026
    -> data/private/ocr/MEDENI_USUL_SB_2026.txt   ('=====PAGE n=====' before each page)
"""
import json
import re
import sys
from pathlib import Path

MIN_GUTTER = 0.012   # gutter must be at least 1.2% of the page width wide
EDGE = 0.08          # ignore gaps in the outer 8% (page margins)
MIN_COLUMN = 0.15    # narrower "columns" are number margins, merged into the text


def columns(lines: list[dict], width: int) -> list[tuple[int, int]]:
    """Return [(left, right), ...] pixel ranges of the text columns."""
    cover = [0] * (width + 1)
    for ln in lines:
        if ln["r"] - ln["x"] < 0.05 * width:   # tiny bits ("A)", page no.) don't define columns
            continue
        for px in range(max(0, ln["x"]), min(width, ln["r"]) + 1):
            cover[px] += 1
    # a strip covered by at most 2 lines (full-width headers cross gutters) is empty
    lo, hi = int(EDGE * width), int((1 - EDGE) * width)
    cuts, run_start = [], None
    for px in range(lo, hi + 1):
        empty = cover[px] <= 2 and px < hi
        if empty and run_start is None:
            run_start = px
        elif not empty and run_start is not None:
            if px - run_start >= MIN_GUTTER * width:
                cuts.append((run_start + px) // 2)
            run_start = None
    # a "column" narrower than 15% of the page is a margin with question or page
    # numbers in it, not text: keep it with the text next to it
    edges = [0] + cuts + [width]
    while len(edges) > 2:
        widths = [b - a for a, b in zip(edges[:-1], edges[1:])]
        i = min(range(len(widths)), key=widths.__getitem__)
        if widths[i] >= MIN_COLUMN * width:
            break
        del edges[i + 1 if i == 0 else i]   # remove the cut between it and its neighbour
    return list(zip(edges[:-1], edges[1:]))


def page_text(page: dict) -> str:
    lines, w = page["lines"], page["w"]
    cols = columns(lines, w)
    full, per_col = [], [[] for _ in cols]
    for ln in lines:
        inside = [i for i, (a, b) in enumerate(cols) if ln["x"] >= a - 5 and ln["r"] <= b + 5]
        if inside:
            per_col[inside[0]].append(ln)
        elif len(cols) > 1 and sum(min(ln["r"], b) - max(ln["x"], a) > 0.1 * (b - a)
                                   for a, b in cols) >= 2:
            full.append(ln)            # really spans 2+ columns: header / wide title
        else:                          # sticks out a little: put it in the column it overlaps most
            best = max(range(len(cols)), key=lambda i: min(ln["r"], cols[i][1]) - max(ln["x"], cols[i][0]))
            per_col[best].append(ln)
    out = [ln["t"] for ln in sorted(full, key=lambda l: l["y"])]
    for col in per_col:
        out += rows(col)
    return "\n".join(out)


def rows(col: list[dict]) -> list[str]:
    """Group lines that sit on the same visual row, then read each row left to right.
    Needed for options printed side by side ('A) ...   B) ...') and for answer
    letters that OCR returns as separate lines a few pixels lower than their text."""
    if not col:
        return []
    heights = sorted(l["b"] - l["y"] for l in col)
    tol = 0.5 * heights[len(heights) // 2]
    out, row = [], []
    for ln in sorted(col, key=lambda l: (l["y"] + l["b"]) / 2):
        mid = (ln["y"] + ln["b"]) / 2
        if row and abs(mid - (row[0]["y"] + row[0]["b"]) / 2) > tol:
            out.append(" ".join(l["t"] for l in sorted(row, key=lambda l: l["x"])))
            row = []
        row.append(ln)
    out.append(" ".join(l["t"] for l in sorted(row, key=lambda l: l["x"])))
    return out


def main() -> None:
    folder = Path(sys.argv[1])
    pages = sorted(folder.glob("p*.json"), key=lambda p: int(re.sub(r"\D", "", p.stem)))
    parts, ncols = [], {}
    for p in pages:
        page = json.loads(p.read_text(encoding="utf-8"))
        n = len(columns(page["lines"], page["w"]))
        ncols[n] = ncols.get(n, 0) + 1
        parts.append(f"=====PAGE {int(p.stem[1:])}=====\n{page_text(page)}")
    out = folder.with_suffix(".txt")
    out.write_text("\n".join(parts) + "\n", encoding="utf-8")
    print(f"{folder.name}: {len(pages)} pages, columns per page {dict(sorted(ncols.items()))} -> {out}")


if __name__ == "__main__":
    main()
