"""Split the OCR text of a scanned question bank into questions.

Step 3:  ocr_books.py  ->  ocr_to_text.py  ->  parse_ocr_bank.py  ->  label_bank.py

Layout (SB-2026 / Müessir books; the explanation follows each question):

    2014 Adli Hakimlik (Orijinal soru)          <- source line, dropped
    17. <stem ...>
    A) ...  B) ...  C) ...  D) ...  E) ...
    Çözüm: <explanation ...> Cevap E'dir.

Output: same JSON as train/parse_bank.py, so label_bank.py works unchanged:
    {book, no, section, stem, options{A..E}, answer, explanation}

OCR makes small mistakes, so the patterns are loose on purpose:
  "39, 6100 sayılı"  (comma for the dot after the number)
  "Cevap Eldir."     ('E'dir' with the apostrophe read as 'l')
  "ç) ..."           (C read as Ç)
Questions where A-E cannot all be found, or no answer letter, are skipped
and counted: a lost question costs nothing, a wrong one costs a bad label.

    python train/parse_ocr_bank.py data/private/ocr/MEDENI_USUL_SB_2026.txt
    -> data/private/books/sb2026_medeni_usul.jsonl  (--book sets the name)
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parse_bank import OPTION_RE, join_text  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGE_RE = re.compile(r"^=====PAGE (\d+)=====$")
QNO_RE = re.compile(r"^(\d{1,3})\s*[.,]\s+(\S.*)$")
# "Cevap B'dir", "Cevap Eldir", "Cevap: C", "Cevap C dir"
# (a stray mark from the margin may follow on the same row: "Cevap D'dir. 10")
# "Cevap, B'dir" (comma), "Didir" (apostrophe read as i)
ANSWER_RE = re.compile(r"Cevap\s*[:,]?\s*([A-E])\s*(?:['’‘`´lI1|iı]\s*)?(?:d[ıi]r|t[ıi]r)?\s*[.)]?(?:\s+\S{1,3})?\s*$")
SOLUTION_RE = re.compile(r"^\s*[ÇçC][ÖöOo][Zz][ÜüUu][Mm]\s*[:;.]?\s*")
SOURCE_RE = re.compile(r"\(Orijinal soru\)|Hakimli[kğ]|Müdürlüğü|Avukatlar için|Sınavı", re.I)
# Past questions from the exams our private ÖSYM test set is built from
# (HMGS, İdari Yargı Ön Sınavı, KPSS): never train on them, even if OCR
# garbled them enough to slip past build_train_set's near-copy check.
TEST_EXAM_RE = re.compile(r"Hukuk Meslek|HMGS|Yarg[ıi]\s*[ÖöOo]n|[İI]Y[ÖO]S|KPSS", re.I)
BOX_RE = re.compile(r"ŞU DA SORULABİLİR|^Soru \d+\s*:", re.I)


def repeated_lines(pages: list[list[str]], share: float = 0.08) -> set[str]:
    """Running headers/footers: lines (digits removed) seen on more than `share` of pages."""
    norm = lambda s: re.sub(r"[\d\s]+", " ", s).strip().lower()
    seen = Counter(n for p in pages for n in {norm(l) for l in p} if n)
    return {n for n, c in seen.items() if c >= 3 and c > share * len(pages)}


def clean(text: str) -> list[str]:
    pages, cur = [], []
    for line in text.splitlines():
        if PAGE_RE.match(line.strip()):
            pages.append(cur)
            cur = []
        else:
            cur.append(line.strip())
    pages.append(cur)
    headers = repeated_lines(pages)
    out = []
    for p in pages:
        for line in p:
            n = re.sub(r"[\d\s]+", " ", line).strip().lower()
            if not line or line.isdigit() or len(line) <= 2 or n in headers:
                continue
            out.append(re.sub(r"^[Çç]\)", "C)", line))
    return out


def split_question(no: int, body: list[str], answer: str, book: str) -> dict | None:
    sol = next((i for i, l in enumerate(body) if SOLUTION_RE.match(l)), None)
    if sol is not None:
        q_text = join_text(body[:sol])
        expl = join_text([SOLUTION_RE.sub("", body[sol])] + body[sol + 1:])
    else:
        # explanation in a box/table with no "Çözüm:" label: it starts after the E) line
        e_line = next((i for i in range(len(body) - 1, -1, -1)
                       if any(m.group(1) == "E" for m in OPTION_RE.finditer(body[i]))), None)
        if e_line is None:
            return None
        q_text, expl = join_text(body[:e_line + 1]), join_text(body[e_line + 1:])
        if len(expl) < 40:
            return None
    pos, start = {}, 0
    for letter in "ABCDE":
        m = next((m for m in OPTION_RE.finditer(q_text, start) if m.group(1) == letter), None)
        if not m:
            return None
        pos[letter] = m
        start = m.end()
    options = {a: q_text[pos[a].end(): pos[b].start()].strip() for a, b in zip("ABCD", "BCDE")}
    options["E"] = q_text[pos["E"].end():].strip()
    stem = q_text[: pos["A"].start()].strip()
    if not stem or any(not v for v in options.values()):
        return None
    return {"book": book, "no": no, "section": "", "stem": stem, "options": options,
            "answer": answer, "explanation": expl}


def parse(text: str, book: str) -> tuple[list[dict], Counter]:
    lines = clean(text)
    stats, questions = Counter(), []
    no, body, source = None, [], []
    for line in lines:
        if no is None:
            m = QNO_RE.match(line)
            if m and not SOURCE_RE.search(line) and not BOX_RE.search(line):
                no, body = int(m.group(1)), [m.group(2)]
            elif SOURCE_RE.search(line):
                source.append(line)          # "2014 Adli Hakimlik (Orijinal soru)" above the question
            continue
        a = ANSWER_RE.search(line)
        if a:
            body.append(line[: a.start()])
            stats["answers"] += 1
            q = split_question(no, body, a.group(1), book)
            src = " ".join(source)
            if q and TEST_EXAM_RE.search(src):
                stats["dropped (from an ÖSYM test exam)"] += 1
            elif q:
                q["source"] = src
                questions.append(q)
            else:
                stats["skipped (options or Çözüm not found)"] += 1
            no, source = None, []
            continue
        if len(body) > 80:   # never found an answer: we were not in a question
            stats["skipped (no answer within 80 lines)"] += 1
            no = None
            m = QNO_RE.match(line)
            if m:
                no, body = int(m.group(1)), [m.group(2)]
            continue
        if SOURCE_RE.search(line) or BOX_RE.search(line):
            continue
        body.append(line)
    return questions, stats


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("txt", type=Path)
    ap.add_argument("--book", required=True, help="short name, e.g. sb2026_medeni_usul")
    args = ap.parse_args()
    qs, stats = parse(args.txt.read_text(encoding="utf-8"), args.book)
    out = ROOT / "data/private/books" / f"{args.book}.jsonl"
    out.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")
    print(f"{args.book}: {len(qs)} questions parsed; {dict(stats)} -> {out}")


if __name__ == "__main__":
    main()
