"""Split a question-bank text file into questions.

Input: text from a PDF (one '=====PAGE n=====' line per page), layout:

    1.
    <stem ...>
    A) ...  B) ...  C) ...  D) ...  E) ...
    <explanation ...>
    CEVAP : B

Output: one JSON object per question
    {book, no, section, stem, options{A..E}, answer, explanation}

Usage:
    python train/parse_bank.py data/private/books/hakimlik_medeni_usul.txt
    -> data/private/books/hakimlik_medeni_usul.jsonl

The books are licensed material: input and output stay in data/private/
(git-ignored).
"""

import json
import re
import sys
from pathlib import Path

PAGE_RE = re.compile(r"^=====PAGE \d+=====$")
SECTION_RE = re.compile(r"^\d+\.\s*Bölüm$")
# "12." alone on a line, or "12. <start of stem>". Only looked for after the
# previous question's CEVAP line, so numbered lists inside explanations are safe.
QNO_RE = re.compile(r"^(\d{1,3})\.(?:\s+(.*))?$")
ANSWER_RE = re.compile(r"CEVAP\s*:\s*([A-E])")
OPTION_RE = re.compile(r"(?<![\wÇĞİÖŞÜçğıöşü])([A-E])\)\s*")
HEADER_LINES = {"Hukuk Meslekleri Akademisi", "Hakimlik Akademisi", "ÇÖZÜM"}


def clean_lines(text: str) -> tuple[list[str], list[str]]:
    """Drop page headers. Returns (lines, section of each line)."""
    lines, sections = [], []
    section = ""
    raw = text.splitlines()
    i = 0
    while i < len(raw):
        line = raw[i].strip()
        if PAGE_RE.match(line):
            # header: 2 brand lines, page number, "N.Bölüm", section title, 2 subject lines
            j = i + 1
            while j < len(raw) and j <= i + 8:
                s = raw[j].strip()
                if SECTION_RE.match(s):
                    section = raw[j + 1].strip() if j + 1 < len(raw) else section
                    j += 2
                    # then the book's subject in up to 2 short lines
                    # ("Medeni Usul" / "Hukuku", "Ceza Hukuku" / "Özel Hükümler")
                    for _ in range(2):
                        t = raw[j].strip() if j < len(raw) else ""
                        if t and len(t) <= 20 and not QNO_RE.match(t) and not OPTION_RE.match(t):
                            j += 1
                    continue
                if s in HEADER_LINES or s.isdigit():
                    j += 1
                    continue
                break
            i = j
            continue
        if line in HEADER_LINES:
            i += 1
            continue
        lines.append(line)
        sections.append(section)
        i += 1
    return lines, sections


def join_text(lines: list[str]) -> str:
    """Join lines; repair words hyphenated at line ends ('görevlen-' + 'dirdiği')."""
    out = ""
    for ln in lines:
        if not ln:
            out += "\n"
            continue
        if out.endswith("-") and ln[:1].islower():
            out = out[:-1] + ln
        else:
            out += (" " if out and not out.endswith("\n") else "") + ln
    return re.sub(r"[ \t]+", " ", out).strip()


def split_options_and_explanation(body: str) -> tuple[str, dict, str] | None:
    """body = everything between 'N.' and 'CEVAP'. Find A) .. E) in order."""
    pos, start = {}, 0
    for letter in "ABCDE":
        m = next((m for m in OPTION_RE.finditer(body, start) if m.group(1) == letter), None)
        if not m:
            return None
        pos[letter] = m
        start = m.end()
    stem = body[: pos["A"].start()].strip()
    options = {}
    for a, b in zip("ABCD", "BCDE"):
        options[a] = body[pos[a].end(): pos[b].start()].strip()
    # E's text ends at the first blank line; the explanation comes after it
    # (the PDF puts a whitespace-only line there); without one, at the line end
    rest = body[pos["E"].end():]
    blank = rest.find("\n\n")
    sep = "\n\n" if 0 <= blank < 200 else "\n"
    e_text, _, explanation = rest.partition(sep)
    options["E"] = e_text.strip()
    return stem, options, explanation.strip()


def parse(text: str, book: str) -> list[dict]:
    lines, sections = clean_lines(text)
    questions, cur, cur_no, cur_section = [], [], None, ""
    for line, section in zip(lines, sections):
        m = QNO_RE.match(line)
        if m and cur_no is None:
            cur_no, cur, cur_section = int(m.group(1)), [], section
            if m.group(2):
                cur.append(m.group(2).strip())
            continue
        if cur_no is None:
            continue
        a = ANSWER_RE.search(line)
        if a:
            # one option per line, blank line between parts -> keep '\n' boundaries
            body = "\n".join(join_text([l]) if l else "" for l in cur)
            body = re.sub(r"\n{2,}", "\n\n", body)
            parts = split_options_and_explanation(body)
            if parts:
                stem, options, explanation = parts
                questions.append({
                    "book": book, "no": cur_no, "section": cur_section,
                    "stem": join_text(stem.split("\n")),
                    "options": {k: join_text(v.split("\n")) for k, v in options.items()},
                    "answer": a.group(1),
                    "explanation": join_text(explanation.split("\n")),
                })
            cur_no = None
            continue
        cur.append(line)
    return questions


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(sys.argv[1])
    qs = parse(path.read_text(encoding="utf-8"), path.stem)
    out = path.with_suffix(".jsonl")
    out.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")
    answers = len(re.findall(r"CEVAP\s*:", path.read_text(encoding="utf-8")))
    no_expl = sum(not q["explanation"] for q in qs)
    print(f"{len(qs)} questions parsed (book has {answers} 'CEVAP' lines), "
          f"{no_expl} without explanation -> {out}")


if __name__ == "__main__":
    main()
