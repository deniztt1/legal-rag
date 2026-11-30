"""Split the plain text of a Turkish law into one record per madde.

Usage:
    python ingest/parse_law.py data/raw/TMK.txt data/parsed/TMK.jsonl

How it works (line by line, in order):
  1. A line like "BİRİNCİ KİTAP" or "İKİNCİ BÖLÜM" is a section line.
     We remember it in `section_path`; it is not part of any madde.
  2. A line starting with "Madde 12-", "MADDE 5/A –", "Geçici Madde 1-" or
     "Ek Madde 2-" starts a new madde.
  3. Short lines right before a madde line are that madde's heading
     (başlık), e.g. "B. Hukukî ilişkiler > I. Dürüst davranma". We take
     them back from the previous madde's text.
  4. Every other line is added to the text of the current madde.
  5. mevzuat.gov.tr adds appendices after the law (provisions of other
     laws, an amendment-date table). Parsing stops at the first of them.
     Footnote markers like "[50]" are removed from the text.
"""

import json
import re
import sys
from dataclasses import dataclass, field, asdict

# "Madde 1-", "MADDE 5/A –", "Geçici Madde 3 -", "EK MADDE 2—",
# also source typos: "MADDE 61. -" (dot) and "MADDE 428 İşyerinin" (no dash,
# accepted only when the text starts with a capital letter or "(").
MADDE_RE = re.compile(
    r"^\s*(?P<kind>Geçici|GEÇİCİ|Ek|EK)?\s*(?:Madde|MADDE)\s+"
    r"(?P<no>\d+(?:/[A-ZÇĞİÖŞÜ])?)\s*\.?\s*"
    r"(?:[-–—]\s*|(?=[A-ZÇĞİÖŞÜ(]))(?P<rest>.*)$"
)

# "BİRİNCİ KİTAP", "İKİNCİ KISIM", "ÜÇÜNCÜ BÖLÜM", "BİRİNCİ AYIRIM"
SECTION_WORDS = ("KİTAP", "KISIM", "BÖLÜM", "AYIRIM", "FASIL")
SECTION_RE = re.compile(r"^[A-ZÇĞİÖŞÜ\s]+\b(" + "|".join(SECTION_WORDS) + r")\b")

# Appendices after the law itself: not part of the law, stop here.
STOP_RE = re.compile(
    r"KANUNA İŞLENEMEYEN HÜKÜMLER|SAYILI KANUNA EK VE DEĞİŞİKLİK GETİREN"
)
FOOTNOTE_RE = re.compile(r"\s*\[\d+\]")
# Footnote number stuck to the end of a sentence or word:
# "değiştirilir.10" (TCK m. 50), "Kiracının güvence vermesi2" (TBK m. 342 heading)
TRAILING_FOOTNOTE_RE = re.compile(r"(?<=[.;:a-zçğıöşüâîû])\d{1,3}$")


def clean_line(raw: str) -> str:
    """Remove footnote markers first, so every later check sees the real text."""
    line = FOOTNOTE_RE.sub("", raw.strip())
    return TRAILING_FOOTNOTE_RE.sub("", line).strip()

# "(…)" marks text removed by an amendment, e.g. between a heading and its
# madde (Anayasa m. 98). It does not break a heading.
REMOVED_RE = re.compile(r"^\((?:…|\.\.\.)\)$")

MAX_HEADING_LEN = 160  # TCK m. 191's heading is 144 characters


@dataclass
class Madde:
    madde_no: str
    position: int
    heading: str | None
    section_path: str
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines).strip()

    @property
    def is_repealed(self) -> bool:
        # Repealed articles look like "Madde 5- (Mülga: 12/3/2020-7226/1 md.)"
        return self.text.startswith("(Mülga") and len(self.text) < 200

    def to_dict(self) -> dict:
        d = asdict(self)
        del d["lines"]
        d["text"] = self.text
        d["is_repealed"] = self.is_repealed
        return d


def looks_like_heading(line: str) -> bool:
    """A heading is short, is not a sentence, and is not a numbered paragraph.
    ALL-CAPS lines ('GERÇEK KİŞİLER') are section titles, not madde headings.
    Older laws (İYUK, Anayasa) end headings with ':' ('Kapsam ve nitelik:')."""
    line = line.strip()
    return (
        0 < len(line) <= MAX_HEADING_LEN
        and not is_title(line)
        and not line.endswith((".", ";", ","))
        and not line.startswith("(")
        and not MADDE_RE.match(line)
    )


def is_title(line: str) -> bool:
    """ALL-CAPS line such as 'GERÇEK KİŞİLER' (letters, none lowercase)."""
    return any(c.isupper() for c in line) and not any(c.islower() for c in line)


SMALL_WORDS = {"ve", "ile", "veya", "ya", "da", "de", "ya da", "için", "ve/veya"}


def is_title_case(line: str) -> bool:
    """'Borç İlişkisinin Hükümleri': every word but 've', 'ile'... capitalized.
    Madde headings are sentence case ('Kanunun uygulanması'), so they fail."""
    words = [w for w in re.findall(r"[^\W\d_]+", line) if w not in SMALL_WORDS]
    return bool(words) and all(w[0].isupper() for w in words) and looks_like_heading(line)


def madde_number(match: re.Match) -> str:
    # Not str.capitalize(): it turns 'GEÇİCİ' into 'Geçi̇ci̇' (Turkish İ).
    kind = {"GEÇİCİ": "Geçici", "EK": "Ek"}.get(match.group("kind"), match.group("kind") or "")
    return f"{kind} {match.group('no')}".strip()


def parse(text: str) -> list[Madde]:
    maddeler: list[Madde] = []
    current: Madde | None = None
    sections: list[tuple[int, str]] = []  # (level, label), outermost first
    pending: list[str] = []  # heading-like lines seen just before, in order
    pending_lines = 0  # lines added to the previous madde since pending began
    after_section = False  # was the previous line a section line?
    name_line = None  # (level, label, line): last Title Case line taken as a section name

    for raw in text.splitlines():
        line = clean_line(raw)
        if not line:
            continue

        if STOP_RE.search(line):
            break

        if SECTION_RE.match(line):
            # A new KİTAP drops the KISIM/BÖLÜM below it, and so on.
            level = _level(line)
            sections = [s for s in sections if s[0] < level] + [(level, line)]
            pending, pending_lines, after_section = [], 0, True
            continue

        if is_title(line):
            # 'KİŞİLER HUKUKU' right under 'BİRİNCİ KİTAP' is that section's
            # name. ALL-CAPS titles never belong to a madde's text.
            if after_section and sections:
                level, label = sections[-1]
                sections[-1] = (level, f"{label}: {line}")
            pending, pending_lines, name_line = [], 0, None
            after_section = False  # one name line per section
            continue

        if after_section and sections and is_title_case(line):
            # 'Borç İlişkisinin Hükümleri' right under 'İKİNCİ BÖLÜM': only
            # this first line is the name; the lines after it are madde headings.
            level, label = sections[-1]
            sections[-1] = (level, f"{label}: {line}")
            name_line, after_section = (level, label, line), False
            pending, pending_lines = [], 0
            continue

        if (name_line and sections and is_title_case(line)
                and name_line[2].endswith((" ve", " ile", " veya", ","))):
            # The name goes on to a second line (CMK: '... Soruşturmada ve' /
            # 'Kovuşturmada Temsili, ...'): the first line was clearly unfinished.
            level, label, first = name_line
            name_line = (level, label, f"{first} {line}")
            sections[-1] = (level, f"{label}: {name_line[2]}")
            continue
        after_section = False

        match = MADDE_RE.match(line)
        if match:
            if not pending and name_line and sections and sections[-1][0] == name_line[0]:
                # The section had no name: that line was this madde's heading.
                level, label, pending_line = name_line
                sections[-1] = (level, label)
                pending = [pending_line]
            name_line = None
            heading = " > ".join(
                h.rstrip(":").strip() for h in pending
            ) or None
            # Those lines were also appended to the previous madde: take them back.
            if current is not None and pending_lines:
                del current.lines[-pending_lines:]
            current = Madde(
                madde_no=madde_number(match),
                position=len(maddeler) + 1,
                heading=heading,
                section_path=" > ".join(label for _, label in sections),
            )
            if match.group("rest"):
                current.lines.append(match.group("rest").strip())
            maddeler.append(current)
            pending, pending_lines = [], 0
            continue

        # Ordinary line: belongs to the current madde (if any yet).
        name_line = None
        if looks_like_heading(line):
            pending.append(line)
            pending_lines += 1
        elif pending and REMOVED_RE.match(line):
            pending_lines += 1  # '(…)' inside a heading block: skip over it
        else:
            pending, pending_lines = [], 0
        if current is not None:
            current.lines.append(line)

    _check_duplicates(maddeler)
    return maddeler


def _level(section_line: str) -> int:
    return next(i for i, w in enumerate(SECTION_WORDS) if w in section_line)


def _check_duplicates(maddeler: list[Madde]) -> None:
    seen = set()
    for m in maddeler:
        if m.madde_no in seen:
            print(f"WARNING: madde {m.madde_no} appears twice", file=sys.stderr)
        seen.add(m.madde_no)


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python ingest/parse_law.py <input.txt> <output.jsonl>")
    src, dst = sys.argv[1], sys.argv[2]
    with open(src, encoding="utf-8") as f:
        maddeler = parse(f.read())
    with open(dst, "w", encoding="utf-8") as f:
        for m in maddeler:
            f.write(json.dumps(m.to_dict(), ensure_ascii=False) + "\n")
    repealed = sum(m.is_repealed for m in maddeler)
    print(f"{len(maddeler)} madde written to {dst} ({repealed} mülga)")


if __name__ == "__main__":
    main()
