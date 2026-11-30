"""Check an answer's citations with plain code (no AI).

Two rules:
1. Every cited madde must be one of the sources the model was given.
   A citation to anything else is invented (hallucinated).
2. Every sentence must end with at least one citation.
   A sentence without one is a claim the user cannot check.

The answer is cut into "claims": the text between citation groups. Each claim
is then split into sentences; only the last sentence of a claim is followed
by a citation, so any earlier sentence in it is uncited.
"""

import re
from dataclasses import dataclass, field

# [TCK m. 81], [TBK m. 299/A], [ANAYASA m. Geçici 1]
CITATION_RE = re.compile(r"\[([^\[\]]+? m\. [^\[\]]+?)\]")

# Abbreviations whose dot does not end a sentence
_ABBREV = ("m.", "md.", "vb.", "vs.", "örn.", "bkz.", "s.", "no.", "Dr.", "Prof.")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_MIN_LETTERS = 8  # shorter leftovers ("ve", "1.", "a)") are not claims


@dataclass
class CheckResult:
    cited: list[str] = field(default_factory=list)
    invalid: list[str] = field(default_factory=list)     # cited but not a source
    uncited: list[str] = field(default_factory=list)     # sentences without citation

    @property
    def ok(self) -> bool:
        return bool(self.cited) and not self.invalid and not self.uncited

    def feedback(self) -> str:
        """Plain-language problems, sent back to the model for one retry."""
        lines = []
        if not self.cited:
            lines.append("- Cevapta hiç kaynak gösterilmemiş.")
        for c in self.invalid:
            lines.append(f"- [{c}] verilen kaynaklar arasında yok; sadece verilen id'leri kullan.")
        for s in self.uncited:
            lines.append(f"- Şu cümlenin kaynağı yok: \"{s}\"")
        return "\n".join(lines)


# Turkish ordinals: "26. maddesi", "1. fıkra". A number's dot followed by a
# lowercase word does not end a sentence (a new sentence starts uppercase).
_ORDINAL_RE = re.compile(r"(\d)\.(?=\s+[a-zçğıöşü])")


def _sentences(text: str) -> list[str]:
    masked = _ORDINAL_RE.sub(r"\1§", text)
    for a in _ABBREV:
        masked = masked.replace(a, a.replace(".", "§"))
    parts = [p.replace("§", ".").strip() for p in _SENTENCE_END.split(masked)]
    return [p for p in parts if p]


def _is_claim(text: str) -> bool:
    stripped = text.strip()
    letters = sum(c.isalpha() for c in stripped)
    # A lead-in line such as "Şartlar şunlardır:" introduces a list; not a claim.
    return letters >= _MIN_LETTERS and not stripped.endswith(":")


@dataclass
class Claim:
    text: str
    citations: list[str]


def split_claims(answer: str) -> list[Claim]:
    """Pair each piece of text with the citation group that follows it.

    "A. [TCK m. 81] B [TCK m. 82][TCK m. 83]." ->
        Claim("A.", ["TCK m. 81"]), Claim("B", ["TCK m. 82", "TCK m. 83"])
    Used by the faithfulness eval: the judge checks each claim against the
    text of the maddeler it cites. Text after the last citation is dropped
    (check() already reports it as uncited).
    """
    parts = CITATION_RE.split(answer)  # text, cit, text, cit, ..., text
    claims: list[Claim] = []
    for i in range(0, len(parts) - 1, 2):
        text, cit = parts[i].strip(), parts[i + 1]
        if claims and not _is_claim(text):
            # "][" or "." between citations: same claim, one more citation
            if cit not in claims[-1].citations:
                claims[-1].citations.append(cit)
        else:
            claims.append(Claim(text.lstrip(".,;: \n"), [cit]))
    return claims


def check(answer: str, source_ids: list[str]) -> CheckResult:
    result = CheckResult()
    sources = set(source_ids)
    for c in CITATION_RE.findall(answer):
        result.cited.append(c)
        if c not in sources and c not in result.invalid:
            result.invalid.append(c)

    # Text between citation groups. The last piece has no citation after it.
    pieces = CITATION_RE.split(answer)[::2]  # split() keeps groups at odd indexes
    for i, piece in enumerate(pieces):
        is_last_piece = i == len(pieces) - 1
        lines = piece.splitlines()
        for j, line in enumerate(lines):
            sents = _sentences(line)
            # Only the last sentence of the last line of a piece is followed by
            # a citation. Everything else in the piece is uncited.
            followed_by_citation = not is_last_piece and j == len(lines) - 1
            uncited = sents[:-1] if followed_by_citation else sents
            result.uncited += [s for s in uncited if _is_claim(s)]
    return result
