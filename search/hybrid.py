"""Hybrid search: keyword + vector combined, plus direct citation lookup.

1. Citation lookup: if the question names a madde ("TCK 81", "TBK m. 342",
   "Medeni Kanun 166. madde"), that madde is put first. Neither keyword nor
   vector search handles exact numbers well.

2. Reciprocal Rank Fusion (RRF): every madde gets, from each list it is in,
       1 / (RRF_K + rank)
   and the points are added. Only ranks are used, never raw scores, so the two
   scales (ts_rank ~0.05, cosine ~0.6) never need to be compared.
   RRF_K = 60 is the value from the original paper (Cormack et al., 2009): it
   keeps the top few ranks from dominating. Rank 1 -> 0.0164, rank 10 -> 0.0143.
"""

import re

from search.retrieve import Hit, keyword_search, vector_search

RRF_K = 60
CANDIDATES = 20  # how many results each method contributes

# Measured on the eval set (31 questions, 2026-11-28), hit@5 by keyword weight:
#   1.0: 77%   0.5: 84%   0.2: 90%   0.1: 94%   0.0 (vector only): 94%, best MRR
# Keyword search adds nothing here, so the default is 0 = vector + citations.
# Kept as a setting: re-measure when the eval set grows or after fine-tuning.
KEYWORD_WEIGHT = 0.0

# Names people use for each law -> code in the database
LAW_ALIASES = {
    "ANAYASA": ["anayasa"],  # not "AY": "her ay 5000 lira" would become a citation
    "TMK": ["tmk", "medeni kanun", "türk medeni kanunu", "mk"],
    "TBK": ["tbk", "borçlar kanunu", "türk borçlar kanunu", "bk"],
    "TCK": ["tck", "ceza kanunu", "türk ceza kanunu"],
    "CMK": ["cmk", "ceza muhakemesi kanunu", "ceza muhakemesi"],
    "HMK": ["hmk", "hukuk muhakemeleri kanunu", "hukuk muhakemeleri"],
    # 'İ' is listed by hand: Python's case-insensitive match doesn't pair İ with i
    "İYUK": ["iyuk", "İYUK", "İyuk", "idari yargılama usulü kanunu", "idari yargılama usulü"],
}
_ALIAS_TO_CODE = {a: code for code, aliases in LAW_ALIASES.items() for a in aliases}
_ALIAS_RE = "|".join(sorted(map(re.escape, _ALIAS_TO_CODE), key=len, reverse=True))

# "TCK 81", "TCK m. 81", "TCK md. 81", "TCK'nın 81. maddesi", "TBK 299/A",
# "Medeni Kanun 166. madde"
CITATION_RE = re.compile(
    rf"\b(?P<law>{_ALIAS_RE})(?:'?[a-zçğıöşü]*)?\s*(?:m\.|md\.|madde)?\s*"
    r"(?P<no>\d{1,4}(?:/[A-Za-zÇĞİÖŞÜçğıöşü])?)\b",
    re.IGNORECASE,
)


def find_citations(question: str) -> list[tuple[str, str]]:
    """[('TCK', '81'), ...] for every madde the question names."""
    found = []
    for m in CITATION_RE.finditer(question):
        code = _ALIAS_TO_CODE.get(m.group("law").lower()) or _ALIAS_TO_CODE.get(m.group("law"))
        if code:
            found.append((code, m.group("no").upper()))
    return found


CITATION_SQL = """
SELECT a.id, l.code || ' m. ' || a.madde_no, a.heading, a.text, 1.0::float8
FROM articles a JOIN laws l ON l.id = a.law_id
WHERE l.code = %s AND a.madde_no = %s
"""


def rrf(rankings: list[list[Hit]], weights: list[float] | None = None) -> list[Hit]:
    """Combine ranked lists. Score = sum of weight / (RRF_K + rank) over the lists."""
    weights = weights or [1.0] * len(rankings)
    scores: dict[int, float] = {}
    by_id: dict[int, Hit] = {}
    for hits, w in zip(rankings, weights):
        for rank, h in enumerate(hits, 1):
            scores[h.article_id] = scores.get(h.article_id, 0.0) + w / (RRF_K + rank)
            by_id.setdefault(h.article_id, h)
    order = sorted(scores, key=scores.get, reverse=True)
    return [Hit(i, by_id[i].citation, by_id[i].heading, by_id[i].text, scores[i]) for i in order]


def hybrid_search(conn, question: str, k: int = 10, use_citations: bool = True,
                  keyword_weight: float = KEYWORD_WEIGHT) -> list[Hit]:
    """The main search: citation lookup first, then (weighted) RRF of both methods."""
    vector = vector_search(conn, question, CANDIDATES)
    if keyword_weight > 0:
        fused = rrf([keyword_search(conn, question, CANDIDATES), vector], [keyword_weight, 1.0])
    else:
        fused = vector  # weight 0: skip the keyword query entirely
    fused = fused[:k + 5]
    if not use_citations:
        return fused[:k]

    cited = []
    for code, no in find_citations(question):
        row = conn.execute(CITATION_SQL, (code, no)).fetchone()
        if row:
            cited.append(Hit(*row))
    cited_ids = {h.article_id for h in cited}
    return (cited + [h for h in fused if h.article_id not in cited_ids])[:k]
