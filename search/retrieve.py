"""The two basic ways to find maddeler for a question.

keyword_search: Postgres full-text search with the Turkish dictionary.
    Matches word stems ('boşanma' ~ 'boşanmak'), scores with ts_rank.
    Good at exact legal terms; blind to synonyms ('özgürlük' != 'hürriyet').

vector_search: bge-m3 embeddings, cosine similarity.
    Matches meaning, so synonyms work; can miss exact terms and numbers.

Combining them (hybrid search) is the next step.
"""

from dataclasses import dataclass

from pgvector.psycopg import register_vector

from search.embeddings import MODEL_NAME, embed, model_id


@dataclass
class Hit:
    article_id: int
    citation: str  # 'TCK m. 81'
    heading: str | None
    text: str
    score: float


# plainto_tsquery joins the question's word stems with AND ('&'): every word
# must appear, so "Tutuklama nedenleri nelerdir?" finds nothing ('nelerdir').
# We turn the ANDs into ORs ('|'): any word may match, and ts_rank scores
# maddeler higher when they contain more (and rarer) of the words.
KEYWORD_SQL = """
SELECT a.id, l.code || ' m. ' || a.madde_no, a.heading, a.text,
       ts_rank(a.tsv, q) AS score
FROM articles a JOIN laws l ON l.id = a.law_id,
     to_tsquery('turkish',
         replace(plainto_tsquery('turkish', %(q)s)::text, ' & ', ' | ')) AS q
WHERE a.tsv @@ q AND NOT a.is_repealed
ORDER BY score DESC
LIMIT %(k)s
"""

# <=> is pgvector's cosine distance (0 = same direction). 1 - distance = similarity.
VECTOR_SQL = """
SELECT a.id, l.code || ' m. ' || a.madde_no, a.heading, a.text,
       1 - (a.embedding <=> %(v)s) AS score
FROM articles a JOIN laws l ON l.id = a.law_id
WHERE NOT a.is_repealed
ORDER BY a.embedding <=> %(v)s
LIMIT %(k)s
"""


def keyword_search(conn, question: str, k: int = 10) -> list[Hit]:
    return [Hit(*row) for row in conn.execute(KEYWORD_SQL, {"q": question, "k": k})]


_checked_model = False


def check_embedding_model(conn) -> None:
    """Stop if the stored vectors were made by a different model than ours."""
    global _checked_model
    if _checked_model:
        return
    row = conn.execute("SELECT model FROM embedding_info WHERE id = 1").fetchone()
    if row and row[0] != model_id():
        raise RuntimeError(
            f"Database vectors were made with '{row[0]}', but EMBED_MODEL is "
            f"'{model_id()}' ({MODEL_NAME}). Fix EMBED_MODEL in .env, or re-embed: "
            f"python ingest/embed.py --all")
    _checked_model = True


def vector_search(conn, question: str, k: int = 10) -> list[Hit]:
    register_vector(conn)
    check_embedding_model(conn)
    vec = embed([question])[0]
    return [Hit(*row) for row in conn.execute(VECTOR_SQL, {"v": vec, "k": k})]
