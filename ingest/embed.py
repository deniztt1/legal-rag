"""Compute an embedding for every madde that does not have one yet.

Usage:
    python ingest/embed.py          # only maddeler with embedding IS NULL
    python ingest/embed.py --all    # recompute everything (e.g. after changing model)

Only missing ones by default: load_db.py clears the embedding when a madde's
text changes, so after a law update this re-embeds just the changed maddeler.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from search.embeddings import MODEL_NAME, embed, madde_to_text, model_id  # noqa: E402

SELECT = """
SELECT a.id, l.code, a.madde_no, a.heading, a.text
FROM articles a JOIN laws l ON l.id = a.law_id
{where}
ORDER BY length(a.text)  -- similar lengths in one batch = less padding, faster
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        register_vector(conn)
        if not args.all:  # adding a few vectors from another model would mix two models
            from search.retrieve import check_embedding_model
            check_embedding_model(conn)
        where = "" if args.all else "WHERE a.embedding IS NULL"
        rows = conn.execute(SELECT.format(where=where)).fetchall()
        if not rows:
            print("Nothing to embed.")
            return
        print(f"Embedding {len(rows)} madde with {MODEL_NAME} ...")

        start = time.time()
        vectors = embed([madde_to_text(code, no, h, t) for _, code, no, h, t in rows])
        print(f"done in {time.time() - start:.0f}s, saving ...")

        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE articles SET embedding = %s WHERE id = %s",
                [(vec, row[0]) for vec, row in zip(vectors, rows)],
            )
            if args.all:  # every vector now comes from this model: record it
                cur.execute("""INSERT INTO embedding_info (id, model) VALUES (1, %s)
                               ON CONFLICT (id) DO UPDATE SET model = EXCLUDED.model,
                                                              updated_at = now()""",
                            (model_id(),))
    print(f"Saved {len(rows)} embeddings.")


if __name__ == "__main__":
    main()
