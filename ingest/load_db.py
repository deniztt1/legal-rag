"""Load one parsed law (JSONL from parse_law.py) into Postgres.

Usage:
    python ingest/load_db.py data/parsed/TMK.jsonl --code TMK \
        --name "Türk Medeni Kanunu" --kanun-no 4721 --url <mevzuat url>

Safe to run again: existing maddeler are updated, not duplicated
(ON CONFLICT on the (law_id, madde_no) unique key). Embeddings are
filled in a later step, so they are not touched here.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone

import psycopg
from dotenv import load_dotenv

UPSERT_LAW = """
INSERT INTO laws (code, name, kanun_no, source_url, fetched_at)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (code) DO UPDATE
    SET name = EXCLUDED.name, kanun_no = EXCLUDED.kanun_no,
        source_url = EXCLUDED.source_url, fetched_at = EXCLUDED.fetched_at
RETURNING id
"""

UPSERT_ARTICLE = """
INSERT INTO articles (law_id, madde_no, position, heading, section_path, text, is_repealed)
VALUES (%s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (law_id, madde_no) DO UPDATE
    SET position = EXCLUDED.position, heading = EXCLUDED.heading,
        section_path = EXCLUDED.section_path, text = EXCLUDED.text,
        is_repealed = EXCLUDED.is_repealed,
        -- the model reads heading + text: if either changed, the old
        -- embedding is wrong, so clear it (ingest/embed.py fills it again)
        embedding = CASE WHEN articles.text = EXCLUDED.text
                          AND articles.heading IS NOT DISTINCT FROM EXCLUDED.heading
                         THEN articles.embedding ELSE NULL END
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--code", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--kanun-no")
    ap.add_argument("--url")
    args = ap.parse_args()

    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: 'İYUK'
    with open(args.jsonl, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:  # one transaction
        law_id = conn.execute(
            UPSERT_LAW,
            (args.code, args.name, args.kanun_no, args.url, datetime.now(timezone.utc)),
        ).fetchone()[0]
        with conn.cursor() as cur:
            cur.executemany(
                UPSERT_ARTICLE,
                [
                    (law_id, r["madde_no"], r["position"], r["heading"],
                     r["section_path"], r["text"], r["is_repealed"])
                    for r in rows
                ],
            )
    print(f"{args.code}: {len(rows)} madde loaded")


if __name__ == "__main__":
    main()
