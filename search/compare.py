"""Show keyword vs vector results side by side for some questions.

Usage:
    python search/compare.py "ifade özgürlüğü" "kasten öldürme"
"""

import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from search.retrieve import keyword_search, vector_search  # noqa: E402


def show(hits) -> list[str]:
    return [f"{h.citation:14} {(h.heading or '')[-38:]:38} {h.score:.3f}" for h in hits]


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        for q in sys.argv[1:]:
            kw, vec = show(keyword_search(conn, q, 5)), show(vector_search(conn, q, 5))
            print(f"\n=== {q}\n{'KEYWORD':60} | VECTOR")
            for i in range(5):
                left = kw[i] if i < len(kw) else ("(no result)" if i == 0 else "")
                print(f"{left:60} | {vec[i] if i < len(vec) else ''}")


if __name__ == "__main__":
    main()
