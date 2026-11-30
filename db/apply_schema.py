"""Create the tables and indexes in the database from db/schema.sql.

Usage:
    python db/apply_schema.py

Safe to run again: every statement uses IF NOT EXISTS.
"""

import os
from pathlib import Path

import psycopg
from dotenv import load_dotenv

load_dotenv()
sql = (Path(__file__).parent / "schema.sql").read_text(encoding="utf-8")
with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    conn.execute(sql)
    tables = conn.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'public' ORDER BY table_name"
    ).fetchall()
print("tables:", ", ".join(t[0] for t in tables))
