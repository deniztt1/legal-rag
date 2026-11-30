"""Write evals/public/REVIEW.md: each question next to its expected madde text,
so a person can check them. Usage: python evals/make_review.py"""

import json
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv()
qs = [json.loads(l) for l in open(ROOT / "evals/public/questions.jsonl", encoding="utf-8") if l.strip()]
out = ["# Eval questions: review", "",
       "For each question: is the expected madde the right (and main) answer?",
       "Write OK, or what is wrong, after **Review:**. Missing a madde that should also count? Add it.", ""]
with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    for q in qs:
        out.append(f"## {q['id']} ({q['type']})")
        out.append(f"**Soru:** {q['question']}")
        if not q["expected"]:
            out.append(f"**Beklenen:** cevap vermemeli (reddetmeli): {q.get('note', '')}")
        for cit in q["expected"]:
            code, no = cit.split(" m. ")
            h, t = conn.execute(
                "SELECT a.heading, a.text FROM articles a JOIN laws l ON l.id = a.law_id "
                "WHERE l.code = %s AND a.madde_no = %s", (code, no)).fetchone()
            out.append(f"**Beklenen:** {cit} ({h})")
            out.append("> " + t[:600].replace("\n", "\n> ") + (" …" if len(t) > 600 else ""))
        out += ["", "**Review:** ", ""]
(ROOT / "evals/public/REVIEW.md").write_text("\n".join(out), encoding="utf-8")
print(f"wrote evals/public/REVIEW.md ({len(qs)} questions)")
