"""Merge the labelled book pairs into one training file, minus anything that
looks like a test question.

Prep books often reuse past ÖSYM questions almost word for word. If such a
question were in training, the ÖSYM test would partly measure memory, not
search. So every training question is compared with every test question:
    overlap = shared 5-word pieces / pieces of the shorter question
and dropped if overlap >= MAX_OVERLAP.

Inputs:  data/private/books/*.pairs.jsonl          (from train/label_bank.py)
Tests:   evals/public/questions.jsonl, evals/private/*.jsonl (all of them)
Output:  data/private/train_pairs.jsonl  {query, positive, source}
         data/private/train_dropped.jsonl (near-copies, with the test id they match)

Usage:
    python train/build_train_set.py              # book pairs only (v1 / v3 recipe)
    python train/build_train_set.py --code-made  # + 600 code-made short pairs (v2, rejected)
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.label_bank import shingles  # noqa: E402

MAX_OVERLAP = 0.30

# ---------- code-made pairs (no AI: the label is right by construction) ----------
# Why: the first fine-tune (book questions only = long exam sentences) made
# short queries worse: "TCK 81" fell from rank 1 to outside the top 10.
# Two short query kinds fix that, both generated from the database itself:
#   citation: "TCK 81", "TBK m. 344", "Türk Ceza Kanunu 81. madde"
#   heading:  "Aşırı yararlanma"  -> TBK m. 28  (the madde's own title)
# No pair is made for a madde that a test question expects, so the tests
# measure whether the model *generalizes* to short queries, not memory.
N_CITATION = 300
N_HEADING = 300
LAW_NAMES = {
    "ANAYASA": ["Anayasa", "Türkiye Cumhuriyeti Anayasası", "2709 sayılı Anayasa"],
    "TMK": ["TMK", "Türk Medeni Kanunu", "Medeni Kanun", "4721 sayılı Kanun"],
    "TBK": ["TBK", "Türk Borçlar Kanunu", "Borçlar Kanunu", "6098 sayılı Kanun"],
    "TCK": ["TCK", "Türk Ceza Kanunu", "Ceza Kanunu", "5237 sayılı Kanun"],
    "CMK": ["CMK", "Ceza Muhakemesi Kanunu", "5271 sayılı Kanun"],
    "HMK": ["HMK", "Hukuk Muhakemeleri Kanunu", "6100 sayılı Kanun"],
    "İYUK": ["İYUK", "İdari Yargılama Usulü Kanunu", "2577 sayılı Kanun"],
}
CITATION_FORMS = ["{law} {no}", "{law} m. {no}", "{law} md. {no}", "{law} {no}. madde",
                  "{law}'nun {no}. maddesi", "{law} madde {no}"]


def code_made_pairs(protected: set[str], rnd) -> list[dict]:
    import os

    import psycopg
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        rows = conn.execute("""SELECT l.code, a.madde_no, a.heading FROM articles a
                               JOIN laws l ON l.id = a.law_id WHERE NOT a.is_repealed""").fetchall()
    rows = [r for r in rows if f"{r[0]} m. {r[1]}" not in protected]
    pairs = []
    for code, no, _ in rnd.sample(rows, min(N_CITATION, len(rows))):
        q = rnd.choice(CITATION_FORMS).format(law=rnd.choice(LAW_NAMES[code]), no=no)
        pairs.append({"query": q, "positive": f"{code} m. {no}", "source": "code-citation"})
    # A heading shared by several maddeler ("Yetki") has no single right answer: skip it.
    count = {}
    for code, _, h in rows:
        if h:
            count[h.lower()] = count.get(h.lower(), 0) + 1
    headed = [r for r in rows if r[2] and count[r[2].lower()] == 1 and len(r[2]) >= 6]
    for code, no, h in rnd.sample(headed, min(N_HEADING, len(headed))):
        # "III. Rehnin sona ermesi > 1. Rehinden kurtarma" -> "Rehinden kurtarma"
        q = re.sub(r"^\s*(?:[IVXLC]+|\d+|[a-zçğıöşü])[.)]\s*", "", h.split(">")[-1]).strip()
        if len(q) >= 6:
            pairs.append({"query": q, "positive": f"{code} m. {no}", "source": "code-heading"})
    return pairs


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    import random

    tests, protected = [], set()
    for p in [ROOT / "evals/public/questions.jsonl", *sorted((ROOT / "evals/private").glob("*.jsonl"))]:
        for t in load(p):
            if "question" in t:
                tests.append((t["id"], shingles(t["question"])))
                protected |= set(t.get("expected") or [])
    print(f"Test questions to protect: {len(tests)} | maddeler they expect: {len(protected)}")

    keep, dropped, seen, dupes = [], [], set(), 0
    for p in sorted((ROOT / "data/private/books").glob("*.pairs.jsonl")):
        for pair in load(p):
            key = re.sub(r"\W+", " ", pair["question"].lower()).strip()
            if key in seen:          # same question printed in two books
                dupes += 1
                continue
            seen.add(key)
            s = shingles(pair["question"])
            worst = max(((len(s & ts) / max(1, min(len(s), len(ts))), tid) for tid, ts in tests),
                        default=(0.0, None))
            row = {"query": pair["question"], "positive": pair["expected"][0], "source": pair["id"]}
            if worst[0] >= MAX_OVERLAP:
                dropped.append({**row, "overlap": round(worst[0], 2), "test_id": worst[1]})
            else:
                keep.append(row)

    print(f"Book pairs: {len(keep)} kept | exact duplicates skipped: {dupes}")
    # v2 (book + code-made) lowered ÖSYM hit@5 88% -> 82% and was rejected (decision log
    # 2026-11-29), so code-made pairs are opt-in.
    if "--code-made" in sys.argv:
        code_made = code_made_pairs(protected, random.Random(42))
        keep += code_made
        print(f"Code-made pairs: {sum(r['source'] == 'code-citation' for r in code_made)} citation, "
              f"{sum(r['source'] == 'code-heading' for r in code_made)} heading")

    out = ROOT / "data/private"
    (out / "train_pairs.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    (out / "train_dropped.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in dropped), encoding="utf-8")
    print(f"Training pairs: {len(keep)} | dropped as near-copies of a test question: {len(dropped)}")
    print(f"Distinct madde: {len({r['positive'] for r in keep})}")


if __name__ == "__main__":
    main()
