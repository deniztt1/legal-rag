"""Score the search methods on the eval questions.

Usage:
    python evals/run_retrieval.py                       # public set
    python evals/run_retrieval.py evals/private/x.jsonl  # another set

Metrics (for questions that have an expected madde):
  hit@1  - the right madde is the first result
  hit@5  - the right madde is somewhere in the top 5
  MRR    - mean reciprocal rank: 1st place = 1, 2nd = 0.5, 3rd = 0.33, ...
           not found in top 10 = 0. Rewards ranking the right madde high.

Refusal questions (expected = []) are not scored here: refusing is decided
later, from the answer. Their best score is printed so we can see whether a
"too low to trust" threshold could work.
"""

import json
import os
import sys
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from search.hybrid import hybrid_search  # noqa: E402
from search.retrieve import keyword_search, vector_search  # noqa: E402

METHODS = {
    "keyword": keyword_search,
    "vector": vector_search,
    "hyb(1:1)": lambda conn, q, k: hybrid_search(conn, q, k, keyword_weight=1.0),
    "MAIN": hybrid_search,  # what the assistant uses: vector + citation lookup
}
K = 10


def rank_of(expected: list[str], hits) -> int | None:
    """1-based rank of the first expected citation among the hits."""
    for i, h in enumerate(hits, 1):
        if h.citation in expected:
            return i
    return None


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if "--only" in args:  # e.g. --only MAIN: score one method (4x faster on big sets)
        i = args.index("--only")
        keep = args[i + 1].split(",")
        for m in list(METHODS):
            if m not in keep:
                del METHODS[m]
        del args[i:i + 2]
    min_hit5 = None
    if "--min-hit5" in args:  # e.g. --min-hit5 0.90: exit 1 if MAIN scores lower (used by CI)
        i = args.index("--min-hit5")
        min_hit5 = float(args[i + 1])
        del args[i:i + 2]
    path = Path(args[0]) if args else ROOT / "evals" / "public" / "questions.jsonl"
    questions = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    scored = [q for q in questions if q["expected"]]
    refuse = [q for q in questions if not q["expected"]]

    results = {m: {} for m in METHODS}
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        for name, search in METHODS.items():
            for q in questions:
                hits = search(conn, q["question"], K)
                results[name][q["id"]] = {
                    "rank": rank_of(q["expected"], hits),
                    "top": [h.citation for h in hits[:3]],
                    "top_score": hits[0].score if hits else None,
                }

    # Per question
    print(f"{'id':11} {'type':8} {'expected':14} " + " ".join(f"{m:>8}" for m in METHODS))
    for q in scored:
        ranks = [results[m][q["id"]]["rank"] for m in METHODS]
        print(f"{q['id']:11} {q['type']:8} {q['expected'][0]:14} "
              + " ".join(f"{r if r else '-':>8}" for r in ranks))

    # Summary, overall and per question type
    def summary(qs, m):
        ranks = [results[m][q["id"]]["rank"] for q in qs]
        n = len(qs)
        return (sum(r == 1 for r in ranks) / n, sum(bool(r and r <= 5) for r in ranks) / n,
                sum(1 / r for r in ranks if r) / n)

    print(f"\n{'':18}" + "".join(f"{m:>26}" for m in METHODS))
    print(f"{'':18}" + "".join(f"{'hit@1  hit@5   MRR':>26}" for _ in METHODS))
    groups = [("ALL", scored)] + [
        (t, [q for q in scored if q["type"] == t]) for t in ("plain", "term", "citation")
    ]
    for label, qs in groups:
        if qs:
            cells = "".join("{:>14.0%}{:>6.0%}{:>6.2f}".format(*summary(qs, m)) for m in METHODS)
            print(f"{label + f' ({len(qs)})':18}{cells}")

    if refuse:
        print("\nRefusal questions, best score (lower = less confident):")
        for q in refuse:
            cells = "  ".join(
                f"{m}: {results[m][q['id']]['top_score'] or 0:.3f} {results[m][q['id']]['top'][:1]}"
                for m in METHODS
            )
            print(f"  {q['id']:10} {cells}")

    from evals.run_answers import results_dir  # private sets -> private results
    out = results_dir(path) / f"retrieval_{path.stem}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nSaved details to {out.relative_to(ROOT)}")

    if min_hit5 is not None:
        hit5 = summary(scored, "MAIN")[1]
        print(f"\nMAIN hit@5 = {hit5:.0%} (floor {min_hit5:.0%})")
        if hit5 < min_hit5:
            sys.exit(f"FAIL: MAIN hit@5 {hit5:.0%} is below the floor {min_hit5:.0%}")


if __name__ == "__main__":
    main()
