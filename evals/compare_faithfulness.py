"""Compare two faithfulness runs (evals/run_faithfulness.py) on the questions both answered.

Each run judges only the answers that were not refused, and the two systems refuse
different questions, so their overall percentages are over different question sets.
This script counts claims only on the shared questions, and lists every claim the
judge did not mark supported, for the human spot-check.

Usage:
    python evals/compare_faithfulness.py <faithfulness_A.jsonl> <faithfulness_B.jsonl>
"""

import json
import sys
from pathlib import Path

VERDICTS = ["supported", "partial", "unsupported"]


def load(path: str) -> dict[str, dict]:
    return {r["id"]: r for r in (json.loads(l) for l in open(path, encoding="utf-8") if l.strip())}


def summary(rows: list[dict]) -> str:
    claims = [v for r in rows for v in r["verdicts"]]
    n = len(claims) or 1
    count = {k: sum(v["verdict"] == k for v in claims) for k in VERDICTS}
    fully = sum(all(v["verdict"] == "supported" for v in r["verdicts"]) for r in rows)
    parts = " | ".join(f"{k} {count[k]} ({count[k] / n:.0%})" for k in VERDICTS)
    return f"{len(claims)} claims: {parts} | answers fully supported {fully}/{len(rows)}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    a_path, b_path = sys.argv[1], sys.argv[2]
    a, b = load(a_path), load(b_path)
    shared = sorted(a.keys() & b.keys())
    print(f"A = {Path(a_path).name}\nB = {Path(b_path).name}")
    print(f"Answered: A {len(a)}, B {len(b)}, both {len(shared)}\n")
    print("All answered questions:")
    print(f"  A  {summary(list(a.values()))}")
    print(f"  B  {summary(list(b.values()))}")
    print("Shared questions only (fair comparison):")
    print(f"  A  {summary([a[i] for i in shared])}")
    print(f"  B  {summary([b[i] for i in shared])}")

    for name, run in (("A", a), ("B", b)):
        bad = [(r["id"], v) for r in run.values() for v in r["verdicts"]
               if v["verdict"] == "unsupported"]
        print(f"\n{name}: unsupported claims ({len(bad)})")
        for qid, v in bad:
            print(f"  {qid:22} {', '.join(v['citations'])}: {v['text'][:90]}")
            print(f"  {'':22} judge: {v['problem'][:120]}")


if __name__ == "__main__":
    main()
