"""Run the whole assistant (search + LLM + checker) on the eval questions.

Usage:
    python evals/run_answers.py                         # public set
    python evals/run_answers.py evals/private/x.jsonl

Metrics
  Should answer (expected madde given):
    answered        - gave an answer (did not refuse)
    cites expected  - the answer cites the expected madde (main correctness signal)
    over-refusal    - refused although the law covers it
  Should refuse (expected = []):
    refused         - correctly refused
  All:
    retries, checker refusals, tokens, seconds, cost

Every answer is saved to evals/results/answers_<set>.jsonl for failure analysis.
"""

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import psycopg  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from answer.llm import get_provider  # noqa: E402
from answer.pipeline import ask  # noqa: E402

# USD per 1M tokens (input, output). Check openai.com/api/pricing; update if changed.
PRICES = {"gpt-6.1-terra": (1.0, 5.0), "gpt-6-luna": (0.10, 0.50), "gpt-6.1-sol": (2.0, 10.0)}


def results_dir(questions_path: Path) -> Path:
    """Results contain the questions, so private sets keep results private too."""
    private = ROOT / "evals" / "private"
    for folder in (private, ROOT / "data" / "private"):
        if questions_path.resolve().is_relative_to(folder.resolve()):
            return private / "results"
    return ROOT / "evals" / "results"


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "evals/public/questions.jsonl"
    questions = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    provider = get_provider()
    model = provider.model

    rows = []
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        for q in questions:
            a = ask(conn, q["question"], provider)
            should_answer = bool(q["expected"])
            row = {
                "id": q["id"], "type": q["type"], "question": q["question"],
                "expected": q["expected"], "should_answer": should_answer,
                "refused": a.refused, "refusal_kind": a.refusal_kind,
                "cites_expected": any(c in a.citations for c in q["expected"]),
                "expected_in_sources": any(c in a.sources for c in q["expected"]),
                "citations": a.citations, "sources": a.sources, "attempts": a.attempts,
                "answer": a.text, "reason": a.reason, "usage": asdict(a.usage),
            }
            rows.append(row)
            mark = ("✓" if row["cites_expected"] else "✗") if should_answer else \
                   ("✓" if a.refused else "✗")
            print(f"{mark} {q['id']:11} {'REFUSED' if a.refused else 'answered':9} "
                  f"cites={','.join(a.citations) or '-'}")

    ans = [r for r in rows if r["should_answer"]]
    ref = [r for r in rows if not r["should_answer"]]
    pct = lambda xs, f: f"{sum(map(f, xs))}/{len(xs)} ({sum(map(f, xs)) / len(xs):.0%})"
    tin = sum(r["usage"]["input_tokens"] for r in rows)
    tout = sum(r["usage"]["output_tokens"] for r in rows)
    pin, pout = PRICES.get(model, (0, 0))
    cost = tin / 1e6 * pin + tout / 1e6 * pout

    print(f"\n=== {model} on {path.name} ===")
    print(f"Should answer ({len(ans)}):")
    print(f"  cites expected madde  {pct(ans, lambda r: r['cites_expected'])}")
    print(f"  answered              {pct(ans, lambda r: not r['refused'])}")
    print(f"  expected was in the 8 sources  {pct(ans, lambda r: r['expected_in_sources'])}")
    if ref:
        print(f"Should refuse ({len(ref)}):")
        print(f"  refused               {pct(ref, lambda r: r['refused'])}")
    print(f"Retried (checker found a problem)  {pct(rows, lambda r: r['attempts'] > 1)}")
    print(f"Refused by checker                 {pct(rows, lambda r: r['refusal_kind'] == 'checker')}")
    print(f"Tokens: {tin} in, {tout} out | avg {tin // len(rows)} in / {tout // len(rows)} out per question")
    print(f"Cost: ${cost:.4f} total, ${cost / len(rows):.5f} per question"
          + ("" if model in PRICES else "  (price unknown for this model)"))
    print(f"Avg time: {sum(r['usage']['seconds'] for r in rows) / len(rows):.1f}s per question")

    out = results_dir(path) / f"answers_{path.stem}_{model}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"Saved answers to {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
