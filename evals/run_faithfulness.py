"""Faithfulness eval: does each cited madde actually say what the answer claims?

The citation checker (answer/citation_checker.py) proves a cited madde was
*given* to the model. It cannot tell whether the madde *supports* the sentence.
This eval does that with a second LLM call (LLM-as-judge):

    for every answer saved by evals/run_answers.py:
        split it into claims (text + the citations after it)
        give the judge each claim + the full text of the maddeler it cites
        judge says: supported / partial / unsupported, and why

Can the judge be trusted? Two checks:
  1. Planted errors (automatic): for each answer, one claim is given the wrong
     madde (the lowest-ranked source it did not cite). The judge should mark
     it unsupported. Detection rate = how many of these it catches.
  2. Human spot-check (by you): evals/results/faithfulness_review.md lists the
     judge's verdicts; mark where you disagree. Agreement rate goes in the log.

Usage:
    python evals/run_faithfulness.py                      # latest public answers
    python evals/run_faithfulness.py <answers.jsonl>

Settings: JUDGE_MODEL in .env (default: LLM_MODEL). A judge from the same model
family may go easy on its own answers; compare with a different/stronger model.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import psycopg  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from answer.citation_checker import Claim, split_claims  # noqa: E402
from answer.llm import OpenAIProvider, Usage  # noqa: E402
from evals.run_answers import PRICES  # noqa: E402

VERDICTS = ["supported", "partial", "unsupported"]

JUDGE_INSTRUCTIONS = """\
Sen titiz bir hukuk denetçisisin. Bir hukuk asistanının cevabındaki iddiaları \
kontrol ediyorsun. Her iddia için, iddianın gösterdiği kanun maddelerinin metni \
<kaynak> etiketleri içinde verilecek.

Her iddia için karar ver:
- supported: İddiadaki her bilgi, gösterilen madde(ler)in metninde açıkça yazıyor \
veya metinden doğrudan çıkıyor.
- partial: İddianın bir kısmı maddede var, ama bir kısmı yok, abartılmış, \
genellenmiş veya bir şart/istisna atlanarak yanlış anlam veriyor.
- unsupported: Gösterilen madde iddiadan bahsetmiyor ya da iddiayla çelişiyor.

Kurallar:
- SADECE verilen madde metnine bak. Kendi hukuk bilgin doğru olsa bile, maddede \
yazmayan bilgi desteklenmiş sayılmaz.
- Başka bir maddenin söylediği şeyi bu madde söylemiyorsa: unsupported.
- Maddeyi sadece yeniden ifade etmek, özetlemek veya sadeleştirmek sorun değildir.
- problem alanına, supported değilse, maddede eksik olan veya çelişen kısmı \
kısaca yaz; supported ise boş bırak.
"""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "no": {"type": "integer"},
                    "verdict": {"type": "string", "enum": VERDICTS},
                    "problem": {"type": "string"},
                },
                "required": ["no", "verdict", "problem"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["claims"],
    "additionalProperties": False,
}

MADDE_SQL = """
SELECT a.heading, a.text FROM articles a JOIN laws l ON l.id = a.law_id
WHERE l.code = %s AND a.madde_no = %s
"""


def fetch_maddeler(conn, citations: set[str]) -> dict[str, str]:
    """'TCK m. 81' -> 'Başlık: ...\\n<full text>'"""
    out = {}
    for c in citations:
        code, no = c.split(" m. ", 1)
        no = no.split("/", 1)[0]  # 'TCK m. 99/6' (fıkra) -> madde 99: chunks are whole maddeler
        row = conn.execute(MADDE_SQL, (code, no)).fetchone()
        if row:
            heading, text = row
            out[c] = (f"Başlık: {heading}\n" if heading else "") + text
    return out


def build_judge_input(question: str, claims: list[Claim], texts: dict[str, str]) -> str:
    cited = dict.fromkeys(c for cl in claims for c in cl.citations)
    sources = "\n\n".join(f'<kaynak id="{c}">\n{texts.get(c, "(metin bulunamadı)")}\n</kaynak>'
                          for c in cited)
    items = "\n".join(f"{i}. {cl.text}  → gösterilen: {', '.join(cl.citations)}"
                      for i, cl in enumerate(claims, 1))
    return f"{sources}\n\nKullanıcının sorusu: {question}\n\nİddialar:\n{items}"


def judge(provider, conn, question: str, claims: list[Claim]) -> tuple[list[dict], Usage]:
    texts = fetch_maddeler(conn, {c for cl in claims for c in cl.citations})
    out, usage = provider.generate_json(JUDGE_INSTRUCTIONS,
                                        build_judge_input(question, claims, texts),
                                        JUDGE_SCHEMA, "faithfulness")
    by_no = {v["no"]: v for v in out["claims"]}
    verdicts = []
    for i, cl in enumerate(claims, 1):
        v = by_no.get(i, {"verdict": "unsupported", "problem": "judge skipped this claim"})
        verdicts.append({"text": cl.text, "citations": cl.citations,
                         "verdict": v["verdict"], "problem": v["problem"]})
    return verdicts, usage


def plant_error(row: dict, claims: list[Claim]) -> Claim | None:
    """The first claim, but pointing at the lowest-ranked source the answer never cited."""
    # closed-book answers (evals/run_closed_book.py) have no sources: nothing to plant
    unused = [s for s in row.get("sources", []) if s not in row["citations"]]
    if not claims or not unused:
        return None
    return Claim(claims[0].text, [unused[-1]])


def write_review(rows: list[dict], path: Path) -> None:
    lines = ["# Faithfulness: human spot-check",
             "",
             "For each claim: read the madde (mevzuat.gov.tr) and put **x** in the",
             "`agree?` box if the judge's verdict is right, or write the right verdict.",
             "Start with every claim the judge did NOT mark supported, then ~20 supported ones.",
             ""]
    for r in rows:
        lines.append(f"## {r['id']}: {r['question']}")
        for i, v in enumerate(r["verdicts"], 1):
            problem = f" — {v['problem']}" if v["problem"] else ""
            lines.append(f"{i}. [ ] agree? **{v['verdict']}** `{', '.join(v['citations'])}`  ")
            lines.append(f"   {v['text']}{problem}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")
    answer_model = os.environ["LLM_MODEL"]
    judge_model = os.getenv("JUDGE_MODEL") or answer_model
    path = (Path(sys.argv[1]).resolve() if len(sys.argv) > 1
            else ROOT / f"evals/results/answers_questions_{answer_model}.jsonl")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = [r for r in rows if not r["refused"]]  # refusals have no claims
    provider = OpenAIProvider(judge_model)
    usage = Usage()

    out_dir = path.parent
    stem = f"faithfulness_{path.stem.removeprefix('answers_')}_judge-{judge_model}"
    # progress file: one line per judged answer, so a crash (e.g. no API credits)
    # loses nothing and a re-run skips the answers already judged
    partial = out_dir / f"{stem}.partial.jsonl"
    done = {}
    if partial.exists():
        done = {d["id"]: d for d in (json.loads(l) for l in open(partial, encoding="utf-8")
                                     if l.strip())}
        print(f"Resuming: {len(done)} answers already judged in {partial.name}")

    results = []
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn, \
            open(partial, "a", encoding="utf-8") as progress:
        for r in rows:
            if r["id"] in done:
                results.append(done[r["id"]])
                continue
            claims = split_claims(r["answer"])
            verdicts, u = judge(provider, conn, r["question"], claims)
            usage += u
            planted = plant_error(r, claims)
            planted_verdict = None
            if planted:
                pv, u = judge(provider, conn, r["question"], [planted])
                usage += u
                planted_verdict = pv[0]
            result = {"id": r["id"], "question": r["question"], "verdicts": verdicts,
                      "planted": planted_verdict}
            results.append(result)
            progress.write(json.dumps(result, ensure_ascii=False) + "\n")
            progress.flush()
            marks = "".join({"supported": "✓", "partial": "~", "unsupported": "✗"}[v["verdict"]]
                            for v in verdicts)
            caught = "-" if not planted_verdict else (
                "caught" if planted_verdict["verdict"] != "supported" else "MISSED")
            print(f"{r['id']:11} claims {marks:12} planted error: {caught}")

    all_v = [v for r in results for v in r["verdicts"]]
    count = {k: sum(v["verdict"] == k for v in all_v) for k in VERDICTS}
    fully = sum(all(v["verdict"] == "supported" for v in r["verdicts"]) for r in results)
    planted = [r["planted"] for r in results if r["planted"]]
    caught = sum(p["verdict"] != "supported" for p in planted)
    caught_strict = sum(p["verdict"] == "unsupported" for p in planted)
    pin, pout = PRICES.get(judge_model, (0, 0))
    cost = usage.input_tokens / 1e6 * pin + usage.output_tokens / 1e6 * pout

    n = len(all_v)
    print(f"\n=== judge {judge_model} on answers from {path.name} ===")
    print(f"Answers judged: {len(results)} | claims: {n}")
    for k in VERDICTS:
        print(f"  {k:12} {count[k]:3} ({count[k] / n:.0%})")
    print(f"Answers with every claim supported: {fully}/{len(results)} ({fully / len(results):.0%})")
    print(f"Planted errors caught (partial or unsupported): {caught}/{len(planted)}"
          f" | marked unsupported: {caught_strict}/{len(planted)}")
    print(f"Judge cost: ${cost:.4f} ({usage.input_tokens} in / {usage.output_tokens} out), "
          f"{usage.seconds:.0f}s")

    (out_dir / f"{stem}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
    # the default run feeds the human spot-check file; other runs must not overwrite it
    review = ("faithfulness_review.md" if len(sys.argv) == 1 else f"{stem}.review.md")
    write_review(results, out_dir / review)
    partial.unlink()  # finished: the full results file replaces the progress file
    print(f"Saved {out_dir / stem}.jsonl and {review}")


if __name__ == "__main__":
    main()
