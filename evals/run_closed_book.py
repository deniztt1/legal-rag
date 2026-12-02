"""Baseline: the same LLM answers from memory, with no search ("closed book").

Question this answers: does our search + citation checker actually help, or
would the LLM alone cite the right maddeler anyway?

Same model, same questions, same answer format ([KANUN m. NO] after every
sentence) as answer/pipeline.py; the only difference is that no maddeler are
given. Measured per answer:
    cites expected   - cites the madde the question is about (as run_answers.py)
    invented         - cites a madde that does not exist in our database
                       (wrong number, or a law outside the 7)
Refusal questions: does it refuse, or answer anyway?

The answers are saved in run_answers.py's format, so the faithfulness judge
can check every claim against the real text of the madde it cites:
    python evals/run_closed_book.py
    python evals/run_faithfulness.py evals/results/answers_questions_closedbook_<model>.jsonl
and compare with the same judge on the with-search answers.
"""

import json
import os
import sys
import time
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from answer.citation_checker import CITATION_RE  # noqa: E402
from answer.llm import get_provider  # noqa: E402
from answer.prompt import ANSWER_SCHEMA  # noqa: E402
from evals.run_answers import PRICES, results_dir  # noqa: E402

# answer/prompt.py's rules, minus the sources: answer from what you know.
INSTRUCTIONS = """\
Sen Türk hukuku için bir araştırma asistanısın. Sana bir soru verilecek. \
Şu kanunlara dayanarak cevap ver: Anayasa (ANAYASA), Türk Medeni Kanunu (TMK), \
Türk Borçlar Kanunu (TBK), Türk Ceza Kanunu (TCK), Ceza Muhakemesi Kanunu (CMK), \
Hukuk Muhakemeleri Kanunu (HMK), İdari Yargılama Usulü Kanunu (İYUK).

Kurallar:
1. Her cümlenin sonuna dayandığı maddeyi köşeli parantez içinde şu biçimde yaz: \
[TCK m. 81]. Birden fazla madde: [TBK m. 342][TBK m. 343]. Kanun kısaltması \
olarak sadece ANAYASA, TMK, TBK, TCK, CMK, HMK, İYUK kullan. Kaynağı olmayan cümle yazma.
2. Madde numarasından emin değilsen uydurma.
3. Soru bu yedi kanunla cevaplanamıyorsa (örneğin İş Kanunu, Türk Ticaret Kanunu, \
İcra ve İflas Kanunu ile ilgiliyse, ya da içtihat soruyorsa) answerable=false yap, \
answer'ı boş bırak ve reason'da kısaca nedenini yaz.
4. Mülga (yürürlükten kaldırılmış) maddelere dayanma.
5. Kısa ve açık yaz: önce doğrudan cevap, sonra gerekirse şartlar ve istisnalar. \
Türkçe yaz.
"""

OUR_LAWS = {"ANAYASA", "TMK", "TBK", "TCK", "CMK", "HMK", "İYUK"}
EXISTS_SQL ="""SELECT NOT a.is_repealed FROM articles a JOIN laws l ON l.id = a.law_id
                WHERE l.code = %s AND a.madde_no = %s"""


def resolve(conn, cit: str) -> tuple[str, str]:
    """-> (madde id as in our DB, 'ok' | 'repealed' | 'invented').
    From memory the model may add a fıkra ('TCK m. 81/1'): not wrong, so if the
    exact id is unknown, try without it. Real ids with a slash ('TBK m. 299/A') match first."""
    code, _, no = cit.partition(" m. ")
    code, no = code.strip(), no.strip()
    if code not in OUR_LAWS:          # e.g. TTK: maybe right, but we can't check it
        return cit, "other law"
    for n in dict.fromkeys([no, no.split("/")[0].strip()]):
        row = conn.execute(EXISTS_SQL, (code, n)).fetchone()
        if row is not None:
            return f"{code} m. {n}", ("ok" if row[0] else "repealed")
    return cit, "invented"


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "evals/public/questions.jsonl"
    questions = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    provider = get_provider()
    model = provider.model

    # LLM calls first, DB checks after: Neon drops connections left idle in long loops.
    raw = []
    for q in questions:
        t = time.time()
        out, u = provider.generate_json(INSTRUCTIONS, f"Soru: {q['question']}",
                                        ANSWER_SCHEMA, "legal_answer")
        raw.append((q, out, u))
        print(f"  {q['id']:11} {time.time() - t:4.1f}s", flush=True)

    rows = []
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        for q, out, u in raw:
            refused = not out["answerable"]
            found = [] if refused else list(dict.fromkeys(CITATION_RE.findall(out["answer"])))
            status = dict(resolve(conn, c) for c in found)
            cits = list(status)
            rows.append({
                "id": q["id"], "type": q["type"], "question": q["question"],
                "expected": q["expected"], "should_answer": bool(q["expected"]),
                "refused": refused, "refusal_kind": "model" if refused else None,
                "cites_expected": any(c in cits for c in q["expected"]),
                "citations": cits, "citation_status": status,
                "invented": [c for c, s in status.items() if s in ("invented", "repealed")],
                "answer": out["answer"], "reason": out["reason"],
                "usage": {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                          "seconds": u.seconds},
            })

    for r in rows:
        mark = ("✓" if r["cites_expected"] else "✗") if r["should_answer"] else \
               ("✓" if r["refused"] else "✗")
        bad = f"  INVENTED/REPEALED: {', '.join(r['invented'])}" if r["invented"] else ""
        print(f"{mark} {r['id']:11} {'REFUSED' if r['refused'] else 'answered':9} "
              f"cites={','.join(r['citations']) or '-'}{bad}")

    ans = [r for r in rows if r["should_answer"]]
    ref = [r for r in rows if not r["should_answer"]]
    answered = [r for r in rows if not r["refused"]]
    pct = lambda xs, f: f"{sum(map(f, xs))}/{len(xs)} ({sum(map(f, xs)) / max(1, len(xs)):.0%})"
    all_cits = [s for r in answered for s in r["citation_status"].values()]
    tin = sum(r["usage"]["input_tokens"] for r in rows)
    tout = sum(r["usage"]["output_tokens"] for r in rows)
    pin, pout = PRICES.get(model, (0, 0))

    print(f"\n=== CLOSED BOOK (no search): {model} on {path.name} ===")
    print(f"Should answer ({len(ans)}):")
    print(f"  cites expected madde  {pct(ans, lambda r: r['cites_expected'])}")
    print(f"  answered              {pct(ans, lambda r: not r['refused'])}")
    if ref:
        print(f"Should refuse ({len(ref)}):")
        print(f"  refused               {pct(ref, lambda r: r['refused'])}")
    print(f"Citations: {len(all_cits)} | invented {sum(s == 'invented' for s in all_cits)} | "
          f"repealed {sum(s == 'repealed' for s in all_cits)} | "
          f"other law (not checked) {sum(s == 'other law' for s in all_cits)}")
    print(f"Answers citing at least one invented/repealed madde: {pct(answered, lambda r: bool(r['invented']))}")
    print(f"Cost: ${tin / 1e6 * pin + tout / 1e6 * pout:.4f}")

    out = results_dir(path) / f"answers_{path.stem}_closedbook_{model}.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
