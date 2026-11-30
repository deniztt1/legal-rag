"""Build the private ÖSYM test set: real exam questions on our 7 laws, each
labelled with the madde it is based on.

Input: OCR'd ÖSYM questions (one JSON per line: exam, stem, options, answer, raw).
Labels: the same two signals as train/label_bank.py (text match + LLM, no
candidates shown). ÖSYM questions have no explanation, so the text match only
sees the stem + correct option and finds fewer maddeler.

  agreed      -> evals/private/osym.jsonl        (the test set)
  the rest    -> evals/private/osym_unlabelled.jsonl  (for a human to label later)

Known bias: "agreed" favours questions that repeat the law's wording, so this
test set is somewhat easier than the full exam. The unlabelled rest is the
harder part; labelling it by hand would remove the bias.

ÖSYM questions are copyrighted: everything stays in evals/private/ (git-ignored).
They must never be used for training.

Usage:
    python evals/build_osym_test.py <path to OCR-ed ÖSYM questions>/osym_all.jsonl
"""

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from answer.llm import OpenAIProvider  # noqa: E402
from train.label_bank import TextMatcher, llm_labels_cached, verdict, verify_cached  # noqa: E402

LAW_NUMBERS = {"2709": "ANAYASA", "4721": "TMK", "6098": "TBK", "5237": "TCK",
               "5271": "CMK", "6100": "HMK", "2577": "İYUK"}
LAW_NAMES = {"Anayasa": "ANAYASA", "Medeni Kanun": "TMK", "Borçlar Kanunu": "TBK",
             "Ceza Kanunu": "TCK", "Ceza Muhakemesi": "CMK", "Hukuk Muhakemeleri": "HMK",
             "İdari Yargılama": "İYUK"}
OUT = ROOT / "evals" / "private"


def law_of(stem: str) -> str | None:
    """The one law the question names (ÖSYM always names it), else None."""
    laws = {LAW_NUMBERS[n] for n in re.findall(r"\b(2709|4721|6098|5237|5271|6100|2577)\b", stem)}
    laws |= {code for name, code in LAW_NAMES.items() if name in stem}
    return next(iter(laws)) if len(laws) == 1 else None


def clean_raw(raw: str) -> str:
    """OCR text of the whole question, minus 'soru No' and the answer key."""
    raw = re.sub(r"(?im)^\s*soru no:.*$", "", raw)
    raw = re.sub(r"(?i)cevap anahtar[ıi]\s*:.*", "", raw)
    return re.sub(r"\s+", " ", raw).strip(" x")


# OCR picked up the answer-key page: "... Soru Kitapçığı 8 9 10 18 19 -20 ..."
_JUNK_RE = re.compile(r"(?:\S+\s+){0,6}\S*(?:Kitapçı|kitapçı)\S*.*$|(?:\s-?\d{1,3}'?){4,}.*$", re.S)


def strip_junk(text: str) -> str:
    return _JUNK_RE.sub("", text).strip()


def query_text(r: dict) -> str:
    """Stem + options; when OCR lost the options, the cleaned raw text."""
    if all(r["options"].get(k) for k in "ABCDE"):
        opts = {k: strip_junk(v) for k, v in r["options"].items()}
        return strip_junk(r["stem"].strip(" x")) + "\n" + "\n".join(f"{k}) {v}" for k, v in opts.items())
    return strip_junk(clean_raw(r["raw"]))


def write_review(labelled: list[dict], matcher, path: Path, per_kind: int = 25) -> None:
    """A human check of the labels: 25 'agreed' + 25 'verified', shuffled together."""
    import random
    rnd = random.Random(0)
    sample = []
    for kind in ("agreed", "verified"):
        xs = [x for x in labelled if x["verdict"] == kind]
        sample += rnd.sample(xs, min(per_kind, len(xs)))
    rnd.shuffle(sample)
    lines = ["# ÖSYM test set: label check",
             "",
             "Is the question really answered by this madde? Put **x** in the box if yes;",
             "if not, write the right madde (or 'none'). The kind (agreed / verified) is in",
             "the hidden list at the bottom, so you are not influenced while checking.",
             ""]
    for i, x in enumerate(sample, 1):
        heading, text = matcher.texts[x["label"]]
        lines += [f"## {i}. [ ] `{x['label']}` {('— ' + heading) if heading else ''}",
                  f"{x['question']}  ",
                  f"**Doğru cevap:** {x['q']['answer']}  ",
                  f"**Madde:** {text[:600]}{'…' if len(text) > 600 else ''}", ""]
    lines += ["---", "<details><summary>kinds (open after checking)</summary>", ""]
    lines += [f"{i}. {x['verdict']}" for i, x in enumerate(sample, 1)]
    lines += ["", "</details>"]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    load_dotenv(ROOT / ".env")
    sys.stdout.reconfigure(encoding="utf-8")
    rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
    rows = [r for r in rows if law_of(r["stem"])]
    model = os.getenv("LABEL_MODEL") or os.environ["LLM_MODEL"]
    provider = OpenAIProvider(model)

    # Short connection: Neon drops connections left idle during long LLM runs.
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        matcher = TextMatcher(conn)

    def as_question(r):
        if all(r["options"].get(k) for k in "ABCDE"):
            return {"stem": r["stem"], "options": r["options"], "answer": r["answer"]}
        return {"stem": clean_raw(r["raw"]), "options": {}, "answer": r["answer"]}

    keyed = [(f"{r['exam']}-{i}", as_question(r)) for i, r in enumerate(rows)]
    OUT.mkdir(exist_ok=True)
    labels, usage = llm_labels_cached(provider, keyed, OUT / f"osym.llm-{model}.cache.jsonl")

    labelled = []
    for (key, q), r in zip(keyed, rows):
        law = law_of(r["stem"])
        text_cit, n1, _, _ = matcher.match(f"{q['stem']} {q['options'].get(q['answer'], '')}")
        # the question names its law, so a text match in another law is noise
        if text_cit and not text_cit.startswith(law + " m. "):
            text_cit = None
        llm_cits, raw = labels[key]
        labelled.append({"id": key, "exam": r["exam"], "law": law, "q": q,
                         "question": query_text(r), "verdict": verdict(text_cit, llm_cits),
                         "text_match": text_cit, "shared": n1, "llm": llm_cits,
                         "llm_confidence": raw["confidence"],
                         "label": text_cit if verdict(text_cit, llm_cits) == "agreed" else None})

    # Signal 3 for LLM-only labels: read the named madde, confirm it gives the answer.
    to_verify = []
    for x in labelled:
        cit = next((c for c in x["llm"] if c in matcher.texts and c.startswith(x["law"] + " m. ")), None)
        if x["verdict"] == "llm_only" and cit and x["q"]["answer"]:  # nothing to verify without the answer
            heading, text = matcher.texts[cit]
            to_verify.append((x["id"], x["q"], cit, (f"Başlık: {heading}\n" if heading else "") + text))
    checks, u2 = verify_cached(provider, to_verify, OUT / f"osym.verify-{model}.cache.jsonl")
    usage += u2
    for key, _, cit, _ in to_verify:
        x = next(x for x in labelled if x["id"] == key)
        x["verify"] = checks[key]
        if checks[key]["supports"]:
            x["verdict"], x["label"] = "verified", cit

    for x in labelled:
        print(f"{x['exam']:16} {x['law']:8} {x['verdict']:9} label={x['label'] or '-':14} "
              f"llm={','.join(x['llm']) or '-'}")

    test = [{"id": x["id"], "type": "osym-" + x["verdict"], "question": x["question"],
             "expected": [x["label"]]} for x in labelled if x["label"]]
    rest = [{k: v for k, v in x.items() if k != "q"} for x in labelled if not x["label"]]
    OUT.mkdir(exist_ok=True)
    (OUT / "osym.jsonl").write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in test),
                                    encoding="utf-8")
    (OUT / "osym_unlabelled.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in rest), encoding="utf-8")

    write_review(labelled, matcher, OUT / "osym_review.md")
    c = Counter(x["verdict"] for x in labelled)
    print(f"\n=== {len(labelled)} ÖSYM questions on our 7 laws ===")
    for k, n in c.most_common():
        print(f"  {k:10} {n:4} ({n / len(labelled):.0%})")
    print("Test set by law:", dict(Counter(t["expected"][0].split(" m. ")[0] for t in test)))
    print(f"LLM tokens {usage.input_tokens} in / {usage.output_tokens} out, {usage.seconds:.0f}s")
    print(f"Saved evals/private/osym.jsonl ({len(test)}) and osym_unlabelled.jsonl ({len(rest)})")


if __name__ == "__main__":
    main()
