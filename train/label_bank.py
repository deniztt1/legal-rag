"""Label question-bank questions with the madde they are based on.

Two independent signals; a label is kept only when they agree.

  1. Text match (plain code, no AI). Explanations often repeat the law's own
     words. Every madde is cut into overlapping 5-word pieces ("shingles");
     the madde sharing the most pieces with the question + correct option +
     explanation is the text-match label. It must share at least MIN_SHARED
     pieces and clearly beat the runner-up (MARGIN).
  2. LLM. The model reads the question, the correct answer and the
     explanation and names the law + madde. It is NOT shown candidates, so it
     cannot just copy signal 1 or our search results.

  agreed      text match found a madde and the LLM named the same one -> keep
  disagree    both named a madde, different ones                      -> drop
  text_only   text match found one, LLM said other law / no madde     -> drop
  llm_only    LLM named one, text match found nothing clear           -> drop
  none        neither                                                 -> drop

Output (all in data/private/, git-ignored):
  <book>.labels.jsonl   every question with both signals and the verdict
  <book>.pairs.jsonl    agreed only, in the eval format {id, type, question, expected}
  <book>.review.md      50 random agreed pairs for a human check

Usage:
    python train/label_bank.py data/private/books/hakimlik_medeni_usul.jsonl
"""

import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from answer.llm import OpenAIProvider, Usage  # noqa: E402

N = 5              # words per shingle
MIN_SHARED = 3     # at least 3 shared 5-word pieces (~7+ words copied in a row)
MARGIN = 1.5       # best madde must share 1.5x more pieces than the runner-up
REVIEW_SIZE = 50
LAWS = ["ANAYASA", "TMK", "TBK", "TCK", "CMK", "HMK", "İYUK"]

# ---------- signal 1: text match ----------

_TR_LOWER = str.maketrans({"I": "ı", "İ": "i", "â": "a", "î": "i", "û": "u", "Â": "a", "Î": "i", "Û": "u"})


def words(text: str) -> list[str]:
    return re.findall(r"[a-zçğıöşü0-9]+", text.translate(_TR_LOWER).lower())


def shingles(text: str) -> set[tuple]:
    w = words(text)
    return {tuple(w[i:i + N]) for i in range(len(w) - N + 1)}


class TextMatcher:
    def __init__(self, conn):
        self.index: dict[tuple, set[str]] = defaultdict(set)
        rows = conn.execute("""SELECT l.code || ' m. ' || a.madde_no, coalesce(a.heading, ''), a.text
                               FROM articles a JOIN laws l ON l.id = a.law_id
                               WHERE NOT a.is_repealed""").fetchall()
        self.texts = {}
        for cit, heading, text in rows:
            self.texts[cit] = (heading, text)
            for s in shingles(text):
                self.index[s].add(cit)
        # pieces found in many maddeler ("bu kanunun ... maddesine göre") say nothing
        self.common = {s for s, cits in self.index.items() if len(cits) > 5}

    def match(self, text: str) -> tuple[str | None, int, int, str | None]:
        """(best madde or None, its shared pieces, runner-up's, runner-up madde)."""
        counts = Counter()
        for s in shingles(text) - self.common:
            for cit in self.index.get(s, ()):
                counts[cit] += 1
        top = counts.most_common(2)
        if not top:
            return None, 0, 0, None
        best, n1 = top[0]
        second, n2 = top[1] if len(top) > 1 else (None, 0)
        ok = n1 >= MIN_SHARED and n1 >= MARGIN * n2
        return (best if ok else None), n1, n2, second


# ---------- signal 2: LLM ----------

LLM_INSTRUCTIONS = f"""\
Sen Türk hukuku uzmanısın. Sana bir sınav sorusu, doğru cevabı ve açıklaması \
verilecek. Sorunun doğru cevabının dayandığı kanun maddesini bul.

- law: şu kanunlardan biri: {", ".join(LAWS)}. Soru başka bir kanuna \
(ör. İİK, TTK, İş Kanunu, Tebligat Kanunu) dayanıyorsa OTHER; belirli bir maddeye \
değil doktrine/genel bilgiye dayanıyorsa NONE.
- maddeler: dayanılan madde numaraları, en önemlisi önce, en fazla 3. Sadece \
numara: "315", "299/A", "Geçici 1". Fıkra yazma. OTHER/NONE ise boş liste.
- confidence: high (madde numarasından eminsin), medium, low.
Emin değilsen low de; tahmin ettiğin numarayı kesinmiş gibi yazma.
"""

LLM_SCHEMA = {
    "type": "object",
    "properties": {
        "law": {"type": "string", "enum": LAWS + ["OTHER", "NONE"]},
        "maddeler": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["law", "maddeler", "confidence"],
    "additionalProperties": False,
}


def norm_madde(no: str) -> str:
    """'315/2' -> '315', 'm. 299/a' -> '299/A', 'geçici 1' -> 'Geçici 1'."""
    no = no.strip()
    m = re.match(r"(?i)^(?:m\.?\s*)?(geçici|ek)\s*(\d+)", no)
    if m:
        return f"{m.group(1).capitalize()} {m.group(2)}"
    m = re.match(r"(?i)^(?:m\.?\s*)?(\d+)(?:/([a-zçğıöşü]))?", no)
    if not m:
        return no
    return m.group(1) + (f"/{m.group(2).upper()}" if m.group(2) else "")


def question_text(q: dict) -> str:
    """What a search query looks like: stem + options (as for the ÖSYM test)."""
    opts = "\n".join(f"{k}) {v}" for k, v in q["options"].items())
    return f"{q['stem']}\n{opts}"


# ---------- signal 3: check an LLM-only label against the madde's text ----------
# Used when the text match found nothing (ÖSYM questions have no explanation).
# Signal 2 *remembers* a madde number; this step *reads* that madde and checks
# that its text actually gives the correct answer. Different task, so a label
# that passes both is far more reliable than a remembered number alone.

VERIFY_INSTRUCTIONS = """\
Sana bir sınav sorusu, doğru cevabı ve bir kanun maddesinin TAM METNİ verilecek. \
Karar ver: Bu soru, doğru cevabı bulmak için esas olarak BU maddeye mi dayanıyor?

supports=true sadece şu durumda: maddenin metni, doğru cevabı (veya doğru cevabın \
dayandığı kuralı) açıkça içeriyor. Konu benzer ama cevap başka maddedeyse, ya da \
madde sadece genel bir ilkeyse: false. Kendi bilgini değil, verilen metni esas al.
"""

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {"supports": {"type": "boolean"}, "why": {"type": "string"}},
    "required": ["supports", "why"],
    "additionalProperties": False,
}


def verify_cached(provider, items: list[tuple[str, dict, str, str]], cache_path: Path,
                  workers: int = 8) -> tuple[dict[str, dict], Usage]:
    """items: (key, question, citation, madde text) -> {key: {supports, why}}, cached."""
    def ask(item):
        _, q, cit, text = item
        user = (f"Soru: {question_text(q) if q['options'] else q['stem']}\n\n"
                f"Doğru cevap: {q['answer']}) {q['options'].get(q['answer'], '')}\n\n"
                f'<madde id="{cit}">\n{text}\n</madde>')
        return provider.generate_json(VERIFY_INSTRUCTIONS, user, VERIFY_SCHEMA, "verify_label")
    return _cached_parallel(ask, items, cache_path, workers)


def _cached_parallel(ask, items, cache_path: Path, workers: int):
    """Run ask(item) -> (dict, Usage) for items not yet in the jsonl cache."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    done = {}
    if cache_path.exists():
        for l in open(cache_path, encoding="utf-8"):
            if l.strip():
                c = json.loads(l)
                done[c["key"]] = c["out"]
    todo = [it for it in items if it[0] not in done]
    usage, lock = Usage(), threading.Lock()
    print(f"{cache_path.name}: {len(done)} cached, {len(todo)} to ask")
    with open(cache_path, "a", encoding="utf-8") as f:
        def work(item):
            nonlocal usage
            out, u = ask(item)
            with lock:
                usage += u
                done[item[0]] = out
                f.write(json.dumps({"key": item[0], "out": out}, ensure_ascii=False) + "\n")
                f.flush()
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(work, todo))
    return done, usage


def llm_labels_cached(provider, items: list[tuple[str, dict]], cache_path: Path,
                      workers: int = 8) -> tuple[dict[str, tuple[list[str], dict]], Usage]:
    """LLM labels for many questions, in parallel, saved line by line to a cache.

    items: (key, question). A key already in the cache is not asked again, so a
    crash or a re-run never pays twice. Returns {key: (citations, raw output)}.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    done = {}
    if cache_path.exists():
        for l in open(cache_path, encoding="utf-8"):
            if l.strip():
                c = json.loads(l)
                done[c["key"]] = (c["citations"], c["raw"])
    todo = [(k, q) for k, q in items if k not in done]
    usage, lock = Usage(), threading.Lock()
    print(f"LLM labels: {len(done)} cached, {len(todo)} to ask")

    with open(cache_path, "a", encoding="utf-8") as f:
        def work(item):
            nonlocal usage
            k, q = item
            cits, raw, u = llm_label(provider, q)
            with lock:
                usage += u
                done[k] = (cits, raw)
                f.write(json.dumps({"key": k, "citations": cits, "raw": raw}, ensure_ascii=False) + "\n")
                f.flush()

        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(work, todo))
    return done, usage


def llm_label(provider, q: dict) -> tuple[list[str], dict, Usage]:
    user = (f"Soru: {question_text(q)}\n\nDoğru cevap: {q['answer']}) "
            f"{q['options'].get(q['answer'], '')}")
    if q.get("explanation"):
        user += f"\n\nAçıklama: {q['explanation']}"
    out, usage = provider.generate_json(LLM_INSTRUCTIONS, user, LLM_SCHEMA, "madde_label")
    if out["law"] in ("OTHER", "NONE"):
        return [], out, usage
    return [f"{out['law']} m. {norm_madde(n)}" for n in out["maddeler"]], out, usage


# ---------- main ----------

def verdict(text_cit: str | None, llm_cits: list[str]) -> str:
    if text_cit and text_cit in llm_cits:
        return "agreed"
    if text_cit and llm_cits:
        return "disagree"
    if text_cit:
        return "text_only"
    if llm_cits:
        return "llm_only"
    return "none"


def write_review(rows: list[dict], matcher: TextMatcher, path: Path) -> None:
    agreed = [r for r in rows if r["label"]]
    sample = random.Random(0).sample(agreed, min(REVIEW_SIZE, len(agreed)))
    lines = ["# Label check: is the question really based on this madde?", "",
             "Put **x** in the box if the label is right. If wrong, write the right madde.",
             "Only the start of each madde is shown; read the full text on mevzuat.gov.tr if unsure.", ""]
    for i, r in enumerate(sample, 1):
        heading, text = matcher.texts[r["label"]]
        lines += [f"## {i}. [ ] `{r['label']}` {('— ' + heading) if heading else ''}",
                  f"**Soru {r['no']}:** {r['stem']}  ",
                  f"**Doğru cevap:** {r['answer']}) {r['options'][r['answer']]}  ",
                  f"**Madde (başı):** {text[:350]}{'…' if len(text) > 350 else ''}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    load_dotenv()
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(sys.argv[1])
    questions = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    model = os.getenv("LABEL_MODEL") or os.environ["LLM_MODEL"]
    provider = OpenAIProvider(model)

    # Short connection: Neon drops connections left idle during long LLM runs.
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        matcher = TextMatcher(conn)

    stem = path.with_suffix("")
    stem_s = str(stem)
    keyed = [(f"{q['book']}#{i}", q) for i, q in enumerate(questions)]
    labels, usage = llm_labels_cached(provider, keyed, Path(stem_s + f".llm-{model}.cache.jsonl"))

    rows = []
    for key, q in keyed:
        text = f"{q['stem']} {q['options'][q['answer']]} {q['explanation']}"
        text_cit, n1, n2, second = matcher.match(text)
        llm_cits, raw = labels[key]
        v = verdict(text_cit, llm_cits)
        rows.append({**q, "text_match": text_cit, "shared": n1, "runner_up": second,
                     "runner_up_shared": n2, "llm": llm_cits, "llm_raw": raw,
                     "verdict": v, "label": text_cit if v == "agreed" else None})

    # Signal 3 for LLM-only labels: read the named madde, confirm it gives the answer.
    to_verify = []
    for key, r in zip((k for k, _ in keyed), rows):
        cit = next((c for c in r["llm"] if c in matcher.texts), None)
        if r["verdict"] == "llm_only" and cit:
            heading, text = matcher.texts[cit]
            to_verify.append((key, r, cit, (f"Başlık: {heading}\n" if heading else "") + text))
    checks, u2 = verify_cached(provider, to_verify, Path(stem_s + f".verify-{model}.cache.jsonl"))
    usage += u2
    for key, r, cit, _ in to_verify:
        r["verify"] = checks[key]
        if checks[key]["supports"]:
            r["verdict"], r["label"] = "verified", cit

    for r in rows:
        print(f"{r['no']:4} {r['verdict']:9} text={r['text_match'] or '-':14} "
              f"({r['shared']}/{r['runner_up_shared']}) llm={','.join(r['llm']) or r['llm_raw']['law']}")

    Path(stem_s + ".labels.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    pairs = [{"id": f"{r['book']}-{i}", "type": "book-" + r["verdict"], "question": question_text(r),
              "expected": [r["label"]]} for i, r in enumerate(rows) if r["label"]]
    Path(stem_s + ".pairs.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    write_review(rows, matcher, Path(stem_s + ".review.md"))

    c = Counter(r["verdict"] for r in rows)
    n = len(rows)
    print(f"\n=== {path.name}: {n} questions, labels by {model} + text match ===")
    for k in ("agreed", "verified", "disagree", "text_only", "llm_only", "none"):
        print(f"  {k:10} {c[k]:4} ({c[k] / n:.0%})")
    other = sum(r["llm_raw"]["law"] in ("OTHER", "NONE") for r in rows)
    print(f"  (LLM said other law / no madde: {other})")
    print(f"Pairs kept (agreed + verified): {len(pairs)} | distinct madde: {len({p['expected'][0] for p in pairs})}")
    print(f"LLM tokens {usage.input_tokens} in / {usage.output_tokens} out, {usage.seconds:.0f}s")
    print(f"Saved {stem.name}.labels.jsonl, .pairs.jsonl, .review.md")


if __name__ == "__main__":
    main()
