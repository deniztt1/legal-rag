"""Untuned vs fine-tuned embedding model, on the test sets. Run once, at the end.

Both models go through exactly the same code: every madde is encoded with the
production settings (search/embeddings.py: 2048 tokens, fp16), each question
is encoded, and maddeler are ranked by cosine similarity (vector search only:
the citation lookup in MAIN is the same for both models, so leaving it out
isolates the model's effect). Nothing is written to the database.

Test sets: evals/public/questions.jsonl and evals/private/osym.jsonl.
None of their questions was used in training (train/build_train_set.py
removed near-copies) or for choosing the epoch (train/finetune.py used its
own dev split).

Usage:
    python evals/compare_models.py                       # BAAI/bge-m3 vs models/bge-m3-legal
    python evals/compare_models.py A_MODEL B_MODEL
"""

import gc
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from search.embeddings import MAX_TOKENS  # noqa: E402
from search.hybrid import find_citations  # noqa: E402
from train.finetune import load_corpus  # noqa: E402

SETS = {"public": ROOT / "evals/public/questions.jsonl", "osym": ROOT / "evals/private/osym.jsonl"}
K = 10


def ranks_for(model_name: str, corpus: dict[str, str], sets: dict[str, list[dict]]) -> dict:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cuda")
    model.max_seq_length = MAX_TOKENS
    model.half()
    ids = list(corpus)
    enc = lambda texts: model.encode(texts, batch_size=16, normalize_embeddings=True,
                                     convert_to_tensor=True, show_progress_bar=False)
    docs = enc([corpus[c] for c in ids])
    out = {}
    for name, qs in sets.items():
        top = (enc([q["question"] for q in qs]) @ docs.T).topk(K, dim=1).indices.tolist()
        for q, row in zip(qs, top):
            vec = [ids[j] for j in row]
            # MAIN pipeline: maddeler the question names ("TCK 81") go first
            named = [f"{c} m. {n}" for c, n in find_citations(q["question"]) if f"{c} m. {n}" in corpus]
            for mode, cits in (("vector", vec), ("main", list(dict.fromkeys(named + vec))[:K])):
                out[(mode, name, q["id"])] = next(
                    (i for i, c in enumerate(cits, 1) if c in q["expected"]), None)
    del model, docs
    gc.collect()
    torch.cuda.empty_cache()
    return out


def summary(rs: list) -> str:
    n = len(rs)
    h1 = sum(r == 1 for r in rs) / n
    h5 = sum(bool(r and r <= 5) for r in rs) / n
    mrr = sum(1 / r for r in rs if r) / n
    return f"{h1:5.0%} {h5:5.0%} {mrr:5.2f}"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    a = sys.argv[1] if len(sys.argv) > 2 else "BAAI/bge-m3"
    b = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "models/bge-m3-legal")
    sets = {n: [q for q in map(json.loads, open(p, encoding="utf-8")) if q.get("expected")]
            for n, p in SETS.items() if p.exists()}
    corpus = load_corpus()
    ra, rb = ranks_for(a, corpus, sets), ranks_for(b, corpus, sets)

    for mode in ("vector", "main"):
        groups = defaultdict(list)  # group name -> keys
        for name, qs in sets.items():
            for q in qs:
                key = (mode, name, q["id"])
                groups[f"{name} ALL"].append(key)
                groups[f"{name} {q['type']}"].append(key)
                if name == "osym":
                    groups[f"osym law {q['expected'][0].split(' m. ')[0]}"].append(key)
        title = ("vector search only" if mode == "vector"
                 else "MAIN = citation lookup + vector, what the assistant uses")
        print(f"\n=== {title} ===   A = {Path(a).name}   B = {Path(b).name}")
        print(f"{'set':24}{'n':>4}   {'A: hit@1 hit@5  MRR':>20}   {'B: hit@1 hit@5  MRR':>20}")
        for g, keys in groups.items():
            print(f"{g:24}{len(keys):4}   {summary([ra[k] for k in keys]):>20}   "
                  f"{summary([rb[k] for k in keys]):>20}")
        keys = [k for k in ra if k[0] == mode]
        better = sum(1 for k in keys if (rb[k] or 99) < (ra[k] or 99))
        worse = sum(1 for k in keys if (rb[k] or 99) > (ra[k] or 99))
        print(f"Per question: B better {better}, B worse {worse}, same {len(keys) - better - worse}")
    out = ROOT / "evals/private/results/compare_models.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"a": a, "b": b, "ranks": {"|".join(k): [ra[k], rb[k]] for k in ra}}, indent=1), encoding="utf-8")
    print(f"Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
