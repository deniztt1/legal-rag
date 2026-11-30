"""Fine-tune the embedding model (bge-m3) on (question -> madde) pairs.

The idea (contrastive learning)
-------------------------------
For each training question we have its correct madde (the "positive").
The model turns the question and every madde in the batch into vectors, and
we score every question against every madde (dot product of unit vectors =
cosine similarity). The loss says: for question i, the right madde i must
score higher than all the others in the batch. That is a classification
over the batch, so the loss is plain cross-entropy (this is "InfoNCE" /
"multiple negatives ranking loss"):

    scores[i, j] = cos(question_i, madde_j) / TEMPERATURE
    loss = cross_entropy(scores, target = i for row i)

Two kinds of wrong maddeler ("negatives") are in each batch:
  - in-batch negatives: the other questions' positives (free, but usually easy:
    a TCK question vs an HMK madde);
  - one hard negative per question: the wrong madde the *untuned* model ranks
    highest for that question. These are what the model actually confuses
    (HMK m. 20 vs m. 19), so they teach the most.
Risk of hard negatives: the "wrong" madde may also answer the question (a
false negative). We mine from rank 2..10 and skip maddeler that are another
question's positive in the same batch (masked out of the loss).

Fitting an 8 GB GPU (RTX 4060)
------------------------------
bge-m3 has 568M parameters; ~250M of them are the word-embedding table (one
row per token in 100+ languages). Training everything with AdamW needs
~16 bytes per parameter (weight, gradient, 2 optimizer states) = ~9 GB.
So we:
  - freeze the word-embedding table and the lower FREEZE_LAYERS of the 24
    transformer layers (lower layers = general language, upper = task);
  - use bfloat16 autocast (half-size activations) and gradient checkpointing
    (recompute activations in the backward pass instead of storing them);
  - cut maddeler to TRAIN_MAX_TOKENS for training only.

Honest evaluation
-----------------
A random DEV_SHARE of the training pairs is held out. After each epoch we
measure on it and keep the best epoch. The ÖSYM test set is NOT used here
at all; it is measured once, at the end, by evals/compare_models.py.
Choosing epochs on the test set would make the test score too optimistic.

Usage:
    python train/finetune.py                  # -> models/bge-m3-legal/
    python train/finetune.py --epochs 1       # quick try
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import psycopg  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from search.embeddings import MODEL_NAME, madde_to_text  # noqa: E402

SEED = 42
DEV_SHARE = 0.15
EPOCHS = 3
BATCH = 16             # questions per step (+16 positives +16 hard negatives)
LR = 1e-5              # small: we only want to nudge a model that already works
WARMUP = 0.1           # first 10% of steps: learning rate ramps up from 0
TEMPERATURE = 0.05     # sharpens the softmax; 0.02-0.05 is usual for bge models
FREEZE_LAYERS = 12     # of 24
TRAIN_MAX_TOKENS = 512
HARD_NEG_RANKS = range(1, 10)  # 0-based ranks 1..9 of the untuned model (skip rank 0)
OUT = ROOT / "models" / "bge-m3-legal"


def load_corpus() -> dict[str, str]:
    """'HMK m. 20' -> model input text, for every madde in force."""
    load_dotenv(ROOT / ".env")
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        rows = conn.execute("""SELECT l.code, a.madde_no, a.heading, a.text
                               FROM articles a JOIN laws l ON l.id = a.law_id
                               WHERE NOT a.is_repealed ORDER BY l.code, a.position""").fetchall()
    return {f"{c} m. {n}": madde_to_text(c, n, h, t) for c, n, h, t in rows}


def encode(model, texts: list[str], batch_size: int = 32) -> torch.Tensor:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model.encode(texts, batch_size=batch_size, normalize_embeddings=True,
                            convert_to_tensor=True, show_progress_bar=False).float()


def evaluate(model, pairs: list[dict], ids: list[str], corpus_vecs: torch.Tensor) -> dict:
    """hit@1, hit@5, MRR@10 of the positive among all maddeler."""
    q = encode(model, [p["query"] for p in pairs])
    top = (q @ corpus_vecs.T).topk(10, dim=1).indices.tolist()
    ranks = []
    for p, row in zip(pairs, top):
        cits = [ids[j] for j in row]
        ranks.append(cits.index(p["positive"]) + 1 if p["positive"] in cits else None)
    n = len(ranks)
    return {"hit@1": sum(r == 1 for r in ranks) / n,
            "hit@5": sum(bool(r and r <= 5) for r in ranks) / n,
            "mrr": sum(1 / r for r in ranks if r) / n}


def mine_hard_negatives(model, pairs, ids, corpus_vecs) -> None:
    """Add p['negative']: a wrong madde the current model ranks high."""
    q = encode(model, [p["query"] for p in pairs])
    top = (q @ corpus_vecs.T).topk(max(HARD_NEG_RANKS) + 1, dim=1).indices.tolist()
    rnd = random.Random(SEED)
    for p, row in zip(pairs, top):
        wrong = [ids[j] for j in (row[r] for r in HARD_NEG_RANKS) if ids[j] != p["positive"]]
        p["negative"] = rnd.choice(wrong[:3])  # one of the 3 highest-ranked wrong ones


def freeze_lower_layers(model) -> tuple[int, int]:
    hf = model[0].auto_model  # the underlying XLM-RoBERTa
    for p in hf.embeddings.parameters():
        p.requires_grad = False
    for layer in hf.encoder.layer[:FREEZE_LAYERS]:
        for p in layer.parameters():
            p.requires_grad = False
    hf.gradient_checkpointing_enable()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def embed_batch(model, texts: list[str]) -> torch.Tensor:
    """Forward pass WITH gradients (model.encode() has none)."""
    features = model.preprocess(texts) if hasattr(model, "preprocess") else model.tokenize(texts)
    features = {k: v.to(model.device) if torch.is_tensor(v) else v for k, v in features.items()}
    return F.normalize(model(features)["sentence_embedding"], dim=-1)


def train_step(model, batch: list[dict], corpus: dict[str, str]) -> torch.Tensor:
    queries = [p["query"] for p in batch]
    docs = [p["positive"] for p in batch] + [p["negative"] for p in batch]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q = embed_batch(model, queries)
        d = embed_batch(model, [corpus[c] for c in docs])
    scores = (q.float() @ d.float().T) / TEMPERATURE   # [B, 2B]
    # A madde that is the RIGHT answer for question i must not count as wrong:
    # mask every column holding question i's positive except column i itself.
    for i, p in enumerate(batch):
        for j, c in enumerate(docs):
            if c == p["positive"] and j != i:
                scores[i, j] = float("-inf")
    target = torch.arange(len(batch), device=scores.device)
    return F.cross_entropy(scores, target)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--pairs", default=str(ROOT / "data/private/train_pairs.jsonl"))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_dir = Path(args.out)
    sys.stdout.reconfigure(encoding="utf-8")
    random.seed(SEED)
    torch.manual_seed(SEED)

    from sentence_transformers import SentenceTransformer

    pairs = [json.loads(l) for l in open(args.pairs, encoding="utf-8") if l.strip()]
    random.shuffle(pairs)
    n_dev = int(len(pairs) * DEV_SHARE)
    dev, train = pairs[:n_dev], pairs[n_dev:]
    corpus = load_corpus()
    ids = list(corpus)
    train = [p for p in train if p["positive"] in corpus]
    print(f"train {len(train)} | dev {len(dev)} | corpus {len(corpus)} maddeler")

    model = SentenceTransformer(MODEL_NAME, device="cuda")
    model.max_seq_length = TRAIN_MAX_TOKENS
    trainable, total = freeze_lower_layers(model)
    print(f"trainable parameters {trainable / 1e6:.0f}M of {total / 1e6:.0f}M")

    corpus_vecs = encode(model, [corpus[c] for c in ids])
    before = evaluate(model, dev, ids, corpus_vecs)
    print(f"epoch 0 (untuned) dev: " + "  ".join(f"{k} {v:.2f}" for k, v in before.items()))
    mine_hard_negatives(model, train, ids, corpus_vecs)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(train) / BATCH)
    warm = int(steps * WARMUP)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / (steps - warm)))

    best, best_epoch, log = before["mrr"], 0, [{"epoch": 0, **before}]
    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train)
        start, losses = time.time(), []
        for i in range(0, len(train), BATCH):
            loss = train_step(model, train[i:i + BATCH], corpus)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.item())
        model.eval()
        corpus_vecs = encode(model, [corpus[c] for c in ids])
        m = evaluate(model, dev, ids, corpus_vecs)
        log.append({"epoch": epoch, "loss": sum(losses) / len(losses), **m})
        print(f"epoch {epoch} loss {log[-1]['loss']:.3f} ({time.time() - start:.0f}s) dev: "
              + "  ".join(f"{k} {v:.2f}" for k, v in m.items())
              + f"  peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        if m["mrr"] > best:
            best, best_epoch = m["mrr"], epoch
            model.save(str(out_dir))
            print(f"  saved (best dev MRR so far) -> {out_dir}")

    if best_epoch == 0:
        print("No epoch beat the untuned model on dev: nothing saved.")
    (ROOT / f"data/private/finetune_log_{out_dir.name}.json").write_text(
        json.dumps({"best_epoch": best_epoch, "settings": {
            "epochs": args.epochs, "batch": BATCH, "lr": LR, "temperature": TEMPERATURE,
            "freeze_layers": FREEZE_LAYERS, "train_max_tokens": TRAIN_MAX_TOKENS,
            "train": len(train), "dev": len(dev)}, "log": log}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
