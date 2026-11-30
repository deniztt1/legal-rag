"""The embedding model: turns text into a 1024-number vector that captures meaning.

Used in two places:
  - ingest/embed.py: once for every madde (stored in the database)
  - search: for each user question, at query time

Both MUST use the same model and the same settings, or the vectors are not
comparable. That is why the model name lives in one place: here.
"""

import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Read .env HERE, not only in the scripts: MODEL_NAME is fixed at import time,
# and scripts import this module before their own load_dotenv() runs. Without
# this line a script silently used the default model (found 2026-11-29).
load_dotenv(Path(__file__).resolve().parents[1] / ".env")
MODEL_NAME = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
MAX_TOKENS = 2048  # longest madde is ~12k characters (~3k tokens); rest is cut


@lru_cache(maxsize=1)
def get_model():
    """Load the model once (downloads ~2.2 GB the first time)."""
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(MODEL_NAME, device=device)
    model.max_seq_length = MAX_TOKENS
    if device == "cuda":
        model.half()  # 16-bit numbers: ~2x faster, half the GPU memory, same quality
    return model


def model_id(name: str = MODEL_NAME) -> str:
    """Short, machine-independent name: 'BAAI/bge-m3' -> 'bge-m3', '.../models/bge-m3-legal' -> 'bge-m3-legal'."""
    return Path(name.rstrip("/\\")).name


def madde_to_text(code: str, madde_no: str, heading: str | None, text: str) -> str:
    """What the model reads for one madde, e.g. 'TCK m. 81 – Kasten öldürme\\n(1) ...'."""
    title = f"{code} m. {madde_no}" + (f" – {heading}" if heading else "")
    return f"{title}\n{text}"


def embed(texts: list[str], batch_size: int = 16):
    """Vectors are normalized (length 1), so cosine similarity = dot product."""
    return get_model().encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > batch_size,
    )
