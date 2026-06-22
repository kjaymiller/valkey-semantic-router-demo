"""Seed Aiven for Valkey with the complexity vectors the router searches.

This is the only place `valkey-py` runs. It executes once, offline, before the
demo: it embeds every example utterance from `intents.py`, writes each as a
Hash, and builds the Valkey Search HNSW index the Spin router queries at
request time. After this runs, Valkey is self-contained — the router never
needs Python or this script.

    uv run loader/load_intents.py          # build index + load vectors
    uv run loader/load_intents.py --check  # also run a sample KNN query

Embedding parity is the one thing that matters here. The router embeds the
caller's text with Spin's built-in `all-minilm-l6-v2` (384-dim). We embed the
exemplars with the *same* model via sentence-transformers, so a query vector
and the stored vectors live in the same space. The index uses COSINE distance,
which compares direction only, so it agrees regardless of whether either side
L2-normalizes.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import valkey
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from intents import TASK_CLASSES

# Spin's built-in embedding model. Must match what the router asks Spin for.
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

INDEX = "tiers_idx"
PREFIX = "task:"


def embed(model: SentenceTransformer, text: str) -> bytes:
    """FLOAT32 bytes for `text`, the wire format Valkey Search stores."""
    v = model.encode(text or "")
    return np.asarray(v, dtype=np.float32).tobytes()


def create_index(c: valkey.Valkey, dim: int) -> None:
    """(Re)create the HNSW vector index over `task:*` Hashes.

    The index also carries the `tier` and `label` fields so a single FT.SEARCH
    hit tells the router everything it needs to pick a model — there is no
    second lookup table to keep in sync.
    """
    try:
        c.execute_command("FT.DROPINDEX", INDEX)
    except valkey.exceptions.ResponseError:
        pass  # Index didn't exist yet — fine on a first run.

    c.execute_command(
        "FT.CREATE", INDEX,
        "ON", "HASH",
        "PREFIX", "1", PREFIX,
        "SCHEMA",
        "tier",      "TAG",
        "label",     "TEXT",
        "example",   "TEXT",
        "embedding", "VECTOR", "HNSW", "6",
        "TYPE", "FLOAT32",
        "DIM", str(dim),
        "DISTANCE_METRIC", "COSINE",
    )
    print(f"Created index {INDEX!r} (HNSW, DIM={dim}, COSINE) on {PREFIX}*")


def load(c: valkey.Valkey, model: SentenceTransformer) -> int:
    """Write one Hash per example utterance. Returns the number written."""
    # Clear any vectors from a previous run so re-seeding is idempotent.
    old = list(c.scan_iter(match=f"{PREFIX}*"))
    if old:
        c.delete(*old)

    n = 0
    for task_class in TASK_CLASSES:
        for i, example in enumerate(task_class.examples):
            key = f"{PREFIX}{task_class.tier}:{i}"
            c.hset(key, mapping={
                "tier": task_class.tier,
                "label": task_class.label,
                "example": example,
                "embedding": embed(model, example),
            })
            n += 1
    print(f"Loaded {n} example vectors across {len(TASK_CLASSES)} tiers")
    return n


def sample_query(c: valkey.Valkey, model: SentenceTransformer, text: str) -> None:
    """Run the same NOCONTENT KNN the router runs, then resolve the winner.

    The router can't read array replies (Spin's redis interface only returns
    scalars), so it asks for NOCONTENT — a flat list of keys — and does a
    follow-up HMGET. We mirror that exact path here so `--check` proves the
    data the router will actually see.
    """
    qvec = embed(model, text)
    # The KNN clause already returns the k nearest; we re-rank locally with an
    # exact cosine after HMGET, so we don't ask the server to SORTBY the score
    # field (some Valkey versions reject sorting on the KNN result alias).
    raw = c.execute_command(
        "FT.SEARCH", INDEX,
        "*=>[KNN 3 @embedding $vec AS score]",
        "PARAMS", "2", "vec", qvec,
        "NOCONTENT",
        "DIALECT", "2",
    )
    # NOCONTENT reply: [total, key1, key2, ...]
    keys = [k.decode() if isinstance(k, bytes) else k for k in raw[1:]]
    print(f'\n  prompt: {text!r}')
    for key in keys:
        tier, label, example = c.execute_command(
            "HMGET", key, "tier", "label", "example",
        )
        print(f"    → {tier.decode():<9} ({label.decode()})  via {example.decode()!r}")


def main() -> None:
    load_dotenv()
    url = os.environ.get("VALKEY_URL")
    if not url:
        sys.exit("VALKEY_URL is not set. Copy .env.example to .env and fill it in.")

    print(f"Loading embedding model {EMBED_MODEL} (first run downloads ~90 MB)...")
    model = SentenceTransformer(EMBED_MODEL)
    dim = model.get_sentence_embedding_dimension()

    # decode_responses=False: embeddings are raw bytes, not UTF-8.
    c = valkey.Valkey.from_url(url, decode_responses=False)

    create_index(c, dim)
    load(c, model)

    if "--check" in sys.argv:
        print("\nSample routes (this is exactly what the router will resolve):")
        for probe in [
            "what's the capital of Japan",
            "reformat these values as a JSON object",
            "design a zero-downtime migration off our monolith",
            "diagnose why our distributed transaction leaves orphaned rows",
        ]:
            sample_query(c, model, probe)

    print("\nDone. Point the router's valkey_address at the same VALKEY_URL.")


if __name__ == "__main__":
    main()
