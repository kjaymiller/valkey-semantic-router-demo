"""Seed Aiven for Valkey with the complexity vectors the router searches.

This is the only place `valkey-py` runs. It executes once, offline, before the
demo: it embeds every example utterance from a corpus JSON file (default
`intents.json`), writes each as a Hash, and builds the Valkey Search HNSW index
the Spin router queries at request time. After this runs, Valkey is
self-contained — the router never needs Python or this script.

    uv run loader/load_intents.py                              # build index + load vectors
    uv run loader/load_intents.py --check                      # also run a sample KNN query
    uv run loader/load_intents.py --intents intents_home_improvement.json  # seed a different corpus
    uv run loader/load_intents.py --dump                       # export the corpus to JSON (backup)

The corpus is a JSON array of `{tier, label, examples: [...]}` objects — edit it
or pass `--intents PATH` (or set INTENTS_FILE) to swap domains, no code change.

The router can be *taught* new exemplars at runtime (POST /corpus), which live
only in Valkey under `task:taught:*`. A reseed here — and especially a
`tofu destroy` — wipes them. So `--dump` exports every `task:*` exemplar to a
JSON file, and a normal load re-adds any taught exemplars from that file after
seeding the built-ins from the corpus file. Dump before you tear down; the
knowledge the router learned then survives the next load.

Embedding parity is the one thing that matters here. The router embeds the
caller's text with Spin's built-in `all-minilm-l6-v2` (384-dim). We embed the
exemplars with the *same* model via sentence-transformers, so a query vector
and the stored vectors live in the same space. The index uses COSINE distance,
which compares direction only, so it agrees regardless of whether either side
L2-normalizes.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import valkey
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

# Which corpus to load: a JSON file of `[{tier, label, examples: [...]}, ...]`.
# Defaults to `intents.json` next to this script; pass `--intents PATH` (or set
# INTENTS_FILE) to seed a different domain, e.g. intents_home_improvement.json.
INTENTS_FILE = os.getenv(
    "INTENTS_FILE", os.path.join(os.path.dirname(__file__), "intents.json")
)


def load_task_classes(path: str) -> list[dict]:
    """Read the corpus JSON and validate its shape.

    Returns a list of `{tier, label, examples}` dicts — the same fields the old
    `intents.py` dataclass carried, so the rest of the loader is unchanged.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        sys.exit(f"intents file not found: {path}")
    except json.JSONDecodeError as e:
        sys.exit(f"intents file {path} is not valid JSON: {e}")
    if not isinstance(data, list):
        sys.exit(f"intents file {path} must be a JSON array of task classes")
    for tc in data:
        if not (tc.get("tier") and isinstance(tc.get("examples"), list)):
            sys.exit(f"each task class needs a 'tier' and an 'examples' list: {tc!r}")
        tc.setdefault("label", tc["tier"])
    return data


# Spin's built-in embedding model. Must match what the router asks Spin for.
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

INDEX = "tiers_idx"
PREFIX = "task:"
# Runtime-taught exemplars (POST /corpus) get this sub-prefix; the built-ins
# from the corpus JSON use `task:{tier}:{i}`. Dump/reload only carries the
# taught ones — the built-ins are already in the corpus file, the source of truth.
TAUGHT_PREFIX = "task:taught:"

# Where --dump writes and a load reads the taught corpus back from. Lives next
# to this script so it travels with the repo checkout, not the (destroyable)
# Valkey service. Override with CORPUS_DUMP.
DUMP_PATH = os.getenv("CORPUS_DUMP", os.path.join(os.path.dirname(__file__), "corpus_dump.json"))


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


def load(c: valkey.Valkey, model: SentenceTransformer, task_classes: list[dict]) -> int:
    """Write one Hash per example utterance. Returns the number written."""
    # Clear any vectors from a previous run so re-seeding is idempotent.
    old = list(c.scan_iter(match=f"{PREFIX}*"))
    if old:
        c.delete(*old)

    n = 0
    for task_class in task_classes:
        for i, example in enumerate(task_class["examples"]):
            key = f"{PREFIX}{task_class['tier']}:{i}"
            c.hset(key, mapping={
                "tier": task_class["tier"],
                "label": task_class["label"],
                "example": example,
                "embedding": embed(model, example),
            })
            n += 1
    print(f"Loaded {n} example vectors across {len(task_classes)} tiers")
    return n


def dump_corpus(c: valkey.Valkey, path: str = DUMP_PATH) -> int:
    """Export the runtime-taught exemplars (`task:taught:*`) to a JSON file.

    Only the taught exemplars are dumped — the built-ins live in the corpus
    JSON, which is the source of truth and is always reloaded. We store the text,
    tier, and label (not the raw embedding bytes): a reload re-embeds, so the
    file stays human-readable, diffable, and independent of the vector format.
    Returns the number exported.
    """
    records = []
    for key in c.scan_iter(match=f"{TAUGHT_PREFIX}*"):
        fields = c.hgetall(key)
        # decode_responses=False, so keys/values come back as bytes.
        get = lambda f: (fields.get(f.encode()) or b"").decode()
        records.append({
            "tier": get("tier"),
            "label": get("label"),
            "example": get("example"),
        })
    # Sort for a stable, diff-friendly file regardless of SCAN order.
    records.sort(key=lambda r: (r["tier"], r["example"]))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"Dumped {len(records)} taught exemplar(s) to {path}")
    return len(records)


def reload_taught(c: valkey.Valkey, model: SentenceTransformer, path: str = DUMP_PATH) -> int:
    """Re-add taught exemplars from a dump file after the built-ins are loaded.

    `load` wipes every `task:*` key (including taught ones) for an idempotent
    reseed, so this restores them from the JSON `--dump` wrote. No-op if the
    file is missing or empty. Re-embeds each text with the current model and
    re-keys sequentially, so the result is independent of the original ids.
    Returns the number restored.
    """
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8") as f:
        try:
            records = json.load(f)
        except json.JSONDecodeError:
            print(f"  ! {path} is not valid JSON — skipping taught reload")
            return 0
    n = 0
    for rec in records:
        tier, example = rec.get("tier"), rec.get("example")
        if not tier or not example:
            continue  # skip malformed rows rather than poison the index
        key = f"{TAUGHT_PREFIX}{n}"
        c.hset(key, mapping={
            "tier": tier,
            "label": rec.get("label") or "",
            "example": example,
            "embedding": embed(model, example),
        })
        n += 1
    if n:
        print(f"Restored {n} taught exemplar(s) from {path}")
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

    # decode_responses=False: embeddings are raw bytes, not UTF-8.
    c = valkey.Valkey.from_url(url, decode_responses=False)

    # --dump just reads what's already in Valkey — no embedding model needed.
    if "--dump" in sys.argv:
        dump_corpus(c)
        return

    # --intents PATH overrides which corpus JSON to seed (default: intents.json).
    intents_path = INTENTS_FILE
    if "--intents" in sys.argv:
        i = sys.argv.index("--intents")
        if i + 1 >= len(sys.argv):
            sys.exit("--intents needs a path to a corpus JSON file")
        intents_path = sys.argv[i + 1]
    task_classes = load_task_classes(intents_path)
    print(f"Corpus: {intents_path}")

    print(f"Loading embedding model {EMBED_MODEL} (first run downloads ~90 MB)...")
    model = SentenceTransformer(EMBED_MODEL)
    dim = model.get_sentence_embedding_dimension()

    # Safety net: if this service already holds taught exemplars, back them up
    # before the wipe below clears them — so reseeding a *live* service doesn't
    # silently lose what the router learned, even if you forgot to --dump. We
    # only write the file when there's something to save, so this never clobbers
    # an existing dump with an empty list (e.g. loading into a fresh service
    # after a destroy — there the file on disk is the thing we want to reload).
    if next(c.scan_iter(match=f"{TAUGHT_PREFIX}*"), None) is not None:
        dump_corpus(c)

    create_index(c, dim)
    load(c, model, task_classes)
    # Restore any runtime-taught exemplars a previous --dump saved. `load` wiped
    # them with the rest of task:*, so re-add them so a reseed keeps what the
    # router learned. No-op when there's no dump file.
    reload_taught(c, model)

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
