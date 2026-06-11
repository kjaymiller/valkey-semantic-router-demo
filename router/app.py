"""Spin semantic router — embed, vector-search Valkey, route to a workflow.

This is the whole hot path, and it runs entirely inside the Spin component
(WebAssembly), so it can sit at the Akamai edge with no Python runtime and no
sidecar. One request does three things:

  1. Embed the caller's text with Spin's built-in `all-minilm-l6-v2` model.
  2. Vector-search Aiven for Valkey for the nearest intent exemplars
     (Valkey Search HNSW KNN).
  3. Route: the winning exemplar names a workflow (refund, tech support, …),
     and we hand the request off to it.

POST a JSON body to the component:

    { "text": "I want my money back", "execute": false }

and get back the routing decision:

    {
      "workflow": "refunds",
      "intent": "refund",
      "label": "Refund & returns",
      "confidence": 0.91,
      "matched_example": "I want my money back",
      "alternatives": [ ... ],
      "result": { ... }            # present only when execute=true
    }

Why the code looks the way it does: Spin's outbound Redis/Valkey interface
(`spin_sdk.redis`) only returns *scalar* replies — nil / status / int / bytes,
with no array case. A normal `FT.SEARCH` returns a nested array, which that
interface can't represent. So we run the KNN with `NOCONTENT`, which replies
with a flat `[count, key, key, ...]` list, then fetch each winner's fields with
`HMGET`. To get a real similarity score (NOCONTENT omits it) we re-rank the
small candidate set locally with an exact cosine — HNSW is approximate, so this
exact re-rank over a handful of keys also tightens the final ordering.
"""

import json
import math
import struct

from spin_sdk import http, llm, redis, variables
from spin_sdk.http import Request, Response
from spin_sdk.wit.imports.redis import RedisParameter_Binary, RedisResult_Binary

import workflows

# Spin's built-in embedding model — the loader uses the same one so the query
# vector and the stored exemplar vectors share a space.
EMBED_MODEL = "all-minilm-l6-v2"
INDEX = "intents_idx"

# How many neighbours to pull from HNSW before the exact local re-rank. A small
# candidate pool keeps the HMGET fan-out and the cosine loop cheap.
K = 5

# Cosine similarity below this is treated as "no confident intent". Tune for the
# corpus: too high and good matches get rejected, too low and noise routes.
MIN_CONFIDENCE = 0.30


def _floats_to_bytes(vec):
    """Pack a list[float] as little-endian FLOAT32 bytes (Valkey wire format)."""
    return struct.pack(f"<{len(vec)}f", *vec)


def _bytes_to_floats(buf):
    """Unpack FLOAT32 bytes back into a list[float]."""
    return list(struct.unpack(f"<{len(buf) // 4}f", buf))


def _cosine(a, b):
    """Exact cosine similarity in [-1, 1]. Higher is more similar."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _knn_keys(conn, query_bytes, k=K):
    """Run an HNSW KNN with NOCONTENT and return the matched Hash keys.

    NOCONTENT makes Valkey reply with a flat array `[count, key, key, ...]`,
    which is the only `FT.SEARCH` reply shape Spin's scalar-only redis
    interface can read back. We pass the query vector as a bound parameter.
    """
    raw = conn.execute(
        "FT.SEARCH",
        [
            RedisParameter_Binary(INDEX.encode()),
            RedisParameter_Binary(f"*=>[KNN {k} @embedding $vec AS score]".encode()),
            RedisParameter_Binary(b"PARAMS"),
            RedisParameter_Binary(b"2"),
            RedisParameter_Binary(b"vec"),
            RedisParameter_Binary(query_bytes),
            RedisParameter_Binary(b"SORTBY"),
            RedisParameter_Binary(b"score"),
            RedisParameter_Binary(b"NOCONTENT"),
            RedisParameter_Binary(b"DIALECT"),
            RedisParameter_Binary(b"2"),
        ],
    )
    # raw[0] is the total (RedisResult_Int64); the rest are key names as bytes.
    keys = []
    for item in raw[1:]:
        if isinstance(item, RedisResult_Binary):
            keys.append(item.value.decode())
    return keys


def _hmget(conn, key, fields):
    """HMGET one key, returning a dict of the requested fields (bytes/None)."""
    args = [RedisParameter_Binary(key.encode())]
    args += [RedisParameter_Binary(f.encode()) for f in fields]
    raw = conn.execute("HMGET", args)
    out = {}
    for field, res in zip(fields, raw):
        out[field] = res.value if isinstance(res, RedisResult_Binary) else None
    return out


def route(text):
    """Embed → KNN → exact re-rank → routing decision (no workflow run yet)."""
    # 1. Embed the caller's text. generate_embeddings takes a list and returns
    #    a list of vectors; we sent one string, so take the first.
    query_vec = llm.generate_embeddings(EMBED_MODEL, [text]).embeddings[0]
    query_bytes = _floats_to_bytes(query_vec)

    # 2. Pull the nearest exemplar Hashes from Valkey Search.
    conn = redis.open(variables.get("valkey_address"))
    keys = _knn_keys(conn, query_bytes)
    if not keys:
        return None

    # 3. Re-rank the small candidate set with an exact cosine. We need the
    #    stored embedding for that, alongside the routing metadata.
    candidates = []
    for key in keys:
        fields = _hmget(conn, key, ["intent_id", "workflow", "label", "example", "embedding"])
        if fields["embedding"] is None:
            continue
        sim = _cosine(query_vec, _bytes_to_floats(fields["embedding"]))
        candidates.append({
            "intent": fields["intent_id"].decode(),
            "workflow": fields["workflow"].decode(),
            "label": fields["label"].decode(),
            "matched_example": fields["example"].decode(),
            "confidence": round(sim, 4),
        })

    candidates.sort(key=lambda c: c["confidence"], reverse=True)
    return candidates


class IncomingHandler(http.IncomingHandler):
    def handle_request(self, request: Request) -> Response:
        # Parse the request body: {"text": "...", "execute": bool}.
        try:
            payload = json.loads(request.body.decode("utf-8")) if request.body else {}
        except json.JSONDecodeError:
            return _json(400, {"error": "body must be JSON"})

        text = (payload.get("text") or "").strip()
        if not text:
            return _json(400, {"error": "field 'text' is required"})
        do_execute = bool(payload.get("execute", False))

        candidates = route(text)
        if not candidates:
            return _json(200, {
                "workflow": None,
                "reason": "no intent vectors found — has the loader run?",
            })

        best = candidates[0]
        if best["confidence"] < MIN_CONFIDENCE:
            return _json(200, {
                "workflow": "fallback",
                "intent": None,
                "confidence": best["confidence"],
                "reason": f"top match below MIN_CONFIDENCE ({MIN_CONFIDENCE})",
                "alternatives": candidates[:3],
            })

        response = {
            "workflow": best["workflow"],
            "intent": best["intent"],
            "label": best["label"],
            "confidence": best["confidence"],
            "matched_example": best["matched_example"],
            "alternatives": candidates[1:3],
        }

        # Optionally run the workflow we routed to, so the demo shows the whole
        # path end to end rather than just the decision.
        if do_execute:
            response["result"] = workflows.run(best["workflow"], text)

        return _json(200, response)


def _json(status, obj):
    return Response(
        status,
        {"content-type": "application/json"},
        json.dumps(obj).encode("utf-8"),
    )
