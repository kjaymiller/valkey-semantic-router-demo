# router — the Spin semantic router (Phase 2 demo)

A single Spin HTTP component, written in Python and compiled to WebAssembly,
that does the entire routing decision on the request path:

```
POST /  { "text": "I want my money back" }
        │
        ▼
 1. llm.generate_embeddings("all-minilm-l6-v2", [text])   ← embed in-component
        │  384-dim vector
        ▼
 2. FT.SEARCH intents_idx  *=>[KNN 5 @embedding $vec]  NOCONTENT   ← Aiven Valkey
        │  nearest exemplar keys
        ▼
 3. HMGET each + exact cosine re-rank → winning intent → workflow
        │
        ▼
   { "workflow": "refunds", "intent": "refund", "confidence": 0.91, ... }
```

Because it's a Wasm component, it runs with no Python runtime and no sidecar —
the kind of thing you can push to the Akamai edge.

## Files

| File               | What it is                                                       |
|--------------------|------------------------------------------------------------------|
| `app.py`           | `IncomingHandler`: embed → KNN → re-rank → route (→ run)          |
| `workflows.py`     | The five demo workflows the router hands off to                  |
| `spin.toml`        | Manifest: `ai_models`, the Valkey variables, outbound host       |
| `requirements.txt` | `spin-sdk` + `componentize-py`, pinned                           |

## Prerequisites

- [Spin](https://spinframework.dev/v3/install) ≥ 3.0
- Python 3.10+ (for `componentize-py` at build time) and `pip`
- A loaded Aiven for Valkey service — run the loader first
  (see the [root README](../README.md#quickstart))

## Build and run

The two variables come from the OpenTofu outputs. `valkey_address` is the full
URI (with credentials); `valkey_host` is the same service as `rediss://host:port`
with no credentials, which is what `allowed_outbound_hosts` needs.

```bash
cd router
pip install -r requirements.txt          # once, for the build toolchain

VK_URL="$(tofu -chdir=../infra output -raw valkey_url)"
# Strip credentials for the outbound-host allowlist: rediss://host:port
VK_HOST="rediss://$(echo "$VK_URL" | sed -E 's#.*@##')"

export SPIN_VARIABLE_valkey_address="$VK_URL"
export SPIN_VARIABLE_valkey_host="$VK_HOST"

spin build --up
```

Spin downloads the `all-minilm-l6-v2` weights into `.spin/ai-models/` on first
run (see the workshop guide for the exact paths if you want to pre-seed them).

## Call it

```bash
# Just the routing decision:
curl -s localhost:3000 -d '{"text":"my parcel still has not arrived"}' | jq

# Route *and* run the workflow:
curl -s localhost:3000 -d '{"text":"the app keeps crashing","execute":true}' | jq
```

Response shape:

```json
{
  "workflow": "tech-support",
  "intent": "tech_support",
  "label": "Technical support",
  "confidence": 0.83,
  "matched_example": "The app keeps crashing on launch",
  "alternatives": [
    { "intent": "billing", "workflow": "billing", "confidence": 0.41, ... }
  ],
  "result": { "action": "diagnostics_started", ... }
}
```

## How the routing decision is made

- **Embed in-component.** `llm.generate_embeddings` uses Spin's built-in
  `all-minilm-l6-v2`. The loader uses the same model, so the query vector and
  the stored exemplar vectors share one 384-dim space.
- **KNN with `NOCONTENT`.** Spin's `redis.execute` only returns *scalar*
  replies (nil/status/int/bytes) — it can't read the nested array a normal
  `FT.SEARCH` returns. `NOCONTENT` makes Valkey reply with a flat
  `[count, key, key, ...]`, which the scalar interface reads cleanly.
- **Exact cosine re-rank.** `NOCONTENT` drops the score, and HNSW is
  approximate, so `app.py` fetches each candidate's stored vector with `HMGET`
  and re-ranks the handful of keys with an exact cosine. That gives a real
  confidence number and tightens the final order.
- **Confidence floor.** Below `MIN_CONFIDENCE` (default `0.30`) the router
  returns the `fallback` workflow instead of forcing a wrong route.

## Tuning

| Knob             | Where            | Effect                                            |
|------------------|------------------|---------------------------------------------------|
| `K`              | `app.py`         | Candidates pulled from HNSW before the re-rank     |
| `MIN_CONFIDENCE` | `app.py`         | Floor below which it routes to `fallback`          |
| intents/examples | `../loader/intents.py` | What can be routed to, and recall per intent |

Change an intent or its examples, re-run the loader, and the router picks it up
on the next request — there's no rebuild, because the corpus lives in Valkey.
