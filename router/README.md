# router — the Spin model router (Phase 2 demo)

A single Spin HTTP component, written in Rust and compiled to WebAssembly,
that does the entire routing decision on the request path:

```
POST /  { "text": "design a zero-downtime database migration" }
        │
        ▼
 1. llm::generate_embeddings(AllMiniLmL6V2, [text])   ← embed in-component
        │  384-dim vector
        ▼
 2. FT.SEARCH tiers_idx  *=>[KNN 5 @embedding $vec]  NOCONTENT   ← Aiven Valkey
        │  nearest exemplar keys
        ▼
 3. HMGET each + exact cosine re-rank → winning tier → Bedrock model id
        │
        ▼
   { "tier": "frontier", "model": "eu.anthropic.claude-opus-4-8", ... }
```

The router is **decision-only**: it picks the model, it doesn't call Bedrock.
The boto3 client in [`../client/`](../client/) reads the `model` and makes the
Converse call. Because it's a Wasm component, the router runs with no language
runtime and no sidecar — the kind of thing you can push to the Akamai edge.

## Files

| File          | What it is                                                  |
|---------------|-------------------------------------------------------------|
| `src/lib.rs`  | `#[http_component]`: embed → KNN → re-rank → pick model      |
| `Cargo.toml`  | `spin-sdk` + `serde`, the Wasm build deps                   |
| `spin.toml`   | Manifest: `ai_models`, Valkey vars, tier→model ids          |

## Prerequisites

- [Spin](https://spinframework.dev/v3/install) ≥ 3.0
- The [Rust toolchain](https://rustup.rs/) with the `wasm32-wasip1` target
  (`rustup target add wasm32-wasip1`)
- A loaded Aiven for Valkey service — run the loader first
  (see the [root README](../README.md#quickstart))

## Build and run

The two variables come from the OpenTofu outputs. `valkey_address` is the full
URI (with credentials); `valkey_host` is the same service as `rediss://host:port`
with no credentials, which is what `allowed_outbound_hosts` needs.

```bash
cd router

VK_URL="$(tofu -chdir=../infra output -raw valkey_url)"
# Strip credentials for the outbound-host allowlist: rediss://host:port
VK_HOST="rediss://$(echo "$VK_URL" | sed -E 's#.*@##')"

export SPIN_VARIABLE_valkey_address="$VK_URL"
export SPIN_VARIABLE_valkey_host="$VK_HOST"

spin build --up    # runs `cargo build --target wasm32-wasip1 --release`
```

Spin downloads the `all-minilm-l6-v2` weights into `.spin/ai-models/` on first
run (see the workshop guide for the exact paths if you want to pre-seed them).

## Call it

```bash
# Just the routing decision:
curl -s localhost:3000 -d '{"text":"what is the capital of Japan"}' | jq
curl -s localhost:3000 -d '{"text":"design a zero-downtime database migration"}' | jq
```

To route *and* run the chosen model, use the client (boto3 + AWS creds):
see [`../client/README.md`](../client/README.md).

Response shape:

```json
{
  "tier": "frontier",
  "model": "eu.anthropic.claude-opus-4-8",
  "label": "Complex — frontier model",
  "confidence": 0.9543,
  "reason": "matched a frontier-tier exemplar",
  "matched_example": "Design a fault-tolerant message queue with exactly-once delivery semantics",
  "alternatives": [
    { "tier": "frontier", "confidence": 0.2727, ... }
  ]
}
```

## How the routing decision is made

- **Embed in-component.** `llm::generate_embeddings` uses Spin's built-in
  `all-minilm-l6-v2`. The loader uses the same model, so the query vector and
  the stored exemplar vectors share one 384-dim space.
- **KNN with `NOCONTENT`.** Spin's `Connection::execute` only returns *scalar*
  replies (nil/status/int/bytes) — it can't read the nested array a normal
  `FT.SEARCH` returns. `NOCONTENT` makes Valkey reply with a flat
  `[count, key, key, ...]`, which the scalar interface reads cleanly.
- **Exact cosine re-rank.** `NOCONTENT` drops the score, and HNSW is
  approximate, so `lib.rs` fetches each candidate's stored vector with `HMGET`
  and re-ranks the handful of keys with an exact cosine. That gives a real
  confidence number and tightens the final order.
- **Tier → model.** The winning exemplar names a complexity tier; `lib.rs` maps
  it to a Bedrock model id from the `model_frontier` / `model_cheap` Spin
  variables (`spin.toml`), so models swap without re-seeding Valkey.
- **The winning tier decides — by margin, not absolute score.**
  `all-minilm-l6-v2` produces low absolute cosines even for good matches (an
  easy prompt can win its tier at ~0.24), so an absolute floor would push most
  easy traffic to the expensive model. Instead the nearest exemplar's *tier*
  is the answer. The router only second-guesses it on a genuine toss-up: if the
  best cheap and best frontier candidates fall within `AMBIGUOUS_MARGIN`
  (default `0.05`) of each other, it escalates to **frontier** rather than risk
  under-serving a boundary case.

## Tuning

| Knob               | Where            | Effect                                          |
|--------------------|------------------|-------------------------------------------------|
| `K`                | `src/lib.rs`     | Candidates pulled from HNSW before the re-rank   |
| `AMBIGUOUS_MARGIN` | `src/lib.rs`     | Cross-tier gap below which it escalates to frontier |
| tiers/examples     | `../loader/intents.py` | The routing space, and recall per tier     |
| `model_*`          | `spin.toml`      | Which Bedrock model each tier maps to            |

Change a tier or its examples, re-run the loader, and the router picks it up
on the next request — there's no rebuild, because the corpus lives in Valkey.
