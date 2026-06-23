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

Every decision is logged to Valkey, and a second route — `GET /analytics` —
reports the queries delivered so far and the **estimated savings** of routing
each prompt to a right-sized model versus sending everything to the frontier
model. See [Analytics](#analytics-estimated-savings) below.

## Files

| File          | What it is                                                       |
|---------------|------------------------------------------------------------------|
| `src/lib.rs`  | `#[http_component]`: route a prompt, `POST /corpus`, `GET /analytics`, `GET /breakdown` |
| `Cargo.toml`  | `spin-sdk` + `serde`, the Wasm build deps                        |
| `spin.toml`   | Manifest: `ai_models`, Valkey vars, tier→model ids, pricing      |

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

Other router routes are also exposed by the client:

| Method | Path | Client command |
|--------|------|----------------|
| `POST` | `/` | `uv run client/converse.py decide "<prompt>"` |
| `POST` | `/corpus` | `uv run client/converse.py teach TIER "<prompt>"` |
| `GET` | `/analytics` | `uv run client/converse.py analytics` |
| `GET` | `/breakdown` | `uv run client/converse.py breakdown` |

Response shape:

```json
{
  "tier": "frontier",
  "model": "eu.anthropic.claude-opus-4-8",
  "label": "Complex — frontier model",
  "confidence": 0.9543,
  "reason": "matched a frontier-tier exemplar",
  "matched_example": "Design a fault-tolerant message queue with exactly-once delivery semantics",
  "estimated_cost_usd": 0.03,
  "alternatives": [
    { "tier": "frontier", "confidence": 0.2727, ... }
  ]
}
```

## Force a model, and teach the router

The route is a *suggestion* you can override, and an override you can make
permanent — the human-in-the-loop feedback loop.

**Force a tier for one call.** Add `force_tier` to the POST body to pin the
answer to a tier's model instead of trusting the nearest-neighbour decision.
The router still embeds and searches (so `confidence` / `matched_example` show
what it *would* have picked), but `tier`/`model` follow your override and the
response carries `"forced": true`:

```bash
curl -s localhost:3000 \
  -d '{"text":"a borderline prompt","force_tier":"frontier"}' | jq
```

**Teach it a new exemplar.** `POST /corpus` with a `text` and a `tier` embeds
the prompt and stores it as a new labeled exemplar. Because the HNSW index is
built over the `task:` prefix, the exemplar is indexed the moment it's written
— no loader re-run, no rebuild — so similar prompts route to that tier on their
own from the next request:

```bash
curl -s localhost:3000/corpus \
  -d '{"text":"a prompt I want treated as hard","tier":"frontier"}' | jq
# → { "stored": "task:taught:1", "tier": "frontier", ... }
```

`tier` must be one of the known tiers (`cheap` / `frontier`); an unknown tier is
rejected with a `400` rather than silently mapped to the frontier model.
Runtime-taught exemplars get `task:taught:{n}` keys (a `corpus:taught:seq`
counter hands out the ids) so they never collide with the loader's
`task:{tier}:{i}` keys.

**Keeping what you teach.** Taught exemplars live only in Valkey, so a reseed —
or a `tofu destroy` — would lose them. Export them to a JSON file in the repo,
and the loader re-adds them on top of the built-ins on the next load:

```bash
uv run loader/load_intents.py --dump   # → loader/corpus_dump.json
uv run loader/load_intents.py          # built-ins + restored taught exemplars
```

A normal `load` also auto-dumps any taught exemplars it finds *before* wiping
`task:*`, so reseeding a live service won't silently drop them even if you
forgot to `--dump`. The built-ins in `intents.py` remain the source of truth —
promote anything you want permanent into that file.

The client wraps both: `--force TIER` sets `force_tier`, and `--teach TIER`
forces the model *and* POSTs to `/corpus`. See
[`../client/README.md`](../client/README.md).

## Analytics (estimated savings)

Each routing decision is logged to Valkey, and `GET /analytics` returns every
query delivered plus the aggregate savings:

```bash
curl -s localhost:3000/analytics | jq
```

```json
{
  "summary": {
    "queries_delivered": 2,
    "by_tier": { "cheap": 1, "frontier": 1 },
    "estimated_cost_actual_usd": 0.03006,
    "estimated_cost_baseline_usd": 0.06,
    "estimated_savings_usd": 0.02994,
    "estimated_savings_pct": 49.9,
    "baseline": "every query answered by the frontier model"
  },
  "queries": [
    { "id": 1, "text": "what is the capital of Japan", "tier": "cheap",
      "model": "eu.amazon.nova-micro-v1:0", "confidence": 0.31,
      "cost": 0.0000595, "baseline_cost": 0.03 },
    { "id": 2, "text": "design a zero-downtime database migration",
      "tier": "frontier", "model": "eu.anthropic.claude-opus-4-8",
      "confidence": 0.95, "cost": 0.03, "baseline_cost": 0.03 }
  ]
}
```

**How the savings are estimated.** The router is decision-only, so it never
sees the real token counts Bedrock returns — those come back downstream in the
client. For a consistent yardstick it costs *every* call with the same assumed
token profile (`assumed_input_tokens` / `assumed_output_tokens`) against the
`pricing` table in `spin.toml`. The **actual** cost uses the model the prompt
was routed to; the **baseline** is what the same call would have cost on the
frontier model. Savings is `baseline − actual` summed across every query — i.e.
what right-sizing buys you over always reaching for the big model. The numbers
are illustrative; keep `pricing` in sync with `client/converse.py` and confirm
current Bedrock prices before quoting them.

Storage stays inside Spin's scalar-only redis interface: an `INCR` sequence
hands out query ids, each decision is one Hash (`analytics:query:{id}`), and a
running-totals Hash (`analytics:totals`) is bumped with `HINCRBY`/`HINCRBYFLOAT`
so the summary is O(1). To reset the analytics, delete those keys in Valkey.

### Per-model breakdown

`GET /breakdown` rolls the same logged decisions up *by model* — how many
prompts each model answered, its total estimated cost, and the savings it
contributed (what those prompts would have cost on the frontier model):

```bash
curl -s localhost:3000/breakdown | jq
```

```json
{
  "by_model": {
    "eu.amazon.nova-micro-v1:0": {
      "prompts": 8, "estimated_cost_usd": 0.000476,
      "estimated_baseline_usd": 0.24, "estimated_savings_usd": 0.239524
    },
    "eu.anthropic.claude-opus-4-8": {
      "prompts": 2, "estimated_cost_usd": 0.06,
      "estimated_baseline_usd": 0.06, "estimated_savings_usd": 0.0
    }
  },
  "totals": {
    "prompts": 10, "estimated_cost_usd": 0.060476,
    "estimated_baseline_usd": 0.3, "estimated_savings_usd": 0.239524,
    "estimated_savings_pct": 79.84,
    "baseline": "every query answered by the frontier model"
  }
}
```

Unlike `/analytics`, this isn't served from the O(1) totals Hash — the write
path only keeps tier-level counters, not per-model ones. The breakdown folds
over the per-query records instead (each carries its `model` and both costs), so
no extra write-path state is needed and there's no set of "models seen" to
maintain — which also keeps it inside the scalar-only redis interface.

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
| `pricing`          | `spin.toml`      | Per-1M-token prices used for the savings estimate |
| `assumed_*_tokens` | `spin.toml`      | The per-call token profile the cost estimate assumes |

Change a tier or its examples, re-run the loader, and the router picks it up
on the next request — there's no rebuild, because the corpus lives in Valkey.
