# Workshop: Build a Bedrock model router with Spin + Aiven for Valkey

> **Phase 3 of 3.** Phase 1 was the one-pager; Phase 2 is the working demo in
> this repo. This workshop walks you through building that demo yourself, from
> an empty Valkey service to a router you can `curl`. Budget **60–90 minutes**.

By the end you'll have a Spin component that reads an incoming prompt, embeds it,
vector-searches Aiven for Valkey to judge *how hard the task is*, and picks the
right-sized AWS Bedrock model — a cheap model for easy prompts, a frontier model
for hard ones — and you'll understand each piece well enough to change it.

## What you'll learn

- How a vector index turns "guess the model" into "route by meaning" — and why
  that's a cost lever (most traffic is easy; don't pay frontier prices for it).
- How Spin's built-in embedding model (`all-minilm-l6-v2`) and Valkey Search's
  HNSW index fit together with no external services.
- Why the same embedding model has to run on both the seed path and the request
  path, and what breaks if it doesn't.
- A real constraint of edge runtimes: Spin's Valkey interface returns scalars
  only, and how `NOCONTENT` + a local re-rank works around it.
- How Bedrock's **Converse** API lets one code path drive every model, so
  right-sizing is just swapping a model id.

## Prerequisites

| Tool | Why | Install |
|------|-----|---------|
| [Spin](https://spinframework.dev/v3/install) ≥ 3.0 | builds & runs the router | `curl -fsSL https://spinframework.dev/downloads/install.sh \| bash` |
| [Rust](https://rustup.rs/) + `wasm32-wasip1` | compiles the router to Wasm | `rustup target add wasm32-wasip1` |
| [`uv`](https://docs.astral.sh/uv/) + Python 3.10+ | runs the loader & Bedrock client | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| [OpenTofu](https://opentofu.org/) ≥ 1.6 | provisions Valkey (optional) | `brew install opentofu` |
| [Aiven account](https://console.aiven.io) + API token | the Valkey service | — |

---

## Step 0 — Provision Aiven for Valkey

One service is the entire data plane. Provision it with OpenTofu:

```bash
cp infra/terraform.tfvars.example infra/terraform.tfvars
# edit: set aiven_api_token and aiven_project
tofu -chdir=infra init
tofu -chdir=infra apply
```

…or click **Create service → Valkey** once in the
[Aiven Console](https://console.aiven.io/) and copy its **Service URI**.

The service takes ~2 minutes to reach `RUNNING`. Grab the URI:

```bash
tofu -chdir=infra output -raw valkey_url
# rediss://default:...@semantic-router-valkey-....aivencloud.com:12345
```

> **Checkpoint:** the URI starts with `rediss://` (TLS). Aiven for Valkey always
> uses TLS — keep the `rediss://` scheme everywhere.

---

## Step 1 — Understand the complexity catalog

Open [`loader/intents.py`](../loader/intents.py). Each `TaskClass` is one
complexity *tier* plus a handful of `examples` — prompts that belong in that
tier:

```python
TaskClass(
    tier="frontier",
    label="Complex — frontier model",
    examples=[
        "Design a fault-tolerant message queue with exactly-once delivery semantics",
        "Plan a zero-downtime migration from our Postgres monolith to sharded tenants",
        ...
    ],
)
```

The router never sees the word "complex." It matches the *vector* of the
incoming prompt against the vectors of these examples, and the nearest one names
the tier. So the quality of routing is the quality of your examples: more and
more-varied examples → better recall. The tier then maps to a Bedrock model id
(in `spin.toml`), so the corpus decides *how hard*, and config decides *which
model*.

> **Try it:** before loading anything, add one example to a tier — a prompt
> phrased the way your real traffic would. You'll see it become a routing target
> in Step 3.

---

## Step 2 — Seed Valkey (the offline path)

The loader is the one place `valkey-py` runs. It embeds every example and writes
it as a Hash, then builds the vector index. Point it at your service and run it:

```bash
cp .env.example .env
# paste your VALKEY_URL into .env
uv run loader/load_intents.py --check
```

What it does, in [`loader/load_intents.py`](../loader/load_intents.py):

1. **Embed.** `SentenceTransformer("all-MiniLM-L6-v2")` turns each example into
   a 384-dim FLOAT32 vector. *This is the same model Spin uses at request time*
   — that parity is the whole trick.
2. **Index.** `FT.CREATE tiers_idx ON HASH PREFIX 1 task: SCHEMA … embedding
   VECTOR HNSW … DIM 384 DISTANCE_METRIC COSINE`. The index also carries
   `tier`, `label`, and `example`, so one search hit tells the router everything
   it needs to pick a model.
3. **Load.** One `HSET` per example. Because the index watches `task:*`, every
   write indexes itself — there's no separate "build" step.

`--check` then runs a few sample queries through the *exact* path the router
will use (KNN + `NOCONTENT` + `HMGET`) and prints the routes:

```
  prompt: 'design a zero-downtime migration off our monolith'
    → frontier  (Complex — frontier model)  via 'Plan a zero-downtime migration ...'
```

> **Checkpoint:** every probe in the `--check` output routes to a sensible tier
> (easy → cheap, hard → frontier). If a probe lands on the wrong tier, add an
> example to the tier it *should* hit and re-run — the loader is idempotent.

### Concept: why HNSW, why COSINE

- **HNSW** is an approximate nearest-neighbour index. It trades a sliver of
  recall (~99%) for search that stays fast as the corpus grows to millions of
  vectors. For a routing corpus this small it's instant either way; HNSW is
  what you'd ship.
- **COSINE** compares *direction*, not magnitude, so it doesn't matter whether
  the loader or Spin L2-normalizes its vectors — the angle between "summarize
  this paragraph" and "give me a one-line summary" is what counts.

---

## Step 3 — Read the router before you run it

Open [`router/src/lib.rs`](../router/src/lib.rs). The `#[http_component]`
handler is four moves:

```rust
// 1. Embed the incoming prompt with Spin's built-in model.
let embed = llm::generate_embeddings(EmbeddingModel::AllMiniLmL6V2, &[text.to_string()])?;
let query_vec = embed.embeddings.into_iter().next().unwrap();

// 2. KNN search Valkey for the nearest exemplars (NOCONTENT → flat key list).
let keys = knn_keys(&conn, floats_to_bytes(&query_vec))?;

// 3. Fetch each candidate + its stored vector, re-rank with an exact cosine.
//    (HMGET per key; cosine(query_vec, stored_vec))

// 4. The winning candidate's tier → map it to a Bedrock model id and return.
//    (A cross-tier near-tie escalates to the frontier model — see Step 5.)
```

The router stops at the *decision*. It returns a `model` id; it doesn't call
Bedrock — that's the client's job in Step 6, and it keeps SigV4 signing out of
the Wasm hot path.

### Concept: the scalar-reply constraint

This is the part worth slowing down on. A normal `FT.SEARCH` returns a *nested
array* — documents, each with their fields. But Spin's outbound Valkey
interface (`spin_sdk::redis`) can only return **scalar** replies: nil, status,
int, or bytes. There is no array case.

So the router asks for `NOCONTENT`, which makes Valkey reply with a *flat*
`[count, key, key, …]` — all scalars, readable through the interface. The score
that `FT.SEARCH` would normally attach is gone, so the router fetches each
candidate's stored vector with `HMGET` and computes an **exact cosine** locally.
That does double duty: it recovers a real confidence number *and* tightens
HNSW's approximate ordering over the handful of finalists.

This is the kind of constraint you hit at the edge, where the runtime is
deliberately minimal. The workaround is cheap because the candidate set is tiny
(`K = 5`).

---

## Step 4 — Build and run the router

The component needs two variables: the full Valkey URI, and the same service as
a credential-free host for the outbound allowlist.

```bash
cd router
VK_URL="$(tofu -chdir=../infra output -raw valkey_url)"
export SPIN_VARIABLE_valkey_address="$VK_URL"
export SPIN_VARIABLE_valkey_host="rediss://$(echo "$VK_URL" | sed -E 's#.*@##')"

# spin build runs `cargo build --target wasm32-wasip1 --release` under the hood.
spin build --up
```

On first run Spin downloads the `all-minilm-l6-v2` weights into
`.spin/ai-models/all-minilm-l6-v2/` (`model.safetensors` + `tokenizer.json`).
If you're offline or want to pre-seed, place those two files there yourself
(from the [Hugging Face model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)).

> **Checkpoint:** `spin build --up` ends with `Serving http://127.0.0.1:3000`.
> A 500 on the first request usually means the Valkey vars aren't exported in
> this shell — re-run the three `export`/`spin` lines together.

---

## Step 5 — Route some traffic (the decision)

```bash
# Easy prompt → cheap model:
curl -s localhost:3000 -d '{"text":"what is the capital of Japan"}' | jq

# Hard prompt → frontier model:
curl -s localhost:3000 -d '{"text":"design a zero-downtime database migration"}' | jq
```

```json
{
  "tier": "frontier",
  "model": "eu.anthropic.claude-opus-4-8",
  "label": "Complex — frontier model",
  "confidence": 0.9543,
  "reason": "matched a frontier-tier exemplar",
  "matched_example": "Design a fault-tolerant message queue with exactly-once delivery semantics",
  "alternatives": [ { "tier": "frontier", "confidence": 0.2727, ... } ]
}
```

> **Try it:** send the example you added in Step 1 (or a paraphrase of it). It
> should win its tier, and `matched_example` should show *which* exemplar it
> matched.

> **Note the low absolute scores.** An easy prompt may win its tier at only
> ~0.24 — `all-minilm-l6-v2` just produces low cosines. That's *why* the router
> routes by which tier wins, not by an absolute threshold (which would shove
> every easy prompt to the expensive model). It only escalates to **frontier**
> on a genuine cross-tier near-tie (best cheap and best frontier within
> `AMBIGUOUS_MARGIN`), the one case where it can't tell how hard the prompt is.

---

## Step 6 — Close the loop: call the chosen model

The router only decides. To actually answer the prompt, the boto3 client reads
the `model` id and calls it through Bedrock's **Converse** API — one call that
works for the cheap model and the frontier model alike.

```bash
uv sync --extra client     # installs boto3
# AWS creds on the standard chain; both models enabled in your region.
uv run client/converse.py "summarize this paragraph in one line: ..."
```

It prints the chosen tier + model, the answer, and the token usage with a rough
cost estimate — so you can *see* the right-sizing payoff per call. See
[`client/README.md`](../client/README.md) for credentials and model access.

---

## Exercises

Work these in order — each builds on the router you now have running.

1. **Add a tier.** Add a `balanced` `TaskClass` (e.g. mapped to Claude Sonnet)
   with five mid-complexity examples to `loader/intents.py`, and a matching
   `model_balanced` variable in `spin.toml`. Re-run the loader. Route a prompt
   that's harder than a lookup but not architecture-level. No router rebuild for
   the corpus change — explain to yourself why, and why the model id *did* need
   a config change.

2. **Tune the margin.** Raise `AMBIGUOUS_MARGIN` in `src/lib.rs`, rebuild, and
   watch more boundary prompts escalate to frontier; lower it and watch the
   router commit to the winning tier more often. Find the value that protects
   genuine toss-ups without sending easy traffic to the expensive model.

3. **Measure the savings.** Run a batch of mixed prompts through
   `client/converse.py` and tally the per-call costs it prints. Compare against
   sending *every* prompt to the frontier model. That delta is the whole pitch.

4. **Cache the answers.** The demo re-calls Bedrock for every prompt, even exact
   repeats. Add a response cache in `client/converse.py`: hash `(prompt, model)`,
   store the answer in Valkey with a TTL, and serve hits without calling the
   model. For bonus credit, make it *semantic* — reuse the router's embedding to
   find a near-duplicate earlier question. (Keep it in the client; the Wasm
   router stays decision-only.)

4. **Hybrid pre-filter.** The KNN query can be pre-filtered with a TAG. Restrict
   the search to one tier (`@tier:{cheap}=>[KNN …]`) and think about when you'd
   want to route *within* a tier rather than *across* tiers.

5. **Inspect the index.** From a machine with `valkey-cli`, run
   `FT.INFO tiers_idx` and `FT.SEARCH tiers_idx '@tier:{frontier}' RETURN
   1 example`. Confirm the data the router sees matches your catalog.

---

## Teardown

```bash
tofu -chdir=infra destroy
```

This deletes the Valkey service and stops the meter.

## Where to go next

- Push the component to the [Akamai edge](https://www.akamai.com/) and measure
  the round trip from a client near the edge vs. the database region.
- Swap `all-MiniLM-L6-v2` for a larger model on *both* paths (loader
  `EMBED_MODEL` and the Spin `ai_models` entry) and compare routing quality —
  remember the index `DIM` is read from the model, so it stays in sync.
- Read the demo's [`router/README.md`](../router/README.md) for the full
  request-path reference and tuning table.
