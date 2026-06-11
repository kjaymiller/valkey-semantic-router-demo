# Workshop: Build a semantic router with Spin + Aiven for Valkey

> **Phase 3 of 3.** Phase 1 was the one-pager; Phase 2 is the working demo in
> this repo. This workshop walks you through building that demo yourself, from
> an empty Valkey service to a router you can `curl`. Budget **60–90 minutes**.

By the end you'll have a Spin component that reads a line of customer text,
embeds it, vector-searches Aiven for Valkey, and routes to the right workflow —
and you'll understand each piece well enough to change it.

## What you'll learn

- How a vector index turns "route by keyword" into "route by meaning."
- How Spin's built-in embedding model (`all-minilm-l6-v2`) and Valkey Search's
  HNSW index fit together with no external services.
- Why the same embedding model has to run on both the seed path and the request
  path, and what breaks if it doesn't.
- A real constraint of edge runtimes: Spin's Valkey interface returns scalars
  only, and how `NOCONTENT` + a local re-rank works around it.

## Prerequisites

| Tool | Why | Install |
|------|-----|---------|
| [Spin](https://spinframework.dev/v3/install) ≥ 3.0 | builds & runs the router | `curl -fsSL https://spinframework.dev/downloads/install.sh \| bash` |
| Python 3.10+ and `pip` | `componentize-py` build toolchain | system Python is fine |
| [`uv`](https://docs.astral.sh/uv/) | runs the loader | `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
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

## Step 1 — Understand the intent catalog

Open [`loader/intents.py`](../loader/intents.py). Each `Intent` is one
*workflow* plus a handful of `examples` — utterances a customer might type that
should route there:

```python
Intent(
    id="refund",
    workflow="refunds",
    label="Refund & returns",
    examples=[
        "I want my money back",
        "How do I return this item?",
        ...
    ],
)
```

The router never sees the word "refund." It matches the *vector* of the
incoming text against the vectors of these examples. So the quality of routing
is the quality of your examples: more and more-varied examples → better recall.

> **Try it:** before loading anything, add one example to an intent — something
> phrased the way a real customer would. You'll see it become a routing target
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
2. **Index.** `FT.CREATE intents_idx ON HASH PREFIX 1 intent: SCHEMA … embedding
   VECTOR HNSW … DIM 384 DISTANCE_METRIC COSINE`. The index also carries
   `workflow`, `intent_id`, `label`, and `example`, so one search hit tells the
   router everything it needs to route.
3. **Load.** One `HSET` per example. Because the index watches `intent:*`, every
   write indexes itself — there's no separate "build" step.

`--check` then runs a few sample queries through the *exact* path the router
will use (KNN + `NOCONTENT` + `HMGET`) and prints the routes:

```
  query: 'my parcel still hasn't shown up'
    → order-status (Order tracking)  via 'Where is my package?'
```

> **Checkpoint:** every probe in the `--check` output routes somewhere
> sensible. If a probe lands on the wrong workflow, add an example to the
> intent it *should* hit and re-run — the loader is idempotent.

### Concept: why HNSW, why COSINE

- **HNSW** is an approximate nearest-neighbour index. It trades a sliver of
  recall (~99%) for search that stays fast as the corpus grows to millions of
  vectors. For a routing corpus this small it's instant either way; HNSW is
  what you'd ship.
- **COSINE** compares *direction*, not magnitude, so it doesn't matter whether
  the loader or Spin L2-normalizes its vectors — the angle between "I want a
  refund" and "give me my money back" is what counts.

---

## Step 3 — Read the router before you run it

Open [`router/app.py`](../router/app.py). The `handle_request` path is four
moves:

```python
# 1. Embed the caller's text with Spin's built-in model.
query_vec = llm.generate_embeddings("all-minilm-l6-v2", [text]).embeddings[0]

# 2. KNN search Valkey for the nearest exemplars (NOCONTENT → flat key list).
keys = _knn_keys(conn, _floats_to_bytes(query_vec))

# 3. Fetch each candidate + its stored vector, re-rank with an exact cosine.
#    (HMGET per key; _cosine(query_vec, stored_vec))

# 4. The top candidate names a workflow → route (and optionally run it).
```

### Concept: the scalar-reply constraint

This is the part worth slowing down on. A normal `FT.SEARCH` returns a *nested
array* — documents, each with their fields. But Spin's outbound Valkey
interface (`spin_sdk.redis`) can only return **scalar** replies: nil, status,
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
pip install -r requirements.txt          # spin-sdk + componentize-py

VK_URL="$(tofu -chdir=../infra output -raw valkey_url)"
export SPIN_VARIABLE_valkey_address="$VK_URL"
export SPIN_VARIABLE_valkey_host="rediss://$(echo "$VK_URL" | sed -E 's#.*@##')"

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

## Step 5 — Route some traffic

```bash
# Just the decision:
curl -s localhost:3000 -d '{"text":"my parcel still has not arrived"}' | jq

# Decision + run the workflow:
curl -s localhost:3000 -d '{"text":"the app keeps crashing","execute":true}' | jq
```

```json
{
  "workflow": "tech-support",
  "intent": "tech_support",
  "label": "Technical support",
  "confidence": 0.83,
  "matched_example": "The app keeps crashing on launch",
  "alternatives": [ { "intent": "billing", "confidence": 0.39, ... } ],
  "result": { "action": "diagnostics_started", "ticket": "SUP-DEMO-2002", ... }
}
```

> **Try it:** send the example you added in Step 1 (or a paraphrase of it). It
> should win, and `matched_example` should show *which* exemplar it matched.

---

## Exercises

Work these in order — each builds on the router you now have running.

1. **Add an intent.** Add a `cancel_account` intent with its own workflow and
   five examples to `loader/intents.py`. Re-run the loader. Route
   `"please close my account for good"`. No router rebuild needed — explain to
   yourself why.

2. **Tune the floor.** Send deliberately ambiguous text (`"hello"`,
   `"I have a question"`). Watch it fall back. Now lower `MIN_CONFIDENCE` in
   `app.py`, rebuild, and watch borderline text start routing. Find the value
   where fallback stops protecting you.

3. **Make a workflow real.** Replace `workflows._refunds` with an outbound
   `http.send` to a service you control (or a mock like
   [httpbin](https://httpbin.org/)). Remember to add the host to
   `allowed_outbound_hosts` in `spin.toml`.

4. **Hybrid pre-filter.** The KNN query can be pre-filtered with a TAG. Restrict
   the search to one workflow (`@workflow:{refunds}=>[KNN …]`) and think about
   when you'd want to route *within* an intent rather than *across* intents.

5. **Inspect the index.** From a machine with `valkey-cli`, run
   `FT.INFO intents_idx` and `FT.SEARCH intents_idx '@intent_id:{refund}' RETURN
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
