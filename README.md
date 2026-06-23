# Model Router: right-size your AWS Bedrock calls by meaning with Spin + Aiven for Valkey

A small, AI-forward demo: a [Spin](https://spinframework.dev) component takes an
incoming prompt, turns it into an embedding, runs a vector search against
**Aiven for Valkey**, and decides *how hard the task is* — then routes it to the
right-sized [AWS Bedrock](https://aws.amazon.com/bedrock/) model. Simple prompts
go to a cheap model (Amazon Nova Micro); complex ones go to a frontier model
(Claude Opus). Most traffic is easy, so right-sizing the model is where the cost
savings live.

The whole routing decision happens inside one WebAssembly component (Rust →
Wasm), so it runs with no language runtime and no sidecar — the kind of thing
you push to the [Akamai](https://www.akamai.com/) edge. The router only
*decides*; a thin client makes the actual Bedrock **Converse** call (one API
across every Bedrock model, so right-sizing is just swapping the model id).

```mermaid
%%{init: {'flowchart': {'curve': 'stepBefore'}}}%%
flowchart LR
    user["Incoming prompt"]

    subgraph spin["Spin component (Wasm — edge)"]
        embed["llm.generate_embeddings/all-minilm-l6-v2"]
        rank["KNN + exact cosine re-rank"]
        route["pick tier → model id"]
    end

    subgraph vk["Aiven for Valkey"]
        hashes["task:* Hashes"]
        idx["tiers_idx/HNSW vector index"]
    end

    loader["loader (valkey-py)/embeds exemplars"]
    client["client (boto3)/Bedrock Converse"]

    user --> embed --> rank
    loader -.->|"HSET + FT.CREATE (offline)"| hashes
    hashes -.->|"auto-indexes"| idx
    rank <-->|"FT.SEARCH KNN/+ HMGET"| idx
    route --> client
    client --> cheap["Amazon Nova Micro/(simple prompts)"]
    client --> frontier["Claude Opus/(complex prompts)"]
```

## How it works

- **Spin embeds in-component.** `llm.generate_embeddings("all-minilm-l6-v2", …)`
  turns the incoming prompt into a 384-dim vector using Spin's built-in model —
  no external embedding API.
- **Valkey is the whole data plane.** Aiven for Valkey stores the complexity
  exemplars as Hashes and serves a Valkey Search **HNSW** vector index. There's
  no separate vector database.
- **Vector search picks the tier.** The component runs a KNN search for the
  nearest exemplars, re-ranks the handful of candidates with an exact cosine,
  and the winning exemplar names the complexity *tier* — which maps to a Bedrock
  model id (from `spin.toml`, so you swap models without re-seeding).
- **One Converse API, two models.** The router decides; the boto3 client invokes
  the chosen model through Bedrock's **Converse** API — the same call for the
  cheap and frontier models, only the id changes.
- **Two embedding paths, one model.** The offline loader (Python `valkey-py`)
  and the request-time router (Rust `spin_sdk::llm`) both use `all-MiniLM-L6-v2`,
  so query and stored vectors live in the same space.

There's a deliberate engineering detail in the router worth knowing: Spin's
outbound Redis/Valkey interface returns *scalar* replies only, so the KNN runs
with `NOCONTENT` (a flat key list) and the score comes from a local exact
cosine. The [`router/README.md`](router/README.md#how-the-routing-decision-is-made)
explains why.

## Quickstart

You need [Spin](https://spinframework.dev/v3/install) ≥ 3.0, the
[Rust toolchain](https://rustup.rs/) with the `wasm32-wasip1` target (builds the
router), [`uv`](https://docs.astral.sh/uv/) + Python 3.10+ (runs the loader and
the Bedrock client), and an [Aiven account](https://console.aiven.io).
([OpenTofu](https://opentofu.org/)/[Terraform](https://developer.hashicorp.com/terraform)
is optional — you can create the Valkey service in the Console instead. The
optional `mise.toml.example` pins all of these for you.)

```bash
# 1. Provision Aiven for Valkey.
#    Either click "Create service" once in https://console.aiven.io/,
#    or use the OpenTofu config in ./infra (see infra/README.md):
cp infra/terraform.tfvars.example infra/terraform.tfvars   # add your API token
tofu -chdir=infra init && tofu -chdir=infra apply

# 2. Tell the loader where Valkey is.
cp .env.example .env
#    Paste your service URI into .env. From OpenTofu:
#      tofu -chdir=infra output -raw valkey_url

# 3. Embed the complexity exemplars and build the Valkey Search index (once).
#    --check prints a few sample routes so you can see it working.
uv run loader/load_intents.py --check

# 4. Build and run the Spin router (Rust → Wasm). It reads the SAME Valkey URI
#    as two vars. Needs the Rust toolchain + wasm32-wasip1 target (see below).
cd router
VK_URL="$(tofu -chdir=../infra output -raw valkey_url)"
export SPIN_VARIABLE_valkey_address="$VK_URL"
export SPIN_VARIABLE_valkey_host="rediss://$(echo "$VK_URL" | sed -E 's#.*@##')"
spin build --up
```

Then route some prompts (just the decision):

```bash
curl -s localhost:3000 -d '{"text":"what is the capital of Japan"}' | jq
# → { "tier": "cheap", "model": "eu.amazon.nova-micro-v1:0", "confidence": 0.71, ... }

curl -s localhost:3000 -d '{"text":"design a zero-downtime database migration"}' | jq
# → { "tier": "frontier", "model": "eu.anthropic.claude-opus-4-8", ... }

# Every decision is logged — see the queries delivered and estimated savings:
curl -s localhost:3000/analytics | jq
# → { "summary": { "queries_delivered": 2, "estimated_savings_usd": 0.03, ... }, ... }

# Or roll it up per model — prompts, cost, and savings for each:
curl -s localhost:3000/breakdown | jq
# → { "by_model": { "...nova-micro...": { "prompts": 8, ... } }, "totals": { ... } }

# Wrong tier? Override one call with force_tier, or teach the router for good:
curl -s localhost:3000 -d '{"text":"a borderline prompt","force_tier":"frontier"}' | jq
curl -s localhost:3000/corpus -d '{"text":"treat prompts like this as hard","tier":"frontier"}' | jq
# → the new exemplar is indexed immediately; similar prompts now route to frontier
```

To actually run the chosen model, use the client (needs AWS creds + Bedrock
model access — see [`client/README.md`](client/README.md)):

```bash
uv sync --extra client
uv run client/converse.py converse "summarize this paragraph in one line: ..."
# → routes to the cheap model, calls Bedrock Converse, prints answer + token cost
```

Taught the router anything at runtime (`POST /corpus`)? Export it first so it
survives the teardown — `tofu destroy` deletes the whole Valkey service:

```bash
uv run loader/load_intents.py --dump   # → loader/corpus_dump.json
```

The next `load` re-adds those exemplars on top of the built-ins automatically.
When you're done, stop the meter: `tofu -chdir=infra destroy`.

## The `converse` client commands

`client/converse.py` exposes every router route. The `converse` command closes
the loop: it POSTs your prompt to the router, reads the chosen `model` id, and
runs the prompt through that model on Bedrock's **Converse** API.

```bash
# Route a prompt and run it on the chosen model (prints answer + token cost)
uv run client/converse.py converse "what's the capital of Japan"          # → cheap model
uv run client/converse.py converse "design a zero-downtime DB migration"  # → frontier model

# Just print the routing decision — no Bedrock call, no AWS creds needed
uv run client/converse.py decide "summarize this paragraph"

# Teach a new exemplar into the live corpus
uv run client/converse.py teach frontier "debug a distributed transaction leak"

# Read router-side estimates from logged decisions
uv run client/converse.py analytics
uv run client/converse.py breakdown
```

The CLI is built on [rich-click](https://github.com/ewels/rich-click), so
`--help` and the per-call output are colourized (the cheap/frontier tiers get
their own accents). Decisions, answers, and JSON utility responses each print in
their own panel.

| Command / option | Router route | What it does |
|------------------|--------------|--------------|
| `converse.py decide "<prompt>"` | `POST /` | Print only the routing decision. Runs without AWS deps. |
| `converse.py converse "<prompt>"` | `POST /` | Route the prompt, invoke the chosen model, print the answer plus token usage and a rough cost estimate. |
| `converse.py teach TIER "<prompt>"` | `POST /corpus` | Add a live exemplar so similar prompts route to `TIER`. |
| `converse.py analytics` | `GET /analytics` | Show logged query counts and estimated savings. |
| `converse.py breakdown` | `GET /breakdown` | Show estimated cost and savings by routed tier/model. |
| `--router-url URL` | all | Spin router endpoint. Defaults to `ROUTER_URL` env or `http://localhost:3000`. |
| `--region REGION` | `converse` only | Region for `bedrock-runtime`. Defaults to `AWS_REGION` env or `us-east-1`. |
| `--help` | all | Show the rich usage screen. |

The two connection options also read from env vars, so either works:

| Var | Default | What |
|-----|---------|------|
| `ROUTER_URL` | `http://localhost:3000` | the running Spin router |
| `AWS_REGION` | `us-east-1` | region for `bedrock-runtime` |

See [`client/README.md`](client/README.md) for prerequisites (AWS creds, Bedrock
model access).

## Why right-size?

The frontier and cheap models can differ by ~100–400× per token, but most
support/agent traffic is easy — lookups, formatting, short Q&A — and a small
model handles it just as well. Routing each prompt to the smallest model that
can do the job is the difference between paying frontier prices for everything
and paying them only when the task earns it.

| Tier | Model (default) | ~$ / 1M in | ~$ / 1M out |
|------|-----------------|-----------|-------------|
| cheap | `eu.amazon.nova-micro-v1:0` | ~$0.035 | ~$0.14 |
| frontier | `eu.anthropic.claude-opus-4-8` | ~$15 | ~$75 |

> Prices are illustrative — **confirm current Bedrock pricing** for your region.
> Swap either model in `router/spin.toml` (`model_frontier` / `model_cheap`)
> without re-seeding Valkey.

To see the savings on *your* traffic, the router logs every decision and
`GET /analytics` adds them up — actual cost vs. a frontier-everything baseline.
See [`router/README.md`](router/README.md#analytics-estimated-savings).

### Going further: cache the answers

Right-sizing cuts the *price per call*; caching cuts the *number of calls*. The
demo doesn't cache today — every prompt is a fresh Bedrock call — but the
obvious next step is a **response cache in Valkey** (the service is already in
the data plane):

- **Exact-match:** key Valkey on a hash of `(prompt, model)`, store the Converse
  response with a TTL, and skip Bedrock on a repeat. Lives in the client, not
  the Wasm router (the router stays decision-only).
- **Semantic:** reuse the embedding the router *already computes* to find a
  near-duplicate earlier question and serve its cached answer — a hit avoids the
  model call entirely. Most on-brand, since it's the same vector machinery.

## Repo layout

```
semantic-router-demo/
├── README.md                  # you are here
├── .env.example               # VALKEY_URL for the loader, copy to .env
├── pyproject.toml             # uv deps: loader, + [client] extra for boto3
│
├── infra/                     # OpenTofu: one Aiven for Valkey service
│   ├── main.tf  variables.tf  outputs.tf
│   ├── terraform.tfvars.example
│   └── README.md
│
├── loader/                    # offline seed — the only place valkey-py runs
│   ├── intents.py             # the complexity tiers + example prompts
│   └── load_intents.py        # embed exemplars, FT.CREATE HNSW, HSET vectors
│
├── router/                    # the Spin component (Rust → Wasm) — Phase 2 demo
│   ├── src/lib.rs             # http_component: embed → KNN → re-rank → pick model
│   ├── Cargo.toml             # spin-sdk + serde, the Wasm build deps
│   ├── spin.toml              # ai_models, Valkey vars, tier→model ids
│   └── README.md              # the request path in detail
│
├── client/                    # closes the loop — calls Bedrock Converse
│   ├── converse.py            # ask router → invoke chosen model → print cost
│   └── README.md
│
├── docs/
│   └── phase-3-workshop.md    # the guided, build-it-yourself lab
│
├── mise.toml.example          # OPTIONAL toolchain + tasks (copy to mise.toml)
└── fnox.toml.example          # OPTIONAL age-encrypted secrets (copy to fnox.toml)
```

## Adding or changing tiers

Everything routable lives in [`loader/intents.py`](loader/intents.py). Add a
`TaskClass` (a whole new tier) or more `examples` to an existing one, re-run the
loader, and the router picks it up on the next request — no rebuild, because the
corpus lives in Valkey, not in the component. The tier→model mapping lives in
[`router/spin.toml`](router/spin.toml), so swapping a model is a config change.

## Reference docs

- [Spin framework](https://spinframework.dev/) ·
  [Spin Python SDK](https://spinframework.github.io/spin-python-sdk/v3) ·
  [Serverless AI API](https://spinframework.dev/v3/serverless-ai-api-guide)
- [Valkey Search](https://valkey.io/topics/search/) ·
  [`FT.CREATE`](https://valkey.io/commands/ft.create/) ·
  [`FT.SEARCH`](https://valkey.io/commands/ft.search/)
- [Aiven for Valkey](https://aiven.io/docs/products/caching) ·
  [Aiven OpenTofu/Terraform provider](https://registry.terraform.io/providers/aiven/aiven/latest/docs)
- [AWS Bedrock Converse API](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html) ·
  [Supported models](https://docs.aws.amazon.com/bedrock/latest/userguide/models-supported.html) ·
  [boto3 `bedrock-runtime`](https://boto3.amazonaws.com/v1/documentation/api/latest/reference/services/bedrock-runtime.html)
