# Semantic Model Router

A demo that routes each incoming prompt to a right-sized [AWS Bedrock](https://aws.amazon.com/bedrock/)
model based on what the prompt *means*. A [Spin](https://spinframework.dev)
component embeds the prompt, runs a vector search against **Aiven for Valkey**,
and decides how hard the task is — then returns the model id to use.

The routing decision runs inside one WebAssembly component (Rust → Wasm), so
there's no language runtime and no sidecar. The router only *decides*; a thin
Python client makes the actual Bedrock **Converse** call. Because Converse is one
API across every Bedrock model, right-sizing is just swapping the model id.

## How it works

Two paths: an offline loader seeds Valkey once, and the router serves decisions
at request time.

```mermaid
flowchart LR
    caller([Caller])

    subgraph router["Router · Spin / Wasm"]
        logic["embed → KNN → re-rank<br/>decide tier → model id"]
    end

    valkey[("Aiven for Valkey<br/>exemplars · HNSW index · analytics")]
    bedrock["AWS Bedrock<br/>cheap · frontier"]

    caller -- "POST / {text}" --> router
    router -- "FT.SEARCH / HMGET / log" --> valkey
    router -- "{tier, model, confidence}" --> caller
    caller -- "converse(model_id, prompt)" --> bedrock
```

The loader runs once to seed Valkey. It embeds each exemplar and builds the
vector index the router queries:

```mermaid
flowchart LR
    intents["intents.json/(tiers + examples)"]
    loader["loader (valkey-py)/embed each exemplar"]

    subgraph vk["Aiven for Valkey"]
        hashes["task:* Hashes"]
        idx["tiers_idx/HNSW index"]
    end

    intents --> loader
    loader -->|"HSET vectors"| hashes
    loader -->|"FT.CREATE"| idx
    hashes -.->|"auto-indexes"| idx
```

At request time the router embeds the prompt, runs a KNN search against the
index, re-ranks the nearest exemplars, and picks the tier they belong to. It
returns `{ tier, model, confidence }` and logs the decision for analytics.

## Components

| Path | What it is |
|------|------------|
| [`router/`](router/README.md) | The Spin/Wasm component that makes the routing decision. |
| [`loader/`](loader/) | Python script that embeds exemplars and builds the Valkey index. |
| [`client/`](client/README.md) | Python CLI (`converse.py`) that calls the router and Bedrock. |
| [`infra/`](infra/README.md) | OpenTofu config that provisions Aiven for Valkey. |

## Quickstart

You need [Spin](https://spinframework.dev/v3/install) ≥ 3.0, the
[Rust toolchain](https://spinframework.dev/v3/rust-components#building-spin-components-in-rust)
with the `wasm32-wasip1` target (to build the router),
[`uv`](https://docs.astral.sh/uv/) + Python 3.10+ (for the loader and client),
and an Aiven for Valkey instance.

The project uses [mise](https://mise.jdx.dev/) to pin those tools and wrap the
flow in tasks. It isn't required — the loader and router run fine with plain
`uv run` / `spin build` and a `.env` — but the tasks are the fastest path, so
the steps below use them. Copy the example config to opt in:

```bash
cp mise.toml.example mise.toml
cp fnox.toml.example fnox.toml   # age-encrypted secrets, used by the tasks
age-keygen -o age.txt            # then put the public key in fnox.toml `recipients`
mise install                     # installs OpenTofu, uv, Spin, Rust + wasm target
```

fnox keeps the Aiven token and connection URL age-encrypted at rest — see
[`fnox.toml.example`](fnox.toml.example) for the key setup.

> Prefer raw commands or a different toolchain? Every task is a thin wrapper —
> open `mise.toml` to see the exact `tofu` / `uv run` / `spin` line it runs.

### 1. Provision Aiven for Valkey

The OpenTofu config in [`infra/`](infra/README.md) stands up one Aiven for
Valkey service. The mise tasks store the Aiven API token and connection URL in
fnox (age-encrypted), so no secret touches disk in plaintext:

```bash
mise run secrets-init   # prompts for your Aiven API token + project
mise run setup          # tofu apply, then saves VALKEY_URL into fnox
```

See [`infra/README.md`](infra/README.md) for what gets created, the Aiven
Console alternative, and the underlying `tofu` commands.

### 2. Load the complexity exemplars

```bash
mise run load   # embed exemplars, FT.CREATE the HNSW index; --check prints sample routes
```

### 3. Build and run the Spin router

```bash
mise run serve   # spin build --up, with the Valkey vars wired from fnox
```

Route some prompts (this returns the decision only, no Bedrock call):

```bash
curl -s localhost:3000 -d '{"text":"what is the capital of Japan"}' | jq
# → { "tier": "cheap", "model": "eu.amazon.nova-micro-v1:0", "confidence": 0.71, ... }

curl -s localhost:3000 -d '{"text":"design a zero-downtime database migration"}' | jq
# → { "tier": "frontier", "model": "eu.anthropic.claude-opus-4-8", ... }
```

Every decision is logged. Roll them up with the analytics tasks:

```bash
mise run analytics
# → { "summary": { "queries_delivered": 2, "estimated_savings_usd": 0.03, ... }, ... }

mise run breakdown   # per-model: prompts, cost, and savings
# → { "by_model": { "...nova-micro...": { "prompts": 8, ... } }, "totals": { ... } }
```

If a prompt routes to the wrong tier, teach the router. The new exemplar is
indexed immediately, so similar prompts route there from then on:

```bash
mise run teach -- frontier "treat prompts like this as hard"
```

### 4. Run the chosen model

To call Bedrock (needs AWS creds + Bedrock model access — see
[`client/README.md`](client/README.md)):

```bash
mise run converse -- "summarize this paragraph in one line: ..."
# → routes to the cheap model, calls Bedrock Converse, prints answer + token cost
```

### 5. Tear down

If you taught the router anything at runtime, export it first — `destroy`
deletes the whole Valkey service:

```bash
mise run dump      # → loader/corpus_dump.json (the next `load` re-adds these)
mise run destroy   # tofu destroy — stops the meter
```

## The `converse` client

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
`--help` and the per-call output are colorized (the cheap and frontier tiers get
their own accents).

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

Both connection options also read from env vars:

| Var | Default | What |
|-----|---------|------|
| `ROUTER_URL` | `http://localhost:3000` | the running Spin router |
| `AWS_REGION` | `us-east-1` | region for `bedrock-runtime` |

See [`client/README.md`](client/README.md) for prerequisites (AWS creds, Bedrock
model access).

## Why route by tier

Frontier and cheap models can differ by ~100–400× per token. Most
support and agent traffic is easy — lookups, formatting, short Q&A — and a small
model handles it well. Routing each prompt to the smallest model that can do the
job avoids paying frontier prices for everything.

| Tier | Model (default) | ~$ / 1M in | ~$ / 1M out |
|------|-----------------|-----------|-------------|
| cheap | `eu.amazon.nova-micro-v1:0` | ~$0.035 | ~$0.14 |
| frontier | `eu.anthropic.claude-opus-4-8` | ~$15 | ~$75 |

> Prices are illustrative — **confirm current Bedrock pricing** for your region.
> Swap either model in `router/spin.toml` (`model_frontier` / `model_cheap`)
> without re-seeding Valkey.

The router logs every decision, and `GET /analytics` adds them up — actual cost
vs. a frontier-everything baseline. See
[`router/README.md`](router/README.md#analytics-estimated-savings).

### Possible extension: cache the answers

Right-sizing cuts the price per call; caching would cut the number of calls. The
demo doesn't cache — every prompt is a fresh Bedrock call — but Valkey is
already in the data plane, so a response cache is a natural next step:

- **Exact-match:** key Valkey on a hash of `(prompt, model)`, store the Converse
  response with a TTL, and skip Bedrock on a repeat. This lives in the client,
  not the Wasm router (the router stays decision-only).
- **Semantic:** reuse the embedding the router already computes to find a
  near-duplicate earlier question and serve its cached answer, avoiding the
  model call entirely.

## Adding or changing tiers

Everything routable lives in [`loader/intents.json`](loader/intents.json) — a
JSON array of `{ "tier", "label", "examples": [...] }` objects. Add an object (a
new tier) or more `examples` to an existing one, re-run the loader, and the
router picks it up on the next request. No rebuild is needed, because the corpus
lives in Valkey, not in the component. Point the loader at a different file with
`--intents loader/intents_home_improvement.json` (or set `INTENTS_FILE`) to swap
the whole domain. The tier→model mapping lives in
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
