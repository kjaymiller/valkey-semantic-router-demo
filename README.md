# Semantic Router: route support requests by meaning with Spin + Aiven for Valkey

A small, AI-forward demo: a [Spin](https://spinframework.dev) component takes a
line of customer text, turns it into an embedding, runs a vector search against
**Aiven for Valkey**, and routes the request to the right workflow — refund,
tech support, billing, order status, or sales — based on *meaning*, not
keywords.

The whole routing decision happens inside one WebAssembly component, so it runs
with no Python runtime and no sidecar — the kind of thing you push to the
[Akamai](https://www.akamai.com/) edge.

```mermaid
%%{init: {'flowchart': {'curve': 'stepBefore'}}}%%
flowchart LR
    user["Customer text"]

    subgraph spin["Spin component (Wasm — edge)"]
        embed["llm.generate_embeddings/all-minilm-l6-v2"]
        rank["KNN + exact cosine re-rank"]
        route["route → workflow"]
    end

    subgraph vk["Aiven for Valkey"]
        hashes["intent:* Hashes"]
        idx["intents_idx/HNSW vector index"]
    end

    loader["loader (valkey-py)/embeds exemplars"]

    user --> embed --> rank
    loader -.->|"HSET + FT.CREATE (offline)"| hashes
    hashes -.->|"auto-indexes"| idx
    rank <-->|"FT.SEARCH KNN/+ HMGET"| idx
    route --> refund["refunds"]
    route --> tech["tech-support"]
    route --> more["billing · order-status · sales"]
```

## The three phases

This demo is the middle of a three-part arc:

| Phase | What it is | Where it lives |
|-------|------------|----------------|
| **1 — One-pager** | The problem and the pitch | done (not in this repo) |
| **2 — Demo** | This repo: a working router you can `curl` | `router/`, `loader/`, `infra/` |
| **3 — Workshop** | A guided, build-it-yourself lab | [`docs/phase-3-workshop.md`](docs/phase-3-workshop.md) |

## How it works

- **Spin embeds in-component.** `llm.generate_embeddings("all-minilm-l6-v2", …)`
  turns the caller's text into a 384-dim vector using Spin's built-in model —
  no external embedding API.
- **Valkey is the whole data plane.** Aiven for Valkey stores the intent
  exemplars as Hashes and serves a Valkey Search **HNSW** vector index. There's
  no separate vector database.
- **Vector search picks the intent.** The component runs a KNN search for the
  nearest exemplars, re-ranks the handful of candidates with an exact cosine,
  and the winning exemplar names the workflow to route to.
- **Two embedding paths, one model.** The offline loader (`valkey-py`) and the
  request-time router (`spin_sdk.llm`) both use `all-MiniLM-L6-v2`, so query and
  stored vectors live in the same space.

There's a deliberate engineering detail in the router worth knowing: Spin's
outbound Redis/Valkey interface returns *scalar* replies only, so the KNN runs
with `NOCONTENT` (a flat key list) and the score comes from a local exact
cosine. The [`router/README.md`](router/README.md#how-the-routing-decision-is-made)
explains why.

## Quickstart

You need [Spin](https://spinframework.dev/v3/install) ≥ 3.0,
[`uv`](https://docs.astral.sh/uv/), Python 3.10+, and an
[Aiven account](https://console.aiven.io). ([OpenTofu](https://opentofu.org/)/[Terraform](https://developer.hashicorp.com/terraform)
is optional — you can create the Valkey service in the Console instead.)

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

# 3. Embed the intents and build the Valkey Search index (offline, once).
#    --check prints a few sample routes so you can see it working.
uv run loader/load_intents.py --check

# 4. Build and run the Spin router. It reads the SAME Valkey URI as two vars.
cd router
pip install -r requirements.txt
VK_URL="$(tofu -chdir=../infra output -raw valkey_url)"
export SPIN_VARIABLE_valkey_address="$VK_URL"
export SPIN_VARIABLE_valkey_host="rediss://$(echo "$VK_URL" | sed -E 's#.*@##')"
spin build --up
```

Then route some text:

```bash
curl -s localhost:3000 -d '{"text":"I was charged twice this month"}' | jq
# → { "workflow": "billing", "intent": "billing", "confidence": 0.78, ... }

curl -s localhost:3000 -d '{"text":"the device wont power on","execute":true}' | jq
# → routes to tech-support AND runs the workflow
```

When you're done, stop the meter: `tofu -chdir=infra destroy`.

## Repo layout

```
semantic-router-demo/
├── README.md                  # you are here
├── .env.example               # VALKEY_URL for the loader, copy to .env
├── pyproject.toml             # uv deps for the loader
│
├── infra/                     # OpenTofu: one Aiven for Valkey service
│   ├── main.tf  variables.tf  outputs.tf
│   ├── terraform.tfvars.example
│   └── README.md
│
├── loader/                    # offline seed — the only place valkey-py runs
│   ├── intents.py             # the intent catalog + example utterances
│   └── load_intents.py        # embed exemplars, FT.CREATE HNSW, HSET vectors
│
├── router/                    # the Spin component — the Phase 2 demo
│   ├── app.py                 # IncomingHandler: embed → KNN → re-rank → route
│   ├── workflows.py           # the workflows routed to
│   ├── spin.toml              # ai_models, Valkey vars, outbound host
│   ├── requirements.txt       # spin-sdk + componentize-py, pinned
│   └── README.md              # the request path in detail
│
├── docs/
│   └── phase-3-workshop.md    # the guided, build-it-yourself lab
│
├── mise.toml.example          # OPTIONAL toolchain + tasks (copy to mise.toml)
└── fnox.toml.example          # OPTIONAL age-encrypted secrets (copy to fnox.toml)
```

## Adding or changing intents

Everything routable lives in [`loader/intents.py`](loader/intents.py). Add an
`Intent` (or more `examples` to an existing one), re-run the loader, and the
router picks it up on the next request — no rebuild, because the corpus lives in
Valkey, not in the component.

## Reference docs

- [Spin framework](https://spinframework.dev/) ·
  [Spin Python SDK](https://spinframework.github.io/spin-python-sdk/v3) ·
  [Serverless AI API](https://spinframework.dev/v3/serverless-ai-api-guide)
- [Valkey Search](https://valkey.io/topics/search/) ·
  [`FT.CREATE`](https://valkey.io/commands/ft.create/) ·
  [`FT.SEARCH`](https://valkey.io/commands/ft.search/)
- [Aiven for Valkey](https://aiven.io/docs/products/caching) ·
  [Aiven OpenTofu/Terraform provider](https://registry.terraform.io/providers/aiven/aiven/latest/docs)
