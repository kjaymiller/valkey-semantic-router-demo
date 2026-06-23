# client — CLI for the router and chosen Bedrock model

The Spin router is decision-only: it returns a `model` id for the prompt's
complexity. `converse.py` exposes every router route from one CLI. Its
`converse` command closes the loop — it asks the router, then invokes the chosen
model through the Bedrock **Converse** API. Converse is one interface across
every Bedrock provider, so the cheap model (Amazon Nova Micro) and the frontier
model (Claude Opus) run through the same call — only the id changes.

## Prerequisites

- The router running (see [`../router/README.md`](../router/README.md)).
- AWS credentials on the standard chain (env vars, a shared profile, or an
  instance role) with `bedrock-runtime` access.
- The two models enabled in your region (Bedrock console → **Model access**).
  Confirm the exact ids for your account with
  `aws bedrock list-inference-profiles`.
- `boto3` installed: `uv sync --extra client` (or `pip install boto3`).

## Use

```bash
# Easy prompt → routes to the cheap model, runs it, prints answer + token cost
uv run client/converse.py converse "what's the capital of Japan"

# Hard prompt → routes to the frontier model
uv run client/converse.py converse "design a zero-downtime migration off our monolith"

# Just the routing decision, no Bedrock call (no AWS creds needed)
uv run client/converse.py decide "summarize this paragraph"

# Teach a new live exemplar
uv run client/converse.py teach frontier "debug a distributed transaction leak"

# Read router-side estimates
uv run client/converse.py analytics
uv run client/converse.py breakdown
```

The CLI uses [rich-click](https://github.com/ewels/rich-click): `--help` and the
per-call output are colourized. Routing decisions, model answers, and utility
JSON each print in their own panel, with the cheap/frontier tier accented. Run
`uv run client/converse.py --help` to see the command list.

## Override the route, and teach it

When the router picks the wrong tier — or you just want to pin a prompt to a
model — override it, and optionally make that override stick:

```bash
# Force this call onto the frontier model, ignoring the route
uv run client/converse.py --force frontier "a borderline prompt"

# Force the model AND add the prompt to the corpus, so similar prompts route
# to that tier on their own next time (the router learns it — no loader re-run)
uv run client/converse.py --teach frontier "a prompt I want treated as hard"
uv run client/converse.py --teach cheap   "a prompt that's fine on the small model"
```

`--force` pins the model for this one call; `--teach` does that *and* writes the
prompt to Valkey as a new exemplar via the router's `POST /corpus` route. Teach
runs before the Bedrock call (and works with `--decide-only`), so the corpus is
updated even if you don't run the model. Both take `cheap` or `frontier`.

## Env

| Command | Router route | What it does |
|---------|--------------|--------------|
| `decide "<prompt>"` | `POST /` | Print the routing decision only. |
| `converse "<prompt>"` | `POST /` | Route, invoke Bedrock Converse, print answer + token cost. |
| `teach TIER "<prompt>"` | `POST /corpus` | Add a live exemplar to the router corpus. |
| `analytics` | `GET /analytics` | Show logged query counts and estimated savings. |
| `breakdown` | `GET /breakdown` | Show estimated cost and savings by tier/model. |

## Options & env

The connection options read from env vars too, so a flag or an env var works:

| Flag | Env | Default | What |
|------|-----|---------|------|
| `--router-url URL` | `ROUTER_URL` | `http://localhost:3000` | the running Spin router; applies to all commands |
| `--region REGION` | `AWS_REGION` | `us-east-1` | region for `bedrock-runtime`; `converse` only |

> The per-token prices in `converse.py` (`PRICING`) are illustrative. Confirm
> current Bedrock pricing for your region before quoting them.
