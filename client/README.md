# client — call the router, then run the chosen Bedrock model

The Spin router is decision-only: it returns a `model` id for the prompt's
complexity. `converse.py` closes the loop — it asks the router, then invokes the
chosen model through the Bedrock **Converse** API. Converse is one interface
across every Bedrock provider, so the cheap model (Amazon Nova Micro) and the
frontier model (Claude Opus) run through the same call — only the id changes.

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
uv run client/converse.py "what's the capital of Japan"

# Hard prompt → routes to the frontier model
uv run client/converse.py "design a zero-downtime migration off our monolith"

# Just the routing decision, no Bedrock call (no AWS creds needed)
uv run client/converse.py --decide-only "summarize this paragraph"
```

Output shows the chosen tier and model, the answer, and the token usage with a
rough cost estimate — so the right-sizing payoff is visible per call.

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

| Var | Default | What |
|-----|---------|------|
| `ROUTER_URL` | `http://localhost:3000` | the running Spin router |
| `AWS_REGION` | `us-east-1` | region for `bedrock-runtime` |

> The per-token prices in `converse.py` (`PRICING`) are illustrative. Confirm
> current Bedrock pricing for your region before quoting them.
