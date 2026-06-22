"""Call the router, then run the prompt on whichever Bedrock model it picked.

The Spin router is decision-only: it classifies the prompt's complexity and
returns a `model` id. This client closes the loop — it POSTs the prompt to the
router, reads the chosen model, and invokes it through the Bedrock **Converse**
API. Converse is one interface across every Bedrock provider, so the same call
runs the cheap model and the frontier model with nothing changed but the id.

    uv run client/converse.py "what's the capital of Japan"          # → cheap
    uv run client/converse.py "design a zero-downtime DB migration"  # → frontier
    uv run client/converse.py --decide-only "summarize this"         # just the route

boto3 signs the request from the standard AWS credential chain (env vars, a
shared profile, or an instance role) — nothing is committed. You need
`bedrock-runtime` access and the chosen models enabled in your region.

Env:
    ROUTER_URL   router endpoint (default http://localhost:3000)
    AWS_REGION   region for bedrock-runtime (default us-east-1)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

# Rough public per-1M-token prices (USD), input/output. Illustrative only —
# CONFIRM current Bedrock pricing for your region before quoting these.
PRICING = {
    "eu.anthropic.claude-opus-4-8": (15.00, 75.00),
    "eu.amazon.nova-micro-v1:0": (0.035, 0.14),
    # US equivalents, if you swap the region/profiles:
    "us.anthropic.claude-opus-4-8": (15.00, 75.00),
    "us.amazon.nova-micro-v1:0": (0.035, 0.14),
}


def ask_router(router_url: str, text: str) -> dict:
    """POST the prompt to the Spin router and return its routing decision."""
    body = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(
        router_url, data=body, headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_converse(region: str, model_id: str, text: str) -> dict:
    """Invoke `model_id` via the Bedrock Converse API. boto3 signs the request."""
    import boto3  # imported lazily so --decide-only works without AWS deps

    client = boto3.client("bedrock-runtime", region_name=region)
    # Keep inferenceConfig minimal and model-agnostic: some newer models (e.g.
    # Claude Opus 4.x) reject `temperature`, so we don't send it — the whole
    # point of routing across models is one call shape that works for all.
    return client.converse(
        modelId=model_id,
        messages=[{"role": "user", "content": [{"text": text}]}],
        inferenceConfig={"maxTokens": 1024},
    )


def estimate_cost(model_id: str, usage: dict) -> str:
    """Rough USD cost for one call, or a note if we don't have a price."""
    price = PRICING.get(model_id)
    if not price:
        return "(no price on file — confirm Bedrock pricing)"
    in_price, out_price = price
    cost = (usage["inputTokens"] / 1e6) * in_price + (usage["outputTokens"] / 1e6) * out_price
    return f"~${cost:.6f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="the prompt to route and (unless --decide-only) run")
    parser.add_argument("--decide-only", action="store_true",
                        help="print the routing decision without calling Bedrock")
    args = parser.parse_args()

    router_url = os.getenv("ROUTER_URL", "http://localhost:3000")
    region = os.getenv("AWS_REGION", "us-east-1")

    decision = ask_router(router_url, args.text)
    model_id = decision.get("model")
    print(f"router → tier={decision.get('tier')}  model={model_id}")
    print(f"         confidence={decision.get('confidence')}  reason={decision.get('reason')}")

    if not model_id:
        sys.exit("router returned no model — has the loader run?")
    if args.decide_only:
        return

    result = run_converse(region, model_id, args.text)
    answer = result["output"]["message"]["content"][0]["text"]
    usage = result["usage"]

    print(f"\n{'-' * 60}\n{answer}\n{'-' * 60}")
    print(f"tokens: in={usage['inputTokens']} out={usage['outputTokens']}  "
          f"cost: {estimate_cost(model_id, usage)}")


if __name__ == "__main__":
    main()
