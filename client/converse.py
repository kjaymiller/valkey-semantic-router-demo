"""Call the router, then run the prompt on whichever Bedrock model it picked.

The Spin router is decision-only: it classifies the prompt's complexity and
returns a `model` id. This client closes the loop — it POSTs the prompt to the
router, reads the chosen model, and invokes it through the Bedrock **Converse**
API. Converse is one interface across every Bedrock provider, so the same call
runs the cheap model and the frontier model with nothing changed but the id.

    uv run client/converse.py "what's the capital of Japan"          # → cheap
    uv run client/converse.py "design a zero-downtime DB migration"  # → frontier
    uv run client/converse.py --decide-only "summarize this"         # just the route

Override the router and (optionally) teach it. `--force` pins the prompt to a
tier's model instead of trusting the route; `--teach` does the same *and* adds
the prompt to the corpus, so the router learns to route similar prompts there
on its own next time — the human-in-the-loop side of the feedback loop:

    uv run client/converse.py --force frontier "tricky borderline prompt"
    uv run client/converse.py --teach frontier "a prompt I want routed as hard"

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
import urllib.error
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


def _post_json(url: str, payload: dict) -> dict:
    """POST `payload` as JSON to `url` and return the decoded JSON reply.

    Turns the usual "router isn't running" connection error into a one-liner
    (with how to start it) instead of a urllib traceback.
    """
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # The router answered with a 4xx/5xx — surface its JSON error message.
        detail = e.read().decode("utf-8", "replace")
        sys.exit(f"router returned HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        sys.exit(
            f"could not reach the router at {url} ({e.reason}).\n"
            "Start it first in another terminal:  mise run serve\n"
            "(or set ROUTER_URL if it's listening elsewhere)."
        )


def ask_router(router_url: str, text: str, force_tier: str | None = None) -> dict:
    """POST the prompt to the Spin router and return its routing decision.

    `force_tier` overrides the route: the router pins the answer to that tier's
    model instead of trusting the nearest-neighbour decision.
    """
    payload: dict = {"text": text}
    if force_tier:
        payload["force_tier"] = force_tier
    return _post_json(router_url, payload)


def teach_router(router_url: str, text: str, tier: str) -> dict:
    """Add `text` to the corpus under `tier` so future prompts route there.

    This is the write side of the feedback loop: once you've forced a prompt to
    the right model and confirmed the answer, teach it. The router embeds and
    stores it as a new exemplar — no loader re-run, the corpus lives in Valkey.
    """
    return _post_json(
        router_url.rstrip("/") + "/corpus", {"text": text, "tier": tier}
    )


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
    parser.add_argument("--force", metavar="TIER", choices=["cheap", "frontier"],
                        help="override the route: pin the answer to this tier's model")
    parser.add_argument("--teach", metavar="TIER", choices=["cheap", "frontier"],
                        help="like --force, and also add this prompt to the corpus "
                             "so similar prompts route to TIER on their own next time")
    args = parser.parse_args()

    if args.force and args.teach:
        sys.exit("use either --force or --teach, not both (--teach already pins the model)")

    router_url = os.getenv("ROUTER_URL", "http://localhost:3000")
    region = os.getenv("AWS_REGION", "us-east-1")

    # --teach pins the model for this call too, so the forced tier is whichever
    # of --force / --teach was given.
    force_tier = args.force or args.teach

    decision = ask_router(router_url, args.text, force_tier)
    model_id = decision.get("model")
    forced = " (forced)" if decision.get("forced") else ""
    print(f"router → tier={decision.get('tier')}{forced}  model={model_id}")
    print(f"         confidence={decision.get('confidence')}  reason={decision.get('reason')}")

    if not model_id:
        sys.exit("router returned no model — has the loader run?")

    # Teach first, so the corpus is updated even with --decide-only and even if
    # the Bedrock call below fails. The router echoes back the key it stored.
    if args.teach:
        taught = teach_router(router_url, args.text, args.teach)
        print(f"taught → stored {taught.get('stored')} under tier={args.teach}")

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
