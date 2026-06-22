"""The complexity classes the model router routes into.

The router decides one thing: how hard is the incoming prompt, and therefore
which Bedrock model should answer it? A frontier model (Claude Opus) for work
that needs real reasoning, a cheap model (Amazon Nova Micro) for the easy stuff.
Most traffic is easy, so right-sizing the model is where the cost savings live.

The router never matches keywords; it matches *meaning*. Every task class carries
a handful of `examples` — real things a user might send that belong in this tier.
The loader embeds each example and stores it as its own vector in Valkey, so one
tier becomes several nearest-neighbour targets.

Add coverage by adding more `examples`. Add a whole new tier (say a "balanced"
mid model) by appending a `TaskClass` and re-running the loader — no router
rebuild, because the corpus lives in Valkey and the router maps the winning
`tier` to a model id from config, not from this file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class TaskClass:
    # The complexity tier this class represents. The router maps this to a
    # concrete Bedrock model id (see router/spin.toml: model_frontier / model_cheap).
    tier: str
    # Human-readable label, shown in the router's JSON response.
    label: str
    # Utterances that should route to this tier. More and more-varied examples
    # → better recall.
    examples: List[str] = field(default_factory=list)


TASK_CLASSES: List[TaskClass] = [
    TaskClass(
        tier="cheap",
        label="Simple — small/cheap model",
        examples=[
            "What's the capital of France?",
            "Convert this date to ISO 8601: March 3, 2026",
            "Translate \"good morning\" into Spanish",
            "Is this sentence positive or negative: I love this product",
            "Reformat this list as a JSON array",
            "What's 15% of 240?",
            "Fix the grammar in this sentence",
            "Summarize this paragraph in one line",
            "Extract the email address from this text",
            "Turn these bullet points into a short paragraph",
            "What day of the week is 2026-01-01?",
            "Give me a synonym for \"happy\"",
        ],
    ),
    TaskClass(
        tier="frontier",
        label="Complex — frontier model",
        examples=[
            "Design a fault-tolerant message queue with exactly-once delivery semantics",
            "Our checkout conversion dropped 12% after the redesign — walk me through how you'd diagnose the cause",
            "Refactor this 800-line service into clean modules and explain the tradeoffs of each boundary",
            "Compare event sourcing vs a CRUD model for our ledger, and recommend one with justification",
            "Plan a zero-downtime migration from our Postgres monolith to sharded tenants",
            "Write a proof that this concurrent algorithm is free of deadlock",
            "The requirements here are contradictory — reconcile them and propose a coherent spec",
            "Analyze this incident timeline and produce a root-cause writeup with contributing factors",
            "Given these three competing architectures, weigh cost, latency, and operability and pick one",
            "Debug why this distributed transaction occasionally leaves orphaned records",
            "Draft a phased rollout strategy for this feature, including risks and rollback criteria",
            "Reason through the edge cases of this date-handling code across time zones and DST",
        ],
    ),
]
