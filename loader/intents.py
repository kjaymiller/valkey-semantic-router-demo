"""The intent catalog the semantic router routes into.

Each intent is a workflow the support app knows how to run (refund, tech
support, …). The router never matches keywords; it matches *meaning*. To do
that, every intent carries a handful of `examples` — real things a customer
might type that should land on this workflow. The loader embeds each example
and stores it as its own vector in Valkey, so one intent becomes several
nearest-neighbour targets.

Add an intent by appending to INTENTS. Add coverage to an existing intent by
adding more `examples`. No code changes are needed elsewhere — the loader and
the router both read this list (the router only needs `id`/`workflow`, which
also live on each stored vector, so it has no Python dependency on this file).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class Intent:
    id: str
    # The workflow the router hands off to once this intent wins. This is the
    # routing decision the whole demo exists to make.
    workflow: str
    # Human-readable label, shown in the router's JSON response.
    label: str
    # Utterances that should route here. More and better examples → better recall.
    examples: List[str] = field(default_factory=list)


INTENTS: List[Intent] = [
    Intent(
        id="refund",
        workflow="refunds",
        label="Refund & returns",
        examples=[
            "I want my money back",
            "How do I return this item?",
            "This isn't what I ordered, I'd like a refund",
            "Can I get a refund for my last order?",
            "The product arrived broken, I want to send it back",
            "Cancel my order and refund me",
            "I was charged twice, please refund the duplicate",
            "Start a return for the shoes I bought last week",
        ],
    ),
    Intent(
        id="tech_support",
        workflow="tech-support",
        label="Technical support",
        examples=[
            "The app keeps crashing on launch",
            "I can't log in to my account",
            "The device won't turn on",
            "My internet connection drops every few minutes",
            "Getting an error 500 when I save settings",
            "The screen is frozen and nothing responds",
            "How do I reset my password?",
            "Sync stopped working between my phone and laptop",
        ],
    ),
    Intent(
        id="billing",
        workflow="billing",
        label="Billing & subscriptions",
        examples=[
            "Why was I charged this month?",
            "I want to upgrade my subscription plan",
            "Update the credit card on my account",
            "Cancel my subscription before the next renewal",
            "Can I get an invoice for last quarter?",
            "My promo code didn't apply at checkout",
            "Switch me from monthly to annual billing",
        ],
    ),
    Intent(
        id="order_status",
        workflow="order-status",
        label="Order tracking",
        examples=[
            "Where is my package?",
            "When will my order arrive?",
            "Give me a tracking number for my shipment",
            "My delivery is late, what's going on?",
            "Has my order shipped yet?",
            "The tracking hasn't updated in three days",
        ],
    ),
    Intent(
        id="sales",
        workflow="sales",
        label="Sales & pre-purchase",
        examples=[
            "Do you offer a discount for teams?",
            "What's the difference between the Pro and Enterprise plans?",
            "I'd like to talk to someone about buying in bulk",
            "Is there a free trial?",
            "Can I get a demo of the product?",
            "Does this integrate with our existing tools?",
        ],
    ),
]
