"""The workflows the router hands off to once an intent wins.

In a real system each of these would do something substantial — open a refund
ticket, kick off a diagnostics flow, look up a shipment with a carrier, page a
sales rep. Here they return a small canned payload so the demo can show the
*whole* path (text → embedding → vector search → route → workflow ran) without
standing up five real backends.

To make a workflow call out to a separate service or another Spin component,
swap its body for an outbound request:

    from spin_sdk import http
    resp = http.send(http.Request("POST", "https://refunds.internal/start",
                                  {"content-type": "application/json"},
                                  json.dumps({"text": text}).encode()))

`allowed_outbound_hosts` in spin.toml must list any host you call this way.
"""


def _refunds(text):
    return {
        "action": "refund_request_opened",
        "next_steps": [
            "Confirmed the order and eligibility window",
            "Issued a return label",
            "Refund posts to the original payment method in 3–5 days",
        ],
        "ticket": "RMA-DEMO-1001",
    }


def _tech_support(text):
    return {
        "action": "diagnostics_started",
        "next_steps": [
            "Ran automated diagnostics",
            "Collected app/device logs",
            "Escalated to a support engineer if unresolved",
        ],
        "ticket": "SUP-DEMO-2002",
    }


def _billing(text):
    return {
        "action": "billing_review_started",
        "next_steps": [
            "Pulled the recent charges on the account",
            "Flagged the line item in question for review",
            "Offered to update the payment method or plan",
        ],
        "ticket": "BIL-DEMO-3003",
    }


def _order_status(text):
    return {
        "action": "shipment_lookup",
        "next_steps": [
            "Located the most recent order",
            "Fetched live tracking from the carrier",
            "Shared the latest scan and an updated ETA",
        ],
        "tracking": "1Z-DEMO-44455566",
    }


def _sales(text):
    return {
        "action": "sales_handoff",
        "next_steps": [
            "Captured the request and company size",
            "Matched the right plan and any volume discount",
            "Routed to an account executive to follow up",
        ],
        "ticket": "SAL-DEMO-5005",
    }


# Maps the `workflow` value stored on each intent to its handler.
_WORKFLOWS = {
    "refunds": _refunds,
    "tech-support": _tech_support,
    "billing": _billing,
    "order-status": _order_status,
    "sales": _sales,
}


def run(workflow, text):
    """Run the named workflow against the caller's text, or report unknown."""
    handler = _WORKFLOWS.get(workflow)
    if handler is None:
        return {"action": "unhandled", "workflow": workflow}
    return handler(text)
