"""CLI for the semantic router and Bedrock Converse demo.

The Spin router is decision-only: it classifies the prompt's complexity and
returns a `model` id. The `converse` command closes the loop — it POSTs the
prompt to the router, reads the chosen model, and invokes it through the Bedrock
**Converse** API. The other commands expose the router's remaining routes.

    uv run client/converse.py converse "what's the capital of Japan" # route + call
    uv run client/converse.py decide "summarize this"                # just route
    uv run client/converse.py teach frontier "hard prompt example"   # POST /corpus
    uv run client/converse.py analytics                              # GET /analytics
    uv run client/converse.py breakdown                              # GET /breakdown

`converse` is the default command, so the subcommand can be omitted — that's
what lets the override flags read naturally without one:

    uv run client/converse.py "what's the capital of Japan"

Override the router and (optionally) teach it. `--force` pins the prompt to a
tier's model instead of trusting the route; `--teach` does the same *and* adds
the prompt to the corpus, so the router learns to route similar prompts there
on its own next time — the human-in-the-loop side of the feedback loop:

    uv run client/converse.py --force frontier "tricky borderline prompt"
    uv run client/converse.py --teach frontier "a prompt I want routed as hard"

boto3 signs the request from the standard AWS credential chain (env vars, a
shared profile, or an instance role) — nothing is committed. You need
`bedrock-runtime` access and the chosen models enabled in your region for the
`converse` command only.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

import rich_click as click
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

# rich-click styling: keep the help screen on-brand with the Rich output below.
click.rich_click.USE_RICH_MARKUP = True
click.rich_click.USE_MARKDOWN = True
click.rich_click.SHOW_ARGUMENTS = True
click.rich_click.STYLE_OPTION = "bold cyan"
click.rich_click.STYLE_ARGUMENT = "bold cyan"
click.rich_click.STYLE_COMMAND = "bold cyan"

console = Console()

# Rough public per-1M-token prices (USD), input/output. Illustrative only —
# CONFIRM current Bedrock pricing for your region before quoting these.
PRICING = {
    "eu.anthropic.claude-opus-4-8": (15.00, 75.00),
    "eu.amazon.nova-micro-v1:0": (0.035, 0.14),
    # US equivalents, if you swap the region/profiles:
    "us.anthropic.claude-opus-4-8": (15.00, 75.00),
    "us.amazon.nova-micro-v1:0": (0.035, 0.14),
}

DEFAULT_MODELS = {
    "cheap": "eu.amazon.nova-micro-v1:0",
    "frontier": "eu.anthropic.claude-opus-4-8",
}

# Per-tier accent colours so the cheap/frontier split reads at a glance.
TIER_STYLE = {"cheap": "green", "frontier": "magenta"}


def endpoint(router_url: str, path: str) -> str:
    """Build a router endpoint URL from the configured base URL and path."""
    base = router_url.rstrip("/")
    return base if path == "/" else f"{base}{path}"


def post_json(router_url: str, path: str, body: dict) -> dict:
    """POST JSON to a router endpoint and return the decoded JSON reply.

    Turns the usual "router isn't running" connection error into a one-liner
    (with how to start it) instead of a urllib traceback.
    """
    payload = json.dumps(body).encode("utf-8")
    url = endpoint(router_url, path)
    req = urllib.request.Request(
        url, data=payload, headers={"content-type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # The router answered with a 4xx/5xx — surface its JSON error message.
        detail = e.read().decode("utf-8", "replace")
        raise click.ClickException(f"router returned HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        raise click.ClickException(
            f"could not reach the router at {url} ({e.reason}).\n"
            "Start it first in another terminal:  mise run serve\n"
            "(or set ROUTER_URL if it's listening elsewhere)."
        )


def get_json(router_url: str, path: str) -> dict:
    """GET a router endpoint and return decoded JSON."""
    url = endpoint(router_url, path)
    try:
        with urllib.request.urlopen(url) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        raise click.ClickException(f"router returned HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        raise click.ClickException(
            f"could not reach the router at {url} ({e.reason}).\n"
            "Start it first in another terminal:  mise run serve\n"
            "(or set ROUTER_URL if it's listening elsewhere)."
        )


def ask_router(router_url: str, text: str, force_tier: str | None = None) -> dict:
    """POST the prompt to the Spin router and return its routing decision.

    `force_tier` overrides the route: the router pins the answer to that tier's
    model instead of trusting the nearest-neighbour decision.
    """
    body: dict = {"text": text}
    if force_tier:
        body["force_tier"] = force_tier
    return post_json(router_url, "/", body)


def run_converse(region: str, model_id: str, text: str) -> dict:
    """Invoke `model_id` via the Bedrock Converse API. boto3 signs the request."""
    import boto3  # imported lazily so decide/teach work without AWS deps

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


def render_decision(decision: dict) -> None:
    """Pretty-print the router's routing decision as a Rich table."""
    tier = decision.get("tier") or "?"
    accent = TIER_STYLE.get(tier, "cyan")

    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column(style="dim", justify="right")
    table.add_column()
    forced = " (forced)" if decision.get("forced") else ""
    table.add_row("tier", Text(f"{tier}{forced}", style=f"bold {accent}"))
    table.add_row("model", Text(str(decision.get("model")), style="bold"))
    confidence = decision.get("confidence")
    if confidence is not None:
        table.add_row("confidence", f"{confidence}")
    if decision.get("matched_example"):
        table.add_row("closest match", Text(str(decision["matched_example"]), style="italic"))
    if decision.get("reason"):
        table.add_row("reason", str(decision["reason"]))

    console.print(
        Panel(table, title="[bold]router decision[/bold]", border_style=accent,
              title_align="left", expand=False)
    )


def render_answer(model_id: str, answer: str, usage: dict) -> None:
    """Pretty-print the model's answer plus token usage and cost."""
    console.print(Panel(answer.strip(), title="[bold]answer[/bold]",
                        border_style="cyan", title_align="left"))
    cost = Text()
    cost.append("tokens ", style="dim")
    cost.append(f"in={usage['inputTokens']} out={usage['outputTokens']}")
    cost.append("   cost ", style="dim")
    cost.append(estimate_cost(model_id, usage), style="bold yellow")
    console.print(cost)


def render_json(title: str, data: dict) -> None:
    """Pretty-print raw JSON responses from utility endpoints."""
    syntax = Syntax(json.dumps(data, indent=2), "json", word_wrap=True)
    console.print(Panel(syntax, title=f"[bold]{title}[/bold]", title_align="left"))


def render_breakdown(data: dict) -> None:
    """Pretty-print the per-model breakdown, with a useful empty state."""
    # The router returns `by_model` keyed by model id; invert DEFAULT_MODELS so
    # we can label each row with its tier. Unknown models fall back to "?".
    model_to_tier = {model: tier for tier, model in DEFAULT_MODELS.items()}
    by_model = data.get("by_model") or {}
    rows = [
        {
            "tier": model_to_tier.get(model, "?"),
            "model": model,
            "prompts": stat.get("prompts", 0),
            "est_cost_usd": stat.get("estimated_cost_usd", 0),
            "est_savings_usd": stat.get("estimated_savings_usd", 0),
            "est_savings_per_1m_usd": stat.get(
                "estimated_savings_per_1m_tokens_usd", 0
            ),
        }
        for model, stat in by_model.items()
    ]
    if not rows:
        rows = [
            {
                "tier": tier,
                "model": model,
                "prompts": 0,
                "est_cost_usd": 0,
                "est_savings_usd": 0,
                "est_savings_per_1m_usd": 0,
            }
            for tier, model in DEFAULT_MODELS.items()
        ]

    table = Table(title="breakdown", title_style="bold", show_lines=False)
    table.add_column("tier", style="bold")
    table.add_column("model")
    table.add_column("prompts", justify="right")
    table.add_column("est cost", justify="right")
    table.add_column("est savings", justify="right")
    table.add_column("savings / 1M tok", justify="right")
    for row in rows:
        table.add_row(
            str(row.get("tier", "")),
            str(row.get("model", "")),
            str(row.get("prompts", 0)),
            f"${row.get('est_cost_usd', 0):.6f}",
            f"${row.get('est_savings_usd', 0):.6f}",
            f"${row.get('est_savings_per_1m_usd', 0):.2f}",
        )
    console.print(table)


def router_url_option(func):
    """Add the shared router URL option to a command."""
    return click.option(
        "--router-url",
        envvar="ROUTER_URL",
        default="http://localhost:3000",
        show_default=True,
        metavar="URL",
        help="Spin router endpoint. Env: `ROUTER_URL`.",
    )(func)


class DefaultGroup(click.RichGroup):
    """A group whose first argument falls back to a default command.

    Lets `converse.py "prompt"` and `converse.py --force frontier "prompt"` run
    the `converse` command without naming it, while `converse.py decide ...` and
    the other subcommands still dispatch normally. Unknown options before the
    command are passed through to the default command (that's how `--force`
    reaches `converse`).
    """

    DEFAULT = "converse"

    def parse_args(self, ctx, args):
        # If there's no explicit subcommand up front (the first non-help token
        # is an option or a bare prompt), prepend the default command so its
        # parser sees the flags and the prompt.
        if args and args[0] not in self.commands and args[0] not in ("-h", "--help"):
            args = [self.DEFAULT, *args]
        return super().parse_args(ctx, args)


@click.group(cls=DefaultGroup, context_settings={"help_option_names": ["-h", "--help"]})
def cli() -> None:
    """Work with the semantic router and Bedrock Converse demo.

    `converse` is the default command, so a bare prompt (with optional
    `--force`/`--teach`) runs it without naming the subcommand.
    """


@cli.command()
@click.argument("text")
@router_url_option
@click.option("--force", "force_tier", type=click.Choice(["cheap", "frontier"]),
              help="Override the route: pin the answer to this tier's model.")
@click.option("--teach", "teach_tier", type=click.Choice(["cheap", "frontier"]),
              help="Like --force, and also add this prompt to the corpus so "
                   "similar prompts route to TIER on their own next time.")
def decide(text: str, router_url: str, force_tier: str | None,
           teach_tier: str | None) -> None:
    """Route TEXT and print only the router decision (no Bedrock call)."""
    if force_tier and teach_tier:
        raise click.UsageError(
            "use either --force or --teach, not both (--teach already pins the model)"
        )
    if teach_tier:
        _teach(router_url, teach_tier, text)
    with console.status("[dim]asking router...[/dim]"):
        decision = ask_router(router_url, text, force_tier or teach_tier)
    render_decision(decision)


@cli.command(name="converse")
@click.argument("text")
@router_url_option
@click.option("--region", envvar="AWS_REGION", default="us-east-1",
              show_default=True, metavar="REGION",
              help="Region for `bedrock-runtime`. Env: `AWS_REGION`.")
@click.option("--force", "force_tier", type=click.Choice(["cheap", "frontier"]),
              help="Override the route: pin the answer to this tier's model.")
@click.option("--teach", "teach_tier", type=click.Choice(["cheap", "frontier"]),
              help="Like --force, and also add this prompt to the corpus so "
                   "similar prompts route to TIER on their own next time.")
@click.option("--decide-only", is_flag=True,
              help="Print the routing decision without calling Bedrock.")
def converse_cmd(text: str, router_url: str, region: str, force_tier: str | None,
                 teach_tier: str | None, decide_only: bool) -> None:
    """Route a prompt by complexity, then run it on the chosen Bedrock model.

    The router classifies TEXT and returns a model id; this command invokes that
    model through Bedrock's **Converse** API and prints the answer with a rough
    token cost. Requires AWS credentials and model access.

    `--force TIER` pins this one call to a tier's model; `--teach TIER` does that
    *and* adds the prompt to the corpus so the router learns it. `--teach` runs
    before the Bedrock call (and works with `--decide-only`), so the corpus is
    updated even if you don't run the model.
    """
    if force_tier and teach_tier:
        raise click.UsageError(
            "use either --force or --teach, not both (--teach already pins the model)"
        )

    # Teach first, so the corpus is updated even with --decide-only and even if
    # the Bedrock call below fails.
    if teach_tier:
        _teach(router_url, teach_tier, text)

    with console.status("[dim]asking router...[/dim]"):
        decision = ask_router(router_url, text, force_tier or teach_tier)
    render_decision(decision)

    model_id = decision.get("model")
    if not model_id:
        raise click.ClickException("router returned no model — has the loader run?")

    if decide_only:
        return

    with console.status(f"[dim]calling {model_id}...[/dim]"):
        result = run_converse(region, model_id, text)
    answer = result["output"]["message"]["content"][0]["text"]
    render_answer(model_id, answer, result["usage"])


def _teach(router_url: str, tier: str, text: str, label: str | None = None) -> dict:
    """Add `text` to the corpus under `tier` via POST /corpus and report it.

    The write side of the feedback loop: the router embeds and stores it as a
    new exemplar — no loader re-run, the corpus lives in Valkey.
    """
    body = {"tier": tier, "text": text}
    if label:
        body["label"] = label
    with console.status("[dim]teaching router...[/dim]"):
        result = post_json(router_url, "/corpus", body)
    console.print(
        f"[dim]taught →[/dim] stored [bold]{result.get('stored')}[/bold] "
        f"under tier=[bold]{tier}[/bold]"
    )
    return result


@cli.command()
@click.argument("tier", type=click.Choice(["cheap", "frontier"]))
@click.argument("text")
@router_url_option
@click.option("--label", help="Optional label to store with the taught exemplar.")
def teach(tier: str, text: str, router_url: str, label: str | None) -> None:
    """Teach the router that TEXT belongs to TIER via POST /corpus."""
    result = _teach(router_url, tier, text, label)
    render_json("taught exemplar", result)


@cli.command()
@router_url_option
def analytics(router_url: str) -> None:
    """Show routed query counts and estimated savings via GET /analytics."""
    with console.status("[dim]reading analytics...[/dim]"):
        result = get_json(router_url, "/analytics")
    render_json("analytics", result)


@cli.command()
@router_url_option
def breakdown(router_url: str) -> None:
    """Show per-tier/model cost estimates via GET /breakdown."""
    with console.status("[dim]reading breakdown...[/dim]"):
        result = get_json(router_url, "/breakdown")
    render_breakdown(result)


if __name__ == "__main__":
    cli()
