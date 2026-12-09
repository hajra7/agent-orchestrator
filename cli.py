"""Run one question through the orchestrator from the terminal and print every event.

Usage:
    python cli.py "Your question"             # plan → steps → final answer
    python cli.py --verbose "Your question"   # also print full step inputs and outputs
    python cli.py --check-tools               # checks that tools=[] gives no tools
"""

import argparse
import asyncio
import json
import sys
from typing import Any

from orchestrator import EventCallback, run
from sdk_helper import AgentError, run_agent

MAX_INPUT_CHARS = 120
PREVIEW_CHARS = 100
DIVIDER = "=" * 60


def _short(text: str, limit: int) -> str:
    """Return text on one line, cut to `limit` characters."""
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= limit else one_line[:limit] + "…"


def print_tool_call(name: str, tool_input: dict[str, Any]) -> None:
    """Print one tool call as soon as it happens."""
    print(f"    🔧 {name} {_short(json.dumps(tool_input, ensure_ascii=False), MAX_INPUT_CHARS)}", flush=True)


def _print_text(label: str, text: str, verbose: bool) -> None:
    """Print a step's input or output: full with --verbose, else a one-line preview."""
    if verbose:
        print(f"    --- {label} ---\n{text}\n    --- end {label} ---")
    else:
        print(f"    {label}: {_short(text, PREVIEW_CHARS)}")


def run_summary(event: dict[str, Any]) -> str:
    """One-line outcome, e.g. '✅ Completed · 3/3 steps · 41.2 s · $0.021 · 5 sources · …'."""
    steps = f"{event['steps_completed']}/{event['steps_planned']} steps"
    if event["status"] == "completed":
        head = "✅ Completed"
    elif event["failed_step"]:
        head = f"❌ Failed at {event['failed_step']} ({event['error']})"
    else:
        head = f"❌ Failed ({event['error']})"
    parts = [head, steps, f"{event['total_duration_s']:.1f} s", f"${event['total_cost_usd']:.4f}"]
    if event["citation_check"]:
        parts.append(event["citation_check"]["summary"])
    return " · ".join(parts)


def make_event_printer(verbose: bool) -> EventCallback:
    """Return an on_event callback that prints each event in a readable way."""
    def print_event(event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "run_started":
            print(f"▶ Run {event['run_id']}\n  Question: {event['question']}")
        elif kind == "plan_created":
            steps = " → ".join(event["steps"]) or "(no workers)"
            fallback = "  (fallback plan)" if event["used_fallback"] else ""
            print(f"\n📋 Plan [{event['intent']}]: {steps}{fallback}\n   Reason: {event['reason']}")
        elif kind == "step_started":
            print(f"\n▶ Step {event['step']} {event['worker']} (attempt {event['attempt']})")
            _print_text("input", event["input"], verbose)
        elif kind == "tool_called":
            print_tool_call(event["tool"], event["input"])
        elif kind == "step_done":
            tokens = event["tokens"]
            print(f"  ✅ {event['worker']} done · {event['duration_s']:.1f} s · ${event['cost_usd']:.4f}"
                  f" · {tokens['input']} in / {tokens['output']} out tokens")
            _print_text("output", event["output"], verbose)
        elif kind == "step_failed":
            next_action = "retrying" if event["will_retry"] else "giving up"
            print(f"  ⚠ {event['worker']} failed (attempt {event['attempt']}): {event['error']} → {next_action}")
        elif kind == "run_done":
            print(f"\n{DIVIDER}\n{run_summary(event)}\n{DIVIDER}\n{event['final_answer']}")
        sys.stdout.flush()
    return print_event


async def check_no_tools() -> bool:
    """Run a tiny session with tools=[] and check that it really has no tools."""
    result = await run_agent(prompt="Say OK.", system_prompt="Reply with one word.", tools=[], max_turns=1)
    print(f"tools in init message: {result['session_tools']} · ${result['cost_usd']:.6f}")
    if result["session_tools"]:
        print(f"FAIL: tools=[] still gives tools: {result['session_tools']}")
        return False
    print("PASS: tools=[] gives no tools")
    return True


def main() -> None:
    """Parse arguments, then run the tools=[] check or one question through the orchestrator."""
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow "—", emojis, web text
    parser = argparse.ArgumentParser(description="Ask the Research & Write assistant from the terminal.")
    parser.add_argument("question", nargs="?", help="the question to answer")
    parser.add_argument("--verbose", action="store_true", help="print full step inputs and outputs")
    parser.add_argument("--check-tools", action="store_true", help="check that tools=[] gives no tools")
    args = parser.parse_args()

    if args.check_tools:
        try:
            ok = asyncio.run(check_no_tools())
        except AgentError as error:
            print(f"❌ {error}")
            ok = False
        sys.exit(0 if ok else 1)

    if not args.question:
        parser.error("give a question, or use --check-tools")
    state = asyncio.run(run(args.question, make_event_printer(args.verbose)))
    print(f"\nRun log: {state.log_path}")
    sys.exit(0 if state.status == "completed" else 1)


if __name__ == "__main__":
    main()
