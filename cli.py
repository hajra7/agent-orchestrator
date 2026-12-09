"""Run workers from the terminal (Phase 2: by hand, no planner or orchestrator yet).

Usage:
    python cli.py "Your question"                     # Researcher only
    python cli.py --chain "Your question"             # Researcher → Writer → Reviewer
    python cli.py --chain --verbose "Your question"   # also print the notes and the draft
    python cli.py --check-tools                       # checks that tools=[] gives no tools
"""

import argparse
import asyncio
import json
import sys
from typing import Any

from sdk_helper import AgentError, run_agent
from workers import RESEARCHER, WORKERS, Worker

MAX_INPUT_CHARS = 120
DIVIDER = "=" * 60


def print_tool_call(name: str, tool_input: dict[str, Any]) -> None:
    """Print one tool call as soon as it happens."""
    text = json.dumps(tool_input, ensure_ascii=False)
    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS] + "…"
    print(f"  🔧 {name} {text}", flush=True)


def print_step_summary(name: str, result: dict[str, Any]) -> None:
    """Print the session's tool list, then duration, cost, tokens and tool-call count."""
    print(f"[{name}] tools in init message: {result['session_tools']}")
    print(
        f"[{name}] {result['duration_ms'] / 1000:.1f} s"
        f" · ${result['cost_usd']:.6f}"
        f" · {result['input_tokens']} in / {result['output_tokens']} out tokens"
        f" · {len(result['tool_calls'])} tool calls"
    )


def print_totals(results: list[dict[str, Any]]) -> None:
    """Print one line with the number of steps, total time and total cost."""
    seconds = sum(r["duration_ms"] for r in results) / 1000
    cost = sum(r["cost_usd"] for r in results)
    print(f"\nTotal: {len(results)} steps · {seconds:.1f} s · ${cost:.6f}")


async def run_step(worker: Worker, question: str, previous_outputs: dict[str, str]) -> dict[str, Any]:
    """Run one worker, printing its tool calls live and its summary at the end."""
    print(f"\n▶ {worker.name} running… (tools: {worker.tools})", flush=True)
    result = await run_agent(
        prompt=worker.build_prompt(question, previous_outputs),
        system_prompt=worker.system_prompt,
        tools=worker.tools,
        on_tool_call=print_tool_call,
        max_turns=worker.max_turns,
    )
    print_step_summary(worker.name, result)
    return result


async def run_researcher(question: str) -> None:
    """Run only the Researcher and print its notes."""
    result = await run_step(RESEARCHER, question, {})
    print(f"\n{DIVIDER}\n{result['text']}")


async def run_chain(question: str, verbose: bool) -> None:
    """Run Researcher → Writer → Reviewer by hand, passing each output to the next step."""
    outputs: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    for worker in WORKERS.values():
        result = await run_step(worker, question, outputs)
        outputs[worker.name] = result["text"]
        results.append(result)
        if verbose:
            print(f"\n--- {worker.name} output ---\n{result['text']}")

    print_totals(results)
    print(f"\n{DIVIDER}\nFINAL ANSWER\n{DIVIDER}\n{results[-1]['text']}")


async def check_no_tools() -> bool:
    """Run a tiny session with tools=[] and check that it really has no tools."""
    result = await run_agent(
        prompt="Say OK.",
        system_prompt="Reply with one word.",
        tools=[],
        max_turns=1,
    )
    print_step_summary("tools=[] check", result)
    if result["session_tools"]:
        print(f"FAIL: tools=[] still gives tools: {result['session_tools']}")
        return False
    print("PASS: tools=[] gives no tools")
    return True


def main() -> None:
    """Parse arguments and run the tools=[] check, the full chain, or the Researcher."""
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow "—", emojis, web text
    parser = argparse.ArgumentParser(description="Run workers from the terminal.")
    parser.add_argument("question", nargs="?", help="the question to answer")
    parser.add_argument("--chain", action="store_true", help="run Researcher → Writer → Reviewer")
    parser.add_argument("--verbose", action="store_true", help="with --chain: print every step's output")
    parser.add_argument("--check-tools", action="store_true", help="check that tools=[] gives no tools")
    args = parser.parse_args()

    try:
        if args.check_tools:
            ok = asyncio.run(check_no_tools())
            sys.exit(0 if ok else 1)
        if not args.question:
            parser.error("give a question, or use --check-tools")
        if args.chain:
            asyncio.run(run_chain(args.question, args.verbose))
        else:
            asyncio.run(run_researcher(args.question))
    except AgentError as error:
        print(f"❌ {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
