"""Run the Researcher from the terminal (Phase 1).

Usage:
    python cli.py "Your question"
    python cli.py --check-tools      # checks that tools=[] gives a session with no tools
"""

import argparse
import asyncio
import json
import sys
from typing import Any

from sdk_helper import AgentError, run_agent
from workers import RESEARCHER

MAX_INPUT_CHARS = 120


def print_tool_call(name: str, tool_input: dict[str, Any]) -> None:
    """Print one tool call as soon as it happens."""
    text = json.dumps(tool_input, ensure_ascii=False)
    if len(text) > MAX_INPUT_CHARS:
        text = text[:MAX_INPUT_CHARS] + "…"
    print(f"  🔧 {name} {text}", flush=True)


def print_step_summary(name: str, result: dict[str, Any]) -> None:
    """Print the session's tool list, then duration, cost, tokens and tool-call count."""
    print(f"\n[{name}] tools in init message: {result['session_tools']}")
    print(
        f"[{name}] {result['duration_ms'] / 1000:.1f} s"
        f" · ${result['cost_usd']:.6f}"
        f" · {result['input_tokens']} in / {result['output_tokens']} out tokens"
        f" · {len(result['tool_calls'])} tool calls"
    )


async def run_researcher(question: str) -> None:
    """Run the Researcher on one question and print everything it did."""
    print(f"▶ {RESEARCHER.name} running… (tools: {RESEARCHER.tools})", flush=True)
    result = await run_agent(
        prompt=RESEARCHER.build_prompt(question, {}),
        system_prompt=RESEARCHER.system_prompt,
        tools=RESEARCHER.tools,
        on_tool_call=print_tool_call,
        max_turns=RESEARCHER.max_turns,
    )
    print_step_summary(RESEARCHER.name, result)
    print("\n" + "=" * 60 + "\n" + result["text"])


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
    """Parse arguments and run the Researcher or the tools=[] check."""
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow "—", emojis, web text
    parser = argparse.ArgumentParser(description="Run the Researcher from the terminal.")
    parser.add_argument("question", nargs="?", help="the question to research")
    parser.add_argument("--check-tools", action="store_true", help="check that tools=[] gives no tools")
    args = parser.parse_args()

    try:
        if args.check_tools:
            ok = asyncio.run(check_no_tools())
            sys.exit(0 if ok else 1)
        if not args.question:
            parser.error("give a question, or use --check-tools")
        asyncio.run(run_researcher(args.question))
    except AgentError as error:
        print(f"❌ {error}")
        sys.exit(1)


if __name__ == "__main__":
    main()
