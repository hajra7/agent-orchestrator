"""The only module that talks to the Claude Agent SDK.

Every Claude call in this project goes through `run_agent()`.
"""

import os
import sys
from collections.abc import Callable
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ToolUseBlock,
)
from dotenv import load_dotenv

load_dotenv()  # puts ANTHROPIC_API_KEY and CLAUDE_MODEL into os.environ

DEFAULT_MODEL = "claude-haiku-5-5"

# Known, harmless CLI stderr messages we hide. Everything else is still shown.
HIDDEN_STDERR = ("claude.ai connectors are disabled because ANTHROPIC_API_KEY",)

ToolCallback = Callable[[str, dict[str, Any]], None]


class AgentError(Exception):
    """Raised when an agent session ends with an error."""


def model_name() -> str:
    """The Claude model every session uses (CLAUDE_MODEL, or the default)."""
    return os.getenv("CLAUDE_MODEL", DEFAULT_MODEL)


def _forward_stderr(line: str) -> None:
    """Print one stderr line from the CLI, unless it is a known harmless message."""
    if not any(message in line for message in HIDDEN_STDERR):
        print(line, file=sys.stderr, flush=True)


def _build_options(system_prompt: str, tools: list[str], max_turns: int) -> ClaudeAgentOptions:
    """Build isolated session options: only the given tools, no local settings."""
    return ClaudeAgentOptions(
        system_prompt=system_prompt,
        tools=tools,
        allowed_tools=tools,
        setting_sources=[],
        permission_mode="dontAsk",
        max_turns=max_turns,
        model=model_name(),
        stderr=_forward_stderr,
    )


def _sum_tokens(model_usage: dict[str, Any] | None) -> tuple[int, int]:
    """Return (input_tokens, output_tokens) summed over all models.

    Input tokens include cache reads and cache writes.
    """
    input_tokens = output_tokens = 0
    for usage in (model_usage or {}).values():
        input_tokens += (
            usage.get("inputTokens", 0)
            + usage.get("cacheReadInputTokens", 0)
            + usage.get("cacheCreationInputTokens", 0)
        )
        output_tokens += usage.get("outputTokens", 0)
    return input_tokens, output_tokens


def _error_text(result: ResultMessage) -> str:
    """Make a short, readable error message from a failed result."""
    details = "; ".join(result.errors or []) or result.result or "no details"
    return f"Agent failed ({result.subtype}): {details}"


async def run_agent(
    prompt: str,
    system_prompt: str,
    tools: list[str],
    on_tool_call: ToolCallback | None = None,
    max_turns: int = 10,
) -> dict[str, Any]:
    """Run one Claude Agent SDK session and return its text, cost and usage.

    Returns a dict with: text, cost_usd, input_tokens, output_tokens,
    tool_calls, duration_ms, session_tools (the tools listed in the init message).
    """
    options = _build_options(system_prompt, tools, max_turns)
    session_tools: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    last_text = ""
    result: ResultMessage | None = None

    async with ClaudeSDKClient(options=options) as client:
        await client.query(prompt)
        async for msg in client.receive_response():
            if isinstance(msg, SystemMessage) and msg.subtype == "init":
                session_tools = list(msg.data.get("tools", []))
            elif isinstance(msg, AssistantMessage):
                last_text = _handle_assistant(msg, tool_calls, on_tool_call) or last_text
            elif isinstance(msg, ResultMessage):
                result = msg

    if result is None:
        raise AgentError("Agent session ended without a result message.")
    if result.is_error:
        raise AgentError(_error_text(result))

    input_tokens, output_tokens = _sum_tokens(result.model_usage)
    return {
        "text": result.result or last_text,
        "cost_usd": result.total_cost_usd or 0.0,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "tool_calls": tool_calls,
        "duration_ms": result.duration_ms,
        "session_tools": session_tools,
    }


def _handle_assistant(
    msg: AssistantMessage,
    tool_calls: list[dict[str, Any]],
    on_tool_call: ToolCallback | None,
) -> str:
    """Record tool calls from one assistant message and return its text."""
    texts: list[str] = []
    for block in msg.content:
        if isinstance(block, TextBlock):
            texts.append(block.text)
        elif isinstance(block, ToolUseBlock):
            tool_calls.append({"name": block.name, "input": block.input})
            if on_tool_call:
                on_tool_call(block.name, block.input)
    return "\n".join(texts)
