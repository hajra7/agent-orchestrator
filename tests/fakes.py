"""Test helpers: a scripted fake for sdk_helper.run_agent, so tests make no Claude calls."""

import json
from typing import Any

from planner import PLANNER_SYSTEM_PROMPT
from workers import WORKERS

# The system prompt tells the fake which agent is being called.
AGENT_BY_PROMPT = {PLANNER_SYSTEM_PROMPT: "planner"} | {w.system_prompt: n for n, w in WORKERS.items()}

NOTES = """\
- Fact one [1]
- Fact two [2]

## Sources
[1] Page one — https://example.com/one (read)
[2] Page two — https://example.com/two (search result)
"""

DRAFT = "Draft answer [1] [2].\n\n## References\n[1] Page one — https://example.com/one"
FINAL = "Final answer [1] [2].\n\nReview notes: no changes needed"


def ok(text: str, cost: float = 0.001) -> dict[str, Any]:
    """A successful run_agent result with the given text and cost."""
    return {"text": text, "cost_usd": cost, "input_tokens": 10, "output_tokens": 5,
            "tool_calls": [], "duration_ms": 100, "session_tools": []}


def plan_json(steps: list[str], intent: str = "task", direct_reply: str = "") -> str:
    """A planner reply as Claude would write it."""
    return json.dumps({"intent": intent, "steps": steps, "reason": "test plan",
                       "direct_reply": direct_reply})


def full_plan() -> dict[str, list[Any]]:
    """A script where the planner picks all three workers and every worker succeeds."""
    return {
        "planner": [ok(plan_json(["researcher", "writer", "reviewer"]))],
        "researcher": [ok(NOTES)],
        "writer": [ok(DRAFT)],
        "reviewer": [ok(FINAL)],
    }


class ScriptedAgent:
    """A fake async run_agent that plays back scripted replies per agent.

    `script` maps an agent name ("planner", "researcher", ...) to a list of replies,
    used in order. A reply is a result dict, an exception to raise, or an async
    function to await (e.g. one that sleeps, to test timeouts).
    """

    def __init__(self, script: dict[str, list[Any]]) -> None:
        self.script = {name: list(replies) for name, replies in script.items()}
        self.calls: list[tuple[str, str]] = []  # (agent name, prompt)

    def called(self, name: str) -> list[str]:
        """The prompts sent to one agent, in order."""
        return [prompt for agent, prompt in self.calls if agent == name]

    async def __call__(self, prompt: str, system_prompt: str, tools: list[str],
                       on_tool_call: Any = None, max_turns: int = 10) -> dict[str, Any]:
        name = AGENT_BY_PROMPT[system_prompt]
        self.calls.append((name, prompt))
        reply = self.script[name].pop(0)
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            return await reply()
        return reply
