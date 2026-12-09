"""The planner: one Claude call that decides which workers to run.

The planner may only DROP steps; our code always keeps the fixed order
researcher → writer → reviewer. Invalid output is retried once with the error
message, then we fall back to the default plan.
"""

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from sdk_helper import run_agent
from workers import WORKERS

PLANNER_TIMEOUT_S = 60
DEFAULT_STEPS = list(WORKERS)  # ["researcher", "writer", "reviewer"]
INTENTS = ("task", "chitchat")


class PlanError(ValueError):
    """Raised when the planner's reply is not a valid plan."""


@dataclass
class Plan:
    """The validated plan, plus how we got it."""

    intent: str
    steps: list[str]
    reason: str
    direct_reply: str
    used_fallback: bool
    attempts: int
    error: str | None
    cost_usd: float
    duration_s: float


def _build_system_prompt() -> str:
    """List the workers and describe the JSON the planner must return."""
    workers = "\n".join(f"- {w.name}: {w.description}" for w in WORKERS.values())
    return f"""\
You are the planner of a Research & Write assistant. Decide which workers should handle
the user's message. Workers always run in this fixed order:

{workers}

Reply with JSON only (no other text), in exactly this shape:
{{"intent": "task" or "chitchat", "steps": [...], "reason": "...", "direct_reply": "..."}}

Rules:
- Greetings, thanks and small talk: intent "chitchat", steps [], and a short friendly
  "direct_reply". No workers run.
- Factual questions, comparisons, recommendations, anything that needs facts:
  intent "task", steps ["researcher", "writer", "reviewer"].
- Pure writing with no facts to check (e.g. "write a haiku about rain"):
  intent "task", steps ["writer"].
- You may leave steps out, but never reorder them, and "reviewer" needs "writer".
- "reason": one short sentence explaining why you chose these steps.
- For a task, "direct_reply" is "".
"""


PLANNER_SYSTEM_PROMPT = _build_system_prompt()


def parse_plan_json(text: str) -> dict[str, Any]:
    """Parse JSON from the reply: plain JSON, JSON in ``` fences, or JSON with text around it."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`").removeprefix("json").strip()
    candidates = [cleaned]
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start:end + 1])

    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            return data
    raise PlanError(f"not valid JSON: {text[:200]!r}")


def validate_plan(data: dict[str, Any]) -> tuple[str, list[str], str, str]:
    """Check the plan and return (intent, steps in the fixed order, reason, direct_reply)."""
    intent = data.get("intent")
    steps = data.get("steps")
    reason = str(data.get("reason") or "").strip()
    direct_reply = str(data.get("direct_reply") or "").strip()

    if intent not in INTENTS:
        raise PlanError(f"intent must be one of {INTENTS}, got {intent!r}")
    if not isinstance(steps, list) or not all(isinstance(s, str) for s in steps):
        raise PlanError("steps must be a list of worker names")
    unknown = [s for s in steps if s not in WORKERS]
    if unknown:
        raise PlanError(f"unknown workers {unknown}; allowed: {DEFAULT_STEPS}")
    if len(set(steps)) != len(steps):
        raise PlanError(f"duplicate steps in {steps}")
    if intent == "task" and not steps:
        raise PlanError("a task needs at least one step")
    if intent == "chitchat" and (steps or not direct_reply):
        raise PlanError("chitchat needs steps [] and a non-empty direct_reply")
    if "reviewer" in steps and "writer" not in steps:
        raise PlanError("reviewer needs writer (there is no draft to review)")

    ordered = [name for name in WORKERS if name in steps]  # keep the fixed order
    return intent, ordered, reason, direct_reply


def _retry_prompt(question: str, bad_reply: str, error: str) -> str:
    """Build the second attempt's prompt: the question, the bad reply and the error."""
    return (
        f"User message:\n{question}\n\n"
        f"Your previous reply:\n{bad_reply}\n\n"
        f"Your reply was invalid: {error}. Reply again with only valid JSON."
    )


async def make_plan(question: str) -> Plan:
    """Ask Claude for a plan; retry once on an invalid reply, then use the default plan."""
    prompt = question
    cost_usd = duration_s = 0.0
    error = ""
    for attempt in (1, 2):
        reply = ""
        try:
            result = await asyncio.wait_for(
                run_agent(prompt, PLANNER_SYSTEM_PROMPT, tools=[], max_turns=1),
                timeout=PLANNER_TIMEOUT_S,
            )
            cost_usd += result["cost_usd"]
            duration_s += result["duration_ms"] / 1000
            reply = result["text"]
            intent, steps, reason, direct_reply = validate_plan(parse_plan_json(reply))
            return Plan(intent, steps, reason, direct_reply, False, attempt, None, cost_usd, duration_s)
        except asyncio.TimeoutError:
            error = f"planner timed out after {PLANNER_TIMEOUT_S} s"
        except Exception as exc:  # bad JSON, invalid plan, or AgentError
            error = str(exc)
        prompt = _retry_prompt(question, reply, error)

    reason = f"Default plan: planner output was invalid ({error})"
    return Plan("task", DEFAULT_STEPS, reason, "", True, 2, error, cost_usd, duration_s)
