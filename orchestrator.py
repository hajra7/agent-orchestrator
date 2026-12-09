"""The orchestrator: plan → run the steps in order → final answer, with events and a run log.

Hand-written on purpose: no orchestration framework and no SDK subagents.
"""

import asyncio
import json
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from planner import make_plan
from sdk_helper import run_agent
from workers import WORKERS, Worker

STEP_TIMEOUT_S = 180
MAX_ATTEMPTS = 2  # 1 try + 1 retry
RUNS_DIR = Path("runs")

EventCallback = Callable[[dict[str, Any]], None]


@dataclass
class StepResult:
    """What happened in one step (the last attempt)."""

    step: int
    worker: str
    status: str  # "done" | "failed"
    attempts: int
    input: str
    output: str | None = None
    duration_s: float = 0.0
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


@dataclass
class RunState:
    """Everything about one run. Saved as runs/<run_id>.json."""

    run_id: str
    question: str
    started_at: str
    plan: dict[str, Any] | None = None
    steps: list[StepResult] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    status: str = "running"  # "running" | "completed" | "failed"
    final_answer: str | None = None
    final_answer_from: str | None = None
    failed_step: str | None = None
    error: str | None = None
    total_duration_s: float = 0.0
    total_cost_usd: float = 0.0
    citation_check: dict[str, Any] | None = None
    log_path: str | None = None


RunResult = RunState  # the final state is the run's result


# --- Events -----------------------------------------------------------------

def _emit(state: RunState, on_event: EventCallback, start: float, type_: str, **data: Any) -> None:
    """Record an event in the state and pass it to the caller."""
    event = {"type": type_, "elapsed_s": round(time.monotonic() - start, 2), **data}
    state.events.append(event)
    on_event(event)


# --- Citation check (plain Python) -----------------------------------------

SOURCE_LINE = re.compile(r"^\s*\[(\d+)\]\s*(.*)$", re.MULTILINE)
CITATION = re.compile(r"\[(\d+)\]")
URL = re.compile(r"https?://\S+")
END_SECTIONS = re.compile(r"^##\s*(References|Sources)\b", re.MULTILINE | re.IGNORECASE)


def _sources_section(notes: str) -> str:
    """Return the text after the '## Sources' heading (or all notes if there is none)."""
    match = re.search(r"^##\s*Sources\b", notes, re.MULTILINE | re.IGNORECASE)
    return notes[match.end():] if match else notes


def check_citations(notes: str | None, answer: str) -> dict[str, Any]:
    """Compare the Researcher's numbered sources with the [n] citations in the answer."""
    source_lines = SOURCE_LINE.findall(_sources_section(notes)) if notes else []
    sources = {int(n) for n, _ in source_lines}
    urls = [m.group(0).rstrip(").,") for _, line in source_lines if (m := URL.search(line))]
    duplicate_urls = sorted({u for u in urls if urls.count(u) > 1})

    end = END_SECTIONS.search(answer)
    body = answer[:end.start()] if end else answer
    cited = [int(n) for n in CITATION.findall(body)]
    invalid = sorted(set(cited) - sources)

    if notes is None:
        summary = f"no sources (research skipped) · {len(cited)} citations"
    else:
        validity = f"invalid: {invalid}" if invalid else "all valid"
        summary = f"{len(sources)} sources · {len(cited)} citations · {validity}"
    if duplicate_urls:
        summary += f" · duplicate URLs: {len(duplicate_urls)}"
    return {
        "sources": len(sources),
        "citations": len(cited),
        "invalid": invalid,
        "duplicate_urls": duplicate_urls,
        "summary": summary,
    }


# --- Steps ------------------------------------------------------------------

def _describe_error(exc: BaseException) -> str:
    """Turn an exception into a short, readable message."""
    if isinstance(exc, asyncio.TimeoutError):
        return f"timed out after {STEP_TIMEOUT_S} s"
    return str(exc) or type(exc).__name__


async def _run_step(
    state: RunState,
    on_event: EventCallback,
    start: float,
    index: int,
    worker: Worker,
    question: str,
    outputs: dict[str, str],
) -> StepResult:
    """Run one worker with a timeout and one retry; emit events along the way."""
    prompt = worker.build_prompt(question, outputs)

    def on_tool_call(name: str, tool_input: dict[str, Any]) -> None:
        _emit(state, on_event, start, "tool_called", step=index, worker=worker.name,
              tool=name, input=tool_input)

    error = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        _emit(state, on_event, start, "step_started", step=index, worker=worker.name,
              attempt=attempt, input=prompt)
        try:
            result = await asyncio.wait_for(
                run_agent(prompt, worker.system_prompt, worker.tools, on_tool_call, worker.max_turns),
                timeout=STEP_TIMEOUT_S,
            )
        except Exception as exc:  # timeout, AgentError, or a CLI/connection error
            error = _describe_error(exc)
            _emit(state, on_event, start, "step_failed", step=index, worker=worker.name,
                  attempt=attempt, error=error, will_retry=attempt < MAX_ATTEMPTS)
            continue

        step = StepResult(
            step=index, worker=worker.name, status="done", attempts=attempt, input=prompt,
            output=result["text"], duration_s=round(result["duration_ms"] / 1000, 2),
            cost_usd=result["cost_usd"], input_tokens=result["input_tokens"],
            output_tokens=result["output_tokens"], tool_calls=result["tool_calls"],
        )
        _emit(state, on_event, start, "step_done", step=index, worker=worker.name,
              duration_s=step.duration_s, cost_usd=step.cost_usd,
              tokens={"input": step.input_tokens, "output": step.output_tokens},
              output=step.output)
        return step

    return StepResult(step=index, worker=worker.name, status="failed",
                      attempts=MAX_ATTEMPTS, input=prompt, error=error)


# --- Final answer -----------------------------------------------------------

PARTIAL_LABELS = {"researcher": "the research notes", "writer": "the unreviewed draft"}


def _last_done_step(state: RunState) -> StepResult | None:
    """Return the last step that finished successfully, if any."""
    done = [s for s in state.steps if s.status == "done"]
    return done[-1] if done else None


def _failure_answer(state: RunState) -> None:
    """On failure: show the last successful output, clearly labelled, or just the error."""
    last = _last_done_step(state)
    if last is None:
        state.final_answer = f"❌ {state.error}"
        return
    what_failed = f"{state.failed_step.capitalize()} failed" if state.failed_step else "The run failed"
    label = PARTIAL_LABELS.get(last.worker, "the output")
    state.final_answer = (
        f"⚠ {what_failed} ({state.error}). "
        f"Showing {label} from {last.worker}:\n\n{last.output}"
    )
    state.final_answer_from = last.worker


async def _execute(state: RunState, on_event: EventCallback, start: float) -> None:
    """Plan, then run the planned steps in order. Sets status and final answer."""
    plan = await make_plan(state.question)
    state.plan = asdict(plan)
    _emit(state, on_event, start, "plan_created", steps=plan.steps, intent=plan.intent,
          reason=plan.reason, used_fallback=plan.used_fallback)

    if plan.intent == "chitchat":
        state.status, state.final_answer = "completed", plan.direct_reply
        return

    outputs: dict[str, str] = {}
    for index, name in enumerate(plan.steps, start=1):
        step = await _run_step(state, on_event, start, index, WORKERS[name], state.question, outputs)
        state.steps.append(step)
        if step.status == "failed":
            state.status, state.failed_step, state.error = "failed", name, step.error
            _failure_answer(state)
            return
        outputs[name] = step.output or ""

    state.status = "completed"
    state.final_answer, state.final_answer_from = outputs[plan.steps[-1]], plan.steps[-1]


# --- Run --------------------------------------------------------------------

def run_summary(event: dict[str, Any]) -> str:
    """One-line outcome from a run_done event, e.g. '✅ Completed · 3/3 steps · 41.2 s · …'.

    Shared by the CLI and the Streamlit app.
    """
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


def _new_run_id() -> str:
    """A sortable, unique id such as 20261210-153012-ab12cd."""
    return f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def _finish(state: RunState, start: float) -> None:
    """Fill in the totals and the citation check."""
    state.total_duration_s = round(time.monotonic() - start, 2)
    planner_cost = (state.plan or {}).get("cost_usd", 0.0)
    state.total_cost_usd = planner_cost + sum(s.cost_usd for s in state.steps)
    last = _last_done_step(state)
    if last is not None:
        notes = next((s.output for s in state.steps if s.worker == "researcher" and s.status == "done"), None)
        state.citation_check = check_citations(notes, last.output or "")


def _save(state: RunState) -> None:
    """Write the full state, including all events, to runs/<run_id>.json."""
    RUNS_DIR.mkdir(exist_ok=True)
    path = RUNS_DIR / f"{state.run_id}.json"
    state.log_path = str(path)
    path.write_text(json.dumps(asdict(state), indent=2, ensure_ascii=False), encoding="utf-8")


async def run(question: str, on_event: EventCallback) -> RunResult:
    """Handle one question: plan, run the steps, and return the final state.

    run_done is always emitted and the run log is always saved, even after an
    unexpected error.
    """
    start = time.monotonic()
    state = RunState(run_id=_new_run_id(), question=question,
                     started_at=datetime.now().isoformat(timespec="seconds"))
    try:
        _emit(state, on_event, start, "run_started", run_id=state.run_id, question=question)
        await _execute(state, on_event, start)
    except Exception as exc:
        state.status, state.error = "failed", f"Unexpected error: {type(exc).__name__}: {exc}"
        _failure_answer(state)
    finally:
        if state.status == "running":  # cancelled (e.g. Ctrl+C)
            state.status, state.error = "failed", "cancelled"
            _failure_answer(state)
        _finish(state, start)
        _emit(state, on_event, start, "run_done", status=state.status,
              steps_completed=sum(s.status == "done" for s in state.steps),
              steps_planned=len((state.plan or {}).get("steps", [])),
              total_duration_s=state.total_duration_s, total_cost_usd=state.total_cost_usd,
              citation_check=state.citation_check, final_answer=state.final_answer,
              failed_step=state.failed_step, error=state.error)
        _save(state)
    return state
