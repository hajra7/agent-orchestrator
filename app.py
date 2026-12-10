"""Streamlit chat UI: ask a question, watch the orchestration live, then inspect the trace.

Run with:  streamlit run app.py

Streamlit reruns this whole script on every click, so everything that must survive
a rerun lives in st.session_state:
- messages: the chat history (display only; the orchestrator never sees it)
- active:   the run in progress (thread + event queue), so a rerun can reattach to it
"""

import asyncio
import json
import queue
import threading
import time
from dataclasses import asdict
from typing import Any

import streamlit as st

import orchestrator
from orchestrator import RUNS_DIR, run_summary
from sdk_helper import model_name
from workers import WORKERS

Run = dict[str, Any]    # a finished run: asdict(RunState), same as runs/<run_id>.json
Event = dict[str, Any]

STAGES = ["planner", *WORKERS]
ICONS = {"pending": "⬜", "running": "⏳", "done": "✅", "failed": "❌"}
POLL_S = 0.2
RECENT_RUNS = 5
TOOL_INPUT_CHARS = 120


def _short(text: str, limit: int) -> str:
    """Return text on one line, cut to `limit` characters."""
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= limit else one_line[:limit] + "…"


# --- Pipeline view ----------------------------------------------------------

def update_stages(stages: dict[str, str], event: Event) -> None:
    """Move pipeline stages forward for one event (pending/running/done/failed/skipped)."""
    kind = event["type"]
    if kind == "run_started":
        stages["planner"] = "running"
    elif kind == "plan_created":
        stages["planner"] = "done"
        for name in WORKERS:
            if name not in event["steps"]:
                stages[name] = "skipped"
    elif kind == "step_started":
        stages[event["worker"]] = "running"
    elif kind == "step_done":
        stages[event["worker"]] = "done"
    elif kind == "step_failed" and not event["will_retry"]:
        stages[event["worker"]] = "failed"
    elif kind == "run_done" and stages["planner"] == "running":
        stages["planner"] = "failed"


def stages_from_events(events: list[Event]) -> dict[str, str]:
    """Rebuild the pipeline state by replaying events."""
    stages = dict.fromkeys(STAGES, "pending")
    for event in events:
        update_stages(stages, event)
    return stages


def pipeline_markdown(stages: dict[str, str]) -> str:
    """E.g. 'Planner ✅ → Researcher ✅ → Writer ⏳ → Reviewer ⬜'; skipped stages are greyed out."""
    parts = []
    for name, status in stages.items():
        label = name.capitalize()
        parts.append(f":gray[~~{label}~~]" if status == "skipped" else f"{label} {ICONS[status]}")
    return " → ".join(parts)


# --- Live status ------------------------------------------------------------

def event_line(event: Event) -> str | None:
    """One short line per event for the live status box (None = don't show)."""
    kind, worker = event["type"], event.get("worker", "").capitalize()
    if kind == "plan_created":
        steps = " → ".join(event["steps"]) or "direct reply"
        return f"📋 **Plan:** {steps}. _{event['reason']}_"
    if kind == "step_started":
        return f"▶ **{worker}** started (attempt {event['attempt']})"
    if kind == "tool_called":
        return f"🔧 {event['tool']} `{_short(json.dumps(event['input'], ensure_ascii=False), TOOL_INPUT_CHARS)}`"
    if kind == "step_done":
        return f"✅ **{worker}** done · {event['duration_s']:.1f} s · ${event['cost_usd']:.4f}"
    if kind == "step_failed":
        next_action = "retrying" if event["will_retry"] else "giving up"
        return f"⚠ **{worker}** failed: {event['error']} → {next_action}"
    return None


def live_label(events: list[Event]) -> str:
    """Status-box label from the latest event, e.g. 'Researcher running… 2 tool calls'."""
    if not events:
        return "Starting…"
    last = events[-1]
    kind, worker = last["type"], last.get("worker", "").capitalize()
    if kind == "run_started":
        return "Planning…"
    if kind == "plan_created":
        return "Plan ready"
    if kind in ("step_started", "tool_called"):
        started = max(i for i, e in enumerate(events) if e["type"] == "step_started")
        attempt = events[started]["attempt"]
        calls = sum(e["type"] == "tool_called" for e in events[started:])
        verb = "running…" if attempt == 1 else f"retrying (attempt {attempt})…"
        return f"{worker} {verb}" + (f" {calls} tool calls" if calls else "")
    if kind == "step_done":
        return f"{worker} done {last['duration_s']:.1f} s · ${last['cost_usd']:.4f}"
    if kind == "step_failed":
        return f"{worker} failed: {last['error']}"
    return "Finishing…"


def start_run(question: str) -> dict[str, Any]:
    """Start the orchestrator in a background thread; its events go into a queue."""
    events: queue.Queue = queue.Queue()

    def target() -> None:
        try:
            state = asyncio.run(orchestrator.run(question, events.put))
            events.put({"type": "_result", "run": asdict(state)})
        except BaseException as exc:  # never leave the UI waiting
            events.put({"type": "_crash", "error": f"{type(exc).__name__}: {exc}"})

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return {"question": question, "thread": thread, "queue": events, "events": [],
            "started": time.monotonic(), "result": None}


def _crash_run(active: dict[str, Any], error: str) -> Run:
    """Build a failed run (with a run_done event) when the background thread crashed."""
    answer = f"❌ App error: {error}"
    done = {"type": "run_done", "status": "failed", "steps_completed": 0, "steps_planned": 0,
            "total_duration_s": round(time.monotonic() - active["started"], 2), "total_cost_usd": 0.0,
            "citation_check": None, "final_answer": answer, "failed_step": None, "error": error}
    return {"run_id": f"crash-{int(time.time())}", "question": active["question"], "plan": None,
            "steps": [], "events": [*active["events"], done], "status": "failed",
            "final_answer": answer, "final_answer_from": None, "total_cost_usd": 0.0}


def _next_item(active: dict[str, Any]) -> Event | None:
    """Take the next item from the queue and store it in `active` BEFORE any st.* call.

    If Streamlit stops this script for a rerun, nothing is lost: the next script
    run replays active["events"] and keeps reading the same queue.
    """
    try:
        item = active["queue"].get(timeout=POLL_S)
    except queue.Empty:
        if not active["thread"].is_alive() and active["queue"].empty():
            active["result"] = _crash_run(active, "the run stopped without a result")
        return None
    if item["type"] == "_result":
        active["result"] = item["run"]
    elif item["type"] == "_crash":
        active["result"] = _crash_run(active, item["error"])
    else:
        active["events"].append(item)
        return item
    return None


def follow_run(active: dict[str, Any]) -> Run:
    """Show the run live in a status box until it finishes; return the finished run."""
    pipeline = st.empty()  # above the box, so it is visible without a click
    with st.status("Starting…", expanded=True) as box:
        for event in active["events"]:  # replay what happened before a rerun
            if line := event_line(event):
                st.markdown(line)
        while active["result"] is None:
            event = _next_item(active)
            if event and (line := event_line(event)):
                st.markdown(line)
            elapsed = time.monotonic() - active["started"]
            pipeline.markdown(pipeline_markdown(stages_from_events(active["events"])))
            # Re-send expanded=True: an update without it lets the box collapse.
            box.update(label=f"{live_label(active['events'])} · {elapsed:.0f} s", expanded=True)
        run = active["result"]
        state = "complete" if run["status"] == "completed" else "error"
        box.update(label=run_summary(run["events"][-1]), state=state, expanded=False)
    return run


# --- Answer + trace ---------------------------------------------------------

def render_plan(plan: dict[str, Any]) -> None:
    """The plan and the planner's reason."""
    steps = " → ".join(plan["steps"]) or "no workers (direct reply)"
    fallback = " · ⚠ fallback plan" if plan["used_fallback"] else ""
    st.markdown(
        f"**Plan**\n"
        f"- Steps: {steps}\n"
        f"- Intent: `{plan['intent']}`\n"
        f"- Reason: {plan['reason']}\n"
        f"- Planner: {plan['attempts']} attempt(s) · ${plan['cost_usd']:.4f}{fallback}"
    )


def render_steps(steps: list[dict[str, Any]]) -> None:
    """Step table, then each step's input and output (the data passed between workers)."""
    st.markdown("**Steps**")
    st.dataframe(
        [{"step": s["step"], "worker": s["worker"], "status": s["status"],
          "attempts": s["attempts"], "duration (s)": s["duration_s"],
          "tool calls": len(s["tool_calls"]), "cost ($)": round(s["cost_usd"], 4)} for s in steps],
        hide_index=True,
    )
    st.markdown("**Step inputs and outputs**")
    tabs = st.tabs([f"{s['step']} · {s['worker']}" for s in steps])
    for tab, step in zip(tabs, steps):
        with tab:
            if step["error"]:
                st.error(step["error"])
            st.caption("Input (prompt sent to the worker)")
            st.code(step["input"], language=None, wrap_lines=True, height=250)
            st.caption("Output")
            with st.container(height=350, border=True):
                st.markdown(step["output"] or "_(no output)_")


def render_tool_calls(events: list[Event]) -> None:
    """All tool calls, from the events (so calls from failed attempts are included)."""
    rows = [{"step": e["step"], "worker": e["worker"], "tool": e["tool"],
             "input": _short(json.dumps(e["input"], ensure_ascii=False), 200)}
            for e in events if e["type"] == "tool_called"]
    if rows:
        st.markdown("**Tool calls**")
        st.dataframe(rows, hide_index=True)


def render_trace(run: Run, key: str) -> None:
    """The orchestration trace: pipeline, plan, steps, tool calls, raw events + download."""
    st.markdown(pipeline_markdown(stages_from_events(run["events"])))
    if run.get("plan"):
        render_plan(run["plan"])
    if run.get("steps"):
        render_steps(run["steps"])
    render_tool_calls(run["events"])
    st.markdown("**Raw event log**")
    st.json(run["events"], expanded=False)
    st.download_button(
        "Download run log",
        data=json.dumps(run, indent=2, ensure_ascii=False),
        file_name=f"{run['run_id']}.json",
        mime="application/json",
        key=f"download-{key}",
        on_click="ignore",  # no rerun needed for a download
    )


def render_answer(run: Run, key: str) -> None:
    """Final answer (styled by outcome), the one-line run summary, and the trace expander.

    `key` must be unique per chat message (used for the download button's widget key).
    """
    answer = run.get("final_answer") or "_(no answer)_"
    if run["status"] == "completed":
        st.markdown(answer)
    elif run.get("final_answer_from"):
        st.warning(answer)  # failed, but with a partial result
    else:
        st.error(answer)    # failed with no result
    st.caption(run_summary(run["events"][-1]))
    with st.expander("Orchestration trace"):
        render_trace(run, key)


# --- Sidebar ----------------------------------------------------------------

def recent_runs(limit: int = RECENT_RUNS) -> list[Run]:
    """The newest saved run logs (file names start with a timestamp)."""
    runs = []
    for path in sorted(RUNS_DIR.glob("*.json"), reverse=True)[:limit]:
        try:
            runs.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return runs


def render_sidebar(busy: bool) -> None:
    """Model, session cost, New chat, and the last saved runs."""
    with st.sidebar:
        st.header("Research & Write")
        st.markdown(f"**Model:** `{model_name()}`")
        cost = sum(m["run"]["total_cost_usd"] for m in st.session_state.messages if m["run"])
        st.markdown(f"**Session cost:** ${cost:.4f}")
        if st.button("New chat", disabled=busy):
            st.session_state.messages = []
            st.rerun()
        st.subheader(f"Last {RECENT_RUNS} runs")
        for run in recent_runs():
            icon = "✅" if run["status"] == "completed" else "❌"
            st.caption(f"{icon} {_short(run['question'], 40)} · "
                       f"${run['total_cost_usd']:.4f} · {run['total_duration_s']:.0f} s")


# --- Main -------------------------------------------------------------------

def main() -> None:
    """Render the chat; start a run on submit; follow the active run live."""
    st.set_page_config(page_title="Research & Write Assistant", page_icon="🔎")
    state = st.session_state
    state.setdefault("messages", [])
    state.setdefault("active", None)

    render_sidebar(busy=state.active is not None)
    st.title("🔎 Research & Write Assistant")

    for index, message in enumerate(state.messages):
        with st.chat_message(message["role"]):
            if message["run"]:
                render_answer(message["run"], key=str(index))
            else:
                st.markdown(message["content"])

    question = st.chat_input("Ask a question…", disabled=state.active is not None)
    if question:
        state.messages.append({"role": "user", "content": question, "run": None})
        state.active = start_run(question)
        st.rerun()

    if state.active is not None:
        with st.chat_message("assistant"):
            run = follow_run(state.active)
        state.messages.append({"role": "assistant", "content": run["final_answer"] or "", "run": run})
        state.active = None
        st.rerun()


if __name__ == "__main__":
    main()
