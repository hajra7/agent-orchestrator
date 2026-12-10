"""Offline tests for the pipeline-view helpers in app.py (pure functions; nothing is rendered)."""

import unittest
from typing import Any

from app import event_line, live_label, pipeline_markdown, stages_from_events

PLAN_ALL = {"type": "plan_created", "steps": ["researcher", "writer", "reviewer"],
            "intent": "task", "reason": "needs facts", "used_fallback": False}


def started(worker: str, attempt: int = 1) -> dict[str, Any]:
    return {"type": "step_started", "worker": worker, "attempt": attempt, "step": 1, "input": "…"}


def done(worker: str) -> dict[str, Any]:
    return {"type": "step_done", "worker": worker, "duration_s": 4.1, "cost_usd": 0.003}


def failed(worker: str, will_retry: bool) -> dict[str, Any]:
    return {"type": "step_failed", "worker": worker, "attempt": 1, "error": "boom",
            "will_retry": will_retry}


def tool(name: str) -> dict[str, Any]:
    return {"type": "tool_called", "worker": "researcher", "step": 1, "tool": name,
            "input": {"query": "A vs B"}}


RUN_STARTED = {"type": "run_started", "run_id": "x", "question": "q"}
RUN_DONE = {"type": "run_done"}


class StagesTest(unittest.TestCase):
    def test_full_run_marks_every_stage_done(self) -> None:
        events = [RUN_STARTED, PLAN_ALL]
        for worker in ("researcher", "writer", "reviewer"):
            events += [started(worker), done(worker)]
        self.assertEqual(set(stages_from_events(events).values()), {"done"})

    def test_running_stage(self) -> None:
        stages = stages_from_events([RUN_STARTED, PLAN_ALL, started("researcher"), done("researcher"),
                                     started("writer")])
        self.assertEqual(stages, {"planner": "done", "researcher": "done",
                                  "writer": "running", "reviewer": "pending"})

    def test_dropped_steps_are_skipped(self) -> None:
        plan = PLAN_ALL | {"steps": ["writer"]}
        stages = stages_from_events([RUN_STARTED, plan])
        self.assertEqual((stages["researcher"], stages["reviewer"]), ("skipped", "skipped"))

    def test_only_the_final_failure_marks_a_stage_failed(self) -> None:
        events = [RUN_STARTED, PLAN_ALL, started("researcher"), failed("researcher", will_retry=True)]
        self.assertEqual(stages_from_events(events)["researcher"], "running")
        events += [started("researcher", 2), failed("researcher", will_retry=False)]
        self.assertEqual(stages_from_events(events)["researcher"], "failed")

    def test_run_ending_before_a_plan_fails_the_planner(self) -> None:
        self.assertEqual(stages_from_events([RUN_STARTED, RUN_DONE])["planner"], "failed")


class PipelineMarkdownTest(unittest.TestCase):
    def test_icons_and_greyed_out_stage(self) -> None:
        stages = {"planner": "done", "researcher": "skipped", "writer": "running", "reviewer": "pending"}
        self.assertEqual(pipeline_markdown(stages),
                         "Planner ✅ → :gray[~~Researcher~~] → Writer ⏳ → Reviewer ⬜")


class LiveLabelTest(unittest.TestCase):
    def test_planning(self) -> None:
        self.assertEqual(live_label([RUN_STARTED]), "Planning…")

    def test_counts_tool_calls_of_the_current_attempt(self) -> None:
        events = [RUN_STARTED, PLAN_ALL, started("researcher"), tool("WebSearch"), tool("WebFetch")]
        self.assertEqual(live_label(events), "Researcher running… 2 tool calls")

    def test_retry(self) -> None:
        events = [RUN_STARTED, PLAN_ALL, started("researcher"), tool("WebSearch"),
                  failed("researcher", will_retry=True), started("researcher", 2)]
        self.assertEqual(live_label(events), "Researcher retrying (attempt 2)…")

    def test_step_done(self) -> None:
        self.assertEqual(live_label([done("writer")]), "Writer done 4.1 s · $0.0030")


class EventLineTest(unittest.TestCase):
    def test_run_started_has_no_line(self) -> None:
        self.assertIsNone(event_line(RUN_STARTED))

    def test_tool_call_line(self) -> None:
        self.assertEqual(event_line(tool("WebSearch")), '🔧 WebSearch `{"query": "A vs B"}`')


if __name__ == "__main__":
    unittest.main()
