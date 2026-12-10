"""Offline tests for orchestrator.py: citation check, run summary, and whole runs with a fake run_agent."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import orchestrator
import planner
from orchestrator import check_citations, run, run_summary
from sdk_helper import AgentError
from tests.fakes import DRAFT, FINAL, NOTES, ScriptedAgent, full_plan, ok, plan_json


class CheckCitationsTest(unittest.TestCase):
    def test_all_valid(self) -> None:
        result = check_citations(NOTES, "A [1]. B [2]. C [1].")
        self.assertEqual((result["sources"], result["citations"], result["invalid"]), (2, 3, []))
        self.assertEqual(result["summary"], "2 sources · 3 citations · all valid")

    def test_citation_without_a_source_is_flagged(self) -> None:
        result = check_citations(NOTES, "A [1]. B [7].")
        self.assertEqual(result["invalid"], [7])
        self.assertIn("invalid: [7]", result["summary"])

    def test_references_section_is_not_counted(self) -> None:
        answer = "A [1].\n\n## References\n[1] Page one — https://example.com/one\n[9] Other"
        result = check_citations(NOTES, answer)
        self.assertEqual((result["citations"], result["invalid"]), (1, []))

    def test_research_skipped(self) -> None:
        result = check_citations(None, "A haiku with no citations.")
        self.assertEqual(result["summary"], "no sources (research skipped) · 0 citations")

    def test_duplicate_urls_are_flagged(self) -> None:
        notes = "## Sources\n[1] A — https://x.com/a (read)\n[2] B — https://x.com/a (read)"
        result = check_citations(notes, "A [1] [2].")
        self.assertEqual(result["duplicate_urls"], ["https://x.com/a"])
        self.assertIn("duplicate URLs: 1", result["summary"])

    def test_notes_without_sources_heading(self) -> None:
        result = check_citations("[1] A — https://x.com/a\n[2] B — https://x.com/b", "A [2].")
        self.assertEqual((result["sources"], result["invalid"]), (2, []))


class RunSummaryTest(unittest.TestCase):
    def event(self, **changes: Any) -> dict[str, Any]:
        event = {"status": "completed", "steps_completed": 3, "steps_planned": 3,
                 "total_duration_s": 41.23, "total_cost_usd": 0.021, "failed_step": None,
                 "error": None, "citation_check": {"summary": "5 sources · 7 citations · all valid"}}
        return event | changes

    def test_completed(self) -> None:
        self.assertEqual(run_summary(self.event()),
                         "✅ Completed · 3/3 steps · 41.2 s · $0.0210 · 5 sources · 7 citations · all valid")

    def test_failed_at_a_step(self) -> None:
        summary = run_summary(self.event(status="failed", steps_completed=1, failed_step="writer",
                                         error="timed out after 180 s", citation_check=None))
        self.assertTrue(summary.startswith("❌ Failed at writer (timed out after 180 s) · 1/3 steps"))

    def test_failed_outside_a_step(self) -> None:
        summary = run_summary(self.event(status="failed", steps_completed=0, error="cancelled",
                                         citation_check=None))
        self.assertTrue(summary.startswith("❌ Failed (cancelled) · 0/3 steps"))


class RunTest(unittest.IsolatedAsyncioTestCase):
    """Whole runs with every Claude call replaced by a ScriptedAgent; logs go to a temp dir."""

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        runs_dir = patch.object(orchestrator, "RUNS_DIR", Path(temp.name))
        runs_dir.start()
        self.addCleanup(runs_dir.stop)
        self.events: list[dict[str, Any]] = []

    async def run_with(self, script: dict[str, list[Any]]) -> tuple[orchestrator.RunState, ScriptedAgent]:
        """Run one question with scripted replies for the planner and the workers."""
        agent = ScriptedAgent(script)
        with patch.object(orchestrator, "run_agent", agent), patch.object(planner, "run_agent", agent):
            state = await run("Compare A and B", self.events.append)
        return state, agent

    def types(self) -> list[str]:
        return [e["type"] for e in self.events]

    def assert_run_done_and_saved(self, state: orchestrator.RunState) -> dict[str, Any]:
        """run_done is the last event and the log file holds the same state."""
        self.assertEqual(self.events[-1]["type"], "run_done")
        self.assertEqual(self.events[-1]["status"], state.status)
        saved = json.loads(Path(state.log_path).read_text(encoding="utf-8"))
        self.assertEqual(saved["run_id"], state.run_id)
        self.assertEqual(saved["events"][-1]["type"], "run_done")
        return saved

    async def test_happy_path(self) -> None:
        state, agent = await self.run_with(full_plan())

        self.assertEqual(self.types(), [
            "run_started", "plan_created",
            "step_started", "step_done", "step_started", "step_done", "step_started", "step_done",
            "run_done",
        ])
        self.assertEqual(state.status, "completed")
        self.assertEqual((state.final_answer, state.final_answer_from), (FINAL, "reviewer"))
        self.assertIn(NOTES.strip(), agent.called("writer")[0])     # writer gets the notes
        self.assertIn(DRAFT.strip(), agent.called("reviewer")[0])   # reviewer gets the draft
        self.assertAlmostEqual(state.total_cost_usd, 0.004)         # planner + 3 steps
        self.assertEqual(state.citation_check["summary"], "2 sources · 2 citations · all valid")
        self.assert_run_done_and_saved(state)

    async def test_chitchat_runs_no_workers(self) -> None:
        reply = plan_json([], intent="chitchat", direct_reply="Hello! Ask me anything.")
        state, agent = await self.run_with({"planner": [ok(reply)]})

        self.assertEqual(self.types(), ["run_started", "plan_created", "run_done"])
        self.assertEqual((state.status, state.final_answer), ("completed", "Hello! Ask me anything."))
        self.assertEqual([name for name, _ in agent.calls], ["planner"])

    async def test_failed_attempt_is_retried(self) -> None:
        script = full_plan()
        script["researcher"].insert(0, AgentError("network hiccup"))
        state, _ = await self.run_with(script)

        failed = [e for e in self.events if e["type"] == "step_failed"]
        self.assertEqual(len(failed), 1)
        self.assertEqual((failed[0]["error"], failed[0]["will_retry"]), ("network hiccup", True))
        self.assertEqual(state.status, "completed")
        self.assertEqual(state.steps[0].attempts, 2)

    async def test_step_fails_after_retry(self) -> None:
        script = full_plan()
        script["researcher"] = [AgentError("first"), AgentError("second")]
        state, agent = await self.run_with(script)

        failed = [e for e in self.events if e["type"] == "step_failed"]
        self.assertEqual([e["will_retry"] for e in failed], [True, False])
        self.assertEqual((state.status, state.failed_step, state.error), ("failed", "researcher", "second"))
        self.assertTrue(state.final_answer.startswith("❌"))
        self.assertEqual(agent.called("writer"), [])  # the run stops at the failed step
        self.assertEqual(self.events[-1]["steps_completed"], 0)
        self.assert_run_done_and_saved(state)

    async def test_step_timeout(self) -> None:
        async def too_slow() -> dict[str, Any]:
            await asyncio.sleep(1)
            return ok(NOTES)

        script = full_plan()
        script["researcher"] = [too_slow, too_slow]
        with patch.object(orchestrator, "STEP_TIMEOUT_S", 0.05):
            state, _ = await self.run_with(script)

        self.assertEqual(state.status, "failed")
        self.assertEqual(state.error, "timed out after 0.05 s")

    async def test_reviewer_failure_gives_labelled_partial_answer(self) -> None:
        script = full_plan()
        script["reviewer"] = [AgentError("overloaded"), AgentError("overloaded")]
        state, _ = await self.run_with(script)

        self.assertEqual((state.status, state.failed_step), ("failed", "reviewer"))
        self.assertEqual(state.final_answer_from, "writer")
        self.assertIn("Reviewer failed (overloaded)", state.final_answer)
        self.assertIn("Showing the unreviewed draft from writer", state.final_answer)
        self.assertTrue(state.final_answer.endswith(DRAFT))
        self.assertIsNotNone(state.citation_check)  # checked on the draft
        self.assertEqual(self.events[-1]["steps_completed"], 2)

    async def test_unexpected_error_still_ends_the_run(self) -> None:
        async def broken_planner(question: str) -> None:
            raise RuntimeError("planner exploded")

        with patch.object(orchestrator, "make_plan", broken_planner):
            state, _ = await self.run_with({})

        self.assertEqual(self.types(), ["run_started", "run_done"])
        self.assertEqual(state.status, "failed")
        self.assertEqual(state.error, "Unexpected error: RuntimeError: planner exploded")
        saved = self.assert_run_done_and_saved(state)
        self.assertEqual(saved["status"], "failed")


if __name__ == "__main__":
    unittest.main()
