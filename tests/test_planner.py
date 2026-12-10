"""Offline tests for planner.py: JSON parsing, plan validation, retry and fallback."""

import asyncio
import unittest
from unittest.mock import patch

import planner
from planner import PlanError, make_plan, parse_plan_json, validate_plan
from sdk_helper import AgentError
from tests.fakes import ScriptedAgent, ok, plan_json


class ParsePlanJsonTest(unittest.TestCase):
    def test_plain_json(self) -> None:
        self.assertEqual(parse_plan_json('{"intent": "task"}'), {"intent": "task"})

    def test_json_in_fences(self) -> None:
        text = '```json\n{"intent": "task", "steps": ["writer"]}\n```'
        self.assertEqual(parse_plan_json(text)["steps"], ["writer"])

    def test_json_with_text_around_it(self) -> None:
        text = 'Here is the plan: {"intent": "chitchat"} Hope that helps!'
        self.assertEqual(parse_plan_json(text), {"intent": "chitchat"})

    def test_invalid_json_raises(self) -> None:
        with self.assertRaises(PlanError):
            parse_plan_json("I think we should research this.")

    def test_json_list_is_not_a_plan(self) -> None:
        with self.assertRaises(PlanError):
            parse_plan_json('["researcher", "writer"]')


class ValidatePlanTest(unittest.TestCase):
    def plan(self, steps: object, intent: str = "task", direct_reply: str = "") -> dict:
        return {"intent": intent, "steps": steps, "reason": " why ", "direct_reply": direct_reply}

    def test_valid_task(self) -> None:
        result = validate_plan(self.plan(["researcher", "writer", "reviewer"]))
        self.assertEqual(result, ("task", ["researcher", "writer", "reviewer"], "why", ""))

    def test_steps_are_put_back_in_the_fixed_order(self) -> None:
        _, steps, _, _ = validate_plan(self.plan(["reviewer", "writer", "researcher"]))
        self.assertEqual(steps, ["researcher", "writer", "reviewer"])

    def test_steps_may_be_dropped(self) -> None:
        _, steps, _, _ = validate_plan(self.plan(["writer"]))
        self.assertEqual(steps, ["writer"])

    def test_valid_chitchat(self) -> None:
        intent, steps, _, reply = validate_plan(self.plan([], "chitchat", "Hi there!"))
        self.assertEqual((intent, steps, reply), ("chitchat", [], "Hi there!"))

    def test_invalid_plans_raise(self) -> None:
        cases = {
            "unknown worker": self.plan(["researcher", "translator"]),
            "duplicate step": self.plan(["writer", "writer"]),
            "bad intent": self.plan(["writer"], intent="question"),
            "steps not a list": self.plan("researcher"),
            "task with no steps": self.plan([]),
            "chitchat with steps": self.plan(["writer"], "chitchat", "Hi!"),
            "chitchat without reply": self.plan([], "chitchat", ""),
            "reviewer without writer": self.plan(["researcher", "reviewer"]),
        }
        for name, data in cases.items():
            with self.subTest(name), self.assertRaises(PlanError):
                validate_plan(data)


class MakePlanTest(unittest.IsolatedAsyncioTestCase):
    async def plan_with(self, replies: list) -> tuple[planner.Plan, ScriptedAgent]:
        """Run make_plan with scripted planner replies."""
        agent = ScriptedAgent({"planner": replies})
        with patch.object(planner, "run_agent", agent):
            return await make_plan("Compare A and B"), agent

    async def test_valid_plan_on_first_attempt(self) -> None:
        plan, _ = await self.plan_with([ok(plan_json(["researcher", "writer", "reviewer"]))])
        self.assertEqual(plan.steps, ["researcher", "writer", "reviewer"])
        self.assertEqual((plan.attempts, plan.used_fallback, plan.error), (1, False, None))

    async def test_retry_sends_the_error_back(self) -> None:
        plan, agent = await self.plan_with([ok("not json"), ok(plan_json(["writer"]))])
        self.assertEqual((plan.steps, plan.attempts, plan.used_fallback), (["writer"], 2, False))
        retry_prompt = agent.called("planner")[1]
        self.assertIn("not valid JSON", retry_prompt)
        self.assertIn("Compare A and B", retry_prompt)

    async def test_fallback_after_two_invalid_replies(self) -> None:
        plan, _ = await self.plan_with([ok("nope", cost=0.01), ok(plan_json(["poet"]), cost=0.02)])
        self.assertTrue(plan.used_fallback)
        self.assertEqual(plan.steps, ["researcher", "writer", "reviewer"])
        self.assertEqual(plan.attempts, 2)
        self.assertIn("unknown workers", plan.error)
        self.assertAlmostEqual(plan.cost_usd, 0.03)

    async def test_fallback_after_agent_errors(self) -> None:
        plan, _ = await self.plan_with([AgentError("boom"), AgentError("boom again")])
        self.assertTrue(plan.used_fallback)
        self.assertEqual(plan.error, "boom again")

    async def test_fallback_after_timeouts(self) -> None:
        async def too_slow() -> dict:
            await asyncio.sleep(1)
            return ok(plan_json(["writer"]))

        with patch.object(planner, "PLANNER_TIMEOUT_S", 0.05):
            plan, _ = await self.plan_with([too_slow, too_slow])
        self.assertTrue(plan.used_fallback)
        self.assertIn("timed out", plan.reason)


if __name__ == "__main__":
    unittest.main()
