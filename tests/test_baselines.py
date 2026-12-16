import unittest
from unittest.mock import patch

from agents.utils import Gemini
from baselines import compare


class Baselines(unittest.TestCase):
    def setUp(self):
        self.report = {
            "artifacts": {
                "person": "p",
                "cloth": "c",
                "selected": "best",
                "catvton": "a",
                "oot": "b",
            },
            "refinement": {
                "s1_image": "fast",
                "final_image": "slow",
                "mode": "always",
                "intent": "",
                "budget": 1,
                "status": "accepted",
                "api_calls": {"vlm": 1, "llm": 1},
            },
            "models": {"vlm": "v", "llm": "l"},
        }
        self.api = Gemini("v", "l")

    def test_selection_and_gate(self):
        with patch.object(
            self.api,
            "ask",
            side_effect=[{"choice": "B"}, {"needs_fix": True}, {"needs_fix": "false"}],
        ):
            self.assertEqual(compare("best_of_two", self.report, self.api)["image"], "b")
            self.assertEqual(compare("gate", self.report, self.api)["replayed_api_calls"], 2)
            with self.assertRaises(ValueError):
                compare("gate", self.report, self.api)

    def test_deco_best_of_two(self):
        self.report["inputs"] = {"primary_model": "decovton"}
        paths = self.report["artifacts"]
        paths["decovton"] = paths.pop("catvton")
        with patch.object(self.api, "ask", return_value={"choice": "A"}) as ask:
            result = compare("best_of_two", self.report, self.api)
            self.assertEqual(ask.call_args.args[-1], ["p", "c", "a", "b"])
            self.assertEqual(result["choice"], "decovton")
            self.assertEqual(result["image"], "a")

    def test_independent_judge(self):
        with self.assertRaises(ValueError):
            compare("judge_s1", self.report, self.api)
        self.api.models["vlm"] = "judge"
        with patch.object(self.api, "ask", return_value={"hand_error": False, "needs_fix": True}):
            self.assertTrue(compare("judge_s1", self.report, self.api)["needs_fix"])

    def test_one_step(self):
        with patch("baselines.edit_image", return_value="edited") as edit:
            self.assertEqual(
                compare("one_step", self.report, self.api, "result")["image"], "edited"
            )
            self.assertEqual(edit.call_args.args[0], "best")
