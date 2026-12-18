import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from evaluate import collect, load_pairs, replay


class Replay(unittest.TestCase):
    def setUp(self):
        self.pairs = []
        for i in range(4):
            signals = {
                "s_pose": 0.9 + i / 40,
                "delta": 0.1,
                "initial": True,
                "hand": {"max_q": 0},
                "accessories": {"ambiguous": []},
                "intent_pending": False,
            }
            item = {"id": i, "needs_fix": i < 2, "quality_s1": int(i >= 2), "quality_s2": 1}
            report = {
                "total_seconds": 10,
                "refinement": {
                    "thresholds": {},
                    "seconds": 8,
                    "s1_seconds": 2,
                    "api_calls": {"vlm": 1, "llm": 1},
                    "final_image": "slow",
                    "s1_image": "fast",
                    "iterations": [{"signals": signals}],
                },
            }
            self.pairs.append((item, report))

    def test_grid_matched_random_and_cost(self):
        rows = replay(self.pairs, [{"pose": 0.95}], bootstrap=50)
        fast, slow, oracle, adaptive, random = rows
        self.assertEqual(fast["estimated_p95_s"], 4)
        self.assertEqual(slow["api_per_image"], 2)
        self.assertEqual(adaptive["api_per_image"], 1)
        self.assertEqual(adaptive["rate"], 0.5)
        self.assertEqual(adaptive["rate"], random["rate"])
        self.assertEqual(adaptive["selected"], oracle["selected"])
        self.assertEqual(adaptive["precision"], 1)
        self.assertEqual(adaptive["recall"], 1)
        self.assertEqual(adaptive["quality_ci95"], [1, 1])
        self.assertTrue(adaptive["pareto"])
        self.assertFalse(slow["pareto"])

    def test_replay_handles_unknown_hand_and_threshold_boundary(self):
        for (_, report), q in zip(self.pairs, (None, 0.45, 0.48, 1.0)):
            report["refinement"]["iterations"][0]["signals"]["hand"]["max_q"] = q
        rows = replay(self.pairs, [{"pose": 0, "hand": 0.45}])
        adaptive = next(row for row in rows if row["policy"] == "adaptive")
        self.assertEqual([item["s2"] for item in adaptive["selected"]], [False, False, True, True])

    def test_collect_current_and_legacy_manifests(self):
        sample = {"id": "s", "person": "p", "cloth": "c", "oot": "b"}
        result = {"artifacts": {"session_dir": "out"}, "refinement": {"status": "accepted"}}
        with patch("app.run_workflow", return_value=result) as run:
            for model in ("decovton", "catvton"):
                list(collect([sample | {model: "a"}], "out"))
                self.assertEqual(run.call_args.kwargs["primary_model"], model)
                self.assertEqual(run.call_args.kwargs["candidates"], ("a", "b"))
            for extra in ({}, {"catvton": "a", "decovton": "a"}):
                with self.assertRaises(ValueError):
                    list(collect([sample | extra], "out"))
            self.assertEqual(run.call_count, 2)

    def test_replay_rejects_mixed_generators(self):
        with TemporaryDirectory() as tmp:
            rows = []
            for idx, inputs in enumerate(
                [{}, {"primary_model": "catvton"}, {"primary_model": "decovton"}]
            ):
                path = Path(tmp) / f"{idx}.json"
                path.write_text(
                    json.dumps(
                        {
                            "inputs": inputs,
                            "models": {},
                            "tryon": {"reused": True},
                            "refinement": {
                                "mode": "always",
                                "budget": 1,
                                "s2_rounds": 1,
                                "intent": "",
                                "status": "accepted",
                                "thresholds": {},
                            },
                        }
                    )
                )
                rows.append({"id": idx, "report": str(path)})
            self.assertEqual(len(load_pairs(rows[:2])), 2)
            with self.assertRaises(ValueError):
                load_pairs(rows)

    def test_no_invalid_replay(self):
        with self.assertRaises(ValueError):
            replay(self.pairs, [{"low": 0.05}])
