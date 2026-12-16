import unittest

from evaluate import replay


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

    def test_no_invalid_replay(self):
        with self.assertRaises(ValueError):
            replay(self.pairs, [{"low": 0.05}])
