import copy
import unittest

from agents.signals import (
    Thresholds,
    accessory_signals,
    compute_pose_similarity,
    hand_signals,
    reasons,
)
from agents.tryon_agent import select_candidate


def pose():
    points = [[0.3, 0.3, 1] for _ in range(33)]
    points[23:25] = [[0.4, 0.7, 1], [0.6, 0.7, 1]]
    return points


def hand(x):
    return {"wrist": [x, 0.2], "confidence": 0.95, "points": [[x, y, 0] for y in range(21)]}


class Signals(unittest.TestCase):
    def test_pose_translation_scale_and_shared_visibility(self):
        a = pose()
        b = [[x * 0.6 + 0.1, y * 0.6 + 0.2, v] for x, y, v in a]
        b[20] = [0.99, 0.99, 0.1]
        self.assertAlmostEqual(compute_pose_similarity(a, b), 1)
        b[20][2] = 1
        self.assertLess(compute_pose_similarity(a, b), 0.95)

    def test_invalid_anchors(self):
        a = pose()
        for b in (None, [], a[:20], [[0, 0, 1]] * 33):
            self.assertIsNone(compute_pose_similarity(a, b))
        a[23][2] = 0
        self.assertIsNone(compute_pose_similarity(a, pose()))

    def test_selection_missing_and_tie(self):
        for scores, name, gap in [
            ([1, 1], "catvton", 0),
            ([0.5, 1], "ootdiffusion", 0.5),
            ([None, -0.1], "ootdiffusion", None),
            ([None, None], "catvton", None),
        ]:
            selection = select_candidate(0, 1, scores.__getitem__)
            self.assertEqual(selection["selected_model"], name)
            self.assertEqual(selection["delta"], gap)

    def test_hands(self):
        a = [hand(0.1), hand(0.9)]
        self.assertEqual(hand_signals([], [])["max_q"], 0)
        self.assertEqual(hand_signals(a, a[:1])["max_q"], 1)
        self.assertAlmostEqual(hand_signals(a, a[::-1])["max_q"], 0.05)
        b = copy.deepcopy(a)
        b[0]["confidence"] = 0.2
        self.assertAlmostEqual(hand_signals(a, b)["max_q"], 0.8)
        b = copy.deepcopy(a)
        b[0]["points"][6] = b[0]["points"][5]
        self.assertEqual(hand_signals(a, b)["max_q"], 1)

    def test_accessory_boundaries_and_duplicates(self):
        def sample(scores):
            return [{"label": "ring", "confidence": s} for s in scores]

        for a, b, certain, ambiguous in [
            ([0.6], [], True, False),
            ([0.15], [], False, True),
            ([0.14], [], False, False),
            ([0.95], [0.3], False, True),
            ([0.9, 0.9], [0.9], False, True),
            ([0.9], [0.9], False, False),
        ]:
            acc = accessory_signals(sample(a), sample(b), Thresholds())
            self.assertEqual(bool(acc["certain"]), certain)
            self.assertEqual(bool(acc["ambiguous"]), ambiguous)

    def test_gate_strict_boundaries(self):
        t = Thresholds()
        s = {
            "initial": True,
            "delta": t.delta,
            "s_pose": t.pose,
            "hand": {"max_q": t.hand},
            "accessories": {"ambiguous": []},
            "intent_pending": False,
        }
        self.assertEqual(reasons(s, t), [])
        s.update(
            delta=None,
            s_pose=None,
            hand={"max_q": 1},
            accessories={"ambiguous": ["ring"]},
            intent_pending=True,
        )
        self.assertEqual(reasons(s, t), ["pose", "delta", "hand", "accessory", "intent"])
        s.update(initial=False)
        self.assertNotIn("delta", reasons(s, t))
        with self.assertRaises(ValueError):
            Thresholds(low=0.8, high=0.5)
