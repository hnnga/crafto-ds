"""Pure System 1 scores and gate. No model SDKs or GPU dependencies."""

from dataclasses import asdict, dataclass
from itertools import permutations
from math import dist, isfinite, sqrt


@dataclass(frozen=True)
class Thresholds:
    # Initial settings only. Calibrate on validation data before evaluating.
    pose: float = 0.95
    delta: float = 0.005
    hand: float = 0.45
    low: float = 0.15
    high: float = 0.60
    visibility: float = 0.50

    def __post_init__(self):
        if not all(0 <= x <= 1 for x in asdict(self).values()) or self.low >= self.high:
            raise ValueError("Ngưỡng phải thuộc [0, 1] và τa thấp < τa cao.")


DEFAULT_THRESHOLDS = Thresholds()


def _normalized(pose, threshold):
    if not pose or len(pose) != 33:
        return {}
    visible = {
        i: (x, y)
        for i, (x, y, v) in enumerate(pose)
        if v >= threshold and all(map(isfinite, (x, y, v)))
    }
    if not {11, 12, 23, 24} <= visible.keys():
        return {}

    def midpoint(i, j):
        return tuple((a + b) / 2 for a, b in zip(visible[i], visible[j]))

    hip = midpoint(23, 24)
    torso = dist(hip, midpoint(11, 12))
    if torso < 1e-6:
        return {}
    return {i: ((x - hip[0]) / torso, (y - hip[1]) / torso) for i, (x, y) in visible.items()}


def compute_pose_similarity(pose_a, pose_b, threshold=0.5):
    """Cosine on the *intersection* of visible landmarks. None = insufficient evidence."""
    a, b = (_normalized(p, threshold) for p in (pose_a, pose_b))
    common = a.keys() & b.keys()
    if not common:
        return None
    pairs = [(x, y) for i in sorted(common) for x, y in zip(a[i], b[i])]
    norm = sqrt(sum(x * x for x, _ in pairs) * sum(y * y for _, y in pairs))
    return max(-1.0, min(1.0, sum(x * y for x, y in pairs) / norm)) if norm else None


def _finger_ratios(points):
    # Three phalange lengths per finger, normalized within that finger.
    for base in (1, 5, 9, 13, 17):
        lengths = [dist(points[j], points[j + 1]) for j in range(base, base + 3)]
        total = sum(lengths)
        for length in lengths:
            yield length / total if total else 0.0


def hand_signals(source, current):
    """Match by closest wrists, independent of detection order or mirrored handedness."""
    mismatch = len(source) != len(current)
    # MediaPipe configured for up to two hands. Pad missing detections explicitly.
    n = max(len(source), len(current))
    original = source + [None] * (n - len(source))
    detected = current + [None] * (n - len(current))

    def cost(order):
        return sum(dist(a["wrist"], b["wrist"]) for a, b in zip(original, order) if a and b)

    scores = []
    for a, b in zip(original, min(permutations(detected), key=cost)):
        confidence = min((h["confidence"] for h in (a, b) if h), default=0)
        deviation = 0.0
        if a and b:
            ratios = zip(_finger_ratios(a["points"]), _finger_ratios(b["points"]))
            deviation = max(abs(x - y) / max(x, y) if max(x, y) else 1.0 for x, y in ratios)
        scores.append(
            {
                "wrist": (b or a)["wrist"],
                "confidence": confidence,
                "ratio_deviation": deviation,
                "matched": bool(a and b),
                "q": max(float(mismatch), 1 - confidence, deviation),
            }
        )
    return {
        "original_count": len(source),
        "count": len(current),
        "hands": scores,
        "max_q": max((s["q"] for s in scores), default=0.0),
    }


def accessory_signals(source, current, thresholds):
    """Never paste a whole class if only some of its instances disappeared."""

    def by_label(items):
        groups = {}
        for item in items:
            if item["confidence"] >= thresholds.low:
                groups.setdefault(item["label"], []).append(item["confidence"])
        return groups

    src, dst = by_label(source), by_label(current)
    classes, missing, certain, ambiguous = {}, [], [], []
    for label in sorted(src.keys() | dst.keys()):
        a, b = src.get(label, []), dst.get(label, [])
        classes[label] = {
            "original_count": len(a),
            "count": len(b),
            "original_confidences": a,
            "confidences": b,
        }
        if len(a) > len(b):
            missing.append(label)
        if min(a + b) < thresholds.high or (b and len(a) > len(b)):
            ambiguous.append(label)
        elif a and not b:
            certain.append(label)
    return {"classes": classes, "missing": missing, "certain": certain, "ambiguous": ambiguous}


def reasons(signals, thresholds):
    """Shared by live routing and offline replay. Δ applies to initial selection only."""
    flags = []
    if signals["s_pose"] is None or signals["s_pose"] < thresholds.pose:
        flags.append("pose")
    if signals["initial"] and (signals["delta"] is None or signals["delta"] < thresholds.delta):
        flags.append("delta")
    if signals["hand"]["max_q"] > thresholds.hand:
        flags.append("hand")
    if signals["accessories"]["ambiguous"]:
        flags.append("accessory")
    if signals["intent_pending"]:
        flags.append("intent")
    return flags
