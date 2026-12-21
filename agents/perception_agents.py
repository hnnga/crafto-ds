"""Per-run local perception. Input and output files are immutable within a run."""

import os
from pathlib import Path

from PIL import Image, ImageChops, ImageStat

from .signals import accessory_signals, compute_pose_similarity, hand_signals
from .workers import ENVS, call

LABELS = ["ring", "necklace", "bracelet", "watch"]


def landmarks(path):
    return call("pose", {"image_path": str(Path(path).resolve())})


def _context_changed(source, current, detection):
    """A large change around a missing item may be a sleeve, collar or moved wrist."""
    if not detection["mask"]:
        return True
    x1, y1, x2, y2 = detection["bbox"]
    pad = max(4, max(x2 - x1, y2 - y1) // 2)
    region = (
        max(0, x1 - pad),
        max(0, y1 - pad),
        min(source.width, x2 + pad),
        min(source.height, y2 + pad),
    )
    with Image.open(detection["mask"]) as mask:
        context = ImageChops.invert(mask.crop(region))
    if not context.getbbox():
        return True
    diff = ImageChops.difference(source.crop(region), current.crop(region))
    return max(ImageStat.Stat(diff, context).mean) > 35


def _mask_union(detections, label):
    masks = [d["mask"] for d in detections if d["label"] == label]
    if not masks or not all(masks):
        return None
    union = None
    for path in masks:
        with Image.open(path) as mask:
            union = mask.copy() if union is None else ImageChops.lighter(union, mask)
    return union


def mask_iou(source, target, label):
    """Class union, same relative coordinates as compositing. No GT mask = unknown."""
    original = _mask_union(source, label)
    if original is None:
        return None
    current = _mask_union(target, label)
    if current is None:
        return None if any(d["label"] == label for d in target) else 0.0
    current = current.resize(original.size, Image.Resampling.NEAREST)
    intersection = ImageChops.darker(original, current).histogram()[255]
    union = ImageChops.lighter(original, current).histogram()[255]
    return intersection / union if union else None


class LocalVision:
    def __init__(self, paths, thresholds):
        self.paths = paths
        self.thresholds = thresholds
        models = Path(os.getenv("CRAFTO_MODEL_DIR", ENVS / "models"))
        self.weights = Path(
            os.getenv("ACCESSORY_MODEL_PATH", models / "yoloe-26l-seg.pt")
        ).resolve()
        self._landmarks = {}
        self._detections = {}
        self._hand_masks = {}

    def body(self, path):
        if path not in self._landmarks:
            self._landmarks[path] = landmarks(path)
        return self._landmarks[path]

    def hand_mask(self, path):
        """Use the isolated Pose environment and reuse any S1 landmarks."""
        if path not in self._hand_masks:
            mask = Path(self.paths.session_dir) / "masks" / Path(path).stem / "hands.png"
            mask.parent.mkdir(parents=True, exist_ok=True)
            self._landmarks[path] = call(
                "pose",
                {
                    "image_path": str(Path(path).resolve()),
                    "hand_mask_path": str(mask),
                    "visibility": self.thresholds.visibility,
                    "body": self._landmarks.get(path),
                },
            )
            self._hand_masks[path] = mask
        with Image.open(self._hand_masks[path]) as image:
            return image.convert("L")

    def pose_score(self, path):
        return compute_pose_similarity(
            self.body(self.paths.person)["pose"],
            self.body(path)["pose"],
            self.thresholds.visibility,
        )

    def detect(self, path):
        if path not in self._detections:
            mask_dir = Path(self.paths.session_dir) / "masks" / Path(path).stem
            mask_dir.mkdir(parents=True, exist_ok=True)
            self._detections[path] = call(
                "yolo",
                {
                    "image_path": str(Path(path).resolve()),
                    "conf": self.thresholds.low,
                    "mask_dir": str(mask_dir),
                },
                model_path=str(self.weights),
                labels=LABELS,
                device=os.getenv("YOLO_DEVICE", "cpu"),
            )
        return self._detections[path]

    def inspect(self, path):
        original = self.paths.person
        source = self.detect(original)
        detected = self.detect(path)
        acc = accessory_signals(source, detected, self.thresholds)
        for label, counts in acc["classes"].items():
            counts["mask_iou"] = mask_iou(source, detected, label)
        # Partial losses of a multi-instance class cannot be resolved with a class-wide paste.
        acc["restorable"] = [
            label
            for label in acc["missing"]
            if not acc["classes"][label]["count"]
            and all(d["mask"] for d in source if d["label"] == label)
        ]
        acc["context_changed"] = []
        if acc["certain"]:
            src = Image.open(original).convert("RGB")
            dst = Image.open(path).convert("RGB").resize(src.size)
            for d in source:
                label = d["label"]
                if label in acc["certain"] and _context_changed(src, dst, d):
                    acc["certain"].remove(label)
                    acc["ambiguous"].append(label)
                    acc["context_changed"].append(label)
        body = self.body(path)
        return {
            "s_pose": self.pose_score(path),
            "accessories": acc,
            "hand": hand_signals(
                self.body(original)["hands"],
                body["hands"],
                pose=body["pose"],
                visibility=self.thresholds.visibility,
            ),
        }

    def restore(self, path, labels, output):
        """Reuse exact original masks. Never paste a label that is already detected."""
        if not labels or not set(labels) <= set(self.inspect(path)["accessories"]["restorable"]):
            raise ValueError(
                "A required mask is missing or the target image already contains the accessory."
            )
        dst = Image.open(path).convert("RGB")
        src = Image.open(self.paths.person).convert("RGB").resize(dst.size)
        for d in self.detect(self.paths.person):
            if d["label"] in labels:
                with Image.open(d["mask"]) as mask:
                    dst.paste(src, mask=mask.resize(dst.size, Image.Resampling.NEAREST))
        dst.save(output)
        return str(output)
