"""Local reference preparation and bounded compositing for Klein edits."""

from pathlib import Path

from PIL import Image, ImageChops, ImageFilter


class MaskUnavailable(ValueError):
    """There is no safe region for a masked edit."""


def _fraction(mask):
    return sum(mask.histogram()[1:]) / (mask.width * mask.height)


def _expand(mask, radius):
    # Bounded, scale-aware margin without a large quadratic max filter.
    return mask.filter(ImageFilter.GaussianBlur(radius)).point(lambda x: 255 if x >= 12 else 0)


def near_hands(vision, targets):
    """Require a reliable, nearby mask for every accessory in a combined edit."""
    original = vision.paths.person
    hands = vision.hand_mask(original)
    if not 0 < _fraction(hands) <= 0.35:
        return False
    nearby = _expand(hands, min(hands.size) * 0.025)
    combined = hands
    found = set()
    for item in vision.detect(original):
        if item["label"] not in targets or item["confidence"] < vision.thresholds.high:
            continue
        if not item["mask"]:
            return False
        with Image.open(item["mask"]) as image:
            mask = image.convert("L")
        if (
            mask.size != hands.size
            or not 0 < _fraction(mask) <= 0.08
            or not ImageChops.darker(mask, nearby).getbbox()
        ):
            return False
        combined = ImageChops.lighter(combined, mask)
        found.add(item["label"])
    return found == targets and _fraction(combined) <= 0.35


class MaskedEdit:
    """Keep source appearance, editable pixels and the raw generation separate."""

    def __init__(self, vision, current, output, *, protected=(), targets=None, hands=True):
        self.vision = vision
        self.current = current
        self.output = Path(output)
        self.raw = self.output.with_stem(self.output.stem + "_raw")
        self.reference = self.output.with_stem(self.output.stem + "_reference")
        original = vision.paths.person
        with Image.open(original) as image:
            source = image.convert("RGB")
        self.hands = vision.hand_mask(original) if hands else Image.new("L", source.size)
        self.blocked = Image.new("L", source.size)
        included = self.hands.copy()
        labels = set()
        for item in vision.detect(original):
            label = item["label"]
            blocked = label in protected or (targets is not None and label not in targets)
            if not item["mask"] or (not blocked and item["confidence"] < vision.thresholds.high):
                continue
            with Image.open(item["mask"]) as image:
                region = image.convert("L").resize(source.size, Image.Resampling.NEAREST)
            if blocked:
                # A wrist or finger mask can itself contain a protected watch or ring.
                self.blocked = ImageChops.lighter(self.blocked, region)
            elif 0 < _fraction(region) <= 0.08:
                included = ImageChops.lighter(included, region)
                labels.add(label)

        self.mask = ImageChops.subtract(included, self.blocked)
        if not 0 < _fraction(self.mask) <= 0.35:
            raise MaskUnavailable(
                "Không xác định được vùng bàn tay hoặc phụ kiện đủ tin cậy trong ảnh gốc."
            )
        neutral = Image.new("RGB", source.size, (127, 127, 127))
        Image.composite(source, neutral, self.mask).save(self.reference)
        ref_mask = self.output.with_stem(self.output.stem + "_reference_mask")
        self.mask.save(ref_mask)
        self.details = {
            "reference_path": str(self.reference),
            "reference_mask": str(ref_mask),
            "accessories": sorted(labels),
            "raw_output": str(self.raw),
        }

    def finish(self):
        """Allow small hand movements, without accepting unrelated generated limbs."""
        with Image.open(self.current) as image:
            before = image.convert("RGB")
        with Image.open(self.raw) as image:
            generated = image.convert("RGB").resize(before.size, Image.Resampling.LANCZOS)
        size = before.size
        short = min(size)
        region = self.mask.resize(size, Image.Resampling.NEAREST)
        if self.hands.getbbox():
            # Handle a small shift between original, try-on and generated hands.
            # Never expand the edit to a distant hand invented by the editor.
            nearby = _expand(self.hands.resize(size, Image.Resampling.NEAREST), short * 0.025)
            for path in (self.current, str(self.raw)):
                hand = self.vision.hand_mask(path).resize(size, Image.Resampling.NEAREST)
                region = ImageChops.lighter(region, ImageChops.darker(hand, nearby))
        edge = max(1, short / 300)
        alpha = _expand(region, edge * 1.6).filter(ImageFilter.GaussianBlur(edge))
        blocked = self.blocked.resize(size, Image.Resampling.NEAREST)
        alpha = ImageChops.subtract(alpha, _expand(blocked, edge))
        if not 0 < _fraction(alpha) <= 0.45:
            raise MaskUnavailable("Mặt nạ chỉnh sửa cuối cùng trống hoặc quá lớn.")
        edit_mask = self.output.with_stem(self.output.stem + "_edit_mask")
        alpha.save(edit_mask)
        Image.composite(generated, before, alpha).save(self.output)
        self.details.update(edit_mask=str(edit_mask), editable_fraction=_fraction(alpha))
        return str(self.output)
