"""Local-only integration check. Bundled photos are test fixtures, not generated VTONs."""

import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.masked_reference import MaskedEdit
from agents.perception_agents import LocalVision, landmarks
from agents.signals import DEFAULT_THRESHOLDS
from agents.workers import close_workers
from app import run_workflow


def main():
    with TemporaryDirectory() as tmp:
        fast = run_workflow(
            "person/1.png",
            "clothes/1.png",
            candidates=("person/1.png", "person/2.png"),
            mode="s1",
            output_dir=tmp,
        )
        sel = fast["tryon"]["selection"]
        assert sel["selected_model"] == "decovton" and sel["s_pose"] > 0.999
        row = fast["refinement"]["iterations"][0]
        if not os.getenv("ACCESSORY_MODEL_PATH"):
            assert fast["models"]["accessory"] == "yoloe-26l-seg.pt"
        hand = row["signals"]["hand"]
        assert hand["count"] == 2 and hand["missing_landmarks"] == 0
        for item in hand["hands"]:
            assert 0.5 <= item["presence"] <= 1 and item["matched"]
            assert item["ratio_deviation"] < 1e-5
            assert abs(item["q"] - (1 - item["presence"])) < 1e-5
        # The same graph must not leak packets between consecutive unrelated images.
        assert not landmarks("clothes/1.png")["hands"]
        single = landmarks("person/2.png")["hands"]
        assert len(single) == 1 and len(single[0]["points"]) == 21
        assert 0.5 <= single[0]["presence"] <= 1
        assert row["signals"]["accessories"]["classes"]["watch"]["original_count"] == 1
        assert not sum(fast["refinement"]["api_calls"].values())
        print("Pose + hands + watch OK", fast["models"]["accessory"], "q =", hand["max_q"])
        # Cover just the segmented watch in a temporary fixture, keeping its context.
        session = Path(fast["artifacts"]["session_dir"])
        with Image.open(session / "masks/person_input/mask_0.png") as mask:
            img = Image.open(session / "person_input.png").convert("RGB")
            img.paste((185, 145, 120), mask=mask)
            dest = Path(tmp) / "missing.png"
            img.save(dest)
        repaired = run_workflow(
            "person/1.png",
            "clothes/1.png",
            candidates=(dest, "person/2.png"),
            mode="s1",
            output_dir=tmp,
        )
        result = repaired["refinement"]
        assert not sum(result["api_calls"].values())
        print("Mask test", result["iterations"][0]["pasted"], result["status"])
        assert result["iterations"][0]["pasted"] == ["watch"]
        assert (
            result["iterations"][0]["signals"]["accessories"]["classes"]["watch"]["mask_iou"] == 1
        )
        with Image.open(repaired["final_output"]) as image:
            assert image.tobytes() == Image.open(session / "person_input.png").tobytes()

        # Run real mask extraction on the thumbs-up fixture without loading Klein.
        paths = SimpleNamespace(session_dir=tmp, person="person/2.png")
        vision = LocalVision(paths, DEFAULT_THRESHOLDS)
        masked = MaskedEdit(vision, paths.person, Path(tmp) / "local.png")
        assert masked.mask.size == (567, 753)
        assert masked.mask.getpixel((322, 500)) == 255  # thumb
        assert masked.mask.getpixel((240, 520)) == 0  # printed shirt
        assert masked.mask.getpixel((260, 215)) == 0  # face
        if not os.getenv("ACCESSORY_MODEL_PATH"):
            assert "watch" in masked.details["accessories"]
        print("Masked reference isolated the thumbs-up", masked.details["accessories"])


if __name__ == "__main__":
    try:
        main()
    finally:
        close_workers()
