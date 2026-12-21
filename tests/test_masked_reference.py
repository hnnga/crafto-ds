import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image, ImageChops

from agents.execution_agents import ExecutionAgent, ExecutionFailure
from agents.masked_reference import MaskedEdit, MaskUnavailable
from agents.signals import DEFAULT_THRESHOLDS
from scripts.klein_trial import klein_models, trial


class MaskedReferenceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.session = Path(tmp.name) / "tryon"
        self.session.mkdir()
        self.person = str(self.session / "person_input.png")
        self.before = str(self.session / "selected_best.png")
        self.paths = SimpleNamespace(person=self.person, session_dir=str(self.session))
        self.out = Path(tmp.name) / "result.png"
        Image.new("RGB", (200, 240), "red").save(self.person)
        Image.new("RGB", (100, 120), "pink").save(self.before)
        self.hand = Image.new("L", (200, 240))
        self.hand.paste(255, (100, 120, 140, 160))
        watch = Image.new("L", self.hand.size)
        watch.paste(255, (130, 140, 158, 160))
        watch.save(self.session / "watch.png")
        self.watch = {"label": "watch", "confidence": 0.94, "mask": str(self.session / "watch.png")}
        self.vision = MagicMock(paths=self.paths, thresholds=DEFAULT_THRESHOLDS)
        self.vision.detect.return_value = [self.watch]
        self.vision.hand_mask.return_value = self.hand

    def test_original_detail_only_and_strict_outside_pixel_equality(self):
        masked = MaskedEdit(self.vision, self.before, self.out)
        with Image.open(masked.reference) as ref:
            self.assertEqual(ref.getpixel((10, 20)), (127, 127, 127))
            self.assertEqual(ref.getpixel((120, 132)), (255, 0, 0))
            self.assertEqual(ref.getpixel((150, 150)), (255, 0, 0))
        # Simulate an editor changing the entire frame and inventing a distant hand.
        Image.new("RGB", (96, 112), "blue").save(masked.raw)
        hallucination = self.hand.copy()
        hallucination.paste(255, (0, 0, 50, 60))
        self.vision.hand_mask.return_value = hallucination
        self.assertEqual(masked.finish(), str(self.out))
        with (
            Image.open(self.out) as result,
            Image.open(masked.details["edit_mask"]) as alpha,
            Image.open(self.before) as before,
        ):
            self.assertEqual(result.size, before.size)
            self.assertEqual(result.getpixel((60, 68)), (0, 0, 255))
            self.assertEqual(result.getpixel((6, 10)), before.getpixel((6, 10)))
            self.assertTrue(any(alpha.histogram()[1:255]))
            diff = ImageChops.difference(before, result)
            diff.paste("black", mask=alpha.point(lambda a: 255 if a else 0))
            self.assertIsNone(diff.getbbox())

    def test_protected_watch_excluded_even_inside_hand(self):
        masked = MaskedEdit(self.vision, self.before, self.out, protected={"watch"})
        self.assertEqual(masked.mask.getpixel((134, 148)), 0)
        Image.new("RGB", (100, 120), "green").save(masked.raw)
        masked.finish()
        with Image.open(masked.details["edit_mask"]) as alpha:
            self.assertEqual(alpha.getpixel((67, 74)), 0)
        self.assertEqual(masked.details["accessories"], [])

    def test_empty_or_unreliable_mask_never_exposes_full_image(self):
        self.vision.detect.return_value = [{**self.watch, "confidence": 0.2}]
        for color in (0, 255):
            self.vision.hand_mask.return_value = Image.new("L", self.hand.size, color)
            with self.assertRaises(MaskUnavailable):
                MaskedEdit(self.vision, self.before, self.out)
        self.assertFalse(self.out.exists())

    def test_accessory_only_and_mask_restore_bypasses_klein(self):
        executor = ExecutionAgent("cpu", self.vision, "klein_masked_ref")
        step = {
            "operator": "image_edit",
            "prompt": "Repair the watch.",
            "accessory_targets": ["watch"],
        }
        with patch("agents.execution_agents.edit_image") as edit:

            def generate(src, dst, prompt, device, **kwargs):
                self.assertEqual(kwargs["editor"], "klein_masked_ref")
                self.assertNotEqual(kwargs["reference_path"], self.person)
                with Image.open(kwargs["reference_path"]) as ref:
                    self.assertEqual(ref.getpixel((110, 125)), (127, 127, 127))
                Image.new("RGB", (100, 120), "blue").save(dst)
                return str(dst)

            edit.side_effect = generate
            record = executor.run({"steps": [step]}, self.before, self.paths, 1)
            self.assertEqual(record["execution_log"][0]["masking"]["accessories"], ["watch"])
            self.vision.hand_mask.assert_not_called()
            restore = {"operator": "accessory_restore", "labels": ["watch"]}
            executor.run({"steps": [restore]}, self.before, self.paths, 2)
            self.vision.restore.assert_called_once()
            edit.assert_called_once()

    def test_no_full_frame_fallback_for_unrelated_prompt(self):
        executor = ExecutionAgent("cpu", self.vision, "klein_masked_ref")
        step = {"operator": "image_edit", "prompt": "Change the background."}
        with (
            patch("agents.execution_agents.call") as run,
            self.assertRaises(ExecutionFailure) as exc,
        ):
            executor.run({"steps": [step]}, self.before, self.paths, 1)
        self.assertEqual(exc.exception.reason, "masked_reference_unavailable")
        run.assert_not_called()

    def test_all_variants_share_input_and_only_masked_uses_neutral_reference(self):
        jobs = []

        def worker(kind, job, **settings):
            jobs.append(job)
            Image.new("RGB", (100, 120), "blue").save(job["output_path"])
            return {"output_image": job["output_path"]}

        models = klein_models("model", "revision", masked=True) + [
            ("edit", "qwen", 10, "Qwen", None)
        ]
        with (
            patch("scripts.klein_trial.LocalVision", return_value=self.vision),
            patch("scripts.klein_trial.call", side_effect=worker),
            redirect_stdout(StringIO()),
        ):
            folder = trial(self.session, models, "Restore gesture and watch", 555, "cpu")
        self.assertEqual(len(jobs), 4)
        self.assertNotIn("reference_path", jobs[0])
        self.assertEqual(jobs[1]["reference_path"], self.person)
        self.assertNotEqual(jobs[2]["reference_path"], self.person)
        self.assertNotIn("reference_path", jobs[3])
        self.assertEqual({job["input_path"] for job in jobs}, {self.before})
        self.assertEqual({job["seed"] for job in jobs}, {555})
        self.assertEqual({job["prompt"] for job in jobs}, {"Restore gesture and watch"})
        results = json.loads((folder / "metrics.json").read_text())["results"]
        self.assertEqual(list(results), ["klein", "klein_ref", "klein_masked_ref", "edit"])
        new = results["klein_masked_ref"]
        self.assertEqual(new["output_image"], str(folder / "klein_masked_ref.png"))
        self.assertEqual(new["masking"]["raw_output"], jobs[2]["output_path"])
        with Image.open(folder / "comparison.png") as preview:
            self.assertEqual(preview.width, 6 * 480)
