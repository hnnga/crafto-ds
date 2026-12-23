import csv
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image, ImageChops

from agents.execution_agents import ExecutionAgent, ExecutionFailure, _joint_edit
from agents.masked_reference import MaskedEdit, MaskUnavailable
from agents.signals import DEFAULT_THRESHOLDS
from scripts.klein_ablation import main as export_ablation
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

    def test_fast_joint_edit_only_for_compatible_nearby_targets(self):
        hand = {"operator": "hand_edit", "prompt": "Restore left thumbs-up."}
        watch = {
            "operator": "image_edit",
            "prompt": "Restore left watch.",
            "accessory_targets": ["watch"],
        }
        steps = [hand, watch]
        self.assertIsNone(_joint_edit(steps, {"watch"}, self.vision))
        for other in (
            {**watch, "prompt": "Restore right watch."},
            {**watch, "accessory_targets": ["necklace"]},
            {"operator": "accessory_restore", "labels": ["watch"]},
            {"operator": "image_edit", "prompt": "Change the background."},
        ):
            self.assertIsNone(_joint_edit([hand, other], (), self.vision))
        self.vision.hand_mask.return_value = self.hand.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        self.assertIsNone(_joint_edit(steps, (), self.vision))
        self.vision.hand_mask.return_value = self.hand

        def run_worker(kind, job, **kwargs):
            Image.new("RGB", (100, 120), "green").save(job["output_path"])
            return {
                "output_image": job["output_path"],
                "worker_reused": True,
                "model_load_seconds": 0,
                "inference_seconds": 0.4,
            }

        executor = ExecutionAgent("cpu", self.vision, "klein_masked_ref")
        with (
            patch("agents.execution_agents.call", side_effect=run_worker) as worker,
            patch("agents.execution_agents.shutil.which", return_value=None),
        ):
            result = executor.run({"steps": steps}, self.before, self.paths, 1, fast_s2=True)
            self.assertEqual(worker.call_count, 1)
            self.assertTrue(worker.call_args.kwargs["keep_klein"])
            self.assertTrue(worker.call_args.args[1]["measure"])
            (entry,) = result["execution_log"]
            self.assertEqual(entry["combined_operators"], ["hand_edit", "image_edit"])
            self.assertIn(hand["prompt"], entry["prompt"])
            self.assertIn(watch["prompt"], entry["prompt"])
            self.assertEqual(entry["masking"]["accessories"], ["watch"])
            self.assertEqual(entry["timing"]["inference_seconds"], 0.4)
            self.assertGreater(entry["timing"]["blend_seconds"], 0)
            worker.reset_mock()
            executor.run({"steps": steps}, self.before, self.paths, 2, fast_s2=False)
            self.assertEqual(worker.call_count, 2)
            self.assertFalse(worker.call_args.kwargs["keep_klein"])

    def test_all_variants_share_input_and_only_masked_uses_neutral_reference(self):
        jobs = []

        def worker(kind, job, **settings):
            jobs.append(job)
            Image.new("RGB", (100, 120), "blue").save(job["output_path"])
            return {
                "output_image": job["output_path"],
                "edit_seconds": 1,
                "peak_allocated_mib": 100,
            }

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
        with Image.open(folder / "ablation.png") as sheet:
            self.assertEqual(sheet.size, (1920, 1360))
            self.assertEqual(sheet.getpixel((3 * 480 + 240, 356)), (0, 0, 255))  # Qwen
            self.assertEqual(sheet.getpixel((2 * 480 + 200, 680 + 306)), (0, 0, 255))  # K2
            self.assertEqual(sheet.getpixel((3 * 480 + 200, 680 + 306)), (255, 192, 203))  # K3
        with (folder / "ablation.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["variant"] for r in rows], ["K0", "K1", "K2", "K3", "Q"])
        self.assertEqual({r["status"] for r in rows}, {"ok"})
        self.assertEqual(rows[2]["inference_id"], rows[3]["inference_id"])
        self.assertEqual(len({r["inference_id"] for r in rows}), len(jobs))
        self.assertEqual(sum(int(r["edit_seconds"] or 0) for r in rows), 4)
        self.assertEqual(rows[2]["total_seconds"], "")
        self.assertTrue(rows[3]["total_seconds"])

    def test_raw_result_survives_rejected_blend_and_qwen_failure(self):
        def worker(kind, job, **settings):
            if kind == "edit":
                raise RuntimeError("private details")
            Image.new("RGB", (100, 120), "blue").save(job["output_path"])
            return {"output_image": job["output_path"], "edit_seconds": 2}

        models = klein_models("model", "revision", masked=True) + [
            ("edit", "qwen", 10, "Qwen", None)
        ]
        with (
            patch("scripts.klein_trial.LocalVision", return_value=self.vision),
            patch("scripts.klein_trial.call", side_effect=worker),
            patch.object(MaskedEdit, "finish", side_effect=MaskUnavailable("Invalid mask.")),
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
        ):
            folder = trial(self.session, models, "Restore gesture and watch", 555, "cpu")
        with (folder / "ablation.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["status"] for r in rows], ["ok", "ok", "ok", "skipped", "failed"])
        self.assertEqual(rows[2]["image"], "klein_masked_ref_raw.png")
        self.assertEqual(rows[2]["edit_seconds"], "2")
        self.assertEqual(rows[3]["image"], "")
        self.assertNotIn("private details", rows[4]["reason"])

    def test_export_older_trials_keeps_partial_runs_separate_and_inputs_intact(self):
        root = self.session.parent
        for seed in (1, 2):
            folder = root / f"klein_{seed}"
            folder.mkdir()
            report = {
                "input": "/old/server/tryon/selected_best.png",
                "seed": seed,
                "prompt": f"=prompt{seed}",
                "results": {"klein": {"output_image": "/old/server/klein.png"}},
            }
            if seed == 1:
                Image.new("RGB", (100, 120), "blue").save(folder / "klein.png")
            else:
                report["results"]["klein_masked_ref"] = {"status": "skipped", "reason": "No hand."}
            (folder / "metrics.json").write_text(json.dumps(report))
        originals = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        with (
            patch.object(sys, "argv", ["klein_ablation.py", str(root)]),
            redirect_stdout(StringIO()),
        ):
            export_ablation()
        self.assertTrue(all(p.read_bytes() == data for p, data in originals.items()))
        with (root / "klein_ablation.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 10)
        self.assertEqual(rows[0]["status"], "ok")
        self.assertEqual(rows[4]["status"], "not_recorded")
        self.assertEqual(rows[5]["status"], "missing_file")
        self.assertEqual(rows[7]["status"], "skipped")
        self.assertEqual(rows[8]["reason"], "No hand.")
        self.assertNotEqual(rows[0]["prompt_sha256"], rows[5]["prompt_sha256"])
        self.assertNotIn("=prompt", (root / "klein_ablation.csv").read_text())
        with Image.open(root / "klein_2" / "ablation.png") as sheet:
            self.assertEqual(sheet.getpixel((480 + 240, 356)), (255, 192, 203))
