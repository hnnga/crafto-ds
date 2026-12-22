import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from PIL import Image

from agents.model_worker import klein_worker
from app import compare_klein
from scripts.klein_trial import klein_models, main, trial


class KleinTrial(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.session = Path(tmp.name) / "tryon_saved"
        self.session.mkdir()
        for name in ("selected_best.png", "person_input.png"):
            Image.new("RGB", (96, 128), "red").save(self.session / name)
        self.models = [
            ("klein", "model-a", 4, "Klein", "revision"),
            ("edit", "model-b", 10, "Qwen", None),
        ]
        self.events = []

    def worker(self, kind, job, **settings):
        self.events.append(kind)
        self.assertEqual(job["input_path"], str(self.session / "selected_best.png"))
        self.assertEqual(job["prompt"], "Restore watch")
        self.assertEqual(job["seed"], 555)
        self.assertTrue(job["measure"])
        self.assertEqual(job["steps"], 4 if kind == "klein" else 10)
        if Path(job["output_path"]).name == "klein_ref.png":
            self.assertEqual(kind, "klein")
            self.assertEqual(job["reference_path"], str(self.session / "person_input.png"))
        else:
            self.assertNotIn("reference_path", job)
        Image.new("RGB", (96, 128), "blue").save(job["output_path"])
        return {"output_image": job["output_path"], "edit_seconds": 1, "peak_allocated_mib": 200}

    def run_trial(self, worker):
        with (
            patch("scripts.klein_trial.call", side_effect=worker),
            patch(
                "scripts.klein_trial.close_workers", side_effect=lambda: self.events.append("stop")
            ),
            redirect_stdout(StringIO()),
        ):
            return trial(self.session, self.models, "Restore watch", 555, "cuda")

    def test_same_candidate_sequential_workers_new_outputs(self):
        source = self.session / "selected_best.png"
        before = source.read_bytes()
        folder = self.run_trial(self.worker)
        self.assertEqual(self.events, ["klein", "stop", "edit", "stop"])
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(len(list(self.session.iterdir())), 2)
        result = json.loads((folder / "metrics.json").read_text())["results"]
        self.assertEqual(result["klein"]["revision"], "revision")
        self.assertEqual(result["edit"]["size"], [96, 128])
        with Image.open(folder / "comparison.png") as image:
            self.assertEqual(image.size, (480 * 4, 680))

    def test_qwen_failure_keeps_klein_result(self):
        def fail_qwen(kind, job, **settings):
            if kind == "edit":
                raise RuntimeError("Unavailable")
            return self.worker(kind, job, **settings)

        with self.assertRaisesRegex(RuntimeError, "Unavailable"):
            self.run_trial(fail_qwen)
        (folder,) = self.session.parent.glob("klein_*")
        self.assertEqual(self.events, ["klein", "stop", "stop"])
        self.assertTrue((folder / "comparison.png").is_file())
        self.assertEqual(
            list(json.loads((folder / "metrics.json").read_text())["results"]), ["klein"]
        )

    def test_reference_comparison_preserves_baseline_and_qwen(self):
        self.models = klein_models("model-a", "revision", with_reference=True) + self.models[1:]
        folder = self.run_trial(self.worker)
        self.assertEqual(self.events, ["klein", "stop", "klein", "stop", "edit", "stop"])
        results = json.loads((folder / "metrics.json").read_text())["results"]
        self.assertEqual(list(results), ["klein", "klein_ref", "edit"])
        self.assertEqual(results["klein"]["model"], results["klein_ref"]["model"])
        self.assertIsNone(results["klein"]["reference_path"])
        self.assertIsNone(results["edit"]["reference_path"])
        self.assertEqual(
            results["klein_ref"]["reference_path"], str(self.session / "person_input.png")
        )
        for key in results:
            self.assertTrue((folder / f"{key}.png").is_file())
        with Image.open(folder / "comparison.png") as image:
            self.assertEqual(image.size, (480 * 5, 680))

    def test_reference_requires_original_before_checkpoint_download(self):
        (self.session / "person_input.png").unlink()
        argv = ["klein_trial.py", str(self.session), "--data", str(self.session.parent), "--ref"]
        with (
            patch.object(sys, "argv", argv),
            patch("scripts.klein_trial.checkpoint") as load,
            patch("sys.stderr", new_callable=StringIO) as stderr,
            self.assertRaises(SystemExit),
        ):
            main()
        self.assertIn("person_input.png", stderr.getvalue())
        load.assert_not_called()
        self.models = self.models[:1]
        self.assertTrue((self.run_trial(self.worker) / "klein.png").is_file())

    def test_gradio_comparison_uses_saved_pair_and_shared_worker(self):
        (self.session.parent / "model_index.json").write_text("{}")
        with (
            patch.dict(os.environ, KLEIN_MODEL_DIR=str(self.session.parent)),
            patch("scripts.klein_trial.call", side_effect=self.worker),
            patch("scripts.klein_trial.close_workers") as close,
            redirect_stdout(StringIO()),
        ):
            path = compare_klein({"trial_session": str(self.session)}, "Restore watch", 555)
        close.assert_not_called()
        self.assertEqual(self.events, ["klein", "klein"])
        with Image.open(path) as image:
            self.assertEqual(image.size, (480 * 4, 680))

    def test_gradio_optional_qwen_runs_only_when_installed(self):
        root = self.session.parent
        (root / "model_index.json").write_text("{}")
        with (
            patch.dict(os.environ, KLEIN_MODEL_DIR=str(root), HAND_EDIT_MODEL=str(root / "qwen")),
            patch("scripts.klein_trial.interpreter", return_value=sys.executable),
            patch("scripts.klein_trial.call", side_effect=self.worker),
            patch("gradio.Warning") as warning,
            redirect_stdout(StringIO()),
            patch("sys.stderr", new_callable=StringIO),
        ):
            args = ({"trial_session": str(self.session)}, "Restore watch", 555)
            path = Path(compare_klein(*args, include_qwen=True))
            warning.assert_called_once()
            report = json.loads((path.parent / "metrics.json").read_text())
            self.assertEqual(report["results"]["edit"]["status"], "skipped")
            self.assertEqual(self.events, ["klein", "klein"])
            (root / "qwen").mkdir()
            (root / "qwen" / "model_index.json").write_text("{}")
            second = Path(compare_klein(*args, include_qwen=True))
            self.assertEqual(self.events[2:], ["klein", "klein", "edit"])
            self.assertTrue((second.parent / "edit.png").is_file())
            self.assertFalse((path.parent / "edit.png").exists())

    def test_klein_worker_conditions_on_target_first_and_resets_between_jobs(self):
        original = self.session / "person_input.png"
        Image.new("RGB", (128, 96), "green").save(original)
        diffusers = MagicMock()
        pipe = diffusers.Flux2KleinPipeline.from_pretrained.return_value.to.return_value
        with patch.dict(sys.modules, {"diffusers": diffusers, "torch": MagicMock()}):
            infer = klein_worker("model-a", "cpu")
            job = {
                "input_path": self.session / "selected_best.png",
                "output_path": "unused.png",
                "prompt": "Restore watch",
                "steps": 4,
                "seed": 555,
            }
            infer(**job, reference_path=original)
            images = pipe.call_args.kwargs["image"]
            self.assertEqual([image.size for image in images], [(96, 128), (128, 96)])
            infer(**job)
            self.assertIsInstance(pipe.call_args.kwargs["image"], Image.Image)
