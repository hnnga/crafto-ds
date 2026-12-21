import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from scripts.klein_trial import trial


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
