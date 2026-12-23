import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agents import workers


class Isolation(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "worker.py"
        script.write_text("""
import os, sys, json, time
for line in sys.stdin:
    req=json.loads(line)
    if req.get("hang"):
        time.sleep(60)
    result = {"isolated":sys.flags.isolated, "pid":os.getpid(),
              "leaks":[k for k in ("PYTHONPATH", "VIRTUAL_ENV", "GEMINI_API_KEY") if k in os.environ]}
    print(json.dumps({"result":result}))
""")
        for context in [
            patch.object(workers, "_SCRIPT", script),
            patch.dict(
                os.environ,
                {
                    "POSE_ENV_PYTHON": sys.executable,
                    "GEMINI_API_KEY": "test",
                    "VIRTUAL_ENV": tmp.name,
                    "PYTHONPATH": tmp.name,
                    "CRAFTO_WORKER_TIMEOUT": "3",
                },
            ),
        ]:
            context.start()
            self.addCleanup(context.stop)
        self.addCleanup(workers.close_workers)

    def test_isolation_and_reuse(self):
        first = workers.call("pose", {})
        self.assertEqual(first["isolated"], 1)
        self.assertEqual(first["leaks"], [])
        self.assertEqual(first["pid"], workers.call("pose", {})["pid"])
        self.assertNotEqual(first["pid"], workers.call("pose", {}, changed=True)["pid"])

    def test_deco_worker_lifetime(self):
        env = {
            "DECOVTON_ENV_PYTHON": sys.executable,
            "CATVTON_ENV_PYTHON": sys.executable,
            "CRAFTO_LOW_VRAM": "0",
        }
        with patch.dict(os.environ, env):
            first = workers.call("deco", {}, resolution=512)
            self.assertEqual(first["leaks"], [])
            self.assertEqual(first["pid"], workers.call("deco", {}, resolution=512)["pid"])
            self.assertNotEqual(first["pid"], workers.call("deco", {}, resolution=1024)["pid"])
            workers.call("cat", {})
            self.assertNotIn("deco", workers._pool)
            os.environ["CRAFTO_LOW_VRAM"] = "1"
            workers.call("deco", {})
            self.assertNotIn("cat", workers._pool)
            self.assertNotIn("deco", workers._pool)

    def test_timeout_clears_process(self):
        with (
            patch.dict(os.environ, {"CRAFTO_WORKER_TIMEOUT": "0.1"}),
            self.assertRaises(TimeoutError),
        ):
            workers.call("pose", {"hang": True})
        self.assertNotIn("pose", workers._pool)
        self.assertEqual(workers.call("pose", {})["isolated"], 1)

    def test_editors_release_each_other_and_obey_low_vram(self):
        env = {
            "KLEIN_ENV_PYTHON": sys.executable,
            "HAND_ENV_PYTHON": sys.executable,
            "CRAFTO_LOW_VRAM": "0",
        }
        with patch.dict(os.environ, env):
            workers.call("klein", {})
            self.assertIn("klein", workers._pool)
            workers.call("edit", {})
            self.assertNotIn("klein", workers._pool)
            os.environ["CRAFTO_LOW_VRAM"] = "1"
            workers.call("klein", {})
            self.assertNotIn("edit", workers._pool)
            self.assertNotIn("klein", workers._pool)

    def test_fast_klein_reuse_expiry_and_eviction_before_gpu_jobs(self):
        with patch.dict(
            os.environ,
            {
                "KLEIN_ENV_PYTHON": sys.executable,
                "DECOVTON_ENV_PYTHON": sys.executable,
                "CRAFTO_LOW_VRAM": "1",
            },
        ):
            first = workers.call("klein", {}, keep_klein=True)
            old_timer = workers._klein_idle
            workers.call("pose", {})
            self.assertEqual(workers.call("klein", {}, keep_klein=True)["pid"], first["pid"])
            old_timer.function()  # A callback already queued before reuse must be harmless.
            self.assertIn("klein", workers._pool)
            workers._klein_idle.function()
            self.assertNotIn("klein", workers._pool)
            for other in ("deco", "klein"):
                active = workers.call("klein", {}, keep_klein=True)
                self.assertNotEqual(workers.call(other, {})["pid"], active["pid"])
                self.assertNotIn("klein", workers._pool)
                self.assertIsNone(workers._klein_idle)
