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

    def test_timeout_clears_process(self):
        with (
            patch.dict(os.environ, {"CRAFTO_WORKER_TIMEOUT": "0.1"}),
            self.assertRaises(TimeoutError),
        ):
            workers.call("pose", {"hang": True})
        self.assertNotIn("pose", workers._pool)
        self.assertEqual(workers.call("pose", {})["isolated"], 1)
