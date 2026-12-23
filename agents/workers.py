"""Manage isolated, serialized model processes. Only JSON and file paths cross the boundary."""

import atexit
import json
import os
import select
import subprocess
from pathlib import Path
from threading import Lock, Timer

_SCRIPT = Path(__file__).with_name("model_worker.py").resolve()
ENVS = Path(os.environ.get("CRAFTO_ENVS", _SCRIPT.parents[1] / ".venvs")).resolve()
_lock = Lock()
_pool = {}
_klein_idle = None
_ENV = {
    "pose": "POSE",
    "yolo": "YOLO",
    "deco": "DECOVTON",
    "cat": "CATVTON",
    "oot": "OOT",
    "edit": "HAND",
    "klein": "KLEIN",
}


def interpreter(kind):
    name = _ENV[kind]
    configured = os.environ.get(f"{name}_ENV_PYTHON")
    if configured:
        return configured
    local = ENVS / kind / "bin/python"
    colab = Path(f"/content/{name.lower()}_env/bin/python")
    return str(colab if not local.is_file() and colab.is_file() else local)


def _cancel_idle():
    global _klein_idle
    if _klein_idle is not None:
        _klein_idle.cancel()
        _klein_idle = None


def _release_klein_later():
    """Only called under _lock. A stale timer cannot evict a newer worker."""
    global _klein_idle

    def expire():
        with _lock:
            if _klein_idle is timer:
                _stop("klein")

    timer = Timer(120, expire)
    timer.daemon = True
    _klein_idle = timer
    timer.start()


def _stop(kind):
    if kind == "klein":
        _cancel_idle()
    if kind in _pool:
        _, proc = _pool.pop(kind)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdin.close()
        proc.stdout.close()


@atexit.register
def close_workers():
    with _lock:
        for kind in list(_pool):
            _stop(kind)


def call(kind, job, *, keep_klein=False, **settings):
    python = interpreter(kind)
    timeout = float(os.getenv("CRAFTO_WORKER_TIMEOUT", "900"))
    with _lock:
        low_vram = os.getenv("CRAFTO_LOW_VRAM") == "1"
        if _klein_idle is not None:
            if kind == "klein" and keep_klein:
                _cancel_idle()
            elif kind not in ("pose", "yolo") or settings.get("device", "cpu") != "cpu":
                # Yield VRAM before VTON, another editor or a non-fast comparison.
                _stop("klein")
        if kind in ("deco", "cat"):
            _stop("cat" if kind == "deco" else "deco")
        if kind in ("edit", "klein"):
            _stop("edit" if kind == "klein" else "klein")
        key = (python, settings)
        old, proc = _pool.get(kind, (None, None))
        if key != old or proc.poll() is not None:
            _stop(kind)
            env = os.environ.copy()
            for name in (
                "PYTHONHOME",
                "PYTHONPATH",
                "VIRTUAL_ENV",
                "GEMINI_API_KEY",
                "GOOGLE_API_KEY",
                "GEMINI_KEY_FILE",
            ):
                env.pop(name, None)
            env.update(MPLBACKEND="Agg", YOLO_AUTOINSTALL="false")
            env.setdefault("XDG_CACHE_HOME", str(ENVS / "cache"))
            # Keep CPU diffusion reproducible across calls in the same process.
            cpu_deco = kind == "deco" and settings.get("device") == "cpu"
            env.setdefault("OMP_NUM_THREADS", "1" if cpu_deco else "2")
            env["PATH"] = str(Path(python).parent) + os.pathsep + env["PATH"]
            cmd = [python, "-I", "-u", str(_SCRIPT), kind, json.dumps(settings)]
            try:
                proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env
                )
            except OSError as exc:
                raise RuntimeError(f"Check {_ENV[kind]}_ENV_PYTHON={python}") from exc
            _pool[kind] = (key, proc)
        try:
            proc.stdin.write(json.dumps(job) + "\n")
            proc.stdin.flush()
            if not select.select([proc.stdout], [], [], timeout)[0]:
                raise TimeoutError(f"The {kind} worker timed out after {timeout} seconds.")
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"The {kind} worker stopped unexpectedly. Check {_ENV[kind]}_ENV_PYTHON and the logs."
                )
            reply = json.loads(line)
            if "error" in reply:
                raise RuntimeError(f"{kind} ({_ENV[kind]}_ENV_PYTHON): {reply['error']}")
            return reply["result"]
        except BaseException:
            _stop(kind)
            raise
        finally:
            if low_vram and kind in ("deco", "cat", "oot", "edit", "klein"):
                if kind == "klein" and keep_klein and kind in _pool:
                    _release_klein_later()
                else:
                    _stop(kind)
