import os
import shutil
from pathlib import Path

from .base import BaseAgent
from .workers import call, interpreter


class ExecutionFailure(RuntimeError):
    """Expose only fixed diagnostics. Worker exceptions can contain private data."""

    def __init__(self, operator, cause):
        self.operator = operator
        if operator == "accessory_restore":
            self.reason = "mask_restore_failed"
            hint = "Check the accessory mask and whether the accessory is still missing."
        elif isinstance(cause, TimeoutError):
            self.reason = "edit_timeout"
            hint = "The Qwen edit worker timed out. Check model loading and CRAFTO_WORKER_TIMEOUT."
        elif isinstance(cause.__cause__, FileNotFoundError):
            self.reason = "edit_python_missing"
            hint = "The edit interpreter is missing. Install the edit environment or check HAND_ENV_PYTHON."
        elif isinstance(cause.__cause__, PermissionError):
            self.reason = "edit_python_denied"
            hint = (
                "The edit interpreter could not start. Check execute permissions and mount options."
            )
        elif isinstance(cause, _MissingCheckpoint):
            self.reason = "edit_checkpoint_missing"
            hint = "The local Qwen model is missing model_index.json. Check HAND_EDIT_MODEL."
        else:
            self.reason = "edit_worker_failed"
            hint = "Check the Qwen edit worker logs and run scripts/check_gpu.py edit."
        super().__init__(f"{operator} · {hint}")


class _MissingCheckpoint(RuntimeError):
    pass


def edit_image(path, output, prompt, device, steps=10, seed=0):
    model = os.getenv("HAND_EDIT_MODEL", "ovedrive/qwen-image-edit-4bit")
    # If Python cannot run, let the launcher report that failure first.
    if (
        Path(model).is_absolute()
        and shutil.which(interpreter("edit"))
        and not (Path(model) / "model_index.json").is_file()
    ):
        raise _MissingCheckpoint("Missing local Qwen model_index.json. Check HAND_EDIT_MODEL.")
    return call(
        "edit",
        {
            "input_path": path,
            "output_path": str(output),
            "prompt": prompt,
            "steps": steps,
            "seed": seed,
        },
        device=device,
        model=model,
    )["output_image"]


class ExecutionAgent(BaseAgent):
    def __init__(self, device, vision):
        self.device = device
        self.vision = vision

    def run(self, plan, current_image, paths, iteration):
        log = []
        for i, step in enumerate(plan["steps"]):
            out = Path(paths.session_dir) / f"s2_{iteration}_{i}.png"
            try:
                if step["operator"] == "accessory_restore":
                    current_image = self.vision.restore(current_image, step["labels"], out)
                else:
                    current_image = edit_image(current_image, out, step["prompt"], self.device)
            except Exception as exc:
                raise ExecutionFailure(step["operator"], exc) from exc
            log.append({"step": step, "output": current_image})
        return {"current_image": current_image, "execution_log": log}
