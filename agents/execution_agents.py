import os
import shutil
from pathlib import Path

from .base import BaseAgent
from .workers import call, interpreter

EDITORS = {"qwen": "Qwen Image Edit", "klein": "FLUX.2 Klein 4B"}
EDIT_STEPS = {"qwen": 10, "klein": 4}


def klein_directory():
    models = Path(os.getenv("CRAFTO_MODEL_DIR", "models"))
    data = Path(os.getenv("CRAFTO_DATA", models.parent))
    return Path(os.getenv("KLEIN_MODEL_DIR", data / "klein-4b")).resolve()


class ExecutionFailure(RuntimeError):
    """Expose only fixed diagnostics. Worker exceptions can contain private data."""

    def __init__(self, operator, cause, editor="qwen"):
        self.operator = operator
        label = EDITORS[editor]
        kind = "klein" if editor == "klein" else "edit"
        env = "KLEIN" if editor == "klein" else "HAND"
        if operator == "accessory_restore":
            self.reason = "mask_restore_failed"
            hint = "Check the accessory mask and whether the accessory is still missing."
        elif isinstance(cause, TimeoutError):
            self.reason = "edit_timeout"
            hint = f"The {label} worker timed out. Check model loading and CRAFTO_WORKER_TIMEOUT."
        elif isinstance(cause.__cause__, FileNotFoundError):
            self.reason = "edit_python_missing"
            hint = f"Install the {kind} environment or check {env}_ENV_PYTHON."
        elif isinstance(cause.__cause__, PermissionError):
            self.reason = "edit_python_denied"
            hint = (
                "The edit interpreter could not start. Check execute permissions and mount options."
            )
        elif isinstance(cause, _MissingCheckpoint):
            self.reason = "edit_checkpoint_missing"
            variable = "KLEIN_MODEL_DIR" if editor == "klein" else "HAND_EDIT_MODEL"
            hint = f"The local {label} model is missing model_index.json. Check {variable}."
        else:
            self.reason = "edit_worker_failed"
            hint = f"Check the {label} logs and run scripts/check_gpu.py {kind}."
        super().__init__(f"{operator} · {hint}")


class _MissingCheckpoint(RuntimeError):
    pass


def edit_image(path, output, prompt, device, steps=None, seed=0, *, editor="qwen"):
    kind = "klein" if editor == "klein" else "edit"
    model = (
        str(klein_directory())
        if editor == "klein"
        else os.getenv("HAND_EDIT_MODEL", "ovedrive/qwen-image-edit-4bit")
    )
    # If Python cannot run, let the launcher report that failure first.
    if (
        Path(model).is_absolute()
        and shutil.which(interpreter(kind))
        and not (Path(model) / "model_index.json").is_file()
    ):
        raise _MissingCheckpoint(f"Missing local {EDITORS[editor]} model_index.json.")
    return call(
        kind,
        {
            "input_path": path,
            "output_path": str(output),
            "prompt": prompt,
            "steps": EDIT_STEPS[editor] if steps is None else steps,
            "seed": seed,
        },
        device=device,
        model=model,
    )["output_image"]


class ExecutionAgent(BaseAgent):
    def __init__(self, device, vision, editor="qwen"):
        self.device = device
        self.vision = vision
        self.editor = editor

    def run(self, plan, current_image, paths, iteration):
        log = []
        for i, step in enumerate(plan["steps"]):
            out = Path(paths.session_dir) / f"s2_{iteration}_{i}.png"
            entry = {"step": step}
            try:
                if step["operator"] == "accessory_restore":
                    current_image = self.vision.restore(current_image, step["labels"], out)
                else:
                    current_image = edit_image(
                        current_image, out, step["prompt"], self.device, editor=self.editor
                    )
                    entry.update(editor=self.editor, steps=EDIT_STEPS[self.editor])
            except Exception as exc:
                raise ExecutionFailure(step["operator"], exc, self.editor) from exc
            log.append({**entry, "output": current_image})
        return {"current_image": current_image, "execution_log": log}
