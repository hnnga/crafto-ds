import os
import re
import shutil
from pathlib import Path

from .base import BaseAgent
from .masked_reference import MaskedEdit, MaskUnavailable
from .planning_agent import _accessory_classes
from .workers import call, interpreter

EDITORS = {
    "qwen": "Qwen Image Edit",
    "klein": "FLUX.2 Klein 4B",
    "klein_ref": "FLUX.2 Klein 4B + original photo",
    "klein_masked_ref": "FLUX.2 Klein 4B + masked reference",
}
EDIT_STEPS = {name: 10 if name == "qwen" else 4 for name in EDITORS}
EDIT_WORKERS = {name: "edit" if name == "qwen" else "klein" for name in EDITORS}


def klein_directory():
    models = Path(os.getenv("CRAFTO_MODEL_DIR", "models"))
    data = Path(os.getenv("CRAFTO_DATA", models.parent))
    return Path(os.getenv("KLEIN_MODEL_DIR", data / "klein-4b")).resolve()


class ExecutionFailure(RuntimeError):
    """Expose only fixed diagnostics. Worker exceptions can contain private data."""

    def __init__(self, operator, cause, editor="qwen"):
        self.operator = operator
        label = EDITORS[editor]
        kind = EDIT_WORKERS[editor]
        env = "KLEIN" if kind == "klein" else "HAND"
        if operator == "accessory_restore":
            self.reason = "mask_restore_failed"
            hint = "Check the accessory mask and whether the accessory is still missing."
        elif isinstance(cause, MaskUnavailable):
            self.reason = "masked_reference_unavailable"
            hint = str(cause)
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
        elif isinstance(cause, _MissingReference):
            self.reason = "edit_reference_missing"
            hint = "The original person photo is missing. Start a new run with the photo."
        elif isinstance(cause, _MissingCheckpoint):
            self.reason = "edit_checkpoint_missing"
            variable = "KLEIN_MODEL_DIR" if kind == "klein" else "HAND_EDIT_MODEL"
            hint = f"The local {label} model is missing model_index.json. Check {variable}."
        else:
            self.reason = "edit_worker_failed"
            hint = f"Check the {label} logs and run scripts/check_gpu.py {kind}."
        super().__init__(f"{operator} · {hint}")


class _MissingCheckpoint(RuntimeError):
    pass


class _MissingReference(ValueError):
    pass


def edit_image(
    path, output, prompt, device, steps=None, seed=0, *, editor="qwen", reference_path=None
):
    kind = EDIT_WORKERS[editor]
    job = {
        "input_path": path,
        "output_path": str(output),
        "prompt": prompt,
        "steps": EDIT_STEPS[editor] if steps is None else steps,
        "seed": seed,
    }
    if editor in ("klein_ref", "klein_masked_ref"):
        if not reference_path or not Path(reference_path).is_file():
            raise _MissingReference("Klein with a reference requires the original person photo.")
        job["reference_path"] = str(reference_path)
    model = (
        str(klein_directory())
        if kind == "klein"
        else os.getenv("HAND_EDIT_MODEL", "ovedrive/qwen-image-edit-4bit")
    )
    # If Python cannot run, let the launcher report that failure first.
    if (
        Path(model).is_absolute()
        and shutil.which(interpreter(kind))
        and not (Path(model) / "model_index.json").is_file()
    ):
        raise _MissingCheckpoint(f"Missing local {EDITORS[editor]} model_index.json.")
    return call(kind, job, device=device, model=model)["output_image"]


class ExecutionAgent(BaseAgent):
    def __init__(self, device, vision, editor="qwen"):
        self.device = device
        self.vision = vision
        self.editor = editor

    def run(self, plan, current_image, paths, iteration, *, protected=()):
        log = []
        for i, step in enumerate(plan["steps"]):
            out = Path(paths.session_dir) / f"s2_{iteration}_{i}.png"
            entry = {"step": step}
            try:
                if step["operator"] == "accessory_restore":
                    current_image = self.vision.restore(current_image, step["labels"], out)
                else:
                    prompt = step["prompt"]
                    options = {}
                    masked = None
                    if self.editor == "klein_masked_ref":
                        targets = set(step.get("accessory_targets", _accessory_classes(prompt)))
                        hands = step["operator"] == "hand_edit" or re.search(
                            r"\b(hands?|fingers?|thumbs?|wrists?|forearms?|arms?|gestures?)\b",
                            prompt,
                            re.IGNORECASE,
                        )
                        if not hands and not targets:
                            raise MaskUnavailable(
                                "Masked Klein supports hand and accessory edits only."
                            )
                        masked = MaskedEdit(
                            self.vision,
                            current_image,
                            out,
                            protected=protected,
                            targets=targets,
                            hands=bool(hands),
                        )
                        options["reference_path"] = str(masked.reference)
                        prompt = (
                            "Edit image 1 only. Use the isolated details in image 2 as a "
                            "reference. Ignore its gray background. Keep the outfit, print "
                            "and waistband of image 1 unchanged. " + prompt
                        )
                        entry.update(reference=masked.reference.name, prompt=prompt)
                    elif self.editor == "klein_ref":
                        options["reference_path"] = paths.person
                        prompt = (
                            "Edit image 1. Use image 2 only as a reference for the requested "
                            "details of the person. Do not copy the outfit or background "
                            "from image 2. " + prompt
                        )
                        entry.update(reference="person_input.png", prompt=prompt)
                    result = edit_image(
                        current_image,
                        masked.raw if masked else out,
                        prompt,
                        self.device,
                        editor=self.editor,
                        **options,
                    )
                    current_image = masked.finish() if masked else result
                    if masked:
                        entry["masking"] = masked.details
                    entry.update(editor=self.editor, steps=EDIT_STEPS[self.editor])
            except Exception as exc:
                raise ExecutionFailure(step["operator"], exc, self.editor) from exc
            log.append({**entry, "output": current_image})
        return {"current_image": current_image, "execution_log": log}
