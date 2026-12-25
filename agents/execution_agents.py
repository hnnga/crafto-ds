import os
import re
import shutil
import time
from pathlib import Path

from .base import BaseAgent
from .log_labels import EDITORS as LOG_EDITORS
from .log_labels import OPERATORS
from .masked_reference import MaskedEdit, MaskUnavailable, near_hands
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
        label = LOG_EDITORS[editor]
        kind = EDIT_WORKERS[editor]
        env = "KLEIN" if kind == "klein" else "HAND"
        if operator == "accessory_restore":
            self.reason = "mask_restore_failed"
            hint = "Hãy kiểm tra mặt nạ của phụ kiện và xem ảnh còn thiếu phụ kiện đó không."
        elif isinstance(cause, MaskUnavailable):
            self.reason = "masked_reference_unavailable"
            hint = str(cause)
        elif isinstance(cause, TimeoutError):
            self.reason = "edit_timeout"
            hint = f"Quá thời gian chờ {label}. Hãy kiểm tra quá trình nạp mô hình và CRAFTO_WORKER_TIMEOUT."
        elif isinstance(cause.__cause__, FileNotFoundError):
            self.reason = "edit_python_missing"
            hint = f"Hãy cài môi trường {kind} hoặc kiểm tra {env}_ENV_PYTHON."
        elif isinstance(cause.__cause__, PermissionError):
            self.reason = "edit_python_denied"
            hint = (
                "Không thể chạy Python để sửa ảnh. Hãy kiểm tra quyền thực thi và cấu hình ổ đĩa."
            )
        elif isinstance(cause, _MissingReference):
            self.reason = "edit_reference_missing"
            hint = "Thiếu ảnh gốc của người mẫu. Hãy tải ảnh lên và chạy lại."
        elif isinstance(cause, _MissingCheckpoint):
            self.reason = "edit_checkpoint_missing"
            variable = "KLEIN_MODEL_DIR" if kind == "klein" else "HAND_EDIT_MODEL"
            hint = f"Thư mục {label} thiếu model_index.json. Hãy kiểm tra {variable}."
        else:
            self.reason = "edit_worker_failed"
            hint = f"Hãy kiểm tra nhật ký của {label} và chạy scripts/check_gpu.py {kind}."
        super().__init__(f"{OPERATORS[operator]} · {hint}")


class _MissingCheckpoint(RuntimeError):
    pass


class _MissingReference(ValueError):
    pass


def edit_image(
    path,
    output,
    prompt,
    device,
    steps=None,
    seed=0,
    *,
    editor="qwen",
    reference_path=None,
    metrics=None,
    fast_s2=False,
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
    if metrics is not None:
        job["measure"] = True
    start = time.perf_counter()
    result = call(kind, job, keep_klein=fast_s2 and kind == "klein", device=device, model=model)
    if metrics is not None:
        metrics["worker_seconds"] = time.perf_counter() - start
        for key in (
            "worker_reused",
            "model_load_seconds",
            "edit_seconds",
            "inference_seconds",
            "peak_allocated_mib",
        ):
            if key in result:
                metrics[key] = result[key]
    return result["output_image"]


def _targets(step):
    return set(step.get("accessory_targets", _accessory_classes(step["prompt"])))


def _joint_edit(steps, protected, vision):
    """Combine only a validated hand repair and a nearby wrist/finger accessory."""
    if len(steps) != 2 or {s["operator"] for s in steps} != {"hand_edit", "image_edit"}:
        return None
    image_step = next(s for s in steps if s["operator"] == "image_edit")
    targets = _targets(steps[0]) | _targets(steps[1])
    if (
        not _targets(image_step)
        or targets.intersection(protected)
        or not targets <= {"ring", "watch", "bracelet"}
    ):
        return None
    suffix = " Preserve all areas outside the requested edit."
    prompt = " ".join(s["prompt"].removesuffix(suffix) for s in steps)
    sides = set(re.findall(r"\b(left|right)\b", prompt.lower()))
    if len(sides) > 1 or not near_hands(vision, targets):
        return None
    return {
        "operator": "hand_edit",
        "prompt": prompt + suffix,
        "accessory_targets": sorted(targets),
    }


class ExecutionAgent(BaseAgent):
    def __init__(self, device, vision, editor="qwen"):
        self.device = device
        self.vision = vision
        self.editor = editor

    def run(self, plan, current_image, paths, iteration, *, protected=(), fast_s2=False):
        log = []
        steps = plan["steps"]
        start = time.perf_counter()
        combined = None
        if fast_s2 and self.editor == "klein_masked_ref":
            try:
                combined = _joint_edit(steps, protected, self.vision)
            except Exception as exc:
                raise ExecutionFailure("hand_edit", exc, self.editor) from exc
        for i, step in enumerate([combined] if combined else steps):
            out = Path(paths.session_dir) / f"s2_{iteration}_{i}.png"
            entry = {"step": step}
            if combined:
                entry["combined_operators"] = [s["operator"] for s in steps]
            metrics = {}
            try:
                if step["operator"] == "accessory_restore":
                    current_image = self.vision.restore(current_image, step["labels"], out)
                else:
                    prompt = step["prompt"]
                    options = {}
                    masked = None
                    if self.editor == "klein_masked_ref":
                        targets = _targets(step)
                        hands = step["operator"] == "hand_edit" or re.search(
                            r"\b(hands?|fingers?|thumbs?|wrists?|forearms?|arms?|gestures?)\b",
                            prompt,
                            re.IGNORECASE,
                        )
                        if not hands and not targets:
                            raise MaskUnavailable(
                                "Chế độ dùng mặt nạ của Klein chỉ hỗ trợ sửa bàn tay và phụ kiện."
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
                        metrics["reference_seconds"] = time.perf_counter() - start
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
                        metrics=metrics,
                        fast_s2=fast_s2,
                        **options,
                    )
                    blend_start = time.perf_counter()
                    current_image = masked.finish() if masked else result
                    if masked:
                        metrics["blend_seconds"] = time.perf_counter() - blend_start
                        entry["masking"] = masked.details
                    entry.update(editor=self.editor, steps=EDIT_STEPS[self.editor])
            except Exception as exc:
                raise ExecutionFailure(step["operator"], exc, self.editor) from exc
            metrics["total_seconds"] = time.perf_counter() - start
            log.append({**entry, "output": current_image, "timing": metrics})
            start = time.perf_counter()
        return {"current_image": current_image, "execution_log": log}
