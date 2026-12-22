"""Compare local edits on a frozen candidate without running Gradio, Gemini or VTON."""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.execution_agents import EDIT_STEPS, EDIT_WORKERS
from agents.masked_reference import MaskedEdit, MaskUnavailable
from agents.perception_agents import LocalVision
from agents.signals import DEFAULT_THRESHOLDS
from agents.workers import call, close_workers, interpreter
from baselines import _ONE_STEP
from scripts.klein_ablation import export_trial, preview

REPO = "black-forest-labs/FLUX.2-klein-4B"
# Skip the duplicate single-file release and example images.
FILES = [
    "model_index.json",
    "scheduler/*",
    "tokenizer/*",
    "text_encoder/*",
    "transformer/*",
    "vae/*",
]


def checkpoint(data):
    from huggingface_hub import model_info, snapshot_download
    from huggingface_hub.utils import filter_repo_objects

    if os.getenv("KLEIN_MODEL_DIR"):
        model = Path(os.environ["KLEIN_MODEL_DIR"]).resolve()
        if not (model / "model_index.json").is_file():
            raise SystemExit("KLEIN_MODEL_DIR must contain a Diffusers model_index.json.")
        return model, None

    model = data / "klein-4b"
    model.mkdir(parents=True, exist_ok=True)
    info = model_info(REPO, files_metadata=True)
    sizes = {item.rfilename: item.size for item in info.siblings}
    files = list(filter_repo_objects(sizes, allow_patterns=FILES))
    if "model_index.json" not in files or any(sizes[f] is None for f in files):
        raise SystemExit("Cannot verify the Klein checkpoint file list and sizes.")
    needed = sum(
        sizes[f]
        for f in files
        if not (model / f).is_file() or (model / f).stat().st_size != sizes[f]
    )
    free = shutil.disk_usage(model).free
    print(
        f"Klein download estimate {needed / 2**30:.2f} GiB, free {free / 2**30:.2f} GiB at {model}",
        flush=True,
    )
    if needed + 2 * 2**30 > free:
        raise SystemExit("Insufficient space for the Klein checkpoint.")
    snapshot_download(REPO, revision=info.sha, local_dir=model, allow_patterns=FILES, max_workers=2)
    return model, info.sha


def local_qwen(data):
    qwen = Path(os.getenv("HAND_EDIT_MODEL", data / "qwen"))
    if (qwen / "model_index.json").is_file() and shutil.which(interpreter("edit")):
        return ("edit", qwen, EDIT_STEPS["qwen"], "Qwen Image Edit", None)
    return None


def klein_models(model, revision, *, with_reference=False, masked=False):
    title = "FLUX.2 Klein 4B" if revision else "Klein (local)"
    with_reference = with_reference or masked
    baseline = title + " (no reference)" if with_reference else title
    models = [("klein", model, EDIT_STEPS["klein"], baseline, revision)]
    if with_reference:
        models.append(
            ("klein_ref", model, EDIT_STEPS["klein_ref"], title + " + original photo", revision)
        )
    if masked:
        models.append(
            (
                "klein_masked_ref",
                model,
                EDIT_STEPS["klein_masked_ref"],
                title + " + masked reference",
                revision,
            )
        )
    return models


def trial(session, models, prompt, seed, device, *, standalone=True, qwen_data=None):
    source = session / "selected_best.png"
    original = session / "person_input.png"
    with_reference = any(key in ("klein_ref", "klein_masked_ref") for key, *_ in models)
    if with_reference and not original.is_file():
        raise ValueError("The reference comparison requires person_input.png in the session.")
    images = [("Before", source)]
    if original.is_file():
        label = "Original person (reference)" if with_reference else "Original (display only)"
        images.insert(0, (label, original))
    folder = Path(tempfile.mkdtemp(prefix="klein_", dir=session.parent))
    print(f"Output directory: {folder}", flush=True)
    report = {"input": str(source), "prompt": prompt, "seed": seed, "device": device, "results": {}}
    if qwen_data is not None:
        qwen = local_qwen(qwen_data)
        if qwen:
            models = [*models, qwen]
        else:
            reason = "Qwen skipped. Check the local HAND_EDIT_MODEL and edit environment."
            report["results"]["edit"] = {"status": "skipped", "reason": reason}
            print(reason, file=sys.stderr)
    for key, model, steps, title, revision in models:
        output = folder / f"{key}.png"
        job = {
            "input_path": str(source),
            "output_path": str(output),
            "prompt": prompt,
            "steps": steps,
            "seed": seed,
            "measure": True,
        }
        kind = EDIT_WORKERS.get(key, key)
        start = time.perf_counter()
        masked = None
        result = {}
        try:
            if key == "klein_ref":
                job["reference_path"] = str(original)
            elif key == "klein_masked_ref":
                # Write all perception artifacts in this trial, never in the original session.
                paths = SimpleNamespace(person=str(original), session_dir=str(folder))
                vision = LocalVision(paths, DEFAULT_THRESHOLDS)
                masked = MaskedEdit(vision, str(source), output)
                job.update(reference_path=str(masked.reference), output_path=str(masked.raw))
            result = call(kind, job, model=str(model), device=device)
            if masked:
                result.update(output_image=masked.finish(), masking=masked.details)
        except MaskUnavailable as exc:
            # A failed final mask can still leave a valid raw edit for K2.
            if masked:
                result.pop("output_image", None)
                result["masking"] = masked.details
            result.update(status="skipped", reason=str(exc))
        except (OSError, RuntimeError, TimeoutError) as exc:
            if key != "edit" or "klein_masked_ref" not in report["results"]:
                raise
            result = {"status": "failed", "reason": f"Qwen worker failed ({type(exc).__name__})."}
        finally:
            # In Gradio, respect the app's worker pool and CRAFTO_LOW_VRAM setting.
            if standalone:
                close_workers()
        result.update(
            total_seconds=time.perf_counter() - start,
            model=str(model),
            revision=revision,
            steps=steps,
            label=title,
        )
        if with_reference:
            result["reference_path"] = job.get("reference_path")
        report["results"][key] = result
        if result.get("status") in ("skipped", "failed"):
            (folder / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"{title}: {result['reason']}", file=sys.stderr)
            continue
        path = Path(result["output_image"])
        with Image.open(path) as image:
            result["size"] = list(image.size)
        images.append((title, path))
        # Preserve completed variants even if a later edit fails.
        (folder / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        preview(images, folder / "comparison.png")
        print(json.dumps(result, indent=2), flush=True)
    if "klein_masked_ref" in report["results"]:
        export_trial(folder, report)
        print(f"Ablation: {folder / 'ablation.png'}", flush=True)
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--prompt", default=_ONE_STEP)
    parser.add_argument("--seed", type=int, default=555)
    parser.add_argument(
        "--ref",
        "--with-reference",
        action="store_true",
        help="Also run Klein using the original person_input.png as a second image.",
    )
    parser.add_argument(
        "--masked-ref",
        action="store_true",
        help="Compare all three Klein modes, including a local hand/accessory reference and composite.",
    )
    parser.add_argument("--qwen", action="store_true", help="Also run the installed Qwen editor.")
    args = parser.parse_args()
    if not (args.session / "selected_best.png").is_file() or not args.prompt.strip():
        parser.error("Provide a valid session and a nonempty edit prompt.")
    if (args.ref or args.masked_ref) and not (args.session / "person_input.png").is_file():
        parser.error("--ref or --masked-ref requires person_input.png in the session.")
    if args.masked_ref:
        for worker in ("pose", "yolo"):
            if not shutil.which(interpreter(worker)):
                parser.error(
                    f"--masked-ref requires the {worker} worker. Run scripts/setup.sh cpu."
                )
    import torch

    device = os.getenv("CRAFTO_DEVICE", "cuda")
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("A CUDA GPU with BF16 support is required. No weights downloaded.")
        print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    elif device != "cpu" or not os.getenv("KLEIN_MODEL_DIR"):
        parser.error("Use cuda, or cpu with a local KLEIN_MODEL_DIR for offline tests.")
    model, revision = checkpoint(args.data)
    models = klein_models(model, revision, with_reference=args.ref, masked=args.masked_ref)
    folder = trial(
        args.session,
        models,
        args.prompt,
        args.seed,
        device,
        qwen_data=args.data if args.qwen else None,
    )
    print(f"Comparison: {folder / 'comparison.png'}")


if __name__ == "__main__":
    main()
