"""Compare local edits on a frozen candidate without running Gradio, Gemini or VTON."""

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.execution_agents import EDIT_STEPS, EDIT_WORKERS
from agents.workers import call, close_workers, interpreter
from baselines import _ONE_STEP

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


def preview(images, output):
    canvas = Image.new("RGB", (480 * len(images), 680), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (name, path) in enumerate(images):
        with Image.open(path) as image:
            image.thumbnail((476, 640))
            canvas.paste(
                image, (i * 480 + (480 - image.width) // 2, 36 + (640 - image.height) // 2)
            )
        draw.text((i * 480 + 8, 6), name, fill="black", font_size=18)
    canvas.save(output)


def klein_models(model, revision, *, with_reference=False):
    title = "FLUX.2 Klein 4B" if revision else "Klein (local)"
    baseline = title + " (no reference)" if with_reference else title
    models = [("klein", model, EDIT_STEPS["klein"], baseline, revision)]
    if with_reference:
        models.append(
            ("klein_ref", model, EDIT_STEPS["klein_ref"], title + " + original photo", revision)
        )
    return models


def trial(session, models, prompt, seed, device, *, standalone=True):
    source = session / "selected_best.png"
    original = session / "person_input.png"
    with_reference = any(key == "klein_ref" for key, *_ in models)
    if with_reference and not original.is_file():
        raise ValueError("The reference comparison requires person_input.png in the session.")
    images = [("Before", source)]
    if original.is_file():
        label = "Original person (reference)" if with_reference else "Original (display only)"
        images.insert(0, (label, original))
    folder = Path(tempfile.mkdtemp(prefix="klein_", dir=session.parent))
    print(f"Output directory: {folder}", flush=True)
    report = {"input": str(source), "prompt": prompt, "seed": seed, "device": device, "results": {}}
    for key, model, steps, title, revision in models:
        job = {
            "input_path": str(source),
            "output_path": str(folder / f"{key}.png"),
            "prompt": prompt,
            "steps": steps,
            "seed": seed,
            "measure": True,
        }
        if key == "klein_ref":
            job["reference_path"] = str(original)
        kind = EDIT_WORKERS.get(key, key)
        start = time.perf_counter()
        try:
            result = call(kind, job, model=str(model), device=device)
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
        path = Path(result["output_image"])
        with Image.open(path) as image:
            result["size"] = list(image.size)
        if with_reference:
            result["reference_path"] = job.get("reference_path")
        report["results"][key] = result
        images.append((title, path))
        # Preserve completed variants even if a later edit fails.
        (folder / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        preview(images, folder / "comparison.png")
        print(json.dumps(result, indent=2), flush=True)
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
    parser.add_argument("--qwen", action="store_true", help="Also run the installed Qwen editor.")
    args = parser.parse_args()
    if not (args.session / "selected_best.png").is_file() or not args.prompt.strip():
        parser.error("Provide a valid session and a nonempty edit prompt.")
    if args.ref and not (args.session / "person_input.png").is_file():
        parser.error("--ref requires person_input.png in the session.")
    import torch

    device = os.getenv("CRAFTO_DEVICE", "cuda")
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("A CUDA GPU with BF16 support is required. No weights downloaded.")
        print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    elif device != "cpu" or not os.getenv("KLEIN_MODEL_DIR"):
        parser.error("Use cuda, or cpu with a local KLEIN_MODEL_DIR for offline tests.")
    model, revision = checkpoint(args.data)
    models = klein_models(model, revision, with_reference=args.ref)
    if args.qwen:
        qwen = Path(os.getenv("HAND_EDIT_MODEL", args.data / "qwen"))
        if not (qwen / "model_index.json").is_file() or not os.access(interpreter("edit"), os.X_OK):
            print("Qwen skipped: local checkpoint or edit environment missing.", file=sys.stderr)
        else:
            models.append(("edit", qwen, EDIT_STEPS["qwen"], "Qwen Image Edit", None))
    folder = trial(args.session, models, args.prompt, args.seed, device)
    print(f"Comparison: {folder / 'comparison.png'}")


if __name__ == "__main__":
    main()
