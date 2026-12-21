import os
import shutil
import time
from pathlib import Path

from PIL import Image, ImageOps

from .base import BaseAgent
from .workers import call

PRIMARY_MODELS = {"decovton": "DeCo-VTON", "catvton": "CatVTON"}


def select_candidate(primary, oot, score, primary_model="catvton"):
    scores = {primary_model: score(primary), "ootdiffusion": score(oot)}
    best = max(scores, key=lambda k: -2 if scores[k] is None else scores[k])
    delta = None if None in scores.values() else abs(scores[primary_model] - scores["ootdiffusion"])
    return {
        f"similarity_{primary_model}": scores[primary_model],
        "similarity_ootdiffusion": scores["ootdiffusion"],
        "selected_image": primary if best == primary_model else oot,
        "selected_model": best,
        "s_pose": scores[best],
        "delta": delta,
    }


def deco_preset(cloth_type, dataset, resolution):
    if dataset == "auto":
        dataset = "vitonhd" if cloth_type == "upper" else "dresscode"
    if dataset not in ("vitonhd", "dresscode") or resolution not in (512, 1024):
        raise ValueError(
            "DeCo-VTON supports vitonhd or dresscode at a height of 512 or 1024 pixels."
        )
    if dataset == "vitonhd" and cloth_type != "upper":
        raise ValueError("VITON-HD supports only tops. Choose auto or dresscode.")
    return dataset


def prepare_mask(source, destination):
    with Image.open(source) as image:
        mask = ImageOps.exif_transpose(image).convert("L")
    threshold = 1 if mask.getextrema()[1] == 1 else 128
    mask = mask.point(lambda x: 255 if x >= threshold else 0)
    if mask.getextrema() != (0, 255):
        raise ValueError(
            "The DeCo-VTON mask must have white areas to change and black areas to preserve."
        )
    mask.save(destination)


def run_deco(person, cloth, mask, output, *, dataset, resolution, device, steps, cfg, seed):
    return call(
        "deco",
        {
            "person": str(person),
            "cloth": str(cloth),
            "mask": str(mask),
            "output": str(output),
            "steps": int(steps),
            "guidance_scale": cfg,
            "seed": int(seed),
        },
        device=device,
        dataset=dataset,
        resolution=int(resolution),
        model_dir=os.getenv("DECOVTON_MODEL_DIR"),
        vae_repo=os.getenv("DECOVTON_VAE", "stabilityai/sd-vae-ft-mse"),
        scheduler_repo=os.getenv(
            "DECOVTON_SCHEDULER", "stable-diffusion-v1-5/stable-diffusion-inpainting"
        ),
        low_vram=os.getenv("CRAFTO_LOW_VRAM") == "1",
    )


def run_cat(paths, cloth_type, device, steps, cfg, seed):
    cat = Path(os.getenv("CATVTON_REPO_ROOT", ".")).resolve()
    if not (cat / "model/pipeline.py").is_file():
        raise ValueError("Check CATVTON_REPO_ROOT or choose DeCo-VTON.")
    return call(
        "cat",
        {
            "person_path": paths.person,
            "cloth_path": paths.cloth,
            "cloth_type": cloth_type,
            "output_path": paths.primary,
            "width": 768,
            "height": 1024,
            "num_inference_steps": int(steps),
            "guidance_scale": cfg,
            "seed": int(seed),
        },
        root=str(cat),
        device=device,
        base_model_path="booksforcharlie/stable-diffusion-inpainting",
        resume_path="zhengchong/CatVTON",
        mixed_precision="bf16",
        allow_tf32=True,
    )


class TryonAgent(BaseAgent):
    """Generate once, or score an existing matched pair of candidates."""

    def run(
        self,
        paths,
        vision,
        cloth_type,
        primary_model,
        primary_steps,
        primary_cfg,
        oot_steps,
        oot_cfg,
        seed,
        oot_mode,
        device,
        reuse=False,
        deco_dataset="auto",
        deco_resolution=1024,
        deco_mask=None,
    ):
        start = time.perf_counter()
        meta = {}
        if not reuse:
            oot = Path(os.getenv("OOT_REPO_ROOT", ".")).resolve()
            if not (oot / "utils_ootd.py").is_file():
                raise ValueError(
                    "Point OOT_REPO_ROOT to the run directory or upload both candidate images."
                )
            mode = ("hd" if cloth_type == "upper" else "dc") if oot_mode == "auto" else oot_mode
            if mode not in ("hd", "dc") or (mode == "hd" and cloth_type != "upper"):
                raise ValueError(
                    "OOT mode hd supports only tops. Choose auto or dc for bottoms and dresses."
                )
            oot_job = {
                "person": paths.person,
                "cloth": paths.cloth,
                "cloth_type": cloth_type,
                "output": paths.oot,
                "steps": int(oot_steps),
                "guidance_scale": oot_cfg,
                "seed": int(seed),
            }
            if primary_model == "decovton":
                if deco_dataset == "auto":
                    deco_dataset = deco_preset(cloth_type, deco_dataset, deco_resolution)
                mask = str(Path(paths.session_dir) / "deco_mask.png")
                if deco_mask:
                    prepare_mask(deco_mask, mask)
                else:
                    # OOT already computes a binary inpainting mask for this person.
                    oot_job["mask_output"] = mask
            else:
                meta["catvton_meta"] = run_cat(
                    paths, cloth_type, device, primary_steps, primary_cfg, seed
                )
            meta["oot_meta"] = call(
                "oot",
                oot_job,
                root=str(oot),
                mode=mode,
                device_id=int(os.getenv("OOT_DEVICE_ID", "0")),
            )
            if primary_model == "decovton":
                info = run_deco(
                    paths.person,
                    paths.cloth,
                    mask,
                    paths.primary,
                    dataset=deco_dataset,
                    resolution=deco_resolution,
                    device=device,
                    steps=primary_steps,
                    cfg=primary_cfg,
                    seed=seed,
                )
                meta["decovton_meta"] = {
                    **info,
                    "mask": mask,
                    "mask_source": "provided" if deco_mask else "oot",
                }
        generated = time.perf_counter()
        selection = select_candidate(paths.primary, paths.oot, vision.pose_score, primary_model)
        shutil.copyfile(selection["selected_image"], paths.selected)
        return {
            **meta,
            "selection": selection,
            "selected_image": paths.selected,
            "reused": reuse,
            "generation_seconds": generated - start,
            "seconds": time.perf_counter() - start,
        }
