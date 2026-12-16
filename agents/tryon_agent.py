import os
import shutil
import time
from pathlib import Path

from .base import BaseAgent
from .workers import call


def select_candidate(cat, oot, score):
    scores = {"catvton": score(cat), "ootdiffusion": score(oot)}
    best = max(scores, key=lambda k: -2 if scores[k] is None else scores[k])
    delta = None if None in scores.values() else abs(scores["catvton"] - scores["ootdiffusion"])
    return {
        "similarity_catvton": scores["catvton"],
        "similarity_ootdiffusion": scores["ootdiffusion"],
        "selected_image": cat if best == "catvton" else oot,
        "selected_model": best,
        "s_pose": scores[best],
        "delta": delta,
    }


class TryonAgent(BaseAgent):
    """Generate once, or score an existing matched pair of candidates."""

    def run(
        self,
        paths,
        vision,
        cloth_type,
        catvton_steps,
        catvton_cfg,
        oot_steps,
        oot_cfg,
        seed,
        oot_mode,
        device,
        reuse=False,
    ):
        start = time.perf_counter()
        meta = {}
        if not reuse:
            cat = Path(os.getenv("CATVTON_REPO_ROOT", ".")).resolve()
            oot = Path(os.getenv("OOT_REPO_ROOT", ".")).resolve()
            if not (cat / "model/pipeline.py").is_file() or not (oot / "utils_ootd.py").is_file():
                raise ValueError(
                    "Kiểm tra CATVTON_REPO_ROOT và OOT_REPO_ROOT (thư mục run), "
                    "hoặc tải lên cả hai ảnh ứng viên."
                )
            meta["catvton_meta"] = call(
                "cat",
                {
                    "person_path": paths.person,
                    "cloth_path": paths.cloth,
                    "cloth_type": cloth_type,
                    "output_path": paths.catvton,
                    "width": 768,
                    "height": 1024,
                    "num_inference_steps": int(catvton_steps),
                    "guidance_scale": catvton_cfg,
                    "seed": int(seed),
                },
                root=str(cat),
                device=device,
                base_model_path="booksforcharlie/stable-diffusion-inpainting",
                resume_path="zhengchong/CatVTON",
                mixed_precision="bf16",
                allow_tf32=True,
            )
            mode = ("hd" if cloth_type == "upper" else "dc") if oot_mode == "auto" else oot_mode
            meta["oot_meta"] = call(
                "oot",
                {
                    "person": paths.person,
                    "cloth": paths.cloth,
                    "cloth_type": cloth_type,
                    "output": paths.oot,
                    "steps": int(oot_steps),
                    "guidance_scale": oot_cfg,
                    "seed": int(seed),
                },
                root=str(oot),
                mode=mode,
                device_id=int(os.getenv("OOT_DEVICE_ID", "0")),
            )
        generated = time.perf_counter()
        selection = select_candidate(paths.catvton, paths.oot, vision.pose_score)
        shutil.copyfile(selection["selected_image"], paths.selected)
        return {
            **meta,
            "selection": selection,
            "selected_image": paths.selected,
            "reused": reuse,
            "generation_seconds": generated - start,
            "seconds": time.perf_counter() - start,
        }
