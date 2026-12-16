import shutil
import time
from typing import Any, Dict

from .base import BaseAgent


class TryonAgent(BaseAgent):
    """Generates try-on candidates with CatVTON and OOTDiffusion, then selects the best by pose cosine similarity."""

    def __init__(self, device: str = "cuda"):
        self.device = device

    def run(
        self,
        person_path: str,
        cloth_path: str,
        cloth_type: str,
        paths: Any,
        catvton_steps: int = 50,
        catvton_cfg: float = 2.5,
        oot_steps: int = 40,
        oot_cfg: float = 2.0,
        seed: int = 42,
        pose_threshold: float = 0.5,
        oot_mode: str = "auto",
    ) -> Dict[str, Any]:
        from app import run_catvton, run_oot_subprocess, select_better_tryon

        t_total = time.time()

        print(f"\n[TryonAgent] CatVTON starting ({catvton_steps} steps)...", flush=True)
        t0 = time.time()
        cat_meta = run_catvton(
            person_path=person_path,
            cloth_path=cloth_path,
            cloth_type=cloth_type,
            output_path=paths.catvton,
            num_inference_steps=catvton_steps,
            guidance_scale=catvton_cfg,
            seed=seed,
            device=self.device,
        )
        print(f"[TryonAgent] CatVTON done ({time.time() - t0:.1f}s)", flush=True)

        print(f"[TryonAgent] OOTDiffusion starting ({oot_steps} steps, mode={oot_mode})...", flush=True)
        t0 = time.time()
        oot_meta = run_oot_subprocess(
            person_path=person_path,
            cloth_path=cloth_path,
            cloth_type=cloth_type,
            output_path=paths.oot,
            steps=oot_steps,
            guidance_scale=oot_cfg,
            seed=seed,
            mode=oot_mode,
            device_id=0,
        )
        print(f"[TryonAgent] OOTDiffusion done ({time.time() - t0:.1f}s)", flush=True)

        print("[TryonAgent] Comparing pose similarity...", flush=True)
        t0 = time.time()
        selection = select_better_tryon(
            person_image=person_path,
            catvton_image=paths.catvton,
            oot_image=paths.oot,
            threshold=pose_threshold,
        )
        shutil.copy2(selection["selected_image"], paths.selected)

        sim_cat = selection.get("similarity_catvton")
        sim_oot = selection.get("similarity_ootdiffusion")
        sim_cat_str = f"{sim_cat:.3f}" if sim_cat is not None else "n/a"
        sim_oot_str = f"{sim_oot:.3f}" if sim_oot is not None else "n/a"
        print(
            f"[TryonAgent] Selected: {selection['selected_model']} "
            f"(catvton={sim_cat_str}, oot={sim_oot_str}) ({time.time() - t0:.1f}s)",
            flush=True,
        )
        print(f"[TryonAgent] Total ({time.time() - t_total:.1f}s)", flush=True)

        return {
            "catvton_meta": cat_meta,
            "oot_meta": oot_meta,
            "selection": selection,
            "selected_image": paths.selected,
        }
