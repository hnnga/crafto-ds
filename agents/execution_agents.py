import time
from pathlib import Path
from typing import Any, Dict

from .base import BaseAgent


class HandEditingAgent(BaseAgent):
    """Fixes distorted hands using Qwen-Image-Edit via subprocess."""

    def __init__(self, device: str = "cuda"):
        self.device = device

    def run(
        self,
        input_path: str,
        output_path: str,
        prompt: str,
        steps: int = 10,
        seed: int = 0,
    ) -> Dict[str, Any]:
        from app import run_hand_edit_subprocess

        print(f"[HandEditing] Qwen-Image-Edit starting ({steps} steps)...", flush=True)
        t0 = time.time()
        meta = run_hand_edit_subprocess(
            input_path=input_path,
            output_path=output_path,
            prompt=prompt,
            steps=steps,
            seed=seed,
            device=self.device,
        )
        print(f"[HandEditing] Done ({time.time() - t0:.1f}s)", flush=True)
        return {
            "applied": True,
            "input": input_path,
            "output": meta["output_image"],
            "prompt": prompt,
        }


class AccessoryEditingAgent(BaseAgent):
    """Restores missing accessories from the original person image using segmentation masks and mask-guided compositing."""

    def run(
        self,
        person_path: str,
        tryon_path: str,
        output_path: str,
    ) -> Dict[str, Any]:
        from app import restore_accessories_from_source

        print("[AccessoryEditing] Restoring accessories via mask compositing...", flush=True)
        t0 = time.time()
        meta = restore_accessories_from_source(
            src_image_path=person_path,
            dst_image_path=tryon_path,
            output_path=output_path,
        )
        print(
            f"[AccessoryEditing] Done ({time.time() - t0:.1f}s) | "
            f"restored={meta.get('restored_count', 0)} {meta.get('restored_labels', [])}",
            flush=True,
        )
        return {
            "applied": True,
            "input": tryon_path,
            "output": meta["output_image"],
            "restored_count": meta.get("restored_count", 0),
            "restored_labels": meta.get("restored_labels", []),
        }


class ExecutionAgent(BaseAgent):
    """Executes a correction plan from the Planning Agent, applying editing steps in priority order."""

    def __init__(self, device: str = "cuda"):
        self.hand_editor = HandEditingAgent(device=device)
        self.accessory_editor = AccessoryEditingAgent()

    def run(
        self,
        plan: Dict[str, Any],
        current_image: str,
        person_path: str,
        paths: Any,
        iteration: int = 0,
    ) -> Dict[str, Any]:
        steps = sorted(plan.get("steps", []), key=lambda s: s.get("priority", 99))
        execution_log = []

        for step in steps:
            operator = step.get("operator")

            if operator == "hand_edit":
                out_path = str(Path(paths.session_dir) / f"hand_fixed_iter{iteration}.png")
                result = self.hand_editor.run(
                    input_path=current_image,
                    output_path=out_path,
                    prompt=step.get("prompt", ""),
                )
                current_image = result["output"]

            elif operator == "accessory_restore":
                out_path = str(Path(paths.session_dir) / f"accessory_fixed_iter{iteration}.png")
                result = self.accessory_editor.run(
                    person_path=person_path,
                    tryon_path=current_image,
                    output_path=out_path,
                )
                current_image = result["output"]

            else:
                continue

            execution_log.append({"step": step, "result": result})

        return {
            "current_image": current_image,
            "execution_log": execution_log,
            "steps_applied": len(execution_log),
        }
