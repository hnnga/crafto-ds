import os
from pathlib import Path

from .base import BaseAgent
from .workers import call


def edit_image(path, output, prompt, device, steps=10, seed=0):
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
        model=os.getenv("HAND_EDIT_MODEL", "ovedrive/qwen-image-edit-4bit"),
    )["output_image"]


class ExecutionAgent(BaseAgent):
    def __init__(self, device, vision):
        self.device = device
        self.vision = vision

    def run(self, plan, current_image, paths, iteration):
        log = []
        for i, step in enumerate(plan["steps"]):
            out = Path(paths.session_dir) / f"s2_{iteration}_{i}.png"
            if step["operator"] == "accessory_restore":
                current_image = self.vision.restore(current_image, step["labels"], out)
            else:
                current_image = edit_image(current_image, out, step["prompt"], self.device)
            log.append({"step": step, "output": current_image})
        return {"current_image": current_image, "execution_log": log}
