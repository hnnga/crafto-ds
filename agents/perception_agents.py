import time
from typing import Any, Dict

from .base import BaseAgent
from .utils import gemini_retry


class AccessoryDetectionAgent(BaseAgent):
    """Detects missing accessories by comparing the original person image against the try-on output using YOLOE."""

    def run(
        self,
        person_path: str,
        tryon_path: str,
        conf: float = 0.15,
    ) -> Dict[str, Any]:
        from app import detect_accessories_on_image

        print("[AccessoryDetection] Running YOLOE on person + try-on...", flush=True)
        t0 = time.time()
        person_result = detect_accessories_on_image(person_path, conf=conf)
        tryon_result = detect_accessories_on_image(tryon_path, conf=conf)

        person_labels = {d["label"] for d in person_result.get("detections", [])}
        tryon_labels = {d["label"] for d in tryon_result.get("detections", [])}
        missing = sorted(person_labels - tryon_labels)

        print(
            f"[AccessoryDetection] Done ({time.time() - t0:.1f}s) | "
            f"person={person_result.get('count', 0)} | "
            f"tryon={tryon_result.get('count', 0)} | "
            f"missing={missing or 'none'}",
            flush=True,
        )

        return {
            "person_accessories": person_result,
            "tryon_accessories": tryon_result,
            "missing_accessories": missing,
            "has_missing": len(missing) > 0,
            "person_count": person_result.get("count", 0),
        }


class HandDistortionDetectionAgent(BaseAgent):
    """Checks whether visible hands are anatomically realistic using a Vision-Language Model (Gemini)."""

    def __init__(self, api_key: str, model_name: str = "gemini-3.5-flash"):
        self.api_key = api_key
        self.model_name = model_name

    def run(self, image_path: str) -> Dict[str, Any]:
        from app import detect_hand_distortion_single_image

        print(f"[HandDetection] Calling Gemini VLM ({self.model_name})...", flush=True)
        t0 = time.time()
        result = gemini_retry(lambda: detect_hand_distortion_single_image(
            image_path=image_path,
            api_key=self.api_key,
            model_name=self.model_name,
        ))
        print(
            f"[HandDetection] Done ({time.time() - t0:.1f}s) | "
            f"distorted={result.get('distorted', False)}",
            flush=True,
        )
        return result
