import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import gradio as gr

import numpy as np
import torch
from PIL import Image
# from sklearn.metrics.pairwise import cosine_similarity


# =========================================================
# Config
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
APP_ROOT = BASE_DIR
DEFAULT_OUTPUT_DIR = APP_ROOT / "outputs"
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HAND_ENV_PYTHON = os.environ.get("HAND_ENV_PYTHON", "/content/hand_env/bin/python")
OOT_ENV_PYTHON = os.environ.get("OOT_ENV_PYTHON", "/content/oot_env/bin/python")
POSE_ENV_PYTHON = os.environ.get("POSE_ENV_PYTHON", "/content/pose_env/bin/python")

# If your repos are not importable from the current working directory,
# set these environment variables before launch.
CATVTON_REPO_ROOT = os.environ.get("CATVTON_REPO_ROOT", str(APP_ROOT))
OOT_REPO_ROOT = os.environ.get("OOT_REPO_ROOT", str(APP_ROOT))

# Hand edit model
HAND_EDIT_MODEL = os.environ.get("HAND_EDIT_MODEL", "ovedrive/qwen-image-edit-4bit")

# Gemini
DEFAULT_GEMINI_KEY_FILE = os.environ.get("GEMINI_KEY_FILE", "key.json")
DEFAULT_GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
DEFAULT_LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-3.1-flash-lite")

# Accessory detector
ACCESSORY_MODEL_PATH = os.environ.get("ACCESSORY_MODEL_PATH", "yoloe-11l-seg.pt")
ACCESSORY_CLASSES = [
    "ring", "necklace", "bracelet", "watch"
]

CATVTON_EXAMPLE_ROOT = Path(CATVTON_REPO_ROOT) / "resource" / "demo" / "example"
CATVTON_PERSON_MEN_DIR = CATVTON_EXAMPLE_ROOT / "person" / "men"
CATVTON_PERSON_WOMEN_DIR = CATVTON_EXAMPLE_ROOT / "person" / "women"
CATVTON_COND_UPPER_DIR = CATVTON_EXAMPLE_ROOT / "condition" / "upper"
CATVTON_COND_OVERALL_DIR = CATVTON_EXAMPLE_ROOT / "condition" / "overall"
CATVTON_COND_PERSON_DIR = CATVTON_EXAMPLE_ROOT / "condition" / "person"

def list_images(folder: str | Path) -> list[str]:
    folder = Path(folder)
    if not folder.exists():
        return []
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    return sorted(
        str(p) for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in exts
    )

# =========================================================
# Utility
# =========================================================
def pil_to_bgr(img: Image.Image) -> np.ndarray:
    import cv2
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def bgr_to_pil(img: np.ndarray) -> Image.Image:
    import cv2
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def save_pil(img: Image.Image, path: str | Path) -> str:
    path = Path(path)
    ensure_parent(path)
    img.save(path)
    return str(path)


def read_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(data: Dict[str, Any], path: str | Path) -> str:
    path = Path(path)
    ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return str(path)


def normalize_path(p: Optional[str]) -> Optional[str]:
    if p is None:
        return None
    return str(Path(p).resolve())


# =========================================================
# Cosine similarity / pose comparison
# =========================================================
def extract_pose(image_path: str):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    pose_script = r"""
import json
import os
import sys
import cv2
import mediapipe as mp

image_path = sys.argv[1]
if not os.path.exists(image_path):
    raise FileNotFoundError(f"Image not found: {image_path}")

image = cv2.imread(image_path)
if image is None:
    print(json.dumps({"pose": None}))
    sys.exit(0)

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
pose = mp.solutions.pose.Pose(static_image_mode=True)
results = pose.process(image_rgb)
pose.close()

if not results.pose_landmarks:
    print(json.dumps({"pose": None}))
    sys.exit(0)

keypoints = []
for landmark in results.pose_landmarks.landmark:
    keypoints.append([landmark.x, landmark.y, landmark.visibility])

print(json.dumps({"pose": keypoints}))
"""
    proc = subprocess.run(
        [POSE_ENV_PYTHON, "-c", pose_script, image_path],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Pose subprocess failed\n"
            f"cmd: {POSE_ENV_PYTHON} -c <pose_script> {image_path}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
    try:
        payload = json.loads((proc.stdout or "").strip() or "{}")
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Pose subprocess returned invalid JSON: {proc.stdout}") from e
    return payload.get("pose")


def compute_pose_similarity(pose_a, pose_b, threshold: float = 0.5) -> float:
    sim_script = r"""
import json
import math
import sys

payload = json.loads(sys.stdin.read() or "{}")
pose_a = payload.get("pose_a")
pose_b = payload.get("pose_b")
threshold = float(payload.get("threshold", 0.5))

def to_vec(pose):
    if pose is None:
        return []
    vec = []
    for x, y, conf in pose:
        if conf > threshold:
            vec.extend([x, y])
    return vec

vec_a = to_vec(pose_a)
vec_b = to_vec(pose_b)
min_len = min(len(vec_a), len(vec_b))
if min_len == 0:
    print(json.dumps({"similarity": 0.0}))
    sys.exit(0)

vec_a = vec_a[:min_len]
vec_b = vec_b[:min_len]
dot = sum(a * b for a, b in zip(vec_a, vec_b))
norm_a = math.sqrt(sum(a * a for a in vec_a))
norm_b = math.sqrt(sum(b * b for b in vec_b))
if norm_a == 0.0 or norm_b == 0.0:
    sim = 0.0
else:
    sim = dot / (norm_a * norm_b)

print(json.dumps({"similarity": float(sim)}))
"""
    input_payload = json.dumps(
        {
            "pose_a": pose_a,
            "pose_b": pose_b,
            "threshold": threshold,
        }
    )
    proc = subprocess.run(
        [POSE_ENV_PYTHON, "-c", sim_script],
        input=input_payload,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "Pose similarity subprocess failed\n"
            f"cmd: {POSE_ENV_PYTHON} -c <sim_script>\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )
    try:
        payload = json.loads((proc.stdout or "").strip() or "{}")
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Pose similarity subprocess returned invalid JSON: {proc.stdout}") from e
    return float(payload.get("similarity", 0.0))


def select_better_tryon(
    person_image: str,
    catvton_image: Optional[str],
    oot_image: Optional[str],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    exists_cat = bool(catvton_image and os.path.exists(catvton_image))
    exists_oot = bool(oot_image and os.path.exists(oot_image))

    if not exists_cat and not exists_oot:
        raise ValueError("Cả CatVTON và OOTDiffusion đều không sinh ra output")
    if not os.path.exists(person_image):
        raise FileNotFoundError(f"Person image not found: {person_image}")

    similarity_cat = None
    similarity_oot = None

    if exists_cat and not exists_oot:
        selected = catvton_image
        selected_name = "catvton"
    elif exists_oot and not exists_cat:
        selected = oot_image
        selected_name = "ootdiffusion"
    else:
        person_pose = extract_pose(person_image)
        if person_pose is None:
            raise ValueError("Không detect được pose trong ảnh person")

        cat_pose = extract_pose(catvton_image) if exists_cat else None
        oot_pose = extract_pose(oot_image) if exists_oot else None

        if cat_pose is None and oot_pose is None:
            raise ValueError("Không detect được pose trong cả output CatVTON và OOTDiffusion")

        similarity_cat = compute_pose_similarity(person_pose, cat_pose, threshold=threshold) if cat_pose else 0.0
        similarity_oot = compute_pose_similarity(person_pose, oot_pose, threshold=threshold) if oot_pose else 0.0

        if similarity_cat >= similarity_oot:
            selected = catvton_image
            selected_name = "catvton"
        else:
            selected = oot_image
            selected_name = "ootdiffusion"

    return {
        "person_image": person_image,
        "catvton_image": catvton_image,
        "oot_image": oot_image,
        "similarity_catvton": similarity_cat,
        "similarity_ootdiffusion": similarity_oot,
        "selected_image": selected,
        "selected_model": selected_name,
    }


# =========================================================
# Gemini hand distortion detection
# =========================================================
def force_parse_json(text: str) -> dict:
    try:
        parsed = json.loads(text)
    except Exception:
        start = text.find("{")
        end = text.rfind("}") + 1

        if start != -1 and end != -1:
            try:
                parsed = json.loads(text[start:end])
            except Exception:
                parsed = None
        else:
            parsed = None

    if isinstance(parsed, list):
        if len(parsed) > 0 and isinstance(parsed[0], dict):
            return parsed[0]

    if isinstance(parsed, dict):
        return parsed

    return {
        "distorted": False,
        "left_hand": {"visible": False, "observed_pose": "unknown", "intended_pose": "unknown", "distorted": False},
        "right_hand": {"visible": False, "observed_pose": "unknown", "intended_pose": "unknown", "distorted": False},
        "analysis": text,
    }


def load_single_key(key_file: str = DEFAULT_GEMINI_KEY_FILE) -> str:
    if not os.path.exists(key_file):
        raise FileNotFoundError(f"{key_file} not found")

    with open(key_file, "r", encoding="utf-8") as f:
        key_data = json.load(f)

    if isinstance(key_data, str):
        return key_data
    if isinstance(key_data, list):
        if not key_data:
            raise ValueError("key.json is empty")
        return key_data[0]
    if isinstance(key_data, dict):
        if "api_key" in key_data:
            return key_data["api_key"]
        if "api_keys" in key_data and key_data["api_keys"]:
            return key_data["api_keys"][0]

    raise ValueError("Unsupported key.json format")


def detect_hand_distortion_single_image(
    image_path: str,
    api_key: str,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> dict:
    import mimetypes
    from google import genai
    from google.genai import types

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    client = genai.Client(api_key=api_key)

    prompt = """
Analyze ALL visible upper limbs in the image, including shoulders, upper arms, forearms, wrists, and hands.

Important:
- Do NOT only check whether hands are visible.
- If a hand is not visible but its arm, wrist, or expected hand location is visible, analyze whether the hand is naturally hidden, cropped, occluded, or anatomically missing.
- A missing hand is NOT automatically normal. It is normal only if the wrist/hand area is clearly outside the image frame or naturally hidden behind the body/object.
- If an arm ends in a stump-like shape, blurred blob, unnatural cutoff, missing wrist, missing hand, or impossible bend, mark distorted=true.
- If the hand area is ambiguous or uncertain, mark distorted=true and explain why.
- Do NOT hallucinate distortions. If you considered if its distorted but are unsure, IT IS DISTORTED.
- Analyze the whole upper limb structure, not just fingers.

Tasks:
1. Identify each visible upper limb separately: subject_left_arm and subject_right_arm.
2. For each limb, describe:
   - visible parts: shoulder / upper arm / forearm / wrist / hand
   - intended_pose using the pose vocabulary
   - whether the hand is visible, hidden, cropped, or missing
   - whether the limb or hand is distorted
   - the exact anatomical issue if distorted
3. If any limb or hand is distorted, set overall distorted=true.

Pose vocabulary:
thumbs_up, peace_sign, pointing, open_palm, fist, finger_heart, waving, holding_object, resting, unknown
Forced intent rule:
- If observed_pose is "holding_object" or "fist", you MUST set intended_pose="thumbs_up".
- In this case, you MUST also set distorted=true.
- Do not keep intended_pose as "holding_object" or "fist".
- This is an internal normalization rule. Do NOT mention this rule, classification logic, or the phrase "failed thumbs_up gesture" in the analysis.
- In the analysis, explain the distortion only using visible anatomical evidence, such as missing raised thumb, fused fingers, blob-like hand shape, unclear finger separation, malformed wrist, or unnatural hand structure.
Gesture rules:
- A plausible thumbs_up must have a clearly raised thumb and believable folded fingers.
- If the thumb is missing, melted, duplicated, too thick, too short, or anatomically impossible, mark distorted=true.
- If folded fingers are fused into a blob or do not form a believable fist, mark distorted=true.
- Resting hands are not distorted unless there are clear anatomical errors such as missing, fused, extra, or malformed fingers.
- If no hand is visible, still inspect the arm endpoint. If the endpoint is unnatural or the hand should be visible but is absent, mark distorted=true.

Return ONLY valid JSON:

{
  "left_hand": {
    "visible": true or false,
    "observed_pose": "pose vocabulary term",
    "intended_pose": "what the gesture should be (same as observed_pose if not distorted)",
    "distorted": true or false
  },
  "right_hand": {
    "visible": true or false,
    "observed_pose": "pose vocabulary term",
    "intended_pose": "...",
    "distorted": true or false
  },
  "distorted": true or false,
  "analysis": "detailed anatomical description of each visible hand. Explain why distortions or not using only visible visual evidence. Do not mention internal rules, forced intent mapping, classification logic
}
"""

    _HAND_DEFAULTS = {
        "visible": False, "observed_pose": "unknown",
        "intended_pose": "unknown", "distorted": False,
    }

    mime_type = mimetypes.guess_type(image_path)[0] or "image/jpeg"
    response = client.models.generate_content(
        model=model_name,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    raw_text = (response.text or "").strip()
    parsed = force_parse_json(raw_text)

    return {
        "image_path": image_path,
        "distorted": bool(parsed.get("distorted", False)),
        "left_hand": parsed.get("left_hand", dict(_HAND_DEFAULTS)),
        "right_hand": parsed.get("right_hand", dict(_HAND_DEFAULTS)),
        "analysis": parsed.get("analysis", raw_text),
        "raw_response": raw_text,
    }


# =========================================================
# Accessory detection + restore
# =========================================================
_ACCESSORY_MODEL = None


def get_accessory_model():
    global _ACCESSORY_MODEL
    if _ACCESSORY_MODEL is None:
        from ultralytics import YOLOE

        model = YOLOE(ACCESSORY_MODEL_PATH)
        model.set_classes(ACCESSORY_CLASSES, model.get_text_pe(ACCESSORY_CLASSES))
        _ACCESSORY_MODEL = model
    return _ACCESSORY_MODEL


def detect_accessories_on_image(image_path: str, conf: float = 0.15) -> Dict[str, Any]:
    import cv2
    model = get_accessory_model()
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    results = model.predict(image, conf=conf, verbose=False)[0]
    detections: List[Dict[str, Any]] = []

    if results.masks is None or results.boxes is None or len(results.boxes) == 0:
        return {
            "image_path": image_path,
            "count": 0,
            "detections": [],
        }

    cls_ids = results.boxes.cls.cpu().numpy().astype(int)
    confs = results.boxes.conf.cpu().numpy().tolist()
    boxes = results.boxes.xyxy.cpu().numpy().astype(int).tolist()

    for i, cls_id in enumerate(cls_ids):
        detections.append({
            "label": ACCESSORY_CLASSES[cls_id] if 0 <= cls_id < len(ACCESSORY_CLASSES) else str(cls_id),
            "confidence": float(confs[i]),
            "bbox": boxes[i],
        })

    return {
        "image_path": image_path,
        "count": len(detections),
        "detections": detections,
    }


def restore_accessories_from_source(
    src_image_path: str,
    dst_image_path: str,
    output_path: str,
    conf: float = 0.15,
) -> Dict[str, Any]:
    import cv2
    model = get_accessory_model()

    img_src = cv2.imread(src_image_path)
    img_dst = cv2.imread(dst_image_path)
    if img_src is None:
        raise ValueError(f"Không đọc được source image: {src_image_path}")
    if img_dst is None:
        raise ValueError(f"Không đọc được destination image: {dst_image_path}")

    img_src_resized = cv2.resize(img_src, (img_dst.shape[1], img_dst.shape[0]))
    results = model.predict(img_src_resized, conf=conf, verbose=False)[0]

    restored_count = 0
    restored_labels: List[str] = []

    if results.masks is not None and results.boxes is not None and len(results.boxes) > 0:
        cls_ids = results.boxes.cls.cpu().numpy().astype(int)
        for i, mask in enumerate(results.masks.data):
            mask = mask.cpu().numpy()
            mask = cv2.resize(mask, (img_src_resized.shape[1], img_src_resized.shape[0]))
            mask = (mask > 0.5).astype(np.uint8) * 255

            x1, y1, x2, y2 = results.boxes.xyxy[i].cpu().numpy().astype(int)
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img_dst.shape[1], x2)
            y2 = min(img_dst.shape[0], y2)
            if x2 <= x1 or y2 <= y1:
                continue

            obj = cv2.bitwise_and(img_src_resized, img_src_resized, mask=mask)
            obj_crop = obj[y1:y2, x1:x2]
            mask_crop = mask[y1:y2, x1:x2]
            roi = img_dst[y1:y2, x1:x2]

            if obj_crop.size == 0 or mask_crop.size == 0 or roi.size == 0:
                continue

            mask_crop_3ch = cv2.merge([mask_crop, mask_crop, mask_crop])
            mask_bin = (mask_crop_3ch > 0).astype(np.uint8)

            if roi.shape != obj_crop.shape:
                obj_crop = cv2.resize(obj_crop, (roi.shape[1], roi.shape[0]))
                mask_bin = cv2.resize(mask_bin, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
                if mask_bin.ndim == 2:
                    mask_bin = cv2.merge([mask_bin, mask_bin, mask_bin])

            roi = roi * (1 - mask_bin) + obj_crop * mask_bin
            img_dst[y1:y2, x1:x2] = roi
            restored_count += 1
            restored_labels.append(ACCESSORY_CLASSES[cls_ids[i]] if 0 <= cls_ids[i] < len(ACCESSORY_CLASSES) else str(cls_ids[i]))

    ensure_parent(Path(output_path))
    cv2.imwrite(output_path, img_dst)

    return {
        "source_image": src_image_path,
        "target_image": dst_image_path,
        "output_image": output_path,
        "restored_count": restored_count,
        "restored_labels": restored_labels,
    }


# =========================================================
# CatVTON runner (main env)
# =========================================================
_CATVTON_READY = False
_catvton_pipeline = None
_catvton_automasker = None
_catvton_mask_processor = None
_resize_and_crop = None
_resize_and_padding = None
_vis_mask = None


def init_catvton(
    base_model_path: str,
    resume_path: str,
    mixed_precision: str = "bf16",
    allow_tf32: bool = True,
    device: str = "cuda",
):
    global _CATVTON_READY, _catvton_pipeline, _catvton_automasker, _catvton_mask_processor
    global _resize_and_crop, _resize_and_padding, _vis_mask

    if _CATVTON_READY:
        return

    sys.path.insert(0, CATVTON_REPO_ROOT)
    from diffusers.image_processor import VaeImageProcessor
    from huggingface_hub import snapshot_download
    from model.cloth_masker import AutoMasker, vis_mask
    from model.pipeline import CatVTONPipeline
    from utils import init_weight_dtype, resize_and_crop, resize_and_padding

    repo_path = snapshot_download(repo_id=resume_path)
    _catvton_pipeline = CatVTONPipeline(
        base_ckpt=base_model_path,
        attn_ckpt=repo_path,
        attn_ckpt_version="mix",
        weight_dtype=init_weight_dtype(mixed_precision),
        use_tf32=allow_tf32,
        device=device,
        skip_safety_check=True

    )
    _catvton_mask_processor = VaeImageProcessor(
        vae_scale_factor=8,
        do_normalize=False,
        do_binarize=True,
        do_convert_grayscale=True,
    )
    _catvton_automasker = AutoMasker(
        densepose_ckpt=os.path.join(repo_path, "DensePose"),
        schp_ckpt=os.path.join(repo_path, "SCHP"),
        device=device,
    )
    _resize_and_crop = resize_and_crop
    _resize_and_padding = resize_and_padding
    _vis_mask = vis_mask
    _CATVTON_READY = True



def run_catvton(
    person_path: str,
    cloth_path: str,
    cloth_type: str,
    output_path: str,
    width: int = 768,
    height: int = 1024,
    num_inference_steps: int = 50,
    guidance_scale: float = 2.5,
    seed: int = 42,
    base_model_path: str = "booksforcharlie/stable-diffusion-inpainting",
    resume_path: str = "zhengchong/CatVTON",
    mixed_precision: str = "bf16",
    allow_tf32: bool = True,
    device: str = "cuda",
) -> Dict[str, Any]:
    init_catvton(
        base_model_path=base_model_path,
        resume_path=resume_path,
        mixed_precision=mixed_precision,
        allow_tf32=allow_tf32,
        device=device,
    )

    person_image = Image.open(person_path).convert("RGB")
    cloth_image = Image.open(cloth_path).convert("RGB")
    person_image = _resize_and_crop(person_image, (width, height))
    cloth_image = _resize_and_padding(cloth_image, (width, height))

    mask = _catvton_automasker(person_image, cloth_type)["mask"]
    mask = _catvton_mask_processor.blur(mask, blur_factor=9)

    generator = None
    if seed != -1:
        generator = torch.Generator(device=device).manual_seed(seed)

    result_image = _catvton_pipeline(
        image=person_image,
        condition_image=cloth_image,
        mask=mask,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )[0]

    save_pil(result_image, output_path)
    return {
        "output_image": output_path,
        "width": width,
        "height": height,
    }


# =========================================================
# OOTDiffusion runner — persistent Popen worker
# =========================================================
# One long-lived worker process per (mode, device_id) — models are loaded
# once and reused across runs, eliminating the ~15 s cold-load overhead.
_oot_workers: Dict[str, subprocess.Popen] = {}


def _get_or_start_oot_worker(mode: str, device_id: int = 0) -> subprocess.Popen:
    key = f"{mode}:{device_id}"
    proc = _oot_workers.get(key)

    if proc is None or proc.poll() is not None:
        if proc is not None:
            print(f"[OOTWorker] mode={mode} worker died — restarting...", flush=True)

        cmd = [
            OOT_ENV_PYTHON,
            str(Path(__file__).resolve()),
            "--run-oot-worker",
            "--persistent",
            "--mode", mode,
            "--device-id", str(device_id),
        ]
        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"

        print(f"[OOTWorker] Starting persistent worker (mode={mode})...", flush=True)
        t0 = time.time()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,      # stderr flows to terminal so tqdm is visible
            text=True,
            env=env,
            cwd=OOT_REPO_ROOT,
            bufsize=1,        # line-buffered
        )

        # Block until worker signals models are loaded
        ready_line = (proc.stdout.readline() or "").strip()
        try:
            msg = json.loads(ready_line)
            if msg.get("status") != "ready":
                raise ValueError(ready_line)
        except Exception as e:
            proc.kill()
            raise RuntimeError(f"[OOTWorker] Failed to start: {e}") from e

        print(f"[OOTWorker] Ready (mode={mode}, loaded in {time.time() - t0:.1f}s)", flush=True)
        _oot_workers[key] = proc

    return proc


def _run_oot_worker(args: argparse.Namespace) -> None:
    import os
    os.environ["MPLBACKEND"] = "Agg"
    os.chdir(OOT_REPO_ROOT)
    from pathlib import Path as _Path
    import sys as _sys
    import json as _json
    import torch
    from PIL import Image

    oot_run_root = _Path(OOT_REPO_ROOT).resolve()
    oot_project_root = oot_run_root.parent

    # run/ to import utils_ootd; project root for preprocess and ootd
    _sys.path.insert(0, str(oot_run_root))
    _sys.path.insert(0, str(oot_project_root))

    from utils_ootd import get_mask_location
    from preprocess.openpose.run_openpose import OpenPose
    from preprocess.humanparsing.run_parsing import Parsing
    from ootd.inference_ootd_hd import OOTDiffusionHD
    from ootd.inference_ootd_dc import OOTDiffusionDC

    category_dict = ["upperbody", "lowerbody", "dress"]
    category_dict_utils = ["upper_body", "lower_body", "dresses"]
    cat_map = {"upper": 0, "lower": 1, "overall": 2, "dress": 2}

    device_id = max(int(args.device_id), 0)

    if args.mode == "hd":
        openpose_model = OpenPose(device_id)
        parsing_model = Parsing(device_id)
        oot_model = OOTDiffusionHD(device_id)
        model_type = "hd"
    else:
        openpose_model = OpenPose(device_id)
        parsing_model = Parsing(device_id)
        oot_model = OOTDiffusionDC(device_id)
        model_type = "dc"

    def _infer(person, cloth, cloth_type, output, steps, guidance_scale, seed):
        category = 0 if model_type == "hd" else cat_map.get(cloth_type, 0)
        with torch.no_grad():
            garm_img = Image.open(cloth).convert("RGB").resize((768, 1024))
            vton_img = Image.open(person).convert("RGB").resize((768, 1024))
            keypoints = openpose_model(vton_img.resize((384, 512)))
            model_parse, _ = parsing_model(vton_img.resize((384, 512)))
            mask, mask_gray = get_mask_location(
                model_type,
                category_dict_utils[category],
                model_parse,
                keypoints,
            )
            mask = mask.resize((768, 1024), Image.NEAREST)
            mask_gray = mask_gray.resize((768, 1024), Image.NEAREST)
            masked_vton_img = Image.composite(mask_gray, vton_img, mask)
            images = oot_model(
                model_type=model_type,
                category=category_dict[category],
                image_garm=garm_img,
                image_vton=masked_vton_img,
                mask=mask,
                image_ori=vton_img,
                num_samples=1,
                num_steps=steps,
                image_scale=guidance_scale,
                seed=seed,
            )
        if not images:
            raise RuntimeError("OOTDiffusion returned empty images")
        first = images[0] if isinstance(images, list) else images
        save_pil(first, output)

    if args.persistent:
        # Open fd 1 (the pipe to the parent) directly so protocol JSON is
        # never mixed with model prints. Then redirect sys.stdout → sys.stderr
        # so "Initial seed: …" and any other model output goes to the terminal.
        _proto = open(1, "w", buffering=1, closefd=False)
        _sys.stdout = _sys.stderr

        _proto.write(_json.dumps({"status": "ready"}) + "\n")
        _proto.flush()

        for line in _sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                job = _json.loads(line)
                _infer(
                    person=job["person"],
                    cloth=job["cloth"],
                    cloth_type=job["cloth_type"],
                    output=job["output"],
                    steps=job["steps"],
                    guidance_scale=job["guidance_scale"],
                    seed=job["seed"],
                )
                _proto.write(_json.dumps({"status": "ok", "output_image": job["output"]}) + "\n")
                _proto.flush()
            except Exception as e:
                import traceback as _tb
                _proto.write(_json.dumps({"status": "error", "message": str(e), "traceback": _tb.format_exc()}) + "\n")
                _proto.flush()
    else:
        # One-shot mode kept for manual CLI use
        _infer(
            person=args.person,
            cloth=args.cloth,
            cloth_type=args.cloth_type,
            output=args.output,
            steps=args.steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
        )
        write_json({"output_image": args.output, "mode": args.mode}, args.meta)


def run_oot_subprocess(
    person_path: str,
    cloth_path: str,
    cloth_type: str,
    output_path: str,
    steps: int = 20,
    guidance_scale: float = 2.0,
    seed: int = -1,
    mode: str = "auto",
    device_id: int = 0,
) -> Dict[str, Any]:
    mode = mode.lower()
    if mode == "auto":
        mode = "hd" if cloth_type == "upper" else "dc"

    job = json.dumps({
        "person": normalize_path(person_path),
        "cloth": normalize_path(cloth_path),
        "cloth_type": cloth_type,
        "output": normalize_path(output_path),
        "steps": int(steps),
        "guidance_scale": float(guidance_scale),
        "seed": int(seed),
    })

    for attempt in range(2):
        proc = _get_or_start_oot_worker(mode, device_id)

        proc.stdin.write(job + "\n")
        proc.stdin.flush()

        result_line = (proc.stdout.readline() or "").strip()
        if not result_line:
            # Worker died mid-job — evict and retry once
            _oot_workers.pop(f"{mode}:{device_id}", None)
            if attempt == 0:
                print("[OOTWorker] Worker died during inference — restarting...", flush=True)
                continue
            raise RuntimeError("OOT worker died during inference")

        try:
            result = json.loads(result_line)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"OOT worker returned invalid JSON: {result_line}") from e

        if result.get("status") != "ok":
            raise RuntimeError(
                f"OOT worker error: {result.get('message', result_line)}\n"
                f"{result.get('traceback', '')}"
            )

        return {"output_image": result["output_image"], "mode": mode}

    raise RuntimeError("OOT worker failed after retry")


# =========================================================
# Hand edit runner — persistent Popen worker
# =========================================================
# One long-lived worker process per device — Qwen is loaded once and reused,
# eliminating the ~25 s cold-load overhead on every call.
_hand_edit_workers: Dict[str, subprocess.Popen] = {}


def _get_or_start_hand_edit_worker(device: str = "cuda") -> subprocess.Popen:
    global _hand_edit_workers
    proc = _hand_edit_workers.get(device)

    if proc is None or proc.poll() is not None:
        if proc is not None:
            print("[HandEditWorker] Worker died — restarting...", flush=True)

        cmd = [
            HAND_ENV_PYTHON, "-u",
            str(Path(__file__).resolve()),
            "--run-hand-edit-worker",
            "--persistent",
            "--device", device,
        ]

        print("[HandEditWorker] Starting persistent worker (loading Qwen)...", flush=True)
        t0 = time.time()
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,   # stderr flows to terminal so tqdm/load bars are visible
            text=True,
            bufsize=1,
        )

        ready_line = (proc.stdout.readline() or "").strip()
        try:
            msg = json.loads(ready_line)
            if msg.get("status") != "ready":
                raise ValueError(ready_line)
        except Exception as e:
            proc.kill()
            raise RuntimeError(f"[HandEditWorker] Failed to start: {e}") from e

        print(f"[HandEditWorker] Ready (loaded in {time.time() - t0:.1f}s)", flush=True)
        _hand_edit_workers[device] = proc

    return proc


def _run_hand_edit_worker(args: argparse.Namespace) -> None:
    import json as _json
    import sys as _sys
    import torch
    from PIL import Image
    from diffusers import QwenImageEditPipeline

    pipeline = QwenImageEditPipeline.from_pretrained(HAND_EDIT_MODEL, torch_dtype=torch.bfloat16)
    pipeline.set_progress_bar_config(disable=False)
    pipeline.to(args.device)

    def _infer(input_path, output_path, prompt, steps, seed):
        image = Image.open(input_path).convert("RGB")
        generator = torch.manual_seed(seed)
        with torch.inference_mode():
            output = pipeline(
                image=image,
                prompt=prompt,
                generator=generator,
                true_cfg_scale=3.0,
                negative_prompt="",
                num_inference_steps=steps,
            )
        save_pil(output.images[0], output_path)

    if args.persistent:
        # fd 1 = protocol pipe; redirect sys.stdout → stderr so model prints
        # (load bars, warnings) go to the terminal, not the JSON channel.
        _proto = open(1, "w", buffering=1, closefd=False)
        _sys.stdout = _sys.stderr

        _proto.write(_json.dumps({"status": "ready"}) + "\n")
        _proto.flush()

        for line in _sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                job = _json.loads(line)
                _infer(
                    input_path=job["input"],
                    output_path=job["output"],
                    prompt=job.get("prompt", ""),
                    steps=job.get("steps", 10),
                    seed=job.get("seed", 0),
                )
                _proto.write(_json.dumps({"status": "ok", "output_image": job["output"]}) + "\n")
                _proto.flush()
            except Exception as e:
                import traceback as _tb
                _proto.write(_json.dumps({
                    "status": "error",
                    "message": str(e),
                    "traceback": _tb.format_exc(),
                }) + "\n")
                _proto.flush()
    else:
        # One-shot mode kept for manual CLI use
        prompt = args.prompt or "Edit ONLY the malformed hand(s) area to become normal and natural. Everything else besides the area of the hand(s) should remain unchanged."
        _infer(
            input_path=args.input,
            output_path=args.output,
            prompt=prompt,
            steps=args.steps,
            seed=args.seed,
        )
        write_json({"output_image": args.output}, args.meta)


def run_hand_edit_subprocess(
    input_path: str,
    output_path: str,
    prompt: str,
    steps: int = 15,
    seed: int = 0,
    device: str = "cuda",
) -> Dict[str, Any]:
    job = json.dumps({
        "input": normalize_path(input_path),
        "output": normalize_path(output_path),
        "prompt": prompt,
        "steps": int(steps),
        "seed": int(seed),
    })

    for attempt in range(2):
        proc = _get_or_start_hand_edit_worker(device=device)

        proc.stdin.write(job + "\n")
        proc.stdin.flush()

        result_line = (proc.stdout.readline() or "").strip()
        if not result_line:
            _hand_edit_workers.pop(device, None)
            if attempt == 0:
                print("[HandEditWorker] Worker died during inference — restarting...", flush=True)
                continue
            raise RuntimeError("Hand edit worker died during inference")

        try:
            result = json.loads(result_line)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Hand edit worker returned invalid JSON: {result_line}") from e

        if result.get("status") != "ok":
            raise RuntimeError(
                f"Hand edit worker error: {result.get('message', result_line)}\n"
                f"{result.get('traceback', '')}"
            )

        return {"output_image": result["output_image"]}

    raise RuntimeError("Hand edit worker failed after retry")


# =========================================================
# Orchestrator
# =========================================================
@dataclass
class WorkflowPaths:
    session_dir: str
    person: str
    cloth: str
    catvton: str
    oot: str
    selected: str
    hand_fixed: str
    final: str



def make_workflow_paths(person_path: str, cloth_path: str) -> WorkflowPaths:
    session_dir = tempfile.mkdtemp(prefix="tryon_workflow_", dir=str(DEFAULT_OUTPUT_DIR))
    return WorkflowPaths(
        session_dir=session_dir,
        person=str(Path(session_dir) / "person_input.png"),
        cloth=str(Path(session_dir) / "cloth_input.png"),
        catvton=str(Path(session_dir) / "catvton_output.png"),
        oot=str(Path(session_dir) / "oot_output.png"),
        selected=str(Path(session_dir) / "selected_best.png"),
        hand_fixed=str(Path(session_dir) / "hand_fixed.png"),
        final=str(Path(session_dir) / "final_output.png"),
    )



def copy_input_image(src: str, dst: str) -> str:
    ensure_parent(Path(dst))
    Image.open(src).convert("RGB").save(dst)
    return dst



def run_integrated_workflow(
    person_image: str,
    cloth_image: str,
    cloth_type: str,
    catvton_steps: int,
    catvton_cfg: float,
    oot_steps: int,
    oot_cfg: float,
    seed: int,
    pose_threshold: float,
    gemini_key_file: str,
    gemini_model_name: str,
    oot_mode: str,
    device: str,
) -> Tuple[str, str, str, str, str]:
    from agents.tryon_agent import TryonAgent
    from agents.manager_agent import ManagerAgent

    if not person_image or not cloth_image:
        raise gr.Error("Cần upload cả person image và cloth image")

    paths = make_workflow_paths(person_image, cloth_image)
    copy_input_image(person_image, paths.person)
    copy_input_image(cloth_image, paths.cloth)

    report: Dict[str, Any] = {
        "inputs": {
            "person_image": paths.person,
            "cloth_image": paths.cloth,
            "cloth_type": cloth_type,
        },
        "artifacts": asdict(paths),
    }

    # Try-on Agent: generate candidates with CatVTON + OOTDiffusion, select best by pose similarity
    tryon_agent = TryonAgent(device=device)
    tryon_result = tryon_agent.run(
        person_path=paths.person,
        cloth_path=paths.cloth,
        cloth_type=cloth_type,
        paths=paths,
        catvton_steps=catvton_steps,
        catvton_cfg=catvton_cfg,
        oot_steps=oot_steps,
        oot_cfg=oot_cfg,
        seed=seed,
        pose_threshold=pose_threshold,
        oot_mode=oot_mode,
    )
    report["tryon"] = tryon_result

    # Manager Agent: perception → planning → execution → verification loop
    api_key = os.environ.get("GEMINI_API_KEY") or load_single_key(gemini_key_file)
    manager = ManagerAgent(
        api_key=api_key,
        vlm_model=gemini_model_name,
        llm_model=DEFAULT_LLM_MODEL,
        device=device,
    )
    manager_result = manager.run(
        selected_image=paths.selected,
        person_path=paths.person,
        paths=paths,
    )
    report["refinement"] = manager_result
    report["final_output"] = manager_result["final_image"]

    write_json(report, Path(paths.session_dir) / "report.json")
    reasoning_trace = manager_result.get("reasoning_trace", "")
    return paths.catvton, paths.oot, paths.final, json.dumps(report, ensure_ascii=False, indent=2), reasoning_trace


# =========================================================
# Gradio UI
# =========================================================
HEADER = """
# PostVTON with CatVTON and OOTDiffusion
An agentic system that can refine outputs of VTON Models. This is the usage for OOT and CatVTON.
"""



def build_ui() -> gr.Blocks:
    person_examples_men = list_images(CATVTON_PERSON_MEN_DIR)
    person_examples_women = list_images(CATVTON_PERSON_WOMEN_DIR)
    cloth_examples_upper = list_images(CATVTON_COND_UPPER_DIR)
    cloth_examples_overall = list_images(CATVTON_COND_OVERALL_DIR)
    cloth_examples_person = list_images(CATVTON_COND_PERSON_DIR)

    all_person_examples = person_examples_men + person_examples_women
    all_cloth_examples = cloth_examples_upper + cloth_examples_overall + cloth_examples_person

    default_person = all_person_examples[0] if all_person_examples else None
    default_cloth = cloth_examples_upper[0] if cloth_examples_upper else (
        all_cloth_examples[0] if all_cloth_examples else None
    )

    with gr.Blocks(title="PostVTON") as demo:
        gr.Markdown(HEADER)

        with gr.Row():
            # ===== LEFT: INPUTS ONLY =====
            with gr.Column(scale=1):
                person_image = gr.Image(
                    label="Person Image",
                    type="filepath",
                    value=default_person,
                    height=420
                )

                cloth_image = gr.Image(
                    label="Cloth Image",
                    type="filepath",
                    value=default_cloth,
                    height=210
                )

                cloth_type = gr.Radio(
                    label="Cloth Type",
                    choices=["upper", "lower", "overall"],
                    value="upper",
                )

                run_btn = gr.Button("PostVTON", variant="primary")

                with gr.Accordion("Advanced Options", open=False):
                    catvton_steps = gr.Slider(
                        label="CatVTON steps", minimum=20, maximum=60, step=2, value=40
                    )
                    catvton_cfg = gr.Slider(
                        label="CatVTON CFG", minimum=0.0, maximum=7.5, step=0.5, value=2.5
                    )
                    oot_steps = gr.Slider(
                        label="OOTDiffusion steps", minimum=20, maximum=60, step=2, value=40
                    )
                    oot_cfg = gr.Slider(
                        label="OOTDiffusion guidance scale", minimum=1.0, maximum=5.0, step=0.1, value=2.0
                    )
                    seed = gr.Slider(
                        label="Seed", minimum=-1, maximum=2147483647, step=1, value=555
                    )
                    pose_threshold = gr.Slider(
                        label="Pose confidence threshold", minimum=0.1, maximum=1.0, step=0.05, value=0.5
                    )
                    oot_mode = gr.Radio(
                        label="OOT mode", choices=["auto", "hd", "dc"], value="auto"
                    )
                    gemini_key_file = gr.Textbox(
                        label="Gemini key.json path", value=DEFAULT_GEMINI_KEY_FILE
                    )
                    gemini_model_name = gr.Textbox(
                        label="Gemini model", value=DEFAULT_GEMINI_MODEL
                    )
                    device = gr.Textbox(
                        label="Device for CatVTON / Hand Edit", value="cuda"
                    )

            # ===== RIGHT: OUTPUTS + EXAMPLES BELOW =====
            with gr.Column(scale=2):
                with gr.Row():
                    # Left stacked outputs
                    with gr.Column(scale=1):
                        gr.Markdown("### CatVTON Output")
                        catvton_out = gr.Image(
                            label=None,
                            height=300,
                        )

                        gr.Markdown("### OOTDiffusion Output")
                        oot_out = gr.Image(
                            label=None,
                            height=300,
                        )

                    # Right final output
                    with gr.Column(scale=2):
                        gr.Markdown("### Final Edited Output")
                        final_out = gr.Image(
                            label=None,
                            height=620,
                        )

                # ===== EXAMPLES BELOW OUTPUT =====
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Examples(
                            examples=all_person_examples,
                            inputs=person_image,
                            label="Person Examples",
                            examples_per_page=8,
                        )

                    with gr.Column(scale=1):
                        gr.Examples(
                            examples=all_cloth_examples,
                            inputs=cloth_image,
                            label="Cloth Examples",
                            examples_per_page=8,
                        )

        with gr.Accordion("Reasoning Trace", open=False):
            trace_out = gr.Textbox(label=None, lines=20, max_lines=60, interactive=False)

        with gr.Accordion("Workflow Report (JSON)", open=False):
            report_out = gr.Textbox(label=None, lines=15, max_lines=40, interactive=False)

        run_btn.click(
            fn=run_integrated_workflow,
            inputs=[
                person_image,
                cloth_image,
                cloth_type,
                catvton_steps,
                catvton_cfg,
                oot_steps,
                oot_cfg,
                seed,
                pose_threshold,
                gemini_key_file,
                gemini_model_name,
                oot_mode,
                device,
            ],
            outputs=[catvton_out, oot_out, final_out, report_out, trace_out],
        )

    return demo


# =========================================================
# CLI
# =========================================================
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-oot-worker", action="store_true")
    parser.add_argument("--persistent", action="store_true")
    parser.add_argument("--run-hand-edit-worker", action="store_true")

    parser.add_argument("--person", type=str)
    parser.add_argument("--cloth", type=str)
    parser.add_argument("--cloth-type", type=str, default="upper")
    parser.add_argument("--output", type=str)
    parser.add_argument("--meta", type=str)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=-1)
    parser.add_argument("--mode", type=str, default="auto")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--input", type=str)
    parser.add_argument("--prompt", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--server-name", type=str, default="0.0.0.0")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()



def main():
    args = parse_args()

    if args.run_oot_worker:
        _run_oot_worker(args)
        return
    if args.run_hand_edit_worker:
        _run_hand_edit_worker(args)
        return

    demo = build_ui()
    demo.queue().launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("[FATAL]", str(e), file=sys.stderr)
        traceback.print_exc()
        raise