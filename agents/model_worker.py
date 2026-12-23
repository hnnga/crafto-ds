"""Self-contained entry point for each model environment (python -I)."""

import json
import os
import sys
import time
import traceback
from pathlib import Path


def _hand_landmarker(mp):
    """Read the actual presence score from the pinned MediaPipe Hands CPU graph."""
    import atexit
    from itertools import count

    from mediapipe.python import resource_util

    root = Path(mp.__file__).parent
    resource_util.set_resource_dir(str(root.parent))
    graph = mp.CalculatorGraph(
        binary_graph_path=str(root / "modules/hand_landmark/hand_landmark_tracking_cpu.binarypb")
    )
    presence = "handlandmarkcpu__hand_presence_score"
    landmarks = "single_hand_landmarks"
    packets = {presence: {}, landmarks: {}}

    def collect(stream, packet):
        # Each candidate hand has its own internal timestamp. Rejected palms can
        # emit a score without landmarks, so matching by list position is unsafe.
        if not packet.is_empty():
            packets[stream][packet.timestamp.value] = packet

    for stream in packets:
        graph.observe_output_stream(stream, collect)
    graph.start_run(
        {
            "num_hands": mp.packet_creator.create_int(2),
            "model_complexity": mp.packet_creator.create_int(1),
            "use_prev_landmarks": mp.packet_creator.create_bool(False),
        }
    )
    atexit.register(graph.close)
    timestamps = count(33333, 33333)

    def detect(rgb):
        for stream_packets in packets.values():
            stream_packets.clear()
        image = mp.packet_creator.create_image_frame(image_format=mp.ImageFormat.SRGB, data=rgb)
        graph.add_packet_to_input_stream("image", image.at(next(timestamps)))
        graph.wait_until_idle()
        h, w = rgb.shape[:2]
        found = []
        for ts, packet in packets[landmarks].items():
            hand = mp.packet_getter.get_proto(packet).landmark
            score = packets[presence].get(ts)
            found.append(
                {
                    "presence": mp.packet_getter.get_float(score) if score is not None else None,
                    "wrist": [hand[0].x, hand[0].y],
                    "points": [[p.x * w, p.y * h, p.z * w] for p in hand],
                }
            )
        return found

    return detect


def _hand_mask(bgr, body, visibility):
    """Refine MediaPipe finger, palm and forearm strokes to local image boundaries."""
    import cv2
    import numpy as np

    # Limit graph-cut memory on large source photos, keeping native coordinates on disk.
    original_size = bgr.shape[1::-1]
    factor = min(1, 1280 / max(original_size))
    if factor < 1:
        bgr = cv2.resize(bgr, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    h, w = bgr.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    pose = body.get("pose")
    arms = []
    if pose and len(pose) == 33:
        for i in (15, 16):
            pair = np.asarray([pose[i], pose[i - 2]])
            if np.isfinite(pair).all() and pair[:, 2].min() >= visibility:
                arms.append(pair[:, :2] * (w, h))

    for hand in body["hands"]:
        if (hand.get("presence") or 0) < 0.5 or len(hand["points"]) != 21:
            continue
        # Hands gives pixel coordinates, Pose gives normalized coordinates.
        p = np.asarray(hand["points"])[:, :2] * factor
        if not np.isfinite(p).all() or not (0 <= p[0, 0] < w and 0 <= p[0, 1] < h):
            continue
        scale = np.linalg.norm(p[0] - p[9])
        if not 4 <= scale <= 0.32 * min(w, h):
            continue
        wrist = p[0]
        nearest = min(arms, key=lambda a: np.linalg.norm(wrist - a[0]), default=None)
        elbow = None
        if (
            nearest is not None
            and np.linalg.norm(nearest[0] - wrist) < scale
            and np.linalg.norm(nearest[1] - wrist) < min(6 * scale, 0.65 * max(w, h))
        ):
            elbow = tuple(np.rint(nearest[1]).astype(int))

        p = np.rint(p).astype(np.int32)
        marks = np.full_like(mask, cv2.GC_BGD)
        palm = cv2.convexHull(p[[0, 1, 5, 9, 13, 17]])
        cv2.fillConvexPoly(marks, palm, cv2.GC_FGD)
        # The outer strokes bound the search. Thin inner strokes seed GrabCut.
        for radius, value in ((0.31, cv2.GC_PR_FGD), (0.055, cv2.GC_FGD)):
            for i in (1, 5, 9, 13, 17):
                chain = p[[0, i, i + 1, i + 2, i + 3]]
                cv2.polylines(marks, [chain], False, value, max(1, round(2 * scale * radius)))
            if elbow is not None:
                thickness = 1.4 if value == cv2.GC_PR_FGD else 0.2
                cv2.line(marks, tuple(p[0]), elbow, value, max(1, round(scale * thickness)))

        x, y, width, height = cv2.boundingRect(marks)
        if not width or not height:
            continue
        region = np.s_[max(y - 8, 0) : y + height + 8, max(x - 8, 0) : x + width + 8]
        roi = marks[region].copy()
        if (roi == cv2.GC_BGD).sum() < 5 or (roi == cv2.GC_FGD).sum() < 5:
            continue
        cv2.setRNGSeed(0)
        cv2.grabCut(bgr[region], roi, None, None, None, 3, cv2.GC_INIT_WITH_MASK)
        # Reject isolated patches of similar colour on the shirt or background.
        _, components = cv2.connectedComponents(roi & 1)
        keep = np.unique(components[roi == cv2.GC_FGD])
        mask[region][np.isin(components, keep)] = 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.resize(mask, original_size, interpolation=cv2.INTER_NEAREST)


def pose_worker():
    import cv2
    import mediapipe as mp

    pose = mp.solutions.pose.Pose(static_image_mode=True)
    hands = _hand_landmarker(mp)

    def infer(image_path, hand_mask_path=None, visibility=0.5, body=None):
        bgr = cv2.imread(image_path)
        if bgr is None:
            raise ValueError(f"Could not read the image at {image_path}.")
        if body is None:
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            points = pose.process(rgb).pose_landmarks
            body = {
                "pose": [[p.x, p.y, p.visibility] for p in points.landmark] if points else None,
                "hands": hands(rgb),
            }
        if hand_mask_path and not cv2.imwrite(hand_mask_path, _hand_mask(bgr, body, visibility)):
            raise OSError("Could not save the hand mask.")
        return body

    return infer


def yolo_worker(model_path, labels, device):
    import cv2
    from ultralytics import YOLOE

    # MobileCLIP resolves its .ts file relative to cwd.
    weights = Path(model_path)
    if weights.name == "yoloe-26l-seg.pt":
        for path in (weights, weights.with_name("mobileclip2_b.ts")):
            if not path.is_file():
                raise FileNotFoundError(f"Missing file {path}. Run bash scripts/setup.sh yolo.")
    os.chdir(weights.parent)
    model = YOLOE(model_path)
    model.set_classes(labels, model.get_text_pe(labels))

    def infer(image_path, conf, mask_dir):
        result = model.predict(
            image_path, conf=conf, verbose=False, device=device, retina_masks=True
        )[0]
        detections = []
        if result.boxes is None:
            return detections
        for i, box in enumerate(result.boxes):
            mask_path = None
            if mask_dir and result.masks is not None:
                mask = (result.masks.data[i].cpu().numpy() > 0.5).astype("uint8") * 255
                if mask.any():
                    mask_path = str(Path(mask_dir) / f"mask_{i}.png")
                    if not cv2.imwrite(mask_path, mask):
                        raise OSError(mask_path)
            detections.append(
                {
                    "label": labels[int(box.cls.item())],
                    "confidence": float(box.conf.item()),
                    "bbox": box.xyxy[0].int().tolist(),
                    "mask": mask_path,
                }
            )
        return detections

    return infer


def cat_worker(root, device, base_model_path, resume_path, mixed_precision, allow_tf32):
    import torch
    from PIL import Image

    sys.path.insert(0, root)
    from diffusers.image_processor import VaeImageProcessor
    from huggingface_hub import snapshot_download
    from model.cloth_masker import AutoMasker
    from model.pipeline import CatVTONPipeline
    from utils import init_weight_dtype, resize_and_crop, resize_and_padding

    repo_path = snapshot_download(repo_id=resume_path)
    pipeline = CatVTONPipeline(
        base_ckpt=base_model_path,
        attn_ckpt=repo_path,
        attn_ckpt_version="mix",
        weight_dtype=init_weight_dtype(mixed_precision),
        use_tf32=allow_tf32,
        device=device,
    )
    mask_processor = VaeImageProcessor(
        vae_scale_factor=8,
        do_normalize=False,
        do_binarize=True,
        do_convert_grayscale=True,
    )
    automasker = AutoMasker(
        densepose_ckpt=os.path.join(repo_path, "DensePose"),
        schp_ckpt=os.path.join(repo_path, "SCHP"),
        device=device,
    )

    def infer(
        person_path,
        cloth_path,
        cloth_type,
        output_path,
        width,
        height,
        num_inference_steps,
        guidance_scale,
        seed,
    ):
        person_image = Image.open(person_path).convert("RGB")
        cloth_image = Image.open(cloth_path).convert("RGB")
        person_image = resize_and_crop(person_image, (width, height))
        cloth_image = resize_and_padding(cloth_image, (width, height))

        mask = automasker(person_image, cloth_type)["mask"]
        mask = mask_processor.blur(mask, blur_factor=9)

        generator = None
        if seed != -1:
            generator = torch.Generator(device=device).manual_seed(seed)

        result_image = pipeline(
            image=person_image,
            condition_image=cloth_image,
            mask=mask,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
        )[0]

        result_image.save(output_path)
        return {
            "output_image": output_path,
            "width": width,
            "height": height,
        }

    return infer


def deco_worker(device, dataset, resolution, model_dir, vae_repo, scheduler_repo, low_vram):
    from contextlib import nullcontext

    import torch
    from decovton import DeCoVTONPipeline, resolve_size, resolve_subfolder
    from diffusers.image_processor import VaeImageProcessor
    from PIL import Image, ImageFilter

    device = torch.device(device)
    dtype = torch.float32
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable to DeCo-VTON. Run bash scripts/run.sh scripts/check_gpu.py deco."
            )
        torch.cuda.set_device(device.index or 0)
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported(including_emulation=False)
            else torch.float16
        )

    height, width = resolve_size(resolution)
    subfolder = resolve_subfolder(dataset, resolution)
    if model_dir:
        checkpoint = Path(model_dir) / Path(subfolder).parent
        if not (checkpoint / "unet/config.json").is_file():
            raise ValueError(f"Missing {checkpoint}/unet/config.json. Check DECOVTON_MODEL_DIR.")
        source = {"base_model_path": str(checkpoint)}
    else:
        source = {"hf_repo": "levinna/DeCo-VTON", "subfolder": subfolder}
    pipeline = DeCoVTONPipeline.from_vton_checkpoint(
        **source, vae_repo=vae_repo, scheduler_repo=scheduler_repo, torch_dtype=dtype
    ).to(device)
    if low_vram:
        pipeline.enable_memory_efficient_mode()
    processor = VaeImageProcessor(vae_scale_factor=8)
    mask_processor = VaeImageProcessor(
        vae_scale_factor=8, do_normalize=False, do_binarize=True, do_convert_grayscale=True
    )

    def rgb_tensor(image):
        return processor.preprocess(image, height=height, width=width).to(device, dtype)

    @torch.inference_mode()
    def infer(person, cloth, mask, output, steps, guidance_scale, seed):
        with Image.open(person) as image:
            original = image.convert("RGB")
        with Image.open(cloth) as image:
            garment = image.convert("RGB")
        with Image.open(mask) as image:
            region = image.convert("L")
        mask_t = mask_processor.preprocess(region, height=height, width=width)
        if mask_t.min() == mask_t.max():
            raise ValueError(
                "The DeCo-VTON mask must have white areas to change and black areas to preserve."
            )
        mask_t = mask_t.to(device, dtype)
        # Upstream stacks the masked person above the garment, then encodes each half.
        condition = torch.cat([rgb_tensor(original) * (mask_t < 0.5), rgb_tensor(garment)], dim=2)
        if seed == -1:
            seed = int.from_bytes(os.urandom(4), "little") % (2**31)
        torch.manual_seed(seed)  # The VAE samples without the diffusion generator.
        generator = torch.Generator(device=device).manual_seed(seed)
        context = torch.autocast("cuda", dtype=dtype) if device.type == "cuda" else nullcontext()
        with context:
            results, _ = pipeline(
                condition_image=condition,
                mask=mask_t,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=generator,
                output_type="pil",
                scheduler_type="ddim",
                eta=1.0,
                concat_mode="latent",
            )
        result = results[0]
        background = original.resize(result.size, Image.Resampling.LANCZOS)
        region = region.resize(result.size, Image.Resampling.NEAREST)
        feather = region.filter(ImageFilter.GaussianBlur((height // 50) | 1))
        Image.composite(result, background, feather).save(output)
        return {
            "output_image": output,
            "checkpoint": subfolder,
            "source": "local" if model_dir else "levinna/DeCo-VTON",
            "width": width,
            "height": height,
            "seed": seed,
            "dtype": str(dtype),
            "sampler": "ddim",
            "repaint": True,
            "vae_tiling": low_vram,
        }

    return infer


def oot_worker(root, mode, device_id):
    os.chdir(root)
    import torch
    from PIL import Image

    sys.path[:0] = [str(Path(root).parent), root]
    from ootd.inference_ootd_dc import OOTDiffusionDC
    from ootd.inference_ootd_hd import OOTDiffusionHD
    from preprocess.humanparsing.run_parsing import Parsing
    from preprocess.openpose.run_openpose import OpenPose
    from utils_ootd import get_mask_location

    category_dict = ["upperbody", "lowerbody", "dress"]
    category_dict_utils = ["upper_body", "lower_body", "dresses"]
    cat_map = {"upper": 0, "lower": 1, "overall": 2, "dress": 2}

    openpose_model = OpenPose(device_id)
    parsing_model = Parsing(device_id)
    oot_model = (OOTDiffusionHD if mode == "hd" else OOTDiffusionDC)(device_id)
    model_type = mode

    def _infer(person, cloth, cloth_type, output, steps, guidance_scale, seed, mask_output=None):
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
            if mask_output:
                if mask.getextrema() != (0, 255):
                    raise ValueError(
                        "OOTDiffusion could not locate the garment region. Check the image and garment type."
                    )
                mask.convert("L").save(mask_output)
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
        first.save(output)
        return {"output_image": output, "mode": mode}

    return _infer


def klein_worker(model, device):
    import torch
    from diffusers import Flux2KleinPipeline
    from PIL import Image

    pipeline = Flux2KleinPipeline.from_pretrained(
        model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        local_files_only=True,
    ).to(device)

    def _infer(input_path, output_path, prompt, steps, seed, reference_path=None):
        with Image.open(input_path) as source:
            image = source.convert("RGB")
        if reference_path is not None:
            # Flux2KleinPipeline uses the first image for output dimensions.
            # Additional images condition the same edit, not a batch of edits.
            with Image.open(reference_path) as ref:
                image = [image, ref.convert("RGB")]
        start = time.perf_counter()
        with torch.inference_mode():
            result = pipeline(
                image=image,
                prompt=prompt,
                num_inference_steps=steps,
                guidance_scale=1.0,
                generator=torch.Generator(device="cpu").manual_seed(seed),
            )
        inference_seconds = time.perf_counter() - start
        result.images[0].save(output_path)
        return {"output_image": output_path, "inference_seconds": inference_seconds}

    return _infer


def edit_worker(model, device):
    import torch
    from diffusers import QwenImageEditPipeline
    from PIL import Image

    pipeline = QwenImageEditPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    pipeline.set_progress_bar_config(disable=False)
    pipeline.to(device)

    def _infer(input_path, output_path, prompt, steps, seed):
        image = Image.open(input_path).convert("RGB")
        generator = torch.manual_seed(seed)
        start = time.perf_counter()
        with torch.inference_mode():
            output = pipeline(
                image=image,
                prompt=prompt,
                generator=generator,
                true_cfg_scale=3.0,
                negative_prompt="",
                num_inference_steps=steps,
            )
        inference_seconds = time.perf_counter() - start
        output.images[0].save(output_path)
        return {"output_image": output_path, "inference_seconds": inference_seconds}

    return _infer


def _measure_edit(infer, job, device):
    """Time one edit separately from process startup and loading the model."""
    import torch

    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = infer(**job)
    if device == "cuda":
        torch.cuda.synchronize()
    result["edit_seconds"] = time.perf_counter() - start
    result["peak_allocated_mib"] = (
        round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == "cuda" else None
    )
    return result


if __name__ == "__main__":
    # Redirect before imports/model initialization, including native writes to fd 1.
    protocol = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    factories = {
        "pose": pose_worker,
        "yolo": yolo_worker,
        "cat": cat_worker,
        "deco": deco_worker,
        "oot": oot_worker,
        "edit": edit_worker,
        "klein": klein_worker,
    }
    infer = None
    for line in sys.stdin:
        try:
            reused = infer is not None
            if infer is None:
                settings = json.loads(sys.argv[2])
                start = time.perf_counter()
                infer = factories[sys.argv[1]](**settings)
                if sys.argv[1] in ("klein", "edit") and settings["device"] == "cuda":
                    import torch

                    torch.cuda.synchronize()
                load_seconds = time.perf_counter() - start
            job = json.loads(line)
            if sys.argv[1] in ("klein", "edit") and job.pop("measure", False):
                result = _measure_edit(infer, job, settings["device"])
                result.update(
                    worker_reused=reused, model_load_seconds=0.0 if reused else load_seconds
                )
            else:
                result = infer(**job)
            protocol.write(json.dumps({"result": result}, allow_nan=False) + "\n")
        except Exception as exc:  # noqa: BLE001 - return model errors to the parent
            traceback.print_exc()
            protocol.write(json.dumps({"error": f"{type(exc).__name__}: {exc}"}) + "\n")
