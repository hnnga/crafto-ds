"""CRAFTO-DS demo and single-pair workflow. Model dependencies live in workers."""

import argparse
import hashlib
import json
import os
import tempfile
import time
from dataclasses import asdict, dataclass
from html import escape
from pathlib import Path

from PIL import Image, ImageOps

from agents.execution_agents import ExecutionAgent
from agents.manager_agent import ManagerAgent
from agents.perception_agents import LocalVision, landmarks
from agents.planning_agent import PlanningAgent
from agents.signals import DEFAULT_THRESHOLDS, Thresholds, compute_pose_similarity
from agents.tryon_agent import PRIMARY_MODELS, TryonAgent, deco_preset, select_candidate
from agents.utils import Gemini

APP_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = APP_ROOT / "outputs"
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
DEFAULT_LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.1-flash-lite")


def list_images(folder):
    return sorted(
        str(p)
        for p in Path(folder).glob("*")
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )


def extract_pose(image_path):
    return landmarks(image_path)["pose"]


def select_better_tryon(
    person_image, catvton_image, oot_image, threshold=0.5, *, primary_model="catvton"
):
    """Keep the legacy first-image argument for callers using CatVTON keywords."""
    original = extract_pose(person_image)

    def score(path):
        if path and Path(path).is_file():
            return compute_pose_similarity(original, extract_pose(path), threshold)
        return None

    if not any(p and Path(p).is_file() for p in (catvton_image, oot_image)):
        raise ValueError("Thiếu cả hai ứng viên.")
    result = select_candidate(catvton_image, oot_image, score, primary_model)
    if not result["selected_image"] or not Path(result["selected_image"]).is_file():
        result.update(selected_model="ootdiffusion", selected_image=oot_image)
    return result


@dataclass
class WorkflowPaths:
    session_dir: str
    person: str
    cloth: str
    primary: str
    oot: str
    selected: str
    final: str


def make_workflow_paths(output_dir=DEFAULT_OUTPUT_DIR, primary_model="decovton"):
    if primary_model not in PRIMARY_MODELS:
        raise ValueError("Chọn decovton hoặc catvton.")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="tryon_", dir=output_dir))
    return WorkflowPaths(
        str(folder),
        *(
            str(folder / f"{name}.png")
            for name in (
                "person_input",
                "cloth_input",
                f"{primary_model}_output",
                "oot_output",
                "selected_best",
                "final_output",
            )
        ),
    )


def copy_input_image(src, dst):
    with Image.open(src) as image:
        ImageOps.exif_transpose(image).convert("RGB").save(dst)


def run_workflow(
    person_image,
    cloth_image,
    cloth_type="upper",
    primary_steps=None,
    primary_cfg=2.5,
    oot_steps=40,
    oot_cfg=2.0,
    seed=555,
    oot_mode="auto",
    device="cuda",
    mode="adaptive",
    budget=1,
    intent="",
    thresholds=DEFAULT_THRESHOLDS,
    candidates=None,
    output_dir=DEFAULT_OUTPUT_DIR,
    api=None,
    *,
    primary_model=None,
    deco_dataset="auto",
    deco_resolution=1024,
    deco_mask=None,
    catvton_steps=None,
    catvton_cfg=None,
):
    """Run live generation or re-score a frozen (primary, OOTDiffusion) pair."""
    start = time.perf_counter()
    if not person_image or not cloth_image:
        raise ValueError("Cần tải lên cả ảnh người và ảnh quần áo.")
    if candidates is not None and (len(candidates) != 2 or not all(candidates)):
        raise ValueError("Cần cung cấp cả hai ảnh ứng viên hoặc để trống cả hai.")
    # Preserve keyword calls from CatVTON-only versions.
    if catvton_steps is not None or catvton_cfg is not None:
        if primary_model not in (None, "catvton"):
            raise ValueError("Tham số catvton_steps/catvton_cfg chỉ dùng với CatVTON.")
        primary_model = "catvton"
        if catvton_steps is not None:
            primary_steps = catvton_steps
        if catvton_cfg is not None:
            primary_cfg = catvton_cfg
    if primary_model is None:
        primary_model = "decovton"
    if primary_steps is None:
        primary_steps = 50 if primary_model == "decovton" else 40
    if cloth_type not in ("upper", "lower", "overall", "dress"):
        raise ValueError("Loại trang phục không hợp lệ.")
    if primary_model == "decovton":
        deco_dataset = deco_preset(cloth_type, deco_dataset, deco_resolution)
    paths = make_workflow_paths(output_dir, primary_model)
    copy_input_image(person_image, paths.person)
    copy_input_image(cloth_image, paths.cloth)
    if candidates:
        copy_input_image(candidates[0], paths.primary)
        copy_input_image(candidates[1], paths.oot)
    vision = LocalVision(paths, thresholds)
    generation = {
        "cloth_type": cloth_type,
        "primary_model": primary_model,
        "primary_steps": primary_steps,
        "primary_cfg": primary_cfg,
        "oot_steps": oot_steps,
        "oot_cfg": oot_cfg,
        "seed": seed,
        "oot_mode": oot_mode,
        "device": device,
    }
    if primary_model == "decovton":
        generation.update(deco_dataset=deco_dataset, deco_resolution=deco_resolution)
    tryon = TryonAgent().run(
        paths, vision, **generation, reuse=bool(candidates), deco_mask=deco_mask
    )
    artifacts = asdict(paths)
    artifacts[primary_model] = artifacts.pop("primary")
    if "decovton_meta" in tryon:
        artifacts["deco_mask"] = tryon["decovton_meta"]["mask"]
    api = api or Gemini(DEFAULT_GEMINI_MODEL, DEFAULT_LLM_MODEL)
    manager = ManagerAgent(vision, PlanningAgent(api), ExecutionAgent(device, vision))
    refinement = manager.run(paths, tryon["selection"], mode, budget, intent)
    report = {
        "inputs": generation,
        "models": {
            **api.models,
            "accessory": vision.weights.name,
            "hands": "mediapipe-hands-presence-v1",
        },
        "artifacts": artifacts,
        "tryon": tryon,
        "refinement": refinement,
        "final_output": paths.final,
        "total_seconds": time.perf_counter() - start,
    }
    (Path(paths.session_dir) / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return report


def _score(value):
    return "N/A" if value is None else f"{value:.5f}"


def timeline(report):
    tr, result = report["tryon"], report["refinement"]
    sel = tr["selection"]
    calls = result["api_calls"]
    status = "Cần người xem lại" if result["needs_review"] else "Đã chấp nhận"
    title = (
        f"<strong>{status}</strong> · {report['total_seconds']:.2f} s · "
        f"S2 {result['s2_rounds']}/{result['budget']} · "
        f"API {sum(calls.values())} (VLM {calls['vlm']}, LLM {calls['llm']})"
    )
    first = "Dùng lại ứng viên" if tr["reused"] else "Sinh ứng viên"
    rows = [
        {
            "system": "S1",
            "message": f"{first} · chọn {sel['selected_model']} · "
            f"s_pose = {_score(sel['s_pose'])} · Δ = {_score(sel['delta'])}",
            "seconds": tr["seconds"],
            "api": {},
        }
    ] + result["timeline"]
    items = []
    for row in rows:
        system = row["system"]
        color = "#18734c" if system == "S1" else "#be5005"
        items.append(
            f'<li style="border-left:4px solid {color};padding:8px;margin:6px 0">'
            f'<b style="background:{color};color:white;padding:2px 6px">{system}</b> '
            f"{escape(row['message'])} · {row['seconds']:.2f} s · "
            f"API tích lũy {sum(row['api'].values())}</li>"
        )
    return title + "<ol style='list-style:none'>" + "".join(items) + "</ol>"


def run_integrated_workflow(
    person_image,
    cloth_image,
    cloth_type,
    primary_steps,
    primary_cfg,
    oot_steps,
    oot_cfg,
    seed,
    visibility,
    oot_mode,
    mode,
    budget,
    intent,
    pose,
    delta,
    hand,
    low,
    high,
    primary_input,
    oot_input,
    cache,
    primary_model="decovton",
    deco_dataset="auto",
    deco_resolution=1024,
    deco_mask=None,
):
    import gradio as gr

    try:
        thresholds = Thresholds(pose, delta, hand, low, high, visibility)
        if not person_image or not cloth_image:
            raise ValueError("Cần tải lên cả ảnh người và ảnh quần áo.")
        if not 0 <= budget <= 5 or int(budget) != budget:
            raise ValueError("K phải là số nguyên từ 0 đến 5.")
        args = (cloth_type, primary_steps, primary_cfg, oot_steps, oot_cfg, seed, oot_mode)
        deco = primary_model == "decovton"
        if not deco:
            deco_mask = None
        key = (
            *args,
            primary_model,
            (deco_dataset, deco_resolution) if deco else None,
            *(
                hashlib.sha256(Path(p).read_bytes()).hexdigest()
                for p in (person_image, cloth_image, deco_mask)
                if p
            ),
        )
        pair = None
        if primary_input or oot_input:
            pair = (primary_input, oot_input)
        elif cache and cache["key"] == key and all(Path(p).is_file() for p in cache["pair"]):
            pair = cache["pair"]
        report = run_workflow(
            person_image,
            cloth_image,
            *args,
            device=os.getenv("CRAFTO_DEVICE", "cuda"),
            mode=mode,
            budget=int(budget),
            intent=intent,
            thresholds=thresholds,
            candidates=pair,
            primary_model=primary_model,
            deco_dataset=deco_dataset,
            deco_resolution=deco_resolution,
            deco_mask=deco_mask,
        )
    except (ValueError, RuntimeError, TimeoutError) as exc:
        raise gr.Error(str(exc)) from exc

    paths = report["artifacts"]
    sel = report["tryon"]["selection"]
    if not primary_input:
        cache = {"key": key, "pair": (paths[primary_model], paths["oot"])}
    return (
        paths[primary_model],
        paths["oot"],
        report["refinement"]["s1_image"],
        paths["final"],
        (
            f"{PRIMARY_MODELS[primary_model]} **{_score(sel['similarity_' + primary_model])}** · "
            f"OOTDiffusion **{_score(sel['similarity_ootdiffusion'])}** · Δ **{_score(sel['delta'])}**"
        ),
        timeline(report),
        json.dumps(report, ensure_ascii=False, indent=2),
        cache,
    )


def build_ui():
    import gradio as gr

    with gr.Blocks(title="CRAFTO-DS") as demo:
        cache = gr.State(None)
        gr.Markdown(
            "# CRAFTO-DS · Thử đồ nhanh – chậm\n"
            "Đổi chế độ và chạy lại để so sánh trên cùng cặp ứng viên. "
            "S2 gửi ảnh người, trang phục, kết quả và ý định tới Gemini. "
            "Chọn **Chỉ S1** để xử lý cục bộ."
        )
        with gr.Row():
            with gr.Column(scale=1):
                person = gr.Image(label="Ảnh người", type="filepath", height=260, format="png")
                cloth = gr.Image(label="Trang phục", type="filepath", height=180, format="png")
                kind = gr.Radio(
                    ["upper", "lower", "overall"], label="Loại trang phục", value="upper"
                )
                primary_model = gr.Radio(
                    [(label, key) for key, label in PRIMARY_MODELS.items()],
                    value="decovton",
                    label="Ứng viên thứ nhất · so với OOTDiffusion",
                )
                mode = gr.Radio(
                    [("Chỉ S1", "s1"), ("Luôn S2", "always"), ("Thích nghi", "adaptive")],
                    value="adaptive",
                    label="Chế độ",
                )
                intent = gr.Textbox(
                    label="Ý định (tuỳ chọn)", placeholder="Giữ đồng hồ, không sửa tay trái…"
                )
                budget = gr.Slider(0, 5, 2, step=1, label="Ngân sách K · số vòng S2 tối đa")
                with gr.Accordion("Dùng cặp ứng viên có sẵn (không cần GPU sinh ảnh)", open=False):
                    primary_in = gr.Image(type="filepath", label="DeCo-VTON có sẵn", format="png")
                    oot_in = gr.Image(type="filepath", label="OOTDiffusion có sẵn", format="png")
                run = gr.Button("Chạy CRAFTO-DS", variant="primary")
                with gr.Accordion("Ngưỡng S1 · giá trị khởi tạo, chưa hiệu chỉnh", open=False):
                    defaults = DEFAULT_THRESHOLDS
                    sliders = [
                        gr.Slider(0, 1, getattr(defaults, k), step=0.001, label=label)
                        for k, label in [
                            ("pose", "τp · pose"),
                            ("delta", "τΔ · khoảng cách"),
                            ("hand", "τh · nghi ngờ tay"),
                            ("low", "τa thấp"),
                            ("high", "τa cao"),
                            ("visibility", "Visibility tối thiểu"),
                        ]
                    ]
                with gr.Accordion("Sinh ảnh", open=False):
                    with gr.Group() as deco_options:
                        dataset = gr.Radio(
                            ["auto", "vitonhd", "dresscode"],
                            value="auto",
                            label="DeCo-VTON · checkpoint",
                        )
                        resolution = gr.Radio(
                            [512, 1024], value=1024, label="DeCo-VTON · chiều cao ảnh"
                        )
                        mask = gr.Image(
                            type="filepath",
                            image_mode="L",
                            format="png",
                            label="Mask DeCo-VTON · trắng là vùng thay đồ, để trống để dùng mask OOT",
                        )
                    primary_steps = gr.Slider(
                        20, 60, 50, step=2, label="Số bước · ứng viên thứ nhất"
                    )
                    primary_cfg = gr.Slider(0, 7.5, 2.5, step=0.5, label="CFG · ứng viên thứ nhất")
                    oot_steps = gr.Slider(20, 60, 40, step=2, label="OOTDiffusion steps")
                    oot_cfg = gr.Slider(1, 5, 2, step=0.1, label="OOTDiffusion CFG")
                    seed = gr.Slider(-1, 2147483647, 555, step=1, label="Seed")
                    oot_mode = gr.Radio(["auto", "hd", "dc"], label="OOT mode", value="auto")
                    gr.Button("Xoá bộ nhớ ứng viên").click(lambda: None, outputs=cache)
            with gr.Column(scale=2):
                with gr.Row():
                    primary = gr.Image(label="DeCo-VTON", height=260)
                    oot = gr.Image(label="OOTDiffusion", height=260)
                scores = gr.Markdown()
                with gr.Row():
                    fast = gr.Image(label="Sau S1", height=340)
                    final = gr.Image(label="Kết quả cuối", height=340)
                gr.Markdown("### Dòng thời gian & chi phí")
                trace = gr.HTML()
                with gr.Accordion("Báo cáo JSON", open=False):
                    report = gr.Textbox(lines=16, interactive=False, show_label=False)
        with gr.Row():
            gr.Examples(list_images(APP_ROOT / "person"), person, label="Ảnh người mẫu")
            gr.Examples(list_images(APP_ROOT / "clothes"), cloth, label="Trang phục mẫu")

        clear_on_switch = [oot_in, mask, oot, fast, final, scores, trace, report, cache]

        def switch_model(model):
            label = PRIMARY_MODELS[model]
            return (
                gr.update(visible=model == "decovton"),
                gr.update(label=f"{label} có sẵn", value=None),
                gr.update(label=label, value=None),
                50 if model == "decovton" else 40,
                *([None] * len(clear_on_switch)),
            )

        primary_model.change(
            switch_model,
            inputs=primary_model,
            outputs=[deco_options, primary_in, primary, primary_steps, *clear_on_switch],
            concurrency_id="tryon",
        )
        run.click(
            run_integrated_workflow,
            inputs=[
                person,
                cloth,
                kind,
                primary_steps,
                primary_cfg,
                oot_steps,
                oot_cfg,
                seed,
                sliders[-1],
                oot_mode,
                mode,
                budget,
                intent,
                *sliders[:-1],
                primary_in,
                oot_in,
                cache,
                primary_model,
                dataset,
                resolution,
                mask,
            ],
            outputs=[primary, oot, fast, final, scores, trace, report, cache],
            concurrency_limit=1,
            concurrency_id="tryon",
        )
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    build_ui().queue().launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
    )
