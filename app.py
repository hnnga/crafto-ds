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

from agents.execution_agents import EDITORS, ExecutionAgent, klein_directory
from agents.manager_agent import ManagerAgent
from agents.perception_agents import LocalVision, landmarks
from agents.planning_agent import PlanningAgent
from agents.signals import DEFAULT_THRESHOLDS, Thresholds, compute_pose_similarity
from agents.tryon_agent import PRIMARY_MODELS, TryonAgent, deco_preset, select_candidate
from agents.utils import Gemini

APP_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = APP_ROOT / "outputs"
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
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
        raise ValueError("Neither candidate image is available.")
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
        raise ValueError("Choose decovton or catvton.")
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
    editor="qwen",
    fast_s2=False,
):
    """Run live generation or re-score a frozen (primary, OOTDiffusion) pair."""
    start = time.perf_counter()
    if editor not in EDITORS:
        raise ValueError(f"Choose an S2 editor from {', '.join(EDITORS)}.")
    if not person_image or not cloth_image:
        raise ValueError("Upload both a photo of the person and a garment image.")
    if candidates is not None and (len(candidates) != 2 or not all(candidates)):
        raise ValueError("Upload both candidate images or leave both fields empty.")
    # Preserve keyword calls from CatVTON-only versions.
    if catvton_steps is not None or catvton_cfg is not None:
        if primary_model not in (None, "catvton"):
            raise ValueError("The catvton_steps and catvton_cfg parameters apply only to CatVTON.")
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
        raise ValueError("Invalid garment type.")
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
    api = api or Gemini(DEFAULT_GEMINI_MODEL, DEFAULT_LLM_MODEL, fast_s2=fast_s2)
    manager = ManagerAgent(vision, PlanningAgent(api), ExecutionAgent(device, vision, editor))
    refinement = manager.run(paths, tryon["selection"], mode, budget, intent, fast_s2=fast_s2)
    report = {
        "inputs": generation,
        "models": {
            **api.models,
            "accessory": vision.weights.name,
            "hands": "mediapipe-hands-presence-v1",
            "editor": editor,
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
    return "chưa có điểm" if value is None else f"{value:.5f}"


def timeline(report):
    tr, result = report["tryon"], report["refinement"]
    sel = tr["selection"]
    calls = result["api_calls"]
    status = "Cần người xem lại" if result["needs_review"] else "Đạt yêu cầu"
    title = (
        f"<strong>{status}</strong> · {report['total_seconds']:.2f} giây · "
        f"S2 {result['s2_rounds']}/{result['budget']} · "
        f"{sum(calls.values())} lượt gọi API (VLM {calls['vlm']}, LLM {calls['llm']})"
    )
    first = "Dùng lại ảnh thử đồ đã tạo" if tr["reused"] else "Tạo ảnh thử đồ"
    selected = sel["selected_model"]
    model = "OOTDiffusion" if selected == "ootdiffusion" else PRIMARY_MODELS.get(selected, selected)
    rows = [
        {
            "system": "S1",
            "message": f"{first} · Chọn {model} · "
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
            f"{escape(row['message'])} · {row['seconds']:.2f} giây · "
            f"Tổng cộng {sum(row['api'].values())} lượt gọi API</li>"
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
    editor="qwen",
    fast_s2=True,
):
    import gradio as gr

    try:
        thresholds = Thresholds(pose, delta, hand, low, high, visibility)
        if not person_image or not cloth_image:
            raise ValueError("Upload both a photo of the person and a garment image.")
        if not 0 <= budget <= 5 or int(budget) != budget:
            raise ValueError("The S2 budget (K) must be an integer from 0 to 5.")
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
        elif cache and cache.get("key") == key and all(Path(p).is_file() for p in cache["pair"]):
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
            editor=editor,
            fast_s2=fast_s2,
        )
    except (ValueError, RuntimeError, TimeoutError) as exc:
        raise gr.Error(str(exc)) from exc

    paths = report["artifacts"]
    sel = report["tryon"]["selection"]
    if not primary_input:
        cache = {"key": key, "pair": (paths[primary_model], paths["oot"])}
    # Keep the reference and selected candidate together even if the user
    # replaces an upload before clicking Compare. Only server-side state is used.
    cache = {**(cache or {}), "trial_session": paths["session_dir"]}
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


def compare_klein(cache, prompt, seed, include_masked=False, include_qwen=False):
    """Compare Klein variants locally on the last selected try-on."""
    import gradio as gr

    from scripts.klein_trial import klein_models, trial

    if not cache or not cache.get("trial_session"):
        raise gr.Error("Run CRAFTO-DS first. S1 only is enough for this comparison.")
    session = Path(cache["trial_session"])
    if not all((session / name).is_file() for name in ("selected_best.png", "person_input.png")):
        raise gr.Error("The saved try-on or original photo is missing. Run CRAFTO-DS again.")
    if not prompt or not prompt.strip():
        raise gr.Error("Enter a shared edit prompt for Klein.")
    model = klein_directory()
    if not (model / "model_index.json").is_file():
        raise gr.Error("Install Klein with scripts/klein.sh or check KLEIN_MODEL_DIR.")
    try:
        folder = trial(
            session,
            klein_models(model, None, with_reference=True, masked=include_masked),
            prompt.strip(),
            int(seed),
            os.getenv("CRAFTO_DEVICE", "cuda"),
            standalone=False,
            qwen_data=Path(os.getenv("CRAFTO_DATA", model.parent)) if include_qwen else None,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise gr.Error(
            "Check the editor workers and GPU logs. Masked mode also needs Pose and YOLOE."
        ) from exc
    if include_masked or include_qwen:
        results = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["results"]
        for result in results.values():
            if result.get("status") in ("skipped", "failed"):
                gr.Warning(result["reason"])
    if include_masked:
        return str(folder / "ablation.png")
    return str(folder / "comparison.png")


def build_ui():
    import gradio as gr

    with gr.Blocks(title="CRAFTO-DS") as demo:
        cache = gr.State(None)
        gr.Markdown(
            "# CRAFTO-DS · Virtual try-on with S1 and S2\n"
            "Switch modes and run again to compare the same two candidates. "
            "S2 sends both photos, the current result, and your edit request to Gemini. "
            "Choose **S1 only** to keep processing local."
        )
        with gr.Row():
            with gr.Column(scale=1):
                person = gr.Image(label="Person photo", type="filepath", height=260, format="png")
                cloth = gr.Image(label="Garment image", type="filepath", height=180, format="png")
                kind = gr.Radio(["upper", "lower", "overall"], label="Garment type", value="upper")
                primary_model = gr.Radio(
                    [(label, key) for key, label in PRIMARY_MODELS.items()],
                    value="decovton",
                    label="Model to compare with OOTDiffusion",
                )
                mode = gr.Radio(
                    [("S1 only", "s1"), ("Always use S2", "always"), ("Adaptive", "adaptive")],
                    value="adaptive",
                    label="Mode",
                )
                editor = gr.Radio(
                    [(label, key) for key, label in EDITORS.items()],
                    value="qwen",
                    label="S2 image editor",
                    info=(
                        "Masked reference isolates hands, forearms and accessories, "
                        "then blends only those regions. Use another editor for global changes."
                    ),
                )
                intent = gr.Textbox(
                    label="Edit request (optional)",
                    placeholder="Keep the watch and leave the left hand unchanged.",
                )
                budget = gr.Slider(0, 5, 2, step=1, label="S2 budget (K) · Maximum rounds")
                fast_s2 = gr.Checkbox(
                    label="Fast S2",
                    value=True,
                    info=(
                        "Use smaller VLM inputs, skip unnecessary planning and reuse Klein. "
                        "Masked Klein can repair a hand and nearby accessories in one edit."
                    ),
                )
                with gr.Accordion("Use existing candidates (skip GPU generation)", open=False):
                    primary_in = gr.Image(
                        type="filepath", label="Existing DeCo-VTON image", format="png"
                    )
                    oot_in = gr.Image(
                        type="filepath", label="Existing OOTDiffusion image", format="png"
                    )
                run = gr.Button("Run CRAFTO-DS", variant="primary")
                with gr.Accordion("S1 thresholds · Uncalibrated defaults", open=False):
                    defaults = DEFAULT_THRESHOLDS
                    sliders = [
                        gr.Slider(0, 1, getattr(defaults, k), step=0.001, label=label)
                        for k, label in [
                            ("pose", "τp · Pose similarity"),
                            ("delta", "τΔ · Score gap"),
                            ("hand", "τh · Hand anomaly score"),
                            ("low", "τa · Low accessory confidence"),
                            ("high", "τa · High accessory confidence"),
                            ("visibility", "Minimum visibility"),
                        ]
                    ]
                with gr.Accordion("Image generation", open=False):
                    with gr.Group() as deco_options:
                        dataset = gr.Radio(
                            ["auto", "vitonhd", "dresscode"],
                            value="auto",
                            label="DeCo-VTON · Checkpoint",
                        )
                        resolution = gr.Radio(
                            [512, 1024], value=1024, label="DeCo-VTON · Image height (px)"
                        )
                        mask = gr.Image(
                            type="filepath",
                            image_mode="L",
                            format="png",
                            label="DeCo-VTON mask · White marks the edit area. Leave blank for OOT.",
                        )
                    primary_steps = gr.Slider(20, 60, 50, step=2, label="Primary model steps")
                    primary_cfg = gr.Slider(0, 7.5, 2.5, step=0.5, label="Primary model CFG")
                    oot_steps = gr.Slider(20, 60, 40, step=2, label="OOTDiffusion steps")
                    oot_cfg = gr.Slider(1, 5, 2, step=0.1, label="OOTDiffusion CFG")
                    seed = gr.Slider(-1, 2147483647, 555, step=1, label="Seed")
                    oot_mode = gr.Radio(["auto", "hd", "dc"], label="OOT mode", value="auto")
                    gr.Button("Clear candidate cache").click(lambda: None, outputs=cache)
            with gr.Column(scale=2):
                with gr.Row():
                    primary = gr.Image(label="DeCo-VTON", height=260)
                    oot = gr.Image(label="OOTDiffusion", height=260)
                scores = gr.Markdown()
                with gr.Row():
                    fast = gr.Image(label="After S1", height=340)
                    final = gr.Image(label="Final result", height=340)
                gr.Markdown("### Nhật ký S1/S2 và số lượt gọi API")
                trace = gr.HTML()
                with gr.Accordion("Báo cáo JSON", open=False):
                    report = gr.Textbox(lines=16, interactive=False, show_label=False)
                with gr.Accordion("Compare Klein 4B reference modes", open=False):
                    gr.Markdown(
                        "Compare no reference, the full original photo and optionally a masked "
                        "reference. The ablation sheet shows the same masked edit before and "
                        "after blending. All use the last selected try-on, prompt and seed. "
                        "No new try-on or Gemini calls."
                    )
                    include_masked = gr.Checkbox(
                        label="Include masked reference and local blending", value=True
                    )
                    include_qwen = gr.Checkbox(
                        label="Include Qwen Image Edit as a separate baseline (one extra edit)",
                        value=False,
                    )
                    comparison_prompt = gr.Textbox(
                        label="Shared edit prompt",
                        value=(
                            "Restore the original hand gesture and missing visible accessories. "
                            "Use the original person photo as a reference if available. "
                            "Keep the try-on outfit, face and background unchanged."
                        ),
                        lines=3,
                    )
                    comparison_seed = gr.Slider(0, 2147483647, 555, step=1, label="Edit seed")
                    compare = gr.Button("Compare Klein versions")
                    comparison = gr.Image(
                        label="Original · Before · Edit comparison",
                        format="png",
                        interactive=False,
                    )
        with gr.Row():
            gr.Examples(list_images(APP_ROOT / "person"), person, label="Example photos")
            gr.Examples(list_images(APP_ROOT / "clothes"), cloth, label="Example garments")

        clear_on_switch = [oot_in, mask, oot, fast, final, scores, trace, report, cache, comparison]

        def switch_model(model):
            label = PRIMARY_MODELS[model]
            return (
                gr.update(visible=model == "decovton"),
                gr.update(label=f"Existing {label} image", value=None),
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
        compare.click(
            compare_klein,
            inputs=[cache, comparison_prompt, comparison_seed, include_masked, include_qwen],
            outputs=comparison,
            concurrency_limit=1,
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
                editor,
                fast_s2,
            ],
            outputs=[primary, oot, fast, final, scores, trace, report, cache],
            concurrency_limit=1,
            concurrency_id="tryon",
        ).success(lambda: None, outputs=comparison, queue=False)
    return demo


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument(
        "--server-port",
        type=int,
        help="Use a fixed port. With --share, 7860 enables Gradio's automatic port selection.",
    )
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args(argv)
    # Older public launchers explicitly pass Gradio's default port. Let Gradio
    # find and bind a free port itself so the tunnel follows the actual listener.
    if args.share and args.server_port == 7860:
        args.server_port = None
    build_ui().queue().launch(
        server_name=args.server_name,
        server_port=args.server_port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
