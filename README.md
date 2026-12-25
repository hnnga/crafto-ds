# CRAFTO-DS · Virtual try-on with S1 and S2

Compare **S1 only**, **Always use S2**, and **Adaptive** in Gradio using the same pair of try-on images. By default, CRAFTO-DS compares **DeCo-VTON** with **OOTDiffusion**. You can switch the primary model to CatVTON.

The S1/S2 timeline, VLM observations and planner summaries use Vietnamese. Edit prompts, operator IDs, accessory labels and JSON keys remain in English. Language instructions are part of the existing Gemini requests.

Each run shows the pose scores, the result after S1, the final image, the reasons for using S2, elapsed time, and VLM and LLM call counts. The app saves inputs, candidates, masks, intermediate edits, and `report.json` in a separate `outputs/tryon_*/` directory for each run.

## Run locally on CPU

Use Linux x86_64 with Git, Bash, curl, sha256sum, and [uv](https://docs.astral.sh/uv/). Run the commands from the repository root. For Colab, open `crafto.ipynb`.

```bash
bash scripts/setup.sh cpu
bash scripts/run.sh -m unittest discover -s tests -v
bash scripts/run.sh scripts/smoke.py
bash scripts/run.sh
```

The setup script installs the UI, MediaPipe, and YOLOE in separate environments. It downloads `yoloe-26l-seg.pt` and `mobileclip2_b.ts` from [Ultralytics Assets v8.4.0](https://github.com/ultralytics/assets/releases/tag/v8.4.0) to `.venvs/models` and verifies the SHA-256 checksum of each file. The first run takes longer while the models load.

To upgrade an older installation, run `bash scripts/setup.sh yolo` and restart the app. This updates only the YOLOE environment and its two weight files. Unset `ACCESSORY_MODEL_PATH` if it points to an old checkpoint and you want the default model. If you use a custom `YOLO_ENV_PYTHON`, update that environment with `requirements/yolo.txt`. To use another weights directory, set `CRAFTO_MODEL_DIR` during both setup and launch.

The smoke test uses the two images in `person/` as candidate fixtures. It covers the watch in a temporary copy and verifies that restoration recovers the original pixels. This checks functionality only.

### Compare candidates in Gradio

1. Open the local URL printed by Gradio. Select a person photo, a garment, and the primary model. Expand **Use existing candidates (skip GPU generation)** and upload both outputs for the same person and garment. Select **S1 only** and click **Run CRAFTO-DS**. This path requires neither a GPU nor a Gemini key. You can use the smoke test images to see how selection works.
2. To generate candidates on a GPU, leave both candidate fields empty. Gradio reuses the pair within the session while the inputs and generation settings stay the same, even with seed `-1`. Change the mode, edit request, or thresholds and run again to compare results.
3. Changing the model, checkpoint, resolution, or mask content invalidates the cached pair. Click **Clear candidate cache** to force regeneration. For timing comparisons, separate cached runs (`tryon.reused`) from runs that generated new images.

Gradio searches for a free port starting at 7860. Launchers that pass `--share --server-port 7860` also use this search. Set `GRADIO_SERVER_PORT` to change the starting port or `GRADIO_NUM_PORTS=1` to try only one port. Other explicit ports stay fixed. If another copy of the app is already running, it can still use GPU memory and API credits.

## DeCo-VTON

The integration installs a [pinned revision of the official code](https://github.com/Levinna/DeCo-VTON/tree/d57a40e616562e90733a1b7d45d3df8b5f92e24c) in `.venvs/deco`. The default model pair works without CatVTON, SCHP, or Detectron2. The authors license [the code under CC BY-NC-SA 4.0 and the weights under CC BY-NC 4.0](https://github.com/Levinna/DeCo-VTON#-license). Review the noncommercial terms before use.

Under **Image generation**, `auto` selects the checkpoint by garment type. For DressCode tops, choose `dresscode` and set **OOT mode** to `dc` so both models use the same dataset.

| Garment type | DeCo-VTON on `auto` | OOT on `auto` |
|---|---|---|
| `upper` | VITON-HD | hd |
| `lower`, `overall` | DressCode | dc |

- By default, DeCo-VTON uses 768×1024 images, DDIM, 50 steps, and CFG 2.5. It blends the original background back in using a mask with softened edges. Set the height to 512 to try 384×512. OOT still outputs 768×1024, so use 1024 for a comparison at the same size.
- If you leave the mask blank, OOT runs first and saves a binary mask from human parsing. DeCo-VTON receives the original person photo, the garment, and that mask. The generated OOT image stays separate. A parsing error can affect both candidates.
- You can upload a grayscale PNG aligned with the person photo. White marks the area to change and black marks the area to preserve. Both 0/1 and 0/255 masks work. Only DeCo-VTON uses the uploaded mask. To compare results with the paper, use the dataset's standard agnostic mask. Check `deco_mask.png` and `tryon.decovton_meta` in a fresh run for the mask source, checkpoint, and actual seed.
- The worker downloads the UNet from [levinna/DeCo-VTON](https://huggingface.co/levinna/DeCo-VTON), the VAE from [stabilityai/sd-vae-ft-mse](https://huggingface.co/stabilityai/sd-vae-ft-mse), and the scheduler from [stable-diffusion-v1-5/stable-diffusion-inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting). The first run requires network access or local checkpoints.

### Run DeCo-VTON alone with an existing mask

After `setup.sh cpu` on a GPU machine, install only the additional DeCo-VTON worker. Replace the three input paths with your own images. This command runs without OOT, Gemini, or Qwen.

```bash
bash scripts/setup.sh deco
bash scripts/run.sh scripts/check_gpu.py deco
bash scripts/run.sh scripts/try_deco.py P.png G.png mask.png --cloth-type upper --resolution 1024 --output outputs/deco.png
```

To run offline, set the following variables before starting the app. This example uses VITON-HD 1024. For other checkpoints, use the corresponding subdirectory `VITON-HD-512`, `DressCode-512`, or `DressCode-1024`.

```bash
export DECOVTON_MODEL_DIR=/models/DeCo-VTON      # Contains VITON-HD-1024/unet/
export DECOVTON_VAE=/models/sd-vae-ft-mse        # Contains config.json and the VAE weights
export DECOVTON_SCHEDULER=/models/sd-inpainting  # Contains scheduler/scheduler_config.json
export HF_HUB_OFFLINE=1                         # Applies to all Hugging Face workers
```

For a CPU check after installing the UI, run the commands below. The script creates a small UNet and VAE with random weights, runs the official pipeline at both sizes, checks seed behavior and background preservation, and removes temporary files. This verifies the execution path only. When switching to a GPU, rerun `bash scripts/setup.sh deco` with the appropriate CUDA build.

```bash
DECO_TORCH_BACKEND=cpu bash scripts/setup.sh deco
bash scripts/run.sh scripts/smoke_deco.py
```

## Worker environments and GPU setup

Each worker runs under `python -I` and receives file paths and parameters as JSON. Only the corresponding worker adds the CatVTON or OOTDiffusion source tree to its import path. Install each requirements file in its own environment. Set `CRAFTO_ENVS` to change the default `.venvs` directory. To use an existing worker environment, set its override below to the absolute path of its Python interpreter. Explicit overrides take priority.

The table describes the environments created by `scripts/setup.sh`.

| Component | Python | Main packages | Interpreter override |
|---|---|---|---|
| UI, Manager, Gemini | 3.12 | Gradio 5, google-genai | Run with `.venvs/ui/bin/python` |
| Pose and hands | 3.12 | MediaPipe 0.10.21, NumPy 1, OpenCV contrib | POSE_ENV_PYTHON |
| Accessories | 3.12 | Ultralytics 8.4.240, Torch CPU, OpenCV | YOLO_ENV_PYTHON |
| DeCo-VTON | 3.12 | Torch 2.8, Diffusers 0.35.1, Transformers 4.46.3 | DECOVTON_ENV_PYTHON |
| CatVTON (optional) | 3.11 | Torch 2.4, Diffusers 0.25, Hub 0.25 | CATVTON_ENV_PYTHON |
| OOTDiffusion | 3.11 | Torch 2.4, Diffusers 0.24, ONNX Runtime 1.22.1 | OOT_ENV_PYTHON |
| Qwen Image Edit | 3.11 | Torch 2.8, Diffusers 0.35.2, bitsandbytes | HAND_ENV_PYTHON |
| FLUX.2 Klein trial | 3.11 | Torch 2.8, Diffusers 0.37.1, Transformers 4.57.6 | KLEIN_ENV_PYTHON |

On an NVIDIA GPU with BF16 support, prepare the source trees and checkpoints, then run the following commands. Offline evaluation replay runs without a GPU.

```bash
bash scripts/setup.sh gpu
export OOT_REPO_ROOT=/content/OOTDiffusion/run
export CRAFTO_LOW_VRAM=1
bash scripts/run.sh scripts/check_gpu.py
bash scripts/run.sh
```

- `setup.sh gpu` installs the `deco`, `oot`, and `edit` environments. DeCo-VTON uses Torch `cu128` by default. Set `DECO_TORCH_BACKEND=cu126` or `cu129` as appropriate for your driver. Each worker has its own library versions. All GPU workers share the NVIDIA driver and VRAM.
- To compare against CatVTON, run `bash scripts/setup.sh cat`, point `CATVTON_REPO_ROOT` to the source directory, and run `bash scripts/run.sh scripts/check_gpu.py cat`. Use a compatible source tree containing `model/pipeline.py`, `model/cloth_masker.py`, and `utils.py`. The old notebook's Zheng-Chong/CatVTON GitHub URL returned 404 when checked. Use a trusted archive from your team. The worker downloads `zhengchong/CatVTON` and the `booksforcharlie/stable-diffusion-inpainting` base model from Hugging Face.
- Point `OOT_REPO_ROOT` to the **run** directory in [OOTDiffusion](https://github.com/levihsu/OOTDiffusion/tree/13ef0faba266cdde9febc8ad39be2395bbb89d9c). Download `levihsu/OOTDiffusion` into the OOT project root and `openai/clip-vit-large-patch14` into `checkpoints/clip-vit-large-patch14`. The notebook includes a download cell. Use HD for tops and DC for the other garment types. The previous ONNX Runtime 1.16.2 failed to load on the Linux test machine. Version 1.22.1 passed the import check.
- `HAND_EDIT_MODEL` defaults to `ovedrive/qwen-image-edit-4bit`. Workers stay loaded by default. Set `CRAFTO_LOW_VRAM=1` to enable VAE tiling in DeCo-VTON and release GPU workers after each task, with a short reuse window for Fast S2 Klein edits. `CRAFTO_WORKER_TIMEOUT` defaults to 900 seconds, including weight downloads. Use `CRAFTO_DEVICE` for DeCo-VTON, CatVTON, and Qwen, and `OOT_DEVICE_ID` for OOT. YOLOE runs on CPU by default.
- `scripts/check_gpu.py` accepts worker names such as `oot edit`. It checks imports and CUDA availability. Verify the weights and image generation separately. Check disk space, VRAM, access permissions, and model licenses before running.
- Set `GEMINI_API_KEY` through a secret manager or point `GEMINI_KEY_FILE` to a JSON file outside the repository with an `api_key` field. The app reads the key when S2 makes a request. A missing key, API error, or unrecoverable plan keeps the previous image and flags the result for review.
- S2 requests `gemini-3.8-flash` for visual review and `gemini-3.1-flash-lite` for planning by default. Set `GEMINI_MODEL` and `LLM_MODEL` before starting the app to override these IDs according to your account access. Check `models.vlm` and `models.llm` in the JSON report to verify the effective configuration.

### Privacy and public access

S2 sends the person photo, garment image, current result, and edit request to Gemini. VLM baselines also send images. Use photos with appropriate consent. Images, masks, prompts, and reports remain on disk until deleted. The app listens locally by default. A public `--share` link can allow others to use your GPU and API credits. Restrict access before sharing.

## Decisions and thresholds

`agents/signals.py` defines the initial thresholds. Calibrate them on an independent validation set before reporting results.

### Pose and candidate selection

Center each pose on the hip midpoint and normalize by the distance from the hip midpoint to the shoulder midpoint. Compute cosine similarity using landmarks visible in both images at a visibility threshold of 0.50. Missing anchors or a zero-length torso yield `null`. The higher score wins. Ties favor the primary candidate, DeCo-VTON by default. The absolute score gap is Δ. If either score is missing, Δ is `null` and the manager flags the selection for review.

### Hand checks

Match hands by wrist distance. The worker reads `hand_presence_score` from the MediaPipe 0.10.21 CPU graph and pairs the score with each hand's 21 landmarks by timestamp. This score estimates whether a hand is present in the region. Handedness classification plays no role in the score.

For each pair, compute `q = max(1 − min(p_original, p_current), ratio_deviation)`. Normalize three 3D bone lengths within each finger, then take the largest `|a − b| / max(a, b)` across the 15 resulting ratios. If both ratios for a bone are zero, its deviation is 1. An unmatched hand, missing presence score, or incomplete landmarks give that hand `q = 1`.

- Cross-check the current image against Pose. A hand counts as visible if its wrist and at least one finger landmark are in frame and meet the visibility threshold. If Pose indicates more visible hands than Hands detected, the report records `missing_landmarks` and sets `max_q = 1` to trigger review.
- If neither image has a hand detection and Pose shows no visible hand in the current image, `max_q = null`. This lack of evidence alone does not trigger S2. The score is a screening signal. In S2, Gemini checks the image to distinguish visible distortion from natural occlusion. The planner can use `hand_edit` only when the VLM returns `distorted=true`.

### Accessory checks

YOLOE-26L checks for rings, watches, bracelets, and necklaces. For each class it records counts, confidence scores, and the intersection over union of the combined masks after resizing. Automatic restoration requires all original detections of that class to score at least 0.60, no target detection at 0.15, and available masks. A pending user request defers automatic restoration.

S2 reviews partial losses, intermediate confidence, or substantial changes around a mask. The occlusion check measures the mean absolute difference in each RGB channel outside the mask in an expanded bounding box. A channel difference above 35 on a 0–255 scale flags a change. This heuristic can miss occlusions or alignment errors.

An available mask (`restorable`) still needs approval from the visual review before S2 can use it. If the VLM marks a watch as covered by a sleeve, the manager protects that class for the rest of the run. With a protected class, generative steps must declare `accessory_targets` (an empty list for unrelated changes). A conflict in the targets or the English prompt, or a missing declaration, stops the plan before execution. The report records `plan.blocked`, keeps the current image, and requests review. This text check cannot detect every possible paraphrase.

### Planner checks and recovery

Each round restricts Gemini's JSON schema to the allowed operators and mask labels. When the VLM requests a correction and approves available masks, with no user request or confirmed hand distortion, the planner can only restore those masks in that round. A missing hand detection alone never authorizes a hand edit.

In this case, if there are no protected accessories and the plan proposes a generative edit, a repeated step or invalid mask labels, the manager discards the proposal and applies only the approved original masks. The report records `plan.recovery.reason`. S1 runs again and the next VLM review checks the placement of the items in `signals.verify_restored`. If the budget runs out first, the result needs human review.

For rejected plans, check `error.reason` and the zero-based `error.step_index` when present. For example, `unconfirmed_hand_edit` means the planner proposed editing a hand without VLM confirmation. Request failures and malformed JSON never trigger mask recovery.

Only `image_edit` and `hand_edit` use the selected image editor. If execution fails, check the failed iteration's `error.operator` and `error.reason`. For Qwen, check the edit virtual environment and `HAND_ENV_PYTHON`. A local `HAND_EDIT_MODEL` directory must contain `model_index.json` and the checkpoint files. Run `bash scripts/run.sh scripts/check_gpu.py edit` or `bash scripts/run.sh scripts/check_gpu.py klein` with the same environment settings as the app to check imports and CUDA.

### When S2 runs

Adaptive mode routes a case to S2 when pose similarity falls below 0.95, Δ falls below 0.005, a score is missing, `max_q` exceeds 0.45, an accessory is ambiguous, or an edit request remains unverified. After an edit, S1 checks the new image and recomputes pose similarity. Δ only affects the initial selection because the original pair stays the same. The manager skips restoration of items the VLM identifies as occluded.

If S2 confirms the current image and requests no edits, the loop stops. An edit alone does not establish that the request was fulfilled. Choose `K ≥ 2` to allow a verification round after an edit.

The budget K limits S2 rounds, including failed attempts. Each round can include a VLM review, a planning step, and edits using the selected editor or masks. API counters track SDK calls separately, including retries.

- **Always use S2** forces the first S2 round when `K > 0`. S1 checks the result of any edits. This baseline uses the current architecture and does not reproduce the old LLM manager.
- **S1 only** or `K = 0` skips API calls. If issues remain when the budget runs out, the report sets `needs_review=true`.

### Fast S2 and latency

Gradio enables **Fast S2** by default. Clear the checkbox to repeat the original workflow. Python callers can opt in with `run_workflow(..., fast_s2=True)`. The comparison tools and offline collection keep their original settings. Replay checks `refinement.fast_s2` to avoid mixing the two configurations.

- Only the images sent to the VLM are limited to 1024 pixels on the long side and compressed. The local input and output files keep their full resolution. Gemini 3 Flash models use LOW thinking when supported. The report records image payload size and thinking level in `iterations[].vlm_request`.
- A VLM confirmation skips the planner when no correction, distortion, approved restoration or unmet request remains. The S1 gate, post-edit checks, occlusion veto and round budget still apply.
- Masked Klein can execute a validated hand repair and an adjacent watch, ring or bracelet correction in one pass. This requires compatible prompts and reliable overlapping or nearby masks. The original plan is retained. The execution log records `combined_operators` and the actual prompt. Direct mask restoration remains separate.
- With `CRAFTO_LOW_VRAM=1`, Fast S2 keeps Klein available for 120 seconds after each successful edit. The worker is released earlier for VTON, Qwen, a standard Klein comparison or GPU-based detection in the same app. CPU pose and accessory checks can run during this interval.

Compare the same saved candidates with Fast S2 off and on. Check hand and accessory recovery, face and garment preservation, and any review flags. The smaller VLM inputs and combined prompt can change the outcome. Separate cold and warm runs when comparing latency.

The timeline summarizes model loading, inference and masking. See `refinement.iterations[].execution.execution_log[].timing` in `report.json` for each step. `worker_seconds` includes process communication, loading and the edit. `model_load_seconds` includes imports and model initialization and is zero on reuse. `edit_seconds` includes image I/O and `inference_seconds`. `reference_seconds` and `blend_seconds` measure local preparation and compositing. Use `total_seconds` for the whole step to avoid counting overlapping times twice.

## Try FLUX.2 Klein on a saved candidate

The [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) comparison runs locally on the selected try-on before mask restoration. It skips VTON generation and Gemini, leaving the original session unchanged.

**In Gradio**, run CRAFTO-DS once (S1 only is sufficient), then open **Compare Klein 4B reference modes** below the JSON report. Leave **Include masked reference and local blending** checked for all three variants, or uncheck it for the original two. Enable **Include Qwen Image Edit** for one additional baseline edit if Qwen is installed locally. Set the shared prompt and seed and click **Compare Klein versions**. The comparison uses the saved inputs from that run, even if you change the uploads afterward. Install the Klein checkpoint first using the command below.

**In the terminal**, pass the saved session directory, which contains `selected_best.png` and `person_input.png`:

```bash
bash scripts/klein.sh /path/to/outputs/tryon_ID --masked-ref --seed 555 \
  --prompt "Edit the first image. Restore the thumbs-up gesture and wristwatch using the original photo if available. Keep the try-on outfit, face and background unchanged."
```

| Option | Edits in order |
| --- | --- |
| No flags | Klein on the try-on alone (original behavior) |
| `--ref` | Klein alone, then Klein with the original person as a second image |
| `--qwen` | Klein alone, then Qwen alone |
| `--ref --qwen` | Klein alone, Klein with the original photo, then Qwen |
| `--masked-ref` | Klein alone, Klein with the original photo, then Klein with a masked reference and local blending |
| `--masked-ref --qwen` | All three Klein variants, then Qwen |

All Klein variants use the same checkpoint, seed, prompt and four steps. A second image may increase GPU memory use. Full-reference mode sends the whole person photo, including the previous clothing.

**Masked reference** uses the existing Pose and YOLOE workers from `scripts/setup.sh cpu`. MediaPipe finger, wrist and elbow landmarks guide a local GrabCut segmentation. High-confidence YOLOE accessory masks are included. Other pixels in the reference are neutral gray. To accommodate small shifts, the final mask also includes nearby hand pixels detected in the try-on and the raw edit. Its edges are feathered. Outside the saved edit mask, the final image uses the exact try-on pixels. Inspect the masks for long sleeves, poorly detected hands or large pose changes. A shifted limb can be clipped.

The comparison uses all detected hand regions and high-confidence accessories. It skips the masked variant and records a reason if no usable region is found. For custom installations set `CRAFTO_MODEL_DIR` to the YOLOE weights directory and `POSE_ENV_PYTHON` and `YOLO_ENV_PYTHON` to the corresponding interpreters.

The launcher installs a separate `klein` environment on first use. It recognizes a sibling `compact/venvs` server installation and reuses the uv cache there. By default it uses Torch 2.8.0 with CUDA 12.8 and requires a BF16-capable GPU. The checkpoint goes in `klein-4b/` beside `outputs/`. Check your actual storage quota if the volume reports shared space. Set `CRAFTO_DATA` to change the model storage root or `KLEIN_MODEL_DIR` to use an existing local Diffusers directory without a download.

Each comparison writes new files in `outputs/klein_*/`:

- `klein.png` is the original single-image edit. `klein_ref.png` is the reference edit when requested. Qwen produces `edit.png` if requested and installed.
- `klein_masked_ref.png` is the blended result. The same prefix with `_reference.png`, `_reference_mask.png`, `_raw.png` and `_edit_mask.png` saves the second input, reference mask, unblended generation and final alpha mask. Compare the raw variants to isolate the effect of the reference, then compare raw and blended results to judge compositing.
- `comparison.png` shows the original photo when available, the selected try-on and each completed edit. Earlier results remain available if a later edit fails.
- `metrics.json` records the shared prompt and seed, each output size and the reference path for the reference trial. Compare `edit_seconds` (image I/O and inference) and `peak_allocated_mib` (peak PyTorch allocation). CLI `total_seconds` includes worker startup, shutdown and any masking work. Gradio may reuse the worker when low-VRAM mode is off.

**For live S2**, choose **FLUX.2 Klein 4B**, **FLUX.2 Klein 4B + original photo** or **FLUX.2 Klein 4B + masked reference** under **S2 image editor**. Qwen remains the default. In reference modes, the current edit goes first and the reference second. Masked mode limits edits to hands, forearms and targeted accessories and excludes masks for protected items. Unsupported edits or missing regions keep the previous image for review. Direct accessory restoration bypasses the image editor. Check `models.editor` and `execution.execution_log` in the report. Use the separate comparison for a fixed prompt because the live planner may choose different steps.

### Paired editor ablation

Use `--masked-ref --qwen` for a new comparison with all editors. Masked trials write `ablation.png` and `ablation.csv` alongside the original `comparison.png` and `metrics.json`. Gradio displays the ablation sheet when masked mode is enabled. The top row shows the original person, selected try-on, masked input and Qwen output. If Qwen was omitted, the local blending mask appears in its place when available.

| ID | Output | What to compare |
| --- | --- | --- |
| K0 | Klein without a reference | Effect of editing the selected try-on using the prompt alone |
| K1 | Klein with the original photo | K1 vs K0 measures the effect of adding the full photo |
| K2 | Klein with the masked reference, before blending | K2 vs K1 isolates the change in reference content |
| K3 | The K2 generation blended into the selected try-on | K3 vs K2 isolates the local blend |
| Q | Qwen Image Edit without a reference | Separate editor baseline, with its own step count |

To export existing trials, use the UI environment and Pillow. This command skips model setup, downloads, inference and API calls.

```bash
bash scripts/klein.sh --export-ablation /path/to/outputs
# Or export only one trial
bash scripts/klein.sh --export-ablation /path/to/outputs/klein_ID
```

The directory command also writes `outputs/klein_ablation.csv`. Re-exporting refreshes only the generated ablation files. Keep reviewer annotations in a separate file keyed by `trial` and `variant`. Keep the corresponding `tryon_ID` directory beside each trial so that the original and selected images remain available.

Pair results within each trial. The CSV records the session, seed, prompt hash, model configuration and availability of every variant. The original prompt stays in `metrics.json`. Report skipped, failed and missing outputs separately. K2 and K3 share one `inference_id`. K2 records inference time and peak allocation. K3 records the end-to-end time including that inference and the blend. Avoid adding the two times together.

For evaluation, score gesture recovery and accessory recovery separately from preservation of the new garment, logo, face and background. Review cases with clipped fingers or extra hands explicitly. K3 copies pixels outside the edit mask by construction, so assess hand quality separately from outside-mask preservation.

## Experiments with shared candidates

After changing YOLOE or the hand scoring method, rerun `collect` on the saved candidates. Replay uses the recorded signals. The `models` section of `report.json` records the accessory checkpoint and hand scoring version so that results from different versions stay separate.

Create a JSONL file with one sample per line. Supply `oot` and exactly one of `decovton` or `catvton`. For existing DeCo-VTON images, set `deco_dataset` and `deco_resolution` to the values used during generation. Older CatVTON reports remain readable. Keep primary models, datasets, validation and test splits, and paired and unpaired samples in separate replays. The optional `needs_fix` label describes the image after S1 and should come from a human or independent judge.

```json
{"id":"001","person":"P.png","cloth":"G.png","decovton":"deco.png","deco_dataset":"vitonhd","deco_resolution":1024,"oot":"oot.png","cloth_type":"upper","split":"validation","needs_fix":true}
```

```bash
# Save S1 and Always use S2 results with K=1. This calls the API and may run Qwen.
bash scripts/run.sh evaluate.py collect samples.jsonl --output outputs/pairs.jsonl
# Replay reads saved files and requires neither API calls nor a GPU.
bash scripts/run.sh evaluate.py replay outputs/pairs.jsonl --pose .93 .95 --delta .005 .01 --hand .4 .5 --seed 42 --output outputs/grid.jsonl
```

Replay compares S1 only, Always use S2, Adaptive, and a random policy that routes the same number of samples as Adaptive. With complete labels, it also includes an oracle and reports precision and recall. Other metrics include the routing rate, API usage, and estimated median and p95 latency. Use one threshold configuration to export the list of selected images.

Add `quality_s1` and `quality_s2` to every row in `pairs.jsonl` to identify Pareto-efficient combinations of mean quality and API calls. Use per-image scores where higher is better. `--bootstrap 1000` estimates a 95% confidence interval for mean quality. FID and KID require separate evaluation at the dataset level.

Measurements on saved candidates exclude image generation. Rerun the pipeline when thresholds change the S1 image, when `K > 1`, or when measuring deployment latency.

### Additional baselines

Set `REPORT` to a trusted run's `report.json` path. Each command writes to a separate directory next to the same report.

```bash
bash scripts/run.sh baselines.py best_of_two "$REPORT"
bash scripts/run.sh baselines.py gate "$REPORT"
bash scripts/run.sh baselines.py one_step "$REPORT"
bash scripts/run.sh baselines.py judge_s1 "$REPORT"
bash scripts/run.sh baselines.py judge_final "$REPORT"
```

- `best_of_two` asks Gemini to choose a candidate.
- `gate` asks Gemini whether to use the saved S2 result.
- `one_step` runs Qwen on the candidate selected by pose similarity.
- `judge_s1` and `judge_final` require a `JUDGE_MODEL` distinct from the models in the pipeline. Verify independent labels before using them for the oracle.

These baselines still need validation with real models. HandRefiner, HandCraft, IDM-VTON, and FID/KID/SSIM/LPIPS evaluation are not integrated. The project has no research results to report for VITON-HD or Dress Code.
