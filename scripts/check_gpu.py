"""Check optional workers and source trees without downloading/loading weights."""

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.workers import ENVS, interpreter

CHECKS = {
    "klein": """
import torch
from diffusers import Flux2KleinPipeline
from transformers import Qwen3ForCausalLM
""",
    "deco": """
import torch
from decovton import DeCoVTONPipeline, resolve_size, resolve_subfolder
from diffusers.image_processor import VaeImageProcessor
assert resolve_size(1024) == (1024, 768)
""",
    "cat": """
import torch
from diffusers.image_processor import VaeImageProcessor
from huggingface_hub import snapshot_download
root = Path(os.environ["CATVTON_REPO_ROOT"]).resolve()
sys.path.insert(0,str(root))
from model.cloth_masker import AutoMasker
from model.pipeline import CatVTONPipeline
from utils import init_weight_dtype, resize_and_crop, resize_and_padding
""",
    "oot": """
import torch
root = Path(os.environ["OOT_REPO_ROOT"]).resolve()
os.chdir(root)
sys.path[:0] = [str(root.parent), str(root)]
from ootd.inference_ootd_dc import OOTDiffusionDC
from ootd.inference_ootd_hd import OOTDiffusionHD
from preprocess.humanparsing.run_parsing import Parsing
from preprocess.openpose.run_openpose import OpenPose
from utils_ootd import get_mask_location
""",
    "edit": """
import torch, bitsandbytes
from diffusers import QwenImageEditPipeline
""",
}


def main():
    failed = False
    for name in sys.argv[1:] or ("deco", "oot", "edit"):
        python = interpreter(name)
        print(f"{name}: {python}", flush=True)
        if not Path(python).is_file():
            print("Missing interpreter", flush=True)
            failed = True
            continue
        code = (
            "import os,sys\nfrom pathlib import Path\n"
            + CHECKS[name]
            + """
print("Imports OK", torch.__version__, flush=True)
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable")
print(torch.cuda.get_device_name(), "bf16:", torch.cuda.is_bf16_supported())
"""
        )
        env = os.environ.copy()
        env.setdefault("XDG_CACHE_HOME", str(ENVS / "cache"))
        for key in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GEMINI_KEY_FILE"):
            env.pop(key, None)
        result = subprocess.run([python, "-I", "-c", code], env=env, check=False)
        failed |= result.returncode != 0
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
