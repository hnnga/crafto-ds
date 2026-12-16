"""Offline CPU test of the pinned DeCo-VTON pipeline with tiny random weights."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image


def create_fixture(folder):
    # Run only under the isolated DeCo-VTON interpreter.
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel

    vae = AutoencoderKL(
        block_out_channels=(8,) * 4,
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        norm_num_groups=4,
        mid_block_add_attention=False,
        sample_size=512,
    )
    vae.save_pretrained(folder / "vae")
    DDPMScheduler().save_pretrained(folder / "scheduler")
    unet = UNet2DConditionModel(
        in_channels=9,
        out_channels=4,
        norm_num_groups=4,
        block_out_channels=(8, 8),
        down_block_types=("DownBlock2D",) * 2,
        up_block_types=("UpBlock2D",) * 2,
        mid_block_type=None,
        layers_per_block=1,
        attention_head_dim=4,
    )
    for preset in ("VITON-HD-512", "DressCode-1024"):
        unet.save_pretrained(folder / preset / "unet")


def smoke(folder):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agents.tryon_agent import run_deco
    from agents.workers import close_workers, interpreter

    os.environ.update(
        HF_HUB_OFFLINE="1",
        XDG_CACHE_HOME=str(folder / "cache"),
        OMP_NUM_THREADS="1",
        DECOVTON_MODEL_DIR=str(folder),
        DECOVTON_VAE=str(folder / "vae"),
        DECOVTON_SCHEDULER=str(folder),
        CRAFTO_LOW_VRAM="0",
    )
    subprocess.run([interpreter("deco"), "-I", __file__, "--fixture", str(folder)], check=True)
    mask = Image.new("L", (384, 512))
    mask.paste(255, (60, 100, 300, 340))
    mask.save(folder / "mask.png")
    try:
        for i, (dataset, height) in enumerate(
            [("vitonhd", 512), ("vitonhd", 512), ("dresscode", 1024)]
        ):
            output = folder / f"result{i}.png"
            meta = run_deco(
                "person/1.png",
                "clothes/1.png",
                folder / "mask.png",
                output,
                dataset=dataset,
                resolution=height,
                device="cpu",
                steps=2,
                cfg=2.5,
                seed=555,
            )
            with Image.open(output) as result, Image.open("person/1.png") as source:
                assert result.size == (height * 3 // 4, height)
                original = source.convert("RGB").resize(result.size, Image.Resampling.LANCZOS)
                assert result.getpixel((0, 0)) == original.getpixel((0, 0))
                assert result.tobytes() != original.tobytes()
            print("OK", meta["checkpoint"], meta["dtype"])
        assert (folder / "result0.png").read_bytes() == (folder / "result1.png").read_bytes()
    finally:
        close_workers()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--fixture"]:
        create_fixture(Path(sys.argv[2]))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            smoke(Path(tmp))
