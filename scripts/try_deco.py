"""Generate one DeCo-VTON candidate from a supplied mask, without OOTDiffusion."""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agents.tryon_agent import deco_preset, prepare_mask, run_deco
from app import copy_input_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("person", type=Path)
    parser.add_argument("cloth", type=Path)
    parser.add_argument("mask", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cloth-type", choices=("upper", "lower", "overall"), default="upper")
    parser.add_argument("--dataset", choices=("auto", "vitonhd", "dresscode"), default="auto")
    parser.add_argument("--resolution", choices=(512, 1024), type=int, default=1024)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--cfg", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=555)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"The file {args.output} already exists. Choose a different name.")
    if args.steps < 1 or args.steps > 1000:
        parser.error("The number of steps must be between 1 and 1000.")
    dataset = deco_preset(args.cloth_type, args.dataset, args.resolution)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        person, cloth, mask = [Path(tmp) / name for name in ("person.png", "cloth.png", "mask.png")]
        copy_input_image(args.person, person)
        copy_input_image(args.cloth, cloth)
        prepare_mask(args.mask, mask)
        info = run_deco(
            person,
            cloth,
            mask,
            args.output.resolve(),
            dataset=dataset,
            resolution=args.resolution,
            device=os.getenv("CRAFTO_DEVICE", "cuda"),
            steps=args.steps,
            cfg=args.cfg,
            seed=args.seed,
        )
        print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
