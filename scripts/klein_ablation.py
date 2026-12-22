"""Export paired Klein ablations from saved trial files. Requires only Pillow."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

# K2 and K3 deliberately share one worker result.
# ID, caption, result key, filename, reference, blend
VARIANTS = (
    ("K0", "No reference", "klein", "klein.png", "none", False),
    ("K1", "Full reference", "klein_ref", "klein_ref.png", "full", False),
    (
        "K2",
        "Masked reference, raw",
        "klein_masked_ref",
        "klein_masked_ref_raw.png",
        "masked",
        False,
    ),
    ("K3", "Masked reference + blend", "klein_masked_ref", "klein_masked_ref.png", "masked", True),
    ("Q", "Qwen Image Edit", "edit", "edit.png", "none", False),
)


def preview(images, output, columns=None):
    """Keep the original one-row comparison and support a fixed ablation layout."""
    columns = columns or len(images)
    rows = (len(images) + columns - 1) // columns
    canvas = Image.new("RGB", (480 * columns, 680 * rows), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (name, path) in enumerate(images):
        x, y = i % columns * 480, i // columns * 680
        draw.text((x + 8, y + 6), name, fill="black", font_size=18)
        if path is None or not Path(path).is_file():
            draw.rectangle((x + 2, y + 36, x + 478, y + 676), fill="#f2f3f5")
            draw.text((x + 240, y + 356), "Unavailable", fill="#555555", anchor="mm", font_size=20)
            continue
        with Image.open(path) as image:
            image.thumbnail((476, 640))
            canvas.paste(image, (x + (480 - image.width) // 2, y + 36 + (640 - image.height) // 2))
    canvas.save(output)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def export_trial(folder, report):
    """Pair only images from this trial, including skipped or unavailable arms."""
    results = report["results"]
    source = Path(report["input"])
    # An archived outputs/ directory may have moved since the trial ran.
    session = folder.parent / source.parent.name
    if not (session / "selected_best.png").is_file():
        session = source.parent
    panels = {}
    rows = []
    # A public demo prompt can contain arbitrary text. Keep it in metrics.json.
    prompt_id = hashlib.sha256(report["prompt"].encode()).hexdigest()
    for variant, title, key, filename, reference, blend in VARIANTS:
        item = results.get(key, {})
        path = folder / filename
        if not item:
            status = "not_recorded"
        elif variant == "K2" and path.is_file():
            # Even when the final alpha was rejected, generation may have succeeded.
            status = "ok"
        elif item.get("status") in ("skipped", "failed"):
            status = item["status"]
        else:
            status = "ok" if path.is_file() else "missing_file"
        caption = f"{variant}   {title}" if variant == "Q" else f"{variant}   Klein · {title}"
        if status != "ok":
            caption += f" ({status.replace('_', ' ')})"
        panels[variant] = (caption, path if status == "ok" else None)
        # Account for GPU work only once. total_seconds includes masking and
        # blending, so attribute that end-to-end cost to the finished K3.
        rows.append(
            {
                "trial": folder.name,
                "session": session.name,
                "seed": report["seed"],
                "prompt_sha256": prompt_id,
                "device": report.get("device"),
                "variant": variant,
                "reference": reference,
                "local_blend": blend,
                "image": filename if status == "ok" else "",
                "status": status,
                "reason": item.get("reason") if status != "ok" else None,
                "model": item.get("model"),
                "revision": item.get("revision"),
                "steps": item.get("steps"),
                "inference_id": f"{folder.name}/{key}"
                if item.get("output_image") or item.get("masking")
                else "",
                "edit_seconds": item.get("edit_seconds") if not blend else None,
                "peak_allocated_mib": item.get("peak_allocated_mib") if not blend else None,
                "total_seconds": item.get("total_seconds") if variant != "K2" else None,
            }
        )
    fourth = panels["Q"]
    alpha = folder / "klein_masked_ref_edit_mask.png"
    if "edit" not in results and alpha.is_file():
        fourth = ("Local blending mask", alpha)
    images = [
        ("Original person", session / "person_input.png"),
        ("Before S2", session / "selected_best.png"),
        ("Masked reference input", folder / "klein_masked_ref_reference.png"),
        fourth,
        panels["K0"],
        panels["K1"],
        panels["K2"],
        panels["K3"],
    ]
    preview(images, folder / "ablation.png", columns=4)
    write_csv(folder / "ablation.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="A klein_ID directory or its outputs/ parent.")
    root = parser.parse_args().path.resolve()
    single = (root / "metrics.json").is_file()
    files = [root / "metrics.json"] if single else sorted(root.glob("klein_*/metrics.json"))
    if not files:
        parser.error("No Klein trial metrics found. Pass a klein_ID directory or outputs/.")
    rows = []
    for path in files:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            trial_rows = export_trial(path.parent, report)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"Skipped {path}: {exc}", file=sys.stderr)
            continue
        rows.extend(trial_rows)
        available = ", ".join(row["variant"] for row in trial_rows if row["status"] == "ok")
        print(f"{path.parent / 'ablation.png'}  [{available}]")
    if not rows:
        parser.error("No readable Klein trials.")
    if not single:
        write_csv(root / "klein_ablation.csv", rows)
    print(f"CSV: {root / ('ablation.csv' if single else 'klein_ablation.csv')}")


if __name__ == "__main__":
    main()
