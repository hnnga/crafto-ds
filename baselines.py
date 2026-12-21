"""Optional external comparisons on an existing run. Never regenerate candidates."""

import argparse
import json
import os
import time
from pathlib import Path

from agents.execution_agents import edit_image
from agents.utils import Gemini

_PICK = """Images: original person, requested garment, candidate A, candidate B.
Choose the most realistic try-on preserving identity, hands, accessories and garment details.
Return only JSON {"choice":"A"} or {"choice":"B"}."""
_GATE = """Images: original person, garment, current try-on. Does it require correction of a
visual error (including distorted hands or a lost visible accessory)? Respect occlusion by clothes.
Return only JSON {"needs_fix":true} or {"needs_fix":false}."""
_JUDGE = """Images: original person, garment, current try-on. Assess whether a visible hand is
anatomically distorted and whether the image needs any correction. A naturally hidden hand or
accessory covered by clothing is not a defect. Return JSON with boolean values for both keys
{"hand_error":false,"needs_fix":false}."""
_ONE_STEP = (
    "Repair any distorted hands and missing accessories in this try-on photo. "
    "Preserve the person's identity, pose, clothing and background."
)


def compare(method, report, api, output=None):
    paths = report["artifacts"]
    result = report["refinement"]
    inputs = [paths["person"], paths["cloth"]]
    start = time.perf_counter()
    if method == "one_step":
        image = edit_image(paths["selected"], output, _ONE_STEP, os.getenv("CRAFTO_DEVICE", "cuda"))
        data = {"image": image}
    elif method == "best_of_two":
        primary = report.get("inputs", {}).get("primary_model", "catvton")
        answer = api.ask("vlm", _PICK, {}, inputs + [paths[primary], paths["oot"]])
        choice = {"A": primary, "B": "oot"}[answer["choice"]]
        data = {"image": paths[choice], "choice": choice}
    elif method == "gate":
        if (
            result["mode"] != "always"
            or result["budget"] != 1
            or result["intent"]
            or result["status"] in ("s2_error", "missing_key")
        ):
            raise ValueError("The gate needs a valid always-S2 pair, K=1, no intent.")
        answer = api.ask("vlm", _GATE, {}, inputs + [result["s1_image"]])
        slow = answer["needs_fix"]
        if type(slow) is not bool:
            raise ValueError("Invalid gate decision")
        data = {
            "image": result["final_image"] if slow else result["s1_image"],
            "s2": slow,
            "replayed_api_calls": sum(result["api_calls"].values()) if slow else 0,
        }
    elif method in ("judge_s1", "judge_final"):
        if api.models["vlm"] in report["models"].values():
            raise ValueError("Choose a judge model that the pipeline does not already use.")
        image = result["s1_image" if method == "judge_s1" else "final_image"]
        answer = api.ask("vlm", _JUDGE, {}, inputs + [image])
        if not all(type(answer[k]) is bool for k in ("hand_error", "needs_fix")):
            raise ValueError("Invalid judge labels")
        data = {
            "image": image,
            "hand_error": answer["hand_error"],
            "needs_fix": answer["needs_fix"],
        }
    else:
        raise ValueError(method)
    return {
        **data,
        "method": method,
        "api_calls": api.calls.copy(),
        "seconds": time.perf_counter() - start,
        "model": api.models["vlm"]
        if method != "one_step"
        else os.getenv("HAND_EDIT_MODEL", "ovedrive/qwen-image-edit-4bit"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "method", choices=["best_of_two", "one_step", "gate", "judge_s1", "judge_final"]
    )
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    model = report["models"]["vlm"]
    if args.method.startswith("judge"):
        model = os.getenv("JUDGE_MODEL")
        if not model:
            parser.error("Set JUDGE_MODEL before running a judge baseline.")
    directory = args.report.parent / args.method
    directory.mkdir(exist_ok=False)
    data = compare(
        args.method, report, Gemini(model, report["models"]["llm"]), directory / "one_step.png"
    )
    (directory / "result.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(data))
