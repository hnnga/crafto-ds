"""Collect paired S1/S2 outputs once and replay one-round routing policies offline."""

import argparse
import itertools
import json
import math
import random
import statistics
from dataclasses import replace
from pathlib import Path

from agents.signals import Thresholds, reasons


def collect(samples, directory):
    from app import run_workflow

    for sample in samples:
        models = [name for name in ("decovton", "catvton") if name in sample]
        if len(models) != 1:
            raise ValueError(
                "Each sample must include exactly one primary image, either decovton or catvton."
            )
        primary = models[0]
        report = run_workflow(
            sample["person"],
            sample["cloth"],
            sample.get("cloth_type", "upper"),
            candidates=(sample[primary], sample["oot"]),
            primary_model=primary,
            deco_dataset=sample.get("deco_dataset", "auto"),
            deco_resolution=sample.get("deco_resolution", 1024),
            mode="always",
            budget=1,
            output_dir=directory,
        )
        result = report["refinement"]
        if result["status"] in ("s2_error", "missing_key"):
            raise RuntimeError(
                f"{sample['id']}: {result['status']} ({report['artifacts']['session_dir']})"
            )
        yield {
            "id": sample["id"],
            "report": str(Path(report["artifacts"]["session_dir"]) / "report.json"),
            **{k: sample[k] for k in ("needs_fix", "split") if k in sample},
        }


def load_pairs(rows):
    pairs = []
    reference = None
    for item in rows:
        report = json.loads(Path(item["report"]).read_text(encoding="utf-8"))
        r = report["refinement"]
        if (
            r["mode"] != "always"
            or r["budget"] != 1
            or r["s2_rounds"] != 1
            or r["intent"]
            or r["status"] in ("s2_error", "missing_key")
        ):
            raise ValueError(
                f"{item['id']}: expected a successful run in 'always' mode with K=1 and no edit request."
            )
        inputs = report.get("inputs", {})
        config = (
            item.get("split"),
            r["thresholds"],
            r.get("fast_s2", False),
            report["models"],
            report["tryon"]["reused"],
            inputs.get("primary_model", "catvton"),
            inputs.get("deco_dataset"),
            inputs.get("deco_resolution"),
        )
        if reference is not None and reference != config:
            raise ValueError(
                "Use the same split, model configuration, thresholds, and generation method for all samples."
            )
        reference = config
        if "needs_fix" in item and type(item["needs_fix"]) is not bool:
            raise ValueError("needs_fix must be true or false.")
        pairs.append((item, report))
    return pairs


def percentile(values, q):
    ordered = sorted(values)
    return ordered[math.ceil(q * len(ordered)) - 1]


def summarize(pairs, choices, seed, bootstrap):
    times, quality, selected, truth, vlm, llm = [], [], [], [], 0, 0
    for (item, report), slow in zip(pairs, choices):
        r = report["refinement"]
        path = r["final_image"] if slow else r["s1_image"]
        selected.append({"id": item["id"], "s2": slow, "image": path})
        if slow:
            vlm += r["api_calls"]["vlm"]
            llm += r["api_calls"]["llm"]
        times.append(report["total_seconds"] - (0 if slow else r["seconds"] - r["s1_seconds"]))
        if "needs_fix" in item:
            truth.append(item["needs_fix"])
        if "quality_s1" in item and "quality_s2" in item:
            quality.append(item["quality_s2"] if slow else item["quality_s1"])
    n = len(pairs)
    summary = {
        "n": n,
        "rate": sum(choices) / n,
        "vlm_calls": vlm,
        "llm_calls": llm,
        "api_per_image": (vlm + llm) / n,
        "estimated_median_s": statistics.median(times),
        "estimated_p95_s": percentile(times, 0.95),
        "selected": selected,
    }
    if len(truth) == n:
        tp = sum(a and b for a, b in zip(truth, choices))
        summary.update(
            precision=tp / sum(choices) if any(choices) else None,
            recall=tp / sum(truth) if any(truth) else None,
        )
    if len(quality) == n:
        summary["mean_quality"] = statistics.fmean(quality)
        if bootstrap:
            rng = random.Random(seed)
            means = [statistics.fmean(rng.choices(quality, k=n)) for _ in range(bootstrap)]
            summary["quality_ci95"] = [percentile(means, 0.025), percentile(means, 0.975)]
    return summary


def replay(pairs, grid, seed=42, bootstrap=0):
    n = len(pairs)
    if not n:
        raise ValueError("Empty manifest")
    base = Thresholds(**pairs[0][1]["refinement"]["thresholds"])
    signals = [r["refinement"]["iterations"][0]["signals"] for _, r in pairs]
    rows = []

    def add(policy, choices, params=None):
        stats = summarize(pairs, choices, seed, bootstrap)
        # A sweep over a test split can otherwise retain millions of duplicate paths.
        if len(grid) > 1:
            del stats["selected"]
        rows.append({"policy": policy, "thresholds": params or {}, **stats})

    add("s1", [False] * n)
    add("always", [True] * n)
    if all("needs_fix" in item for item, _ in pairs):
        add("oracle", [item["needs_fix"] for item, _ in pairs])
    order = list(range(n))
    random.Random(seed).shuffle(order)
    for params in grid:
        if set(params) - {"pose", "delta", "hand"}:
            raise ValueError("Run S1 again after changing visibility or accessory thresholds.")
        t = replace(base, **params)
        chosen = [bool(reasons(s, t)) for s in signals]
        random_set = set(order[: sum(chosen)])
        params = {"pose": t.pose, "delta": t.delta, "hand": t.hand}
        add("adaptive", chosen, params)
        add("random", [i in random_set for i in range(n)], params)
    for a in rows:
        if "mean_quality" in a and a["policy"] != "oracle":
            a["pareto"] = not any(
                b["api_per_image"] <= a["api_per_image"]
                and b["mean_quality"] >= a["mean_quality"]
                and (
                    b["api_per_image"] < a["api_per_image"] or b["mean_quality"] > a["mean_quality"]
                )
                for b in rows
                if b["policy"] != "oracle"
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["collect", "replay"])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pose", nargs="+", type=float)
    parser.add_argument("--delta", nargs="+", type=float)
    parser.add_argument("--hand", nargs="+", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=0)
    args = parser.parse_args()
    samples = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not samples or len({r["id"] for r in samples}) != len(samples):
        parser.error("Provide at least one sample and use a unique ID for each sample.")
    if args.bootstrap < 0:
        parser.error("--bootstrap must be nonnegative")
    if args.action == "collect":
        results = collect(samples, args.output.parent)
    else:
        options = {k: vars(args)[k] for k in ("pose", "delta", "hand") if vars(args)[k]}
        grid = [dict(zip(options, values)) for values in itertools.product(*options.values())]
        results = replay(load_pairs(samples), grid, args.seed, args.bootstrap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for row in results:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream, flush=True)


if __name__ == "__main__":
    main()
