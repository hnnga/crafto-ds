"""Budgeted S1 → S2 → S1 control loop. The gate is local and deterministic."""

import shutil
import time
from dataclasses import asdict
from pathlib import Path

from .base import BaseAgent
from .execution_agents import ExecutionFailure
from .planning_agent import PlanValidationError
from .signals import reasons
from .utils import MissingKey

MODES = ("adaptive", "s1", "always")
REASONS = {
    "pose": "low pose similarity or missing landmarks",
    "delta": "small score gap (Δ) or missing score",
    "hand": "possible hand defect",
    "accessory": "uncertain accessory detection",
    "intent": "unverified edit request",
    "recovery": "verify the mask applied after a rejected plan",
    "always": "Always use S2 mode",
}


def _edit_summary(execution):
    edits = [e for e in execution["execution_log"] if "editor" in e]
    if not edits:
        return ""
    details = ["1 combined edit"] if edits[0].get("combined_operators") else []
    timings = [e["timing"] for e in edits]
    if all("model_load_seconds" in t for t in timings):
        load = sum(t["model_load_seconds"] for t in timings)
        details.append(
            "worker reused" if all(t["worker_reused"] for t in timings) else f"load {load:.2f}s"
        )
    if all("inference_seconds" in t for t in timings):
        details.append(f"inference {sum(t['inference_seconds'] for t in timings):.2f}s")
    if any("blend_seconds" in t for t in timings):
        masking = sum(t.get("reference_seconds", 0) + t.get("blend_seconds", 0) for t in timings)
        details.append(f"mask + blend {masking:.2f}s")
    return "".join(" · " + detail for detail in details)


class ManagerAgent(BaseAgent):
    def __init__(self, vision, planner, executor):
        self.vision = vision
        self.planner = planner
        self.executor = executor

    def run(self, paths, selection, mode="adaptive", budget=1, intent="", *, fast_s2=False):
        if mode not in MODES or not isinstance(budget, int) or budget < 0:
            raise ValueError("Invalid mode or S2 budget.")
        intent = intent.strip()
        start = time.perf_counter()
        current = paths.selected
        thresholds = self.vision.thresholds
        api = self.planner.api
        initial_calls = api.calls.copy()

        def counts():
            return {key: value - initial_calls[key] for key, value in api.calls.items()}

        history, events = [], []
        rounds = 0
        protected = set()
        verify_restored = []
        review = False

        def log(system, message, since):
            events.append(
                {
                    "system": system,
                    "message": str(message),
                    "seconds": time.perf_counter() - since,
                    "api": counts(),
                }
            )

        while True:
            t = time.perf_counter()
            signals = self.vision.inspect(current)
            acc = signals["accessories"]
            before = {**acc, "ambiguous": list(acc["ambiguous"])}
            # Defer automatic pastes if a user constraint or VLM veto may conflict.
            targets = [] if intent else sorted(set(acc["certain"]) - protected)
            if targets:
                out = Path(paths.session_dir) / f"s1_{rounds}.png"
                current = self.vision.restore(current, targets, out)
                signals = self.vision.inspect(current)
                acc = signals["accessories"]
            # A remaining loss after a paste is unresolved, not an automatic pass.
            for label in acc["certain"]:
                if label not in acc["ambiguous"]:
                    acc["ambiguous"].append(label)
            signals.update(
                initial=rounds == 0, delta=selection["delta"], intent_pending=bool(intent)
            )
            if verify_restored:
                signals["verify_restored"] = verify_restored
            flags = reasons(signals, thresholds)
            if rounds == 0 and mode == "always":
                flags.append("always")
            row = {
                "round": rounds,
                "image": current,
                "signals": signals,
                "accessories_before": before,
                "pasted": targets,
                "reasons": flags,
            }
            history.append(row)
            hand = signals["hand"]
            q = hand["max_q"]
            summary = f"Check {rounds} · " + (
                "insufficient hand data" if q is None else f"hand score q = {q:.3f}"
            )
            if hand["missing_landmarks"]:
                summary += " · missing landmarks for a visible hand"
            if "pose" in flags:
                score = signals["s_pose"]
                summary += " · s_pose = " + ("N/A" if score is None else f"{score:.5f}")
            if targets:
                summary += " · restored " + ", ".join(targets)
            if rounds == 0:
                s1_image = current
                s1_seconds = time.perf_counter() - start
            if not flags:
                status = "accepted"
                log("S1", summary + " · all checks passed", t)
                break
            why = ", ".join(REASONS[f] for f in flags)
            if mode == "s1" or rounds >= budget:
                review = True
                status = "s1_only" if mode == "s1" else "budget_exhausted"
                stop = "S1 only" if mode == "s1" else "S2 budget exhausted"
                log("S1", f"{summary} · {why} · {stop} · review required", t)
                break

            log("S1", f"{summary} · Escalating to S2 · {why}", t)
            rounds += 1
            t = time.perf_counter()
            stage = "VLM"
            try:
                critique = self.planner.critique(paths, current, signals, intent)
                row["critique"] = critique
                if getattr(api, "last_vlm", None):
                    row["vlm_request"] = api.last_vlm.copy()
                protected.update(critique["occluded"])
                log("S2", "VLM · " + str(critique.get("analysis", "")), t)
                if (
                    fast_s2
                    and not critique["needs_edit"]
                    and not critique["distorted"]
                    and not critique["restore"]
                    and (not intent or critique["intent_satisfied"])
                ):
                    # Validation would reject any edit here. This image has already
                    # received its VLM review, including any post-edit verification.
                    row["plan"] = {"steps": [], "skipped": "vlm_confirmed"}
                    status = "confirmed"
                    log(
                        "S2", "Confirmed · no changes needed · planner skipped", time.perf_counter()
                    )
                    break
                stage, t = "Planner", time.perf_counter()
                # Preserve the current critique in the report and carry previous
                # occlusions into planning, just as S1 does for automatic pastes.
                constraints = {
                    **critique,
                    "occluded": sorted(protected),
                    "restore": sorted(set(critique["restore"]) - protected),
                }
                plan = self.planner.run(signals, constraints, intent)
                row["plan"] = plan
                log("S2", "Planner · " + str(plan.get("summary", "")), t)
                if not plan["steps"]:
                    # VLM has inspected this exact image. No edit means no new pixels to check.
                    review = (
                        bool(plan.get("blocked"))
                        or critique["needs_edit"]
                        or bool(intent and not critique["intent_satisfied"])
                    )
                    status = "unresolved" if review else "confirmed"
                    log(
                        "S2",
                        "Unresolved · review required"
                        if review
                        else "Confirmed · no changes needed",
                        time.perf_counter(),
                    )
                    break
                stage, t = "Execution", time.perf_counter()
                execution = self.executor.run(
                    plan, current, paths, rounds, protected=protected, fast_s2=fast_s2
                )
                row["execution"] = execution
                current = execution["current_image"]
                verify_restored = plan["steps"][0]["labels"] if plan.get("recovery") else []
                applied = ", ".join(s["operator"] for s in plan["steps"])
                if any(s["operator"] != "accessory_restore" for s in plan["steps"]):
                    applied += f" · {self.executor.editor}"
                log("S2", "Applied · " + applied + _edit_summary(execution), t)
                # A planned edit is not proof of intent satisfaction. Re-check on the new image.
            except Exception as exc:  # noqa: BLE001 - isolate provider errors from the demo
                review = True
                status = "missing_key" if isinstance(exc, MissingKey) else "s2_error"
                row["error"] = {"stage": stage, "type": type(exc).__name__}
                # Never expose provider exception bodies or credentials in the UI/report.
                msg = str(exc) if isinstance(exc, MissingKey) else f"{stage}: {type(exc).__name__}"
                if isinstance(getattr(exc, "code", None), int):
                    row["error"]["code"] = exc.code
                    msg += f" (HTTP {exc.code})"
                if isinstance(exc, ExecutionFailure):
                    row["error"].update(operator=exc.operator, reason=exc.reason)
                    msg = f"Execution · {exc}"
                elif isinstance(exc, PlanValidationError):
                    row["error"].update(exc.details)
                    msg = f"Planner · {exc}"
                elif stage == "Planner" and isinstance(exc, ValueError):
                    row["error"]["reason"] = "planner_request_failed"
                    msg = "Planner · model request failed before plan validation"
                log("S2", msg + " · kept the previous image · review required", t)
                break

        shutil.copyfile(current, paths.final)
        return {
            "mode": mode,
            "fast_s2": fast_s2,
            "budget": budget,
            "intent": intent,
            "thresholds": asdict(thresholds),
            "s1_image": s1_image,
            "s1_seconds": s1_seconds,
            "final_image": paths.final,
            "iterations": history,
            "timeline": events,
            "status": status,
            "needs_review": review,
            "s2_rounds": rounds,
            "api_calls": counts(),
            "seconds": time.perf_counter() - start,
        }
