"""Budgeted S1 → S2 → S1 control loop. The gate is local and deterministic."""

import shutil
import time
from dataclasses import asdict
from pathlib import Path

from .base import BaseAgent
from .signals import reasons
from .utils import MissingKey

MODES = ("adaptive", "s1", "always")
REASONS = {
    "pose": "pose thấp hoặc thiếu mốc",
    "delta": "Δ nhỏ hoặc thiếu điểm",
    "hand": "tay nghi ngờ",
    "accessory": "phụ kiện chưa chắc chắn",
    "intent": "ý định chưa xác nhận",
    "always": "chế độ luôn S2",
}


class ManagerAgent(BaseAgent):
    def __init__(self, vision, planner, executor):
        self.vision = vision
        self.planner = planner
        self.executor = executor

    def run(self, paths, selection, mode="adaptive", budget=1, intent=""):
        if mode not in MODES or not isinstance(budget, int) or budget < 0:
            raise ValueError("Chế độ hoặc ngân sách S2 không hợp lệ.")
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
            summary = f"Kiểm tra {rounds} · " + (
                "không đủ dữ liệu tay" if q is None else f"q tay = {q:.3f}"
            )
            if hand["missing_landmarks"]:
                summary += " · thiếu mốc tay trong khung hình"
            if targets:
                summary += " · đã dán " + ", ".join(targets)
            if rounds == 0:
                s1_image = current
                s1_seconds = time.perf_counter() - start
            if not flags:
                status = "accepted"
                log("S1", summary + " · đạt ngưỡng, dừng", t)
                break
            why = ", ".join(REASONS[f] for f in flags)
            if mode == "s1" or rounds >= budget:
                review = True
                status = "s1_only" if mode == "s1" else "budget_exhausted"
                stop = "chỉ S1" if mode == "s1" else "hết ngân sách"
                log("S1", f"{summary} · {why} · {stop}, cần xem lại", t)
                break

            log("S1", f"{summary} · chuyển S2 vì {why}", t)
            rounds += 1
            t = time.perf_counter()
            stage = "VLM"
            try:
                critique = self.planner.critique(paths, current, signals, intent)
                row["critique"] = critique
                protected.update(critique["occluded"])
                log("S2", "VLM · " + str(critique.get("analysis", "")), t)
                stage, t = "Planner", time.perf_counter()
                plan = self.planner.run(signals, critique, intent)
                row["plan"] = plan
                log("S2", "Planner · " + str(plan.get("summary", "")), t)
                if not plan["steps"]:
                    # VLM has inspected this exact image. No edit means no new pixels to check.
                    review = critique["needs_edit"] or bool(
                        intent and not critique["intent_satisfied"]
                    )
                    status = "unresolved" if review else "confirmed"
                    log(
                        "S2",
                        "Chưa giải quyết, cần xem lại" if review else "Đã xác nhận, giữ nguyên",
                        time.perf_counter(),
                    )
                    break
                stage, t = "Execution", time.perf_counter()
                execution = self.executor.run(plan, current, paths, rounds)
                row["execution"] = execution
                current = execution["current_image"]
                log("S2", "Thực thi · " + ", ".join(s["operator"] for s in plan["steps"]), t)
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
                if stage == "Execution":
                    msg += " · kiểm tra worker, GPU và bộ nhớ"
                log("S2", msg + " · giữ ảnh trước, cần xem lại", t)
                break

        shutil.copyfile(current, paths.final)
        return {
            "mode": mode,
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
