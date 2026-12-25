"""Budgeted S1 → S2 → S1 control loop. The gate is local and deterministic."""

import shutil
import time
from dataclasses import asdict
from pathlib import Path

from .base import BaseAgent
from .execution_agents import ExecutionFailure
from .log_labels import EDITORS, OPERATORS, accessory_names
from .planning_agent import PlanValidationError
from .signals import reasons
from .utils import MissingKey

MODES = ("adaptive", "s1", "always")
REASONS = {
    "pose": "tư thế ít tương đồng hoặc thiếu điểm mốc",
    "delta": "chênh lệch điểm (Δ) nhỏ hoặc thiếu điểm",
    "hand": "bàn tay có thể bị lỗi",
    "accessory": "kết quả nhận diện phụ kiện chưa chắc chắn",
    "intent": "chưa xác nhận yêu cầu chỉnh sửa",
    "recovery": "cần kiểm tra lại phụ kiện đã ghép sau khi loại bỏ kế hoạch không hợp lệ",
    "always": "đã bật chế độ luôn dùng S2",
}


def _edit_summary(execution):
    edits = [e for e in execution["execution_log"] if "editor" in e]
    if not edits:
        return ""
    details = ["gộp hai thao tác trong một lần sửa"] if edits[0].get("combined_operators") else []
    timings = [e["timing"] for e in edits]
    if all("model_load_seconds" in t for t in timings):
        load = sum(t["model_load_seconds"] for t in timings)
        details.append(
            "dùng lại mô hình đã nạp"
            if all(t["worker_reused"] for t in timings)
            else f"nạp mô hình {load:.2f} giây"
        )
    if all("inference_seconds" in t for t in timings):
        details.append(f"sinh ảnh {sum(t['inference_seconds'] for t in timings):.2f} giây")
    if any("blend_seconds" in t for t in timings):
        masking = sum(t.get("reference_seconds", 0) + t.get("blend_seconds", 0) for t in timings)
        details.append(f"tạo mặt nạ và ghép ảnh {masking:.2f} giây")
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
            check = f"Kiểm tra lại sau vòng S2 thứ {rounds}" if rounds else "Kiểm tra ban đầu"
            summary = f"{check} · " + (
                "không đủ dữ liệu về bàn tay" if q is None else f"điểm lỗi bàn tay q = {q:.3f}"
            )
            if hand["missing_landmarks"]:
                summary += " · thiếu điểm mốc của bàn tay trong khung hình"
            if "pose" in flags:
                score = signals["s_pose"]
                summary += " · s_pose = " + ("chưa có điểm" if score is None else f"{score:.5f}")
            if targets:
                summary += " · đã khôi phục " + accessory_names(targets)
            if rounds == 0:
                s1_image = current
                s1_seconds = time.perf_counter() - start
            if not flags:
                status = "accepted"
                log("S1", summary + " · đạt tất cả tiêu chí", t)
                break
            why = ", ".join(REASONS[f] for f in flags)
            if mode == "s1" or rounds >= budget:
                review = True
                status = "s1_only" if mode == "s1" else "budget_exhausted"
                stop = "chỉ chạy S1" if mode == "s1" else "đã hết lượt S2"
                log("S1", f"{summary} · {why} · {stop} · cần người xem lại", t)
                break

            log("S1", f"{summary} · Chuyển sang S2 · {why}", t)
            rounds += 1
            t = time.perf_counter()
            stage = "VLM"
            try:
                critique = self.planner.critique(paths, current, signals, intent)
                row["critique"] = critique
                if getattr(api, "last_vlm", None):
                    row["vlm_request"] = api.last_vlm.copy()
                protected.update(critique["occluded"])
                log(
                    "S2",
                    "Nhận xét của VLM · " + str(critique.get("analysis") or "Không có nhận xét."),
                    t,
                )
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
                        "S2",
                        "Đã xác nhận · không cần sửa thêm · bỏ qua bước lập kế hoạch",
                        time.perf_counter(),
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
                log("S2", "Kế hoạch · " + str(plan.get("summary") or "Không có tóm tắt."), t)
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
                        "Chưa xử lý xong · cần người xem lại"
                        if review
                        else "Đã xác nhận · không cần sửa thêm",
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
                applied = ", ".join(OPERATORS[s["operator"]] for s in plan["steps"])
                if any(s["operator"] != "accessory_restore" for s in plan["steps"]):
                    applied += f" · {EDITORS[self.executor.editor]}"
                log("S2", "Đã thực hiện · " + applied + _edit_summary(execution), t)
                # A planned edit is not proof of intent satisfaction. Re-check on the new image.
            except Exception as exc:  # noqa: BLE001 - isolate provider errors from the demo
                review = True
                status = "missing_key" if isinstance(exc, MissingKey) else "s2_error"
                row["error"] = {"stage": stage, "type": type(exc).__name__}
                # Never expose provider exception bodies or credentials in the UI/report.
                stage_name = {
                    "VLM": "đánh giá ảnh",
                    "Planner": "lập kế hoạch",
                    "Execution": "chỉnh sửa ảnh",
                }[stage]
                msg = f"Lỗi khi {stage_name} · {type(exc).__name__}"
                if isinstance(exc, MissingKey):
                    msg = "Thiếu khóa API · Hãy đặt GEMINI_API_KEY hoặc GEMINI_KEY_FILE để dùng S2."
                if isinstance(getattr(exc, "code", None), int):
                    row["error"]["code"] = exc.code
                    msg += f" (HTTP {exc.code})"
                if isinstance(exc, ExecutionFailure):
                    row["error"].update(operator=exc.operator, reason=exc.reason)
                    msg = f"Lỗi thực thi · {exc}"
                elif isinstance(exc, PlanValidationError):
                    row["error"].update(exc.details)
                    msg = f"Lỗi lập kế hoạch · {exc}"
                elif stage == "Planner" and isinstance(exc, ValueError):
                    row["error"]["reason"] = "planner_request_failed"
                    msg = "Lỗi lập kế hoạch · không nhận được phản hồi hợp lệ từ mô hình"
                log("S2", msg + " · giữ lại ảnh trước đó · cần người xem lại", t)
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
