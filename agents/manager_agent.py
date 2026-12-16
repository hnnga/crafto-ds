import json
import shutil
import time
from typing import Any, Dict, List, Tuple

from .base import BaseAgent
from .perception_agents import AccessoryDetectionAgent, HandDistortionDetectionAgent
from .planning_agent import PlanningAgent
from .execution_agents import ExecutionAgent
from .utils import gemini_retry

_MANAGER_SYSTEM_PROMPT = """You are the Manager Agent in a virtual try-on post-processing system.
Evaluate the current perception report and prior iteration history, then decide the next action.

Decisions:
- "proceed": clear visual issues exist that are worth correcting
- "accept": image is visually clean or remaining issues are negligible

Be conservative — only "proceed" for genuinely visible, impactful artifacts.
Return ONLY compact JSON: {"decision": "proceed|accept", "reason": "<one concise sentence>"}"""


class ManagerAgent(BaseAgent):
    """LLM-driven coordinator for the PostVTON refinement pipeline.

    Each iteration = perceive → decide → plan → execute → verify.
    Stalled loops (same issue after a prior attempt) are aborted deterministically
    without relying on the LLM to detect them.
    """

    MAX_ITERATIONS = 2

    def __init__(
        self,
        api_key: str,
        vlm_model: str = "gemini-3.5-flash",
        llm_model: str = "gemini-3.1-flash-lite",
        device: str = "cuda",
    ):
        self.api_key = api_key
        self.llm_model = llm_model
        self.accessory_detector = AccessoryDetectionAgent()
        self.hand_detector = HandDistortionDetectionAgent(api_key=api_key, model_name=vlm_model)
        self.planner = PlanningAgent(api_key=api_key, model_name=llm_model)
        self.executor = ExecutionAgent(device=device)

    def _perceive(self, tryon_path: str, person_path: str) -> Dict[str, Any]:
        return {
            "hand": self.hand_detector.run(image_path=tryon_path),
            "accessories": self.accessory_detector.run(
                person_path=person_path,
                tryon_path=tryon_path,
            ),
        }

    def _should_abort(
        self,
        perception: Dict[str, Any],
        history: List[Dict[str, Any]],
    ) -> Tuple[bool, str]:
        """Deterministic stall detection — no LLM needed."""
        hand_distorted = perception["hand"].get("distorted", False)
        missing_acc = set(perception["accessories"].get("missing_accessories", []))

        for h in history:
            if h.get("status") != "refined":
                continue
            prior_steps = {s.get("issue_type") for s in h.get("plan", {}).get("steps", [])}
            prior_missing = set(
                h.get("perception", {}).get("accessories", {}).get("missing_accessories", [])
            )
            if hand_distorted and "hand_distortion" in prior_steps:
                return True, "Hand distortion persists after a prior correction — aborting to avoid loop."
            if missing_acc and "missing_accessories" in prior_steps and missing_acc == prior_missing:
                return True, "Same accessories still missing after a prior restoration — aborting."

        return False, ""

    def _decide(
        self,
        perception: Dict[str, Any],
        iteration: int,
        history: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """LLM routing decision — minimal latency, no thinking."""
        from google import genai
        from google.genai import types

        context = json.dumps({
            "iteration": iteration + 1,
            "hand_distorted": perception["hand"].get("distorted", False),
            "hand_analysis": perception["hand"].get("analysis", ""),
            "missing_accessories": perception["accessories"].get("missing_accessories", []),
            "prior_corrections": [
                {
                    "iteration": h["iteration"] + 1,
                    "steps": [s.get("issue_type") for s in h.get("plan", {}).get("steps", [])],
                }
                for h in history if h.get("status") == "refined"
            ],
        }, ensure_ascii=False)

        client = genai.Client(api_key=self.api_key)
        try:
            response = gemini_retry(lambda: client.models.generate_content(
                model=self.llm_model,
                contents=context,
                config=types.GenerateContentConfig(
                    system_instruction=_MANAGER_SYSTEM_PROMPT,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            ))
            result = json.loads((response.text or "").strip())
        except Exception:
            has_issues = (
                perception["hand"].get("distorted", False)
                or bool(perception["accessories"].get("missing_accessories"))
            )
            result = {
                "decision": "proceed" if has_issues else "accept",
                "reason": "Fallback heuristic (LLM call failed)",
            }

        return {
            "decision": result.get("decision", "proceed"),
            "reason": result.get("reason", ""),
        }

    def _fmt_perception(self, perception: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "hand": {k: v for k, v in perception["hand"].items() if k != "raw_response"},
            "accessories": perception["accessories"],
        }

    def run(
        self,
        selected_image: str,
        person_path: str,
        paths: Any,
    ) -> Dict[str, Any]:
        current_image = selected_image
        iterations = []
        trace: List[str] = []
        t_total = time.time()

        for i in range(self.MAX_ITERATIONS):
            t_iter = time.time()
            print(f"\n[Manager] ── Iteration {i + 1}/{self.MAX_ITERATIONS} ──", flush=True)
            trace.append(f"{'=' * 40}")
            trace.append(f"Iteration {i + 1}")
            trace.append(f"{'=' * 40}")

            # ── Perception ───────────────────────────────────
            print("[Manager] Perception...", flush=True)
            t0 = time.time()
            perception = self._perceive(current_image, person_path)
            print(f"[Manager] Perception done ({time.time() - t0:.1f}s)", flush=True)
            trace.append(
                "[Perception Report]\n"
                + json.dumps(self._fmt_perception(perception), ensure_ascii=False, indent=2)
            )

            # ── Deterministic abort check ─────────────────────
            abort, abort_reason = self._should_abort(perception, iterations)
            if abort:
                print(f"[Manager] Abort: {abort_reason}", flush=True)
                trace.append(f"[Abort] {abort_reason}")
                iterations.append({
                    "iteration": i, "perception": perception,
                    "decision": {"decision": "abort", "reason": abort_reason},
                    "status": "abort",
                })
                break

            # ── Manager LLM decision ──────────────────────────
            print("[Manager] Evaluating...", flush=True)
            t0 = time.time()
            decision_result = self._decide(perception, i, iterations)
            decision = decision_result["decision"]
            reason = decision_result["reason"]
            print(f"[Manager] Decision: {decision} ({time.time() - t0:.1f}s) — {reason}", flush=True)
            trace.append(
                "[Manager Decision]\n"
                + json.dumps(decision_result, ensure_ascii=False, indent=2)
            )

            if decision == "accept":
                iterations.append({
                    "iteration": i, "perception": perception,
                    "decision": decision_result, "status": "accept",
                })
                break

            # ── Planning ──────────────────────────────────────
            print("[Manager] Planning...", flush=True)
            t0 = time.time()
            plan = self.planner.run(perception)
            step_summary = ", ".join(
                f"{s['issue_type']}(p={s['priority']})" for s in plan.get("steps", [])
            )
            print(
                f"[Manager] Planning done ({time.time() - t0:.1f}s) | "
                f"steps=[{step_summary or 'none'}]",
                flush=True,
            )
            trace.append(
                "[Planner Plan]\n"
                + json.dumps(plan, ensure_ascii=False, indent=2)
            )

            if not plan.get("steps"):
                print("[Manager] No steps — stopping.", flush=True)
                trace.append("[Status] Planner produced no steps — stopping.")
                iterations.append({
                    "iteration": i, "perception": perception,
                    "decision": decision_result, "plan": plan, "status": "no_steps",
                })
                break

            # ── Execution ─────────────────────────────────────
            print("[Manager] Executing...", flush=True)
            t0 = time.time()
            execution = self.executor.run(
                plan=plan,
                current_image=current_image,
                person_path=person_path,
                paths=paths,
                iteration=i,
            )
            current_image = execution["current_image"]
            print(
                f"[Manager] Execution done ({time.time() - t0:.1f}s) | "
                f"applied={execution['steps_applied']}",
                flush=True,
            )
            trace.append(
                f"[Execution] Applied {execution['steps_applied']} step(s).\n"
                f"  output → {current_image}"
            )

            # ── Verification ──────────────────────────────────
            print("[Manager] Verifying...", flush=True)
            t0 = time.time()
            perception_after = self._perceive(current_image, person_path)
            verify_decision = self._decide(perception_after, i, iterations)
            print(
                f"[Manager] Verification: {verify_decision['decision']} ({time.time() - t0:.1f}s)",
                flush=True,
            )
            trace.append(
                "[Verification Perception]\n"
                + json.dumps(self._fmt_perception(perception_after), ensure_ascii=False, indent=2)
            )
            trace.append(
                "[Verification Decision]\n"
                + json.dumps(verify_decision, ensure_ascii=False, indent=2)
            )

            iterations.append({
                "iteration": i,
                "perception": perception,
                "decision": decision_result,
                "plan": plan,
                "execution": execution,
                "verification": {
                    "perception": perception_after,
                    "decision": verify_decision,
                },
                "status": "refined",
            })

            print(f"[Manager] Iteration {i + 1} total ({time.time() - t_iter:.1f}s)", flush=True)

            if verify_decision["decision"] == "accept":
                trace.append("[Status] Verification passed — stopping.")
                break

        trace.append(f"{'=' * 40}")
        trace.append(f"Final output: {paths.final}")

        shutil.copy2(current_image, paths.final)
        print(
            f"\n[Manager] Done — {len(iterations)} iteration(s), "
            f"total ({time.time() - t_total:.1f}s)",
            flush=True,
        )

        return {
            "final_image": paths.final,
            "iterations": iterations,
            "total_iterations": len(iterations),
            "reasoning_trace": "\n".join(trace),
        }
