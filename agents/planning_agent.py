import json
import time
from typing import Any, Dict, List, Set

from .base import BaseAgent
from .utils import gemini_retry

# Accessories worn on wrists/fingers — fixing hand distortion after these
# would overwrite them, so they must be restored first.
_HAND_ACCESSORIES: Set[str] = {"watch", "bracelet", "ring"}

_SYSTEM_PROMPT = """You are the Planning Agent in a virtual try-on post-processing system.
Analyze the perception report and return an ordered correction plan.

Input format:
{
  "hand": {
    "distorted": bool,
    "left_hand":  { "visible": bool, "observed_pose": str, "intended_pose": str, "distorted": bool },
    "right_hand": { "visible": bool, "observed_pose": str, "intended_pose": str, "distorted": bool },
    "analysis": str
  },
  "accessories": { "has_missing": bool, "missing_accessories": [...], ... }
}

Priority rules:
- DEFAULT: fix hand distortions BEFORE accessories (hand edits affect the whole image).
- EXCEPTION: if missing_accessories contains "watch", "bracelet", or "ring",
  restore accessories FIRST (priority 1) then fix the hand (priority 2),
  so the hand editor sees them and keeps them in place.
- Only include steps for issues that are actually present.
- If no issues exist, return an empty steps list.

Hand edit prompt rules:
- Keep the prompt SHORT (2-3 sentences).
- MUST start with an action verb: "Fix", "Repair", "Correct", or "Restore".
  GOOD: "Fix the hand to show a natural thumbs_up gesture, restoring the missing thumb."
  BAD:  "A close-up of a hand showing natural fingers." — this is a description, NOT an instruction.
- Do NOT describe the image. Write an EDIT INSTRUCTION.
- Read the analysis field to determine which hand(s) are distorted and the exact
  anatomical reason. Address all distorted hands in one instruction that names the
  affected hand(s) and describes precisely what must be corrected.
- If there are missing accessories, add: "Keep accessories in their correct position."
- The prompt MUST end with the exact phrase:
  "Everything else besides the area of the hand(s) should remain unchanged."

Available operators:
- "hand_edit": Fix distorted hands via Qwen-Image-Edit. Requires a prompt.
- "accessory_restore": Restore missing accessories via mask-guided compositing. No prompt needed.

Return ONLY valid JSON:
{
  "reasoning": "brief summary",
  "steps": [
    {
      "issue_type": "hand_distortion" | "missing_accessories",
      "operator": "hand_edit" | "accessory_restore",
      "priority": 1,
      "prompt": "...",
      "reason": "..."
    }
  ]
}"""


_TAIL = "Everything else besides the area of the hand(s) should remain unchanged."
_ACC_PHRASE = "Keep accessories in their correct position."

_IMPERATIVE_STARTERS = (
    "fix", "repair", "correct", "restore", "edit", "adjust",
    "make", "reconstruct", "remove", "replace", "regenerate",
)
_SAFE_FALLBACK = "Fix the distorted hand to look natural and anatomically correct"


def _ensure_imperative(core: str) -> str:
    """Reset to a safe default if the LLM produced a description instead of an instruction."""
    if not any(core.lower().startswith(s) for s in _IMPERATIVE_STARTERS):
        return _SAFE_FALLBACK
    return core


def _build_hand_prompt(base_prompt: str, has_missing_accessories: bool) -> str:
    """Construct a short, correctly-terminated hand edit prompt."""
    core = base_prompt.strip()
    # Strip mandatory tail if already present.
    if core.endswith(_TAIL):
        core = core[: -len(_TAIL)].rstrip(". ")
    else:
        core = core.rstrip(".")
    # Strip accessory phrase if already present to avoid duplication.
    if core.endswith(_ACC_PHRASE.rstrip(".")):
        core = core[: -len(_ACC_PHRASE)].rstrip(". ")
    core = _ensure_imperative(core)
    if has_missing_accessories:
        return f"{core}. {_ACC_PHRASE} {_TAIL}"
    return f"{core}. {_TAIL}"


class PlanningAgent(BaseAgent):
    """Uses an LLM to reason over perception reports and produce an ordered correction plan."""

    def __init__(self, api_key: str, model_name: str = "gemini-3.1-flash-lite"):
        self.api_key = api_key
        self.model_name = model_name

    def run(self, perception_report: Dict[str, Any]) -> Dict[str, Any]:
        from google import genai
        from google.genai import types

        report_text = json.dumps(perception_report, ensure_ascii=False, indent=2)
        contents = f"Create a correction plan for this perception report:\n\n{report_text}"
        client = genai.Client(api_key=self.api_key)

        plan: Dict[str, Any] = {}

        print(f"[PlanningAgent] Calling Gemini LLM ({self.model_name})...", flush=True)
        t0 = time.time()

        try:
            response = gemini_retry(lambda: client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=_SYSTEM_PROMPT,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            ))
            plan = json.loads((response.text or "").strip())

            # Enforce prompt format on every hand_edit step the LLM produces
            has_missing = perception_report.get("accessories", {}).get("has_missing", False)
            for step in plan.get("steps", []):
                if step.get("operator") == "hand_edit":
                    step["prompt"] = _build_hand_prompt(
                        step.get("prompt", "Repair the malformed hand to look natural."),
                        has_missing,
                    )
        except Exception:
            plan = self._fallback_plan(perception_report)

        steps = plan.get("steps", [])
        print(
            f"[PlanningAgent] Done ({time.time() - t0:.1f}s) | steps={len(steps)}",
            flush=True,
        )

        return {
            "reasoning": plan.get("reasoning", ""),
            "steps": steps,
        }

    def _fallback_plan(self, report: Dict[str, Any]) -> Dict[str, Any]:
        steps: List[Dict[str, Any]] = []

        hand = report.get("hand", {})
        hand_distorted = hand.get("distorted", False)

        accessories = report.get("accessories", {})
        has_missing = accessories.get("has_missing", False)
        missing: Set[str] = set(accessories.get("missing_accessories", []))
        has_hand_accessories = bool(missing & _HAND_ACCESSORIES)

        # When wrist/finger accessories are missing, restore them before the hand edit
        # so Qwen can see and preserve them.
        if hand_distorted and has_missing and has_hand_accessories:
            hand_priority, acc_priority = 2, 1
        else:
            hand_priority, acc_priority = 1, 2

        if hand_distorted:
            analysis = hand.get("analysis", "")
            base = f"Fix the distorted hand: {analysis}" if analysis else "Fix the distorted hand to look natural and anatomically correct."
            steps.append({
                "issue_type": "hand_distortion",
                "operator": "hand_edit",
                "priority": hand_priority,
                "prompt": _build_hand_prompt(base, has_missing),
                "reason": "Hand distortion detected",
            })

        if has_missing:
            steps.append({
                "issue_type": "missing_accessories",
                "operator": "accessory_restore",
                "priority": acc_priority,
                "prompt": "",
                "reason": f"Missing accessories: {sorted(missing)}",
            })

        return {"reasoning": "Fallback rule-based plan", "steps": steps}
