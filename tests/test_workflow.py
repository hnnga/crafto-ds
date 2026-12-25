import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from agents.execution_agents import edit_image
from agents.signals import Thresholds
from app import run_workflow, timeline


def assessment(edit=False, satisfied=True, **extra):
    return {
        "analysis": "<b>visible</b>",
        "needs_edit": edit,
        "intent_satisfied": satisfied,
        "distorted": False,
        "occluded": [],
        "restore": [],
    } | extra


class Responses:
    def __init__(self, *answers):
        self.models = {"vlm": "test", "llm": "test"}
        self.calls = {"vlm": 0, "llm": 0}
        self.answers = iter(answers)
        self.inputs = []
        self.instructions = []
        self.schemas = []

    def ask(self, role, prompt, data, images=(), *, response_json_schema=None):
        self.instructions.append(prompt)
        self.inputs.append((role, data, images))
        self.schemas.append(response_json_schema)
        self.calls[role] += 1
        answer = next(self.answers)
        if isinstance(answer, Exception):
            raise answer
        return answer


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = str(self.root / "src.png")
        self.candidate = str(self.root / "dst.png")
        Image.new("RGB", (50, 50), "white").save(self.source)
        Image.new("RGB", (50, 50), "white").save(self.candidate)
        self.missing = False
        self.visible_hand = False
        self.mask = str(self.root / "mask.png")
        m = Image.new("L", (50, 50))
        m.paste(255, (10, 10, 20, 20))
        m.save(self.mask)
        self.api = Responses()
        for target, fn in [
            ("agents.perception_agents.call", self.worker),
            ("agents.execution_agents.edit_image", self.edit),
        ]:
            mock = patch(target, side_effect=fn)
            mock.start()
            self.addCleanup(mock.stop)

    def worker(self, kind, job, **settings):
        path = Path(job["image_path"])
        if kind == "pose":
            points = [[0.3, 0.3, 1] for _ in range(33)]
            points[15][2] = float(self.visible_hand)
            points[16][2] = 0
            points[23:25] = [[0.4, 0.7, 1], [0.6, 0.7, 1]]
            return {"pose": points, "hands": []}
        if kind != "yolo":
            raise AssertionError(kind)
        if self.missing and path.name == "selected_best.png":
            return []
        return [{"label": "watch", "mask": self.mask, "confidence": 0.95, "bbox": [10, 10, 20, 20]}]

    def edit(self, path, out, prompt, device, *, editor="qwen", **kwargs):
        Image.new("RGB", (50, 50), "blue").save(out)
        return str(out)

    def workflow(self, **kwargs):
        r = run_workflow(
            self.source,
            self.source,
            output_dir=self.root,
            api=self.api,
            candidates=(self.candidate, self.candidate),
            thresholds=Thresholds(delta=kwargs.pop("delta", 0)),
            **kwargs,
        )
        self.assertEqual(
            r, json.loads((Path(r["artifacts"]["session_dir"]) / "report.json").read_text())
        )
        self.assertNotIn("<b>visible", timeline(r))
        return r["refinement"]

    def test_clean_never_contacts_api(self):
        r = self.workflow()
        self.assertEqual(r["status"], "accepted")
        self.assertIsNone(r["iterations"][0]["signals"]["hand"]["max_q"])
        self.assertFalse(self.api.inputs)

    def test_vietnamese_log_keeps_english_edit_prompts_and_machine_fields(self):
        self.api = Responses(
            assessment(True, distorted=True, analysis="Bàn tay trái bị biến dạng."),
            {
                "summary": "Sửa bàn tay trái.",
                "steps": [{"operator": "hand_edit", "prompt": "Repair the left hand."}],
            },
        )
        result = self.workflow(mode="always")
        path = Path(result["final_image"]).with_name("report.json")
        report = json.loads(path.read_text(encoding="utf-8"))
        html = timeline(report)
        for phrase in (
            "Đạt yêu cầu",
            "Dùng lại ảnh thử đồ đã tạo",
            "Chuyển sang S2",
            "Nhận xét của VLM · Bàn tay trái bị biến dạng.",
            "Kế hoạch · Sửa bàn tay trái.",
            "Đã thực hiện · sửa bàn tay",
            "Tổng cộng 2 lượt gọi API",
            "đạt tất cả tiêu chí",
        ):
            self.assertIn(phrase, html)
        self.assertEqual([role for role, *_ in self.api.inputs], ["vlm", "llm"])
        for instruction in self.api.instructions:
            self.assertIn("Vietnamese", instruction)
        self.assertIn("edit prompts in English", self.api.instructions[1])
        step = result["iterations"][0]["plan"]["steps"][0]
        self.assertEqual(step["operator"], "hand_edit")
        self.assertTrue(step["prompt"].startswith("Repair the left hand."))
        self.assertNotIn("Repair the left hand", html)
        self.assertEqual(result["status"], "accepted")

    def test_vietnamese_review_log_preserves_error_codes_and_hides_exception_body(self):
        self.api = Responses(RuntimeError("private details"))
        result = self.workflow(mode="always")
        path = Path(result["final_image"]).with_name("report.json")
        report = json.loads(path.read_text(encoding="utf-8"))
        html = timeline(report)
        self.assertIn("Cần người xem lại", html)
        self.assertIn("Lỗi khi đánh giá ảnh", html)
        self.assertIn("giữ lại ảnh trước đó", html)
        self.assertNotIn("private details", json.dumps(report))
        self.assertEqual(result["iterations"][0]["error"], {"stage": "VLM", "type": "RuntimeError"})

    def test_missing_hand_evidence_needs_visual_confirmation(self):
        self.visible_hand = True
        self.api = Responses(assessment(), {"steps": []})
        r = self.workflow()
        self.assertEqual(r["iterations"][0]["reasons"], ["hand"])
        self.assertEqual(r["api_calls"], {"vlm": 1, "llm": 1})
        self.assertEqual(r["status"], "confirmed")
        self.assertEqual(len(self.api.inputs[0][2]), 3)
        self.assertEqual(self.api.inputs[0][1]["signals"]["hand"]["missing_landmarks"], 1)

    def test_low_presence_then_confirmed_edit_is_checked_again(self):
        self.visible_hand = True

        def worker(kind, job, **settings):
            result = self.worker(kind, job, **settings)
            if kind == "pose":
                selected = Path(job["image_path"]).name == "selected_best.png"
                result["hands"].append(
                    {
                        "wrist": [0.3, 0.3],
                        "points": [[0, y, 0] for y in range(21)],
                        "presence": 0.52 if selected else 0.96,
                    }
                )
            return result

        self.api = Responses(
            assessment(edit=True, distorted=True),
            {"steps": [{"operator": "hand_edit", "prompt": "Fix left fingers"}]},
        )
        with patch("agents.perception_agents.call", side_effect=worker):
            r = self.workflow()
        before, after = r["iterations"]
        self.assertEqual(before["reasons"], ["hand"])
        self.assertAlmostEqual(before["signals"]["hand"]["max_q"], 0.48)
        self.assertAlmostEqual(after["signals"]["hand"]["max_q"], 0.04)
        self.assertEqual(r["status"], "accepted")
        self.assertEqual(r["api_calls"], {"vlm": 1, "llm": 1})

    def test_unconfirmed_hand_edit_is_blocked(self):
        self.visible_hand = True
        self.api = Responses(
            assessment(edit=True),
            {"steps": [{"operator": "hand_edit", "prompt": "Fix fingers"}]},
        )
        r = self.workflow()
        self.assertEqual(r["status"], "s2_error")
        self.assertNotIn("execution", r["iterations"][0])
        error = r["iterations"][0]["error"]
        self.assertEqual(error["reason"], "unconfirmed_hand_edit")
        self.assertEqual(error["step_index"], 0)
        self.assertIn("VLM chưa xác nhận bàn tay bị biến dạng", r["timeline"][-1]["message"])

    def test_s2_editors_dispatch_the_same_plan_with_their_own_settings(self):
        def worker(kind, job, **settings):
            Image.new("RGB", (50, 50), "blue").save(job["output_path"])
            return {"output_image": job["output_path"]}

        checkpoint = self.root / "klein-4b"
        checkpoint.mkdir()
        (checkpoint / "model_index.json").write_text("{}")
        env = {"KLEIN_MODEL_DIR": str(checkpoint), "HAND_EDIT_MODEL": "test/qwen"}
        for editor, kind, steps in [
            ("qwen", "edit", 10),
            ("klein", "klein", 4),
            ("klein_ref", "klein", 4),
        ]:
            for op in ("image_edit", "hand_edit"):
                self.api = Responses(
                    assessment(True, distorted=op == "hand_edit"),
                    {"steps": [{"operator": op, "prompt": "Repair the visible defect."}]},
                )
                with (
                    self.subTest(editor=editor, operator=op),
                    patch.dict(os.environ, env),
                    patch("agents.execution_agents.edit_image", new=edit_image),
                    patch("agents.execution_agents.call", side_effect=worker) as run,
                ):
                    result = self.workflow(
                        mode="always", **({"editor": editor} if editor != "qwen" else {})
                    )
                    self.assertEqual(result["status"], "accepted")
                    self.assertEqual(run.call_args.args[0], kind)
                    job = run.call_args.args[1]
                    self.assertEqual(job["steps"], steps)
                    self.assertEqual(
                        run.call_args.kwargs["model"],
                        str(checkpoint) if kind == "klein" else "test/qwen",
                    )
                    entry = result["iterations"][0]["execution"]["execution_log"][0]
                    self.assertEqual(entry["editor"], editor)
                    if editor == "klein_ref":
                        original = Path(job["input_path"]).with_name("person_input.png")
                        self.assertEqual(job["reference_path"], str(original))
                        self.assertEqual(original.read_bytes(), Path(self.source).read_bytes())
                        self.assertIn("image 2", job["prompt"])
                        self.assertTrue(job["prompt"].endswith(entry["step"]["prompt"]))
                        self.assertEqual(entry["prompt"], job["prompt"])
                    else:
                        self.assertNotIn("reference_path", job)
                        self.assertEqual(job["prompt"], entry["step"]["prompt"])
                    action = "sửa bàn tay" if op == "hand_edit" else "chỉnh sửa ảnh"
                    label = "Qwen Image Edit" if editor == "qwen" else "FLUX.2 Klein 4B"
                    self.assertIn(
                        f"Đã thực hiện · {action} · {label}", result["timeline"][-2]["message"]
                    )

    def test_missing_klein_keeps_photo_without_qwen_fallback(self):
        self.api = Responses(
            assessment(True), {"steps": [{"operator": "image_edit", "prompt": "Fix the collar"}]}
        )
        env = {"KLEIN_ENV_PYTHON": sys.executable, "KLEIN_MODEL_DIR": str(self.root / "absent")}
        with (
            patch.dict(os.environ, env),
            patch("agents.execution_agents.edit_image", new=edit_image),
            patch("agents.execution_agents.call") as run,
        ):
            result = self.workflow(mode="always", editor="klein")
        run.assert_not_called()
        self.assertEqual(result["iterations"][0]["error"]["reason"], "edit_checkpoint_missing")
        self.assertIn("KLEIN_MODEL_DIR", result["timeline"][-1]["message"])
        self.assertEqual(
            Path(result["final_image"]).read_bytes(), Path(result["s1_image"]).read_bytes()
        )

    def test_s1_only_and_zero_budget(self):
        for mode, budget in [("s1", 2), ("adaptive", 0), ("always", 0)]:
            r = self.workflow(mode=mode, budget=budget, intent="Keep the watch")
            self.assertTrue(r["needs_review"])
            self.assertFalse(self.api.inputs)

    def test_always_s2_confirmation(self):
        self.api = Responses(assessment(), {"steps": []})
        r = self.workflow(mode="always")
        self.assertEqual(r["status"], "confirmed")
        self.assertEqual(r["api_calls"], {"vlm": 1, "llm": 1})

    def test_only_mask_is_pasted_and_rechecked(self):
        self.missing = True
        img = Image.open(self.candidate).convert("RGB")
        img.paste("black", (10, 10, 20, 20))
        img.putpixel((0, 0), (255, 0, 0))
        img.save(self.candidate)
        r = self.workflow()
        self.assertEqual(r["iterations"][0]["pasted"], ["watch"])
        self.assertEqual(r["status"], "accepted")
        with Image.open(r["final_image"]) as final:
            self.assertEqual(final.getpixel((12, 12)), (255, 255, 255))
            self.assertEqual(final.getpixel((0, 0)), (255, 0, 0))

    def test_occlusion_blocks_paste(self):
        self.missing = True
        Image.new("RGB", (50, 50), "black").save(self.candidate)
        self.api = Responses(assessment(occluded=["watch"]), {"steps": []})
        r = self.workflow()
        self.assertEqual(r["iterations"][0]["reasons"], ["accessory"])
        self.assertFalse(r["iterations"][0]["pasted"])
        self.assertEqual(r["status"], "confirmed")

    def test_planner_cannot_override_occlusion(self):
        self.missing = True
        self.api = Responses(
            assessment(True, False, occluded=["watch"], restore=["watch"]),
            {"steps": [{"operator": "accessory_restore", "labels": ["watch"]}]},
        )
        r = self.workflow(intent="keep the watch")
        self.assertEqual(r["status"], "s2_error")
        self.assertFalse(r["iterations"][0]["pasted"])

    def test_covered_watch_cannot_be_redrawn_by_image_edit(self):
        self.missing = self.visible_hand = True
        Image.new("RGB", (50, 50), "black").save(self.candidate)
        self.api = Responses(
            assessment(True, False, occluded=["watch"]),
            {"steps": [{"operator": "image_edit", "prompt": "Add a classic wristwatch."}]},
        )
        with patch("agents.execution_agents.edit_image") as edit:
            result = self.workflow(budget=2)
        edit.assert_not_called()
        row = result["iterations"][0]
        self.assertEqual(row["signals"]["hand"]["max_q"], 1)
        self.assertEqual(row["signals"]["accessories"]["restorable"], ["watch"])
        self.assertEqual(row["plan"]["blocked"], "occluded_accessory")
        self.assertEqual(row["plan"]["steps"], [])
        self.assertEqual(result["status"], "unresolved")
        self.assertTrue(result["needs_review"])
        self.assertEqual(result["api_calls"], {"vlm": 1, "llm": 1})
        self.assertEqual(
            Path(result["final_image"]).read_bytes(), Path(result["s1_image"]).read_bytes()
        )

    def test_covered_accessory_blocks_conflicting_or_unspecified_targets(self):
        for metadata, reason in [
            ({"accessory_targets": ["watch"]}, "occluded_accessory"),
            ({}, "missing_targets"),
        ]:
            with self.subTest(metadata=metadata):
                self.api = Responses(
                    assessment(True, distorted=True, occluded=["Wristwatch"]),
                    {
                        "steps": [
                            {"operator": "hand_edit", "prompt": "Adjust the wrist.", **metadata}
                        ]
                    },
                )
                with patch("agents.execution_agents.edit_image") as edit:
                    result = self.workflow(mode="always")
                edit.assert_not_called()
                self.assertEqual(result["iterations"][0]["plan"]["blocked"], reason)

    def test_unrelated_edit_can_preserve_a_covered_watch_across_rounds(self):
        self.api = Responses(
            assessment(True, False, occluded=["watch"]),
            {
                "steps": [
                    {"operator": "image_edit", "prompt": "Add a bag.", "accessory_targets": []}
                ]
            },
            assessment(True, False),
            {
                "steps": [
                    {"operator": "image_edit", "prompt": "Draw a watch.", "accessory_targets": []}
                ]
            },
        )
        with patch("agents.execution_agents.edit_image", side_effect=self.edit) as edit:
            result = self.workflow(intent="add a bag", budget=2)
        self.assertEqual(edit.call_count, 1)
        self.assertIn("Keep covered accessories hidden.", edit.call_args.args[2])
        self.assertEqual(result["iterations"][1]["plan"]["blocked"], "occluded_accessory")

    def test_s2_targeted_restore_and_local_recheck(self):
        self.missing = True
        Image.new("RGB", (50, 50), "black").save(self.candidate)
        self.api = Responses(
            assessment(True, restore=["watch"]),
            {"steps": [{"operator": "accessory_restore", "labels": ["watch"]}]},
        )
        r = self.workflow(delta=0.05, budget=2)
        self.assertEqual(r["status"], "accepted")
        self.assertEqual(len(r["iterations"]), 2)
        self.assertEqual(r["s2_rounds"], 1)
        self.assertEqual(r["api_calls"], {"vlm": 1, "llm": 1})
        self.assertNotIn("recovery", r["iterations"][0]["plan"])
        with Image.open(r["final_image"]) as final:
            self.assertEqual(final.getpixel((15, 15)), (255, 255, 255))
            self.assertEqual(final.getpixel((0, 0)), (0, 0, 0))

    def test_missing_hand_and_watch_recover_only_the_approved_mask(self):
        self.missing = self.visible_hand = True
        Image.new("RGB", (50, 50), "black").save(self.candidate)
        watch = {"operator": "accessory_restore", "labels": ["watch"]}
        self.api = Responses(
            assessment(True, False, restore=["watch"], analysis="Gesture changed. Watch missing."),
            {"steps": [watch, {"operator": "hand_edit", "prompt": "private details"}]},
            assessment(),
            {"steps": []},
        )
        with patch("agents.execution_agents.edit_image") as edit:
            result = self.workflow(budget=2)
        edit.assert_not_called()
        first, second = result["iterations"]
        self.assertEqual(first["signals"]["hand"]["max_q"], 1)
        self.assertEqual(first["signals"]["accessories"]["context_changed"], ["watch"])
        self.assertEqual(self.api.inputs[1][1]["allowed_operators"], ["accessory_restore"])
        fields = self.api.schemas[1]["properties"]["steps"]["items"]["properties"]
        self.assertEqual(fields["operator"]["enum"], ["accessory_restore"])
        self.assertEqual(fields["labels"]["items"]["enum"], ["watch"])
        self.assertEqual(first["plan"]["steps"], [watch])
        self.assertIn("đồng hồ", first["plan"]["summary"])
        self.assertEqual(
            first["plan"]["recovery"], {"reason": "unconfirmed_hand_edit", "step_index": 1}
        )
        self.assertNotIn("private details", json.dumps(result))
        self.assertIn("hand", second["reasons"])
        self.assertIn("recovery", second["reasons"])
        self.assertEqual(self.api.inputs[2][1]["signals"]["verify_restored"], ["watch"])
        self.assertEqual(self.api.inputs[2][2][-1], first["execution"]["current_image"])
        self.assertEqual(result["api_calls"], {"vlm": 2, "llm": 2})
        self.assertEqual(result["status"], "confirmed")
        with Image.open(result["final_image"]) as final:
            self.assertEqual(final.getpixel((15, 15)), (255, 255, 255))
            self.assertEqual(final.getpixel((0, 0)), (0, 0, 0))

    def test_recovered_mask_requires_verification_even_with_clean_local_checks(self):
        self.missing = True
        Image.new("RGB", (50, 50), "black").save(self.candidate)
        watch = {"operator": "accessory_restore", "labels": ["watch"]}
        for steps, reason in [
            ([{"operator": "accessory_restore", "labels": ["wrist watch"]}], "unapproved_mask"),
            ([watch, watch], "repeated_operator"),
            ([{"operator": "image_edit", "prompt": "Redraw a watch"}], "mask_required"),
        ]:
            with self.subTest(reason=reason), patch("agents.execution_agents.edit_image") as edit:
                self.api = Responses(assessment(True, restore=["watch"]), {"steps": steps})
                result = self.workflow(budget=1)
                edit.assert_not_called()
                first, second = result["iterations"]
                self.assertEqual(first["plan"]["steps"], [watch])
                self.assertEqual(first["plan"]["recovery"]["reason"], reason)
                self.assertEqual(second["reasons"], ["recovery"])
                self.assertTrue(result["needs_review"])
                self.assertEqual(result["status"], "budget_exhausted")
                self.assertEqual(result["api_calls"], {"vlm": 1, "llm": 1})

    def test_no_mask_recovery_on_unsafe_or_failed_request(self):
        self.missing = True
        Image.new("RGB", (50, 50), "black").save(self.candidate)
        hand = {"steps": [{"operator": "hand_edit", "prompt": "private details"}]}
        for answer, intent, covered, reason in [
            (hand, "Keep the wrists unchanged", [], "unconfirmed_hand_edit"),
            (hand, "", ["watch"], "unconfirmed_hand_edit"),
            ({"steps": [{"operator": "private details"}]}, "", [], "invalid_operator"),
            ({"steps": None}, "", [], "invalid_plan"),
            (json.JSONDecodeError("private details", "", 0), "", [], "invalid_json"),
            (ValueError("private details"), "", [], "planner_request_failed"),
        ]:
            with self.subTest(reason=reason, intent=intent):
                self.api = Responses(assessment(True, restore=["watch"], occluded=covered), answer)
                result = self.workflow(intent=intent)
                row = result["iterations"][0]
                self.assertEqual(row["error"]["reason"], reason)
                self.assertNotIn("execution", row)
                self.assertNotIn("private details", json.dumps(result))
                self.assertTrue(result["needs_review"])
                self.assertEqual(
                    Path(result["final_image"]).read_bytes(), Path(result["s1_image"]).read_bytes()
                )

    def test_intent_is_propagated_and_must_be_verified(self):
        intent = "add a handbag and leave the left hand unchanged"
        for k, expected in [(1, "budget_exhausted"), (2, "confirmed")]:
            self.api = Responses(
                assessment(True, False),
                {"steps": [{"operator": "image_edit", "prompt": "Add bag"}]},
                assessment(),
                {"steps": []},
            )
            r = self.workflow(intent=intent, budget=k)
            self.assertEqual(r["status"], expected)
            self.assertEqual(r["s2_rounds"], k)
            self.assertTrue(all(data["intent"] == intent for _, data, _ in self.api.inputs))
            self.assertEqual(len(r["iterations"]), 2)
            self.assertNotEqual(
                Path(r["s1_image"]).read_bytes(), Path(r["final_image"]).read_bytes()
            )

    def test_no_silent_pass_on_invalid_vlm_or_unmet_intent(self):
        self.api = Responses({"needs_edit": "false"})
        self.assertEqual(self.workflow(intent="test")["status"], "s2_error")
        self.api = Responses(assessment(satisfied=False), {"steps": []})
        self.assertEqual(self.workflow(intent="test")["status"], "unresolved")

    def test_fast_s2_keeps_visual_verification_but_skips_redundant_planning(self):
        self.api = Responses(
            assessment(True, False, distorted=True),
            {"steps": [{"operator": "hand_edit", "prompt": "Repair the hand."}]},
            assessment(),
        )
        result = self.workflow(intent="Repair the hand", budget=2, fast_s2=True)
        self.assertEqual(result["status"], "confirmed")
        self.assertEqual(result["api_calls"], {"vlm": 2, "llm": 1})
        self.assertEqual(result["iterations"][1]["plan"]["skipped"], "vlm_confirmed")
        self.assertIn("bỏ qua bước lập kế hoạch", result["timeline"][-1]["message"])
        self.assertEqual(
            self.api.inputs[-1][2][-1], result["iterations"][0]["execution"]["current_image"]
        )
        self.api = Responses(assessment(satisfied=False), {"steps": []})
        self.assertEqual(self.workflow(intent="add a bag", fast_s2=True)["status"], "unresolved")
        self.assertEqual(self.api.calls, {"vlm": 1, "llm": 1})

    def test_reject_incomplete_pair(self):
        with self.assertRaises(ValueError):
            run_workflow(self.source, self.source, candidates=(self.candidate, None))

    def generate_fixture(self, kind, job, **settings):
        output = job.get("output_path") or job["output"]
        Path(output).write_bytes(Path(self.source).read_bytes())
        if "mask_output" in job:
            Path(job["mask_output"]).write_bytes(Path(self.mask).read_bytes())
        if kind == "deco":
            with Image.open(job["mask"]) as mask:
                self.assertEqual(mask.getextrema(), (0, 255))
                self.assertEqual(mask.getpixel((15, 15)), 255)
        return {"output_image": output}

    def test_deco_uses_oot_mask_and_correct_presets_without_cat(self):
        (self.root / "utils_ootd.py").touch()
        for kind, mode, dataset in [
            ("upper", "hd", "vitonhd"),
            ("lower", "dc", "dresscode"),
            ("overall", "dc", "dresscode"),
        ]:
            with (
                self.subTest(kind=kind),
                patch.dict("os.environ", {"OOT_REPO_ROOT": str(self.root)}),
                patch("agents.tryon_agent.call", side_effect=self.generate_fixture) as calls,
            ):
                report = run_workflow(
                    self.source, self.source, kind, mode="s1", output_dir=self.root
                )
                self.assertEqual([c.args[0] for c in calls.call_args_list], ["oot", "deco"])
                oot, deco = calls.call_args_list
                self.assertEqual(oot.kwargs["mode"], mode)
                self.assertEqual(deco.kwargs["dataset"], dataset)
                self.assertEqual(deco.kwargs["resolution"], 1024)
                self.assertEqual(oot.args[1]["mask_output"], deco.args[1]["mask"])
                self.assertEqual(deco.args[1]["steps"], 50)
                self.assertEqual(deco.args[1]["guidance_scale"], 2.5)
                self.assertEqual(report["artifacts"]["deco_mask"], deco.args[1]["mask"])
                self.assertEqual(report["tryon"]["decovton_meta"]["mask_source"], "oot")
                self.assertNotIn("catvton", report["artifacts"])
                sel = report["tryon"]["selection"]
                self.assertEqual(sel["selected_model"], "decovton")
                self.assertEqual(sel["similarity_decovton"], 1)
                self.assertNotIn("similarity_catvton", sel)

    def test_deco_supplied_mask_and_offline_checkpoints(self):
        (self.root / "utils_ootd.py").touch()
        binary = Image.new("L", (50, 50))
        binary.paste(1, (10, 10, 20, 20))
        binary.save(self.mask)
        env = {
            "OOT_REPO_ROOT": str(self.root),
            "CRAFTO_LOW_VRAM": "1",
            "DECOVTON_MODEL_DIR": "/weights",
            "DECOVTON_VAE": "/vae",
            "DECOVTON_SCHEDULER": "/sd",
        }
        with (
            patch.dict("os.environ", env),
            patch("agents.tryon_agent.call", side_effect=self.generate_fixture) as calls,
        ):
            report = run_workflow(
                self.source,
                self.source,
                mode="s1",
                output_dir=self.root,
                deco_dataset="dresscode",
                deco_resolution=512,
                deco_mask=self.mask,
                primary_cfg=3,
                primary_steps=22,
                seed=10,
            )
        oot, deco = calls.call_args_list
        self.assertNotIn("mask_output", oot.args[1])
        self.assertEqual(
            deco.kwargs,
            {
                "device": "cuda",
                "dataset": "dresscode",
                "resolution": 512,
                "model_dir": "/weights",
                "vae_repo": "/vae",
                "scheduler_repo": "/sd",
                "low_vram": True,
            },
        )
        self.assertEqual(deco.args[1]["steps"], 22)
        self.assertEqual(deco.args[1]["guidance_scale"], 3)
        self.assertEqual(deco.args[1]["seed"], 10)
        self.assertEqual(report["tryon"]["decovton_meta"]["mask_source"], "provided")
        self.assertNotEqual(report["artifacts"]["deco_mask"], self.mask)

    def test_deco_invalid_inputs_fail_before_generation(self):
        (self.root / "utils_ootd.py").touch()
        with (
            patch.dict("os.environ", {"OOT_REPO_ROOT": str(self.root)}),
            patch("agents.tryon_agent.call") as calls,
        ):
            for options in [
                {"primary_model": "../invalid"},
                {"deco_mask": self.source},
                {"deco_resolution": 768},
                {"cloth_type": "lower", "deco_dataset": "vitonhd"},
                {"cloth_type": "overall", "oot_mode": "hd"},
                {"primary_model": "decovton", "catvton_steps": 20},
            ]:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    run_workflow(self.source, self.source, output_dir=self.root, **options)
            calls.assert_not_called()

    def test_cache_distinguishes_models_presets_and_mask_content(self):
        from app import run_integrated_workflow

        (self.root / "utils_ootd.py").touch()
        (self.root / "model").mkdir()
        (self.root / "model/pipeline.py").touch()

        def click(cache, **options):
            return run_integrated_workflow(
                self.source,
                self.source,
                "upper",
                40,
                2.5,
                40,
                2,
                12,
                0.5,
                "auto",
                "s1",
                1,
                "",
                0.95,
                0,
                0.45,
                0.15,
                0.6,
                None,
                None,
                cache,
                **options,
            )[-1]

        env = {"OOT_REPO_ROOT": str(self.root), "CATVTON_REPO_ROOT": str(self.root)}
        with (
            patch.dict("os.environ", env),
            patch(
                "app.run_workflow",
                side_effect=lambda *a, **kw: run_workflow(*a, output_dir=self.root, **kw),
            ),
            patch("agents.tryon_agent.call", side_effect=self.generate_fixture) as calls,
        ):
            first = click(None)
            click(first)
            click(first, editor="klein")
            click(first, editor="klein_ref")
            self.assertEqual(calls.call_count, 2)
            click(first, primary_model="catvton")
            click(first, deco_dataset="dresscode")
            click(first, deco_resolution=512)
            explicit = click(first, deco_mask=self.mask)
            self.assertEqual(calls.call_count, 10)
            click(explicit, deco_mask=self.mask)
            self.assertEqual(calls.call_count, 10)
            with Image.open(self.mask) as img:
                img.putpixel((0, 0), 255)
                img.save(self.mask)
            click(explicit, deco_mask=self.mask)
            self.assertEqual(calls.call_count, 12)

    def test_cache_survives_mode_switch_but_not_seed_change(self):
        from app import run_integrated_workflow

        (self.root / "model").mkdir()
        (self.root / "model/pipeline.py").touch()
        (self.root / "utils_ootd.py").touch()
        generated = []

        def generate(kind, job, **settings):
            generated.append(kind)
            output = job.get("output_path") or job["output"]
            Path(output).write_bytes(Path(self.source).read_bytes())
            return {"output_image": output}

        def click(mode, seed, cache):
            return run_integrated_workflow(
                self.source,
                self.source,
                "upper",
                40,
                2.5,
                40,
                2.0,
                seed,
                0.5,
                "auto",
                mode,
                1,
                "",
                0.95,
                0,
                0.45,
                0.15,
                0.6,
                None,
                None,
                cache,
                primary_model="catvton",
            )

        def temporary_run(*args, **kwargs):
            return run_workflow(*args, **kwargs, output_dir=self.root, api=self.api)

        self.api = Responses(assessment(), {"steps": []})
        with (
            patch.dict(
                "os.environ", {"CATVTON_REPO_ROOT": str(self.root), "OOT_REPO_ROOT": str(self.root)}
            ),
            patch("agents.tryon_agent.call", side_effect=generate),
            patch("app.run_workflow", side_effect=temporary_run),
        ):
            first = click("s1", 11, None)
            second = click("always", 11, first[-1])
            self.assertEqual(generated, ["cat", "oot"])
            self.assertEqual(
                second[-1]["trial_session"], json.loads(second[6])["artifacts"]["session_dir"]
            )
            self.assertTrue(json.loads(second[6])["tryon"]["reused"])
            self.assertEqual(json.loads(second[6])["refinement"]["status"], "confirmed")
            click("adaptive", 12, second[-1])
            self.assertEqual(generated, ["cat", "oot", "cat", "oot"])

    def test_execution_error_preserves_previous_image(self):
        self.api = Responses(
            assessment(True, False), {"steps": [{"operator": "image_edit", "prompt": "Add bag"}]}
        )
        with patch(
            "agents.execution_agents.edit_image", side_effect=RuntimeError("private details")
        ):
            result = self.workflow(intent="add a bag")
        self.assertEqual(result["status"], "s2_error")
        self.assertTrue(result["needs_review"])
        self.assertNotIn("private details", json.dumps(result))
        self.assertEqual(result["iterations"][0]["error"]["reason"], "edit_worker_failed")
        self.assertEqual(
            Path(result["s1_image"]).read_bytes(), Path(result["final_image"]).read_bytes()
        )

    def test_edit_setup_errors_hide_paths_and_identify_the_failed_step(self):
        private = self.root / "private-location"
        denied = self.root / "not-executable"
        denied.touch(mode=0o600)
        for python, reason in [
            (private / "python", "edit_python_missing"),
            (denied, "edit_python_denied"),
            (sys.executable, "edit_checkpoint_missing"),
        ]:
            self.api = Responses(
                assessment(True, False),
                {"steps": [{"operator": "image_edit", "prompt": "Add bag"}]},
            )
            env = {"HAND_ENV_PYTHON": str(python), "HAND_EDIT_MODEL": str(private)}
            with (
                self.subTest(reason=reason),
                patch.dict(os.environ, env),
                patch("agents.execution_agents.edit_image", new=edit_image),
            ):
                result = self.workflow(intent="add a bag")
                error = result["iterations"][0]["error"]
                self.assertEqual(error["operator"], "image_edit")
                self.assertEqual(error["reason"], reason)
                self.assertNotIn("private-location", json.dumps(result))

    def test_replay_rejects_incomplete_or_mixed_runs(self):
        from evaluate import load_pairs, replay

        self.api = Responses(assessment(), {"steps": []})
        result = self.workflow(mode="always")
        report = str(Path(result["final_image"]).with_name("report.json"))
        item = {"id": "a", "report": report, "split": "validation", "needs_fix": False}
        rows = replay(load_pairs([item]), [{"pose": 0.95}])
        self.assertEqual(rows[1]["api_per_image"], 2)
        self.api = Responses(assessment())
        fast = self.workflow(mode="always", fast_s2=True)
        fast_item = dict(
            item, id="fast", report=str(Path(fast["final_image"]).with_name("report.json"))
        )
        self.assertEqual(replay(load_pairs([fast_item]), [{"pose": 0.95}])[1]["api_per_image"], 1)
        with self.assertRaises(ValueError):
            load_pairs([item, fast_item])
        with self.assertRaises(ValueError):
            load_pairs([item, dict(item, id="b", split="test")])
        with self.assertRaises(ValueError):
            load_pairs(
                [
                    dict(
                        item,
                        report=str(Path(self.workflow()["final_image"]).with_name("report.json")),
                    )
                ]
            )
