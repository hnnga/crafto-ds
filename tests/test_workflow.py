import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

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

    def ask(self, role, prompt, data, images=()):
        self.inputs.append((role, data, images))
        self.calls[role] += 1
        return next(self.answers)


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
            points[23:25] = [[0.4, 0.7, 1], [0.6, 0.7, 1]]
            return {"pose": points, "hands": []}
        if kind != "yolo":
            raise AssertionError(kind)
        if self.missing and path.name == "selected_best.png":
            return []
        return [{"label": "watch", "mask": self.mask, "confidence": 0.95, "bbox": [10, 10, 20, 20]}]

    def edit(self, path, out, prompt, device):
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
        self.assertEqual(self.workflow()["status"], "accepted")
        self.assertFalse(self.api.inputs)

    def test_s1_only_and_zero_budget(self):
        for mode, budget in [("s1", 2), ("adaptive", 0), ("always", 0)]:
            r = self.workflow(mode=mode, budget=budget, intent="Giữ đồng hồ")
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
        r = self.workflow(intent="giữ đồng hồ")
        self.assertEqual(r["status"], "s2_error")
        self.assertFalse(r["iterations"][0]["pasted"])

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
        with Image.open(r["final_image"]) as final:
            self.assertEqual(final.getpixel((15, 15)), (255, 255, 255))
            self.assertEqual(final.getpixel((0, 0)), (0, 0, 0))

    def test_intent_is_propagated_and_must_be_verified(self):
        intent = "thêm túi xách, không sửa tay trái"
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

    def test_reject_incomplete_pair(self):
        with self.assertRaises(ValueError):
            run_workflow(self.source, self.source, candidates=(self.candidate, None))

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
            result = self.workflow(intent="thêm túi")
        self.assertEqual(result["status"], "s2_error")
        self.assertTrue(result["needs_review"])
        self.assertNotIn("private details", json.dumps(result))
        self.assertEqual(
            Path(result["s1_image"]).read_bytes(), Path(result["final_image"]).read_bytes()
        )

    def test_replay_rejects_incomplete_or_mixed_runs(self):
        from evaluate import load_pairs, replay

        self.api = Responses(assessment(), {"steps": []})
        result = self.workflow(mode="always")
        report = str(Path(result["final_image"]).with_name("report.json"))
        item = {"id": "a", "report": report, "split": "validation", "needs_fix": False}
        rows = replay(load_pairs([item]), [{"pose": 0.95}])
        self.assertEqual(rows[1]["api_per_image"], 2)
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
