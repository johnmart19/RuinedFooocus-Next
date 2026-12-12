"""Contextual native controls preserve explicit values without loading models."""

import ast
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gradio as gr
import ruinedfooocus.app

from ruinedfooocus.features.image_editing import ui_native_workflows as ui


ROOT = Path(__file__).resolve().parents[1]


class NativeWorkflowUI(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(ui, "t", side_effect=lambda text: text))

    def build(self, defaults=None, family="SDXL"):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        root = Path(temporary).resolve()
        self.recipe = root / "custom.yaml"
        self.recipe.write_text("model: {}", encoding="utf-8")
        manager = SimpleNamespace(
            get_model_folders=lambda category: [root],
            paths={"path_clip": []},
            get_abspath=Path,
            EXTENSIONS=(".safetensors",),
        )
        registered = {}
        self.names = ["Stage C", "Stage B", "Other"]
        shared = SimpleNamespace(
            models=SimpleNamespace(
                get_names=lambda kind: list(self.names), get_file=lambda *args: None
            ),
            path_manager=manager,
            settings=SimpleNamespace(default_settings=defaults or {}),
            add_ctrl=lambda key, obj: registered.update({key: obj}),
            get_ctrl=registered.__getitem__,
        )
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "ruinedfooocus.app.state": shared,
                    "comfy.samplers": SimpleNamespace(
                        KSampler=SimpleNamespace(SAMPLERS=["euler"], SCHEDULERS=["simple"])
                    ),
                },
            )
        )
        self.enterContext(patch.object(ruinedfooocus.app, "state", shared, create=True))
        self.enterContext(
            patch(
                "ruinedfooocus.features.image_editing.ui_guidance.family_for_checkpoint",
                side_effect=lambda name: name,
            )
        )
        self.enterContext(
            patch(
                "ruinedfooocus.features.image_editing.image_guidance.effective_preset_checkpoint",
                side_effect=lambda name, preset, mode: preset or name,
            )
        )
        with gr.Blocks(analytics_enabled=False) as demo:
            self.clip = gr.Number(value=1)
            shared.add_ctrl("clip_skip", self.clip)
            base = gr.Textbox(value=family)
            preset = gr.Textbox(value="")
            refresh = gr.Number(value=0)
            controls = ui.create_ui(base, preset_selection=preset, model_refresh=refresh)
        return demo, controls, registered

    def test_startup_retains_saved_values_zero_and_recipe_replay_identity(self):
        defaults = dict(
            model_recipe_path="unavailable.yaml",
            clip_layer_source="recipe",
            model_recipe_sha256="a" * 64,
            model_recipe_overrides={"prediction": "v_prediction"},
        )
        _, controls, _ = self.build(defaults, family="SDXL")
        for key, value in defaults.items():
            self.assertEqual(controls[key].value, value)
        self.assertTrue(controls["clip_layer_source"].interactive)
        _, ordinary, _ = self.build(defaults, family="Flux")
        self.assertEqual(ordinary["model_recipe_path"].value, "")
        self.assertEqual(ordinary["clip_layer_source"].value, "request")
        self.assertIsNone(ordinary["model_recipe_sha256"].value)

    def test_registered_controls_and_exact_gui_transport(self):
        demo, controls, registered = self.build()
        self.assertEqual(set(registered), {"clip_skip", *ui.FIELDS})
        self.assertEqual(controls["clip_layer_source"].value, "request")
        tree = ast.parse((ROOT / "ruinedfooocus/ui/app.py").read_text(encoding="utf-8"))
        image_keys = next(
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "image_keys"
                for target in node.targets
            )
        )
        self.assertTrue(set(ui.FIELDS).issubset(ast.literal_eval(image_keys)))
        self.assertTrue(demo.fns)

    def test_sdxl_refiner_automatic_controls_survive_real_component_preprocessing(self):
        _, controls, _ = self.build({}, family="SDXL")
        switch = controls["sdxl_refiner_switch_step"]
        self.assertEqual(switch.value, 0)
        self.assertEqual(switch.preprocess(0), 0)
        cfg = controls["sdxl_refiner_cfg"]
        self.assertIsNone(cfg.value)
        self.assertIsNone(cfg.preprocess(None))
        self.assertEqual(cfg.preprocess(0), 0)
        self.assertTrue(cfg.allow_custom_value)

    def test_sdxl_refiner_context_preserves_explicit_zero_and_unavailable_source(self):
        defaults = dict(
            sdxl_refiner_model="Missing refiner",
            sdxl_refiner_cfg=0,
            sdxl_refiner_switch_step=3,
            sdxl_refiner_clip="Missing G",
        )
        demo, controls, _ = self.build(defaults, family="SDXL")
        for key, value in defaults.items():
            self.assertEqual(controls[key].value, value)
        context = next(fn for fn in demo.fns.values() if fn.fn.__name__ == "refiner_context")
        active = context.fn("SDXL", "Missing refiner", "")
        self.assertTrue(active[0]["visible"])
        self.assertEqual(active[1]["value"], "Missing refiner")
        inactive = context.fn("Flux", "Missing refiner", "")
        self.assertFalse(inactive[0]["visible"])
        self.assertIsNone(inactive[1]["value"])
        self.assertNotIn(controls["sdxl_refiner_cfg"], context.outputs)
        self.assertNotIn(controls["sdxl_refiner_switch_step"], context.outputs)
        refresh = next(
            fn for fn in demo.fns.values() if fn.fn.__name__ == "refiner_encoder_choices"
        )
        with patch(
            "ruinedfooocus.features.models.component_candidates.installed_candidates",
            return_value=[
                dict(name="Installed G", compatibility="compatible"),
                dict(name="Wrong L", compatibility="incompatible"),
            ],
        ):
            choices = refresh.fn("Missing G")
        self.assertEqual(choices["value"], "Missing G")
        self.assertIn("Installed G", choices["choices"])
        self.assertNotIn("Wrong L", choices["choices"])

    def test_native_and_preset_context_only_exposes_matching_workflow(self):
        demo, controls, _ = self.build()
        context = next(fn for fn in demo.fns.values() if fn.fn.__name__ == "context")
        for family, expected in (("SDXL", True), ("Unknown", False)):
            with self.subTest(family=family):
                result = context.fn("Other", family)
                self.assertEqual(result[0]["visible"], expected)
                if family == "SDXL":
                    self.assertEqual(result[1:], [gr.skip()] * 4)
                else:
                    self.assertEqual(result[1:], ["", "request", None, None])

    def test_recipe_selection_refresh_and_clip_skip_preserve_intent(self):
        demo, controls, _ = self.build()
        refresh = next(
            fn.fn for fn in demo.fns.values() if fn.fn.__name__ == "refresh_recipe_choices"
        )
        result = refresh(str(self.recipe))
        self.assertEqual(result[0]["value"], str(self.recipe))
        self.assertEqual(result[1:], (gr.skip(), gr.skip(), gr.skip()))
        self.recipe.unlink()
        missing = refresh(str(self.recipe))
        self.assertEqual(missing[0]["value"], str(self.recipe))
        self.assertIn(("Selected recipe · Unavailable", str(self.recipe)), missing[0]["choices"])
        self.assertEqual(missing[1:], (gr.skip(), gr.skip(), gr.skip()))
        clip_event = next(fn for fn in demo.fns.values() if (self.clip._id, "input") in fn.targets)
        self.assertEqual(clip_event.fn(), "request")
        preset_event = next(
            fn
            for fn in demo.fns.values()
            if fn.outputs == [controls["clip_layer_source"]]
            and fn.inputs
            and fn.inputs != [controls["model_recipe_path"]]
        )
        self.assertEqual(preset_event.fn("chosen.png"), "request")
        self.assertEqual(preset_event.fn(None), gr.skip())
        recipe_input = next(
            fn
            for fn in demo.fns.values()
            if fn.outputs == [controls["model_recipe_sha256"], controls["model_recipe_overrides"]]
        )
        self.assertEqual(recipe_input.fn(), (None, None))


if __name__ == "__main__":
    unittest.main()
