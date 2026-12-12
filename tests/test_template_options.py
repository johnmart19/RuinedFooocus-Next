"""Create's Model options come from the selected model's ComfyUI template inputs."""

import unittest
from unittest.mock import patch

import gradio as gr

from ruinedfooocus.backends.comfy.workflow_templates import Control, Workflow
from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.features.generation import ui_template_options as ui

PROMPT = {
    "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "x", "clip": ["9", 0]}},
    "2": {"class_type": "KSampler", "inputs": {"positive": ["1", 0], "seed": 1}},
    "3": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
    "4": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "t.safetensors"}},
    "5": {"class_type": "TextGenerate", "inputs": {"max_length": 512}},
    "6": {"class_type": "KSampler", "inputs": {"sampler_name": "euler"}},
    "7": {"class_type": "Mode", "inputs": {"mode": "fast"}},
}
CONTROLS = [
    Control("text", "1", "text", "x", label="prompt", kind="STRING"),
    Control("seed", "2", "seed", 1, kind="INT"),
    Control("value", "3", "value", False, label="turbo_mode", kind="BOOLEAN"),
    Control("lora", "4", "lora_name", "t.safetensors", kind="COMBO", options={"choices": ["t"]}),
    Control(
        "max_length",
        "5",
        "max_length",
        512,
        label="LLM_max_token",
        kind="INT",
        options={"min": 1, "max": 4096, "tooltip": "Token budget"},
    ),
    Control("mode", "7", "mode", "fast", kind="COMBO", options={"choices": ["fast", "full"]}),
]


class TemplateOptionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(
            patch.object(ct, "workflow", return_value=Workflow(PROMPT, CONTROLS, ["2"]))
        )

    def test_only_template_features_are_options(self):
        options = ct.options("t")
        self.assertEqual([option["name"] for option in options], ["value", "max_length", "mode"])
        self.assertEqual(options[0]["label"], "Turbo mode")
        self.assertEqual(options[1]["label"], "Llm max token")
        self.assertEqual((options[1]["min"], options[1]["max"]), (1, 4096))
        self.assertEqual(options[1]["info"], "Token budget")
        self.assertEqual(options[2]["choices"], ["fast", "full"])

    def test_values_are_coerced_to_the_comfyui_schema(self):
        by_name = {option["name"]: option for option in ct.options("t")}
        self.assertIs(ct.option_value(by_name["value"], 1), True)
        self.assertEqual(ct.option_value(by_name["max_length"], 99999), 4096)
        self.assertEqual(ct.option_value(by_name["max_length"], "bad"), 512)
        self.assertEqual(ct.option_value(by_name["mode"], "full"), "full")
        self.assertEqual(ct.option_value(by_name["mode"], "other"), "fast")

    def test_ui_components_follow_the_option_kind(self):
        with gr.Blocks():
            boolean = ui.component(ct.options("t")[0], True)
            number = ui.component(ct.options("t")[1], 30)
            combo = ui.component(ct.options("t")[2], "full")
        self.assertIsInstance(boolean, gr.Checkbox)
        self.assertIsInstance(number, gr.Number)
        self.assertEqual((number.minimum, number.maximum, number.precision), (1, 4096, 0))
        self.assertIsInstance(combo, gr.Dropdown)

    def test_template_options_follow_the_selected_file(self):
        with patch.object(ct, "template_for", side_effect=lambda name: "t" if name else None):
            self.assertEqual(ui.template_options("model.safetensors")[0], "t")
            self.assertEqual(ui.template_options(None), (None, []))


class UnpromotedRoleTests(unittest.TestCase):
    PLAIN = {
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "m.safetensors"}},
        "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "pos", "clip": ["4", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "neg", "clip": ["4", 1]}},
        "3": {
            "class_type": "KSampler",
            "inputs": {
                "seed": 1,
                "steps": 20,
                "cfg": 8,
                "sampler_name": "euler",
                "scheduler": "normal",
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0],
                "model": ["4", 0],
            },
        },
    }

    def test_a_plain_graph_exposes_every_role_on_its_single_nodes(self):
        found = ct.roles(Workflow(self.PLAIN, [], ["3"]))
        self.assertEqual(
            {role: (control.node, control.widget) for role, control in found.items()},
            {
                "positive": ("6", "text"),
                "negative": ("7", "text"),
                "seed": ("3", "seed"),
                "steps": ("3", "steps"),
                "cfg": ("3", "cfg"),
                "sampler_name": ("3", "sampler_name"),
                "scheduler": ("3", "scheduler"),
                "width": ("5", "width"),
                "height": ("5", "height"),
                "model": ("4", "ckpt_name"),
            },
        )

    def test_two_samplers_keep_the_template_values_and_linked_sizes_are_settable(self):
        prompt = dict(self.PLAIN)
        prompt["8"] = dict(prompt["3"], inputs=dict(prompt["3"]["inputs"]))
        prompt["5"] = {
            "class_type": "EmptyFlux2LatentImage",
            "inputs": {"width": ["9", 0], "height": ["9", 1]},
        }
        found = ct.roles(Workflow(prompt, [], ["3"]))
        self.assertNotIn("steps", found)
        self.assertNotIn("cfg", found)
        self.assertEqual((found["width"].node, found["height"].node), ("5", "5"))

    def test_template_roles_follow_the_engine_setting(self):
        with (
            patch.object(ct, "template_for", return_value="t"),
            patch.object(ct, "workflow", return_value=Workflow(self.PLAIN, [], ["3"])),
        ):
            with patch.object(ct, "_settings", return_value={"image_engine": "native"}):
                self.assertIsNone(ct.template_roles("m.safetensors"))
            with patch.object(ct, "_settings", return_value={"image_engine": "auto"}):
                self.assertIn("negative", ct.template_roles("m.safetensors"))

    def test_sampling_rows_follow_what_the_template_takes(self):
        from types import SimpleNamespace

        from ruinedfooocus.ui import sampling_table

        settings = SimpleNamespace(
            CUSTOM_PERFORMANCE="Own settings",
            MODEL_PERFORMANCE="Model Defaults",
            performance_options={},
            control_options=lambda *a, **k: {},
            model_recommendations=SimpleNamespace(
                details=lambda *a, **k: {}, family_details=lambda *a, **k: {}
            ),
        )
        with patch.object(
            ct, "template_roles", return_value=frozenset({"positive", "sampler_name", "seed"})
        ):
            payload = sampling_table.build_sampling_table_payload(
                settings, "Own settings", "X", "m.safetensors", {}, ["euler"], ["normal"]
            )
        keys = [row["key"] for row in payload["rows"]]
        self.assertEqual(keys, ["sampler_name"])


if __name__ == "__main__":
    unittest.main()
