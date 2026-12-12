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


if __name__ == "__main__":
    unittest.main()
