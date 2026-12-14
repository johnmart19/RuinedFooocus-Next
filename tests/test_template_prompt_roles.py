"""Which template input receives the user's prompt."""

import unittest

from ruinedfooocus.backends.comfy import workflow_templates as wt
from ruinedfooocus.features.generation import comfy_templates as ct


def text(value):
    return {"class_type": "PrimitiveStringMultiline", "inputs": {"value": value}}


def sampler():
    return {"class_type": "KSampler", "inputs": {"positive": ["4", 0], "negative": ["5", 0]}}


def encode(source):
    return {"class_type": "CLIPTextEncode", "inputs": {"text": source}}


class PromptRoleTests(unittest.TestCase):
    def test_prompt_enhancer_instructions_are_not_the_prompt(self):
        prompt = {
            "1": text("You are a prompt expander."),
            "2": text("a fox"),
            "3": {
                "class_type": "TextGenerateV2",
                "inputs": {"system_prompt": ["1", 0], "prompt": ["2", 0]},
            },
            "4": encode(["3", 0]),
            "5": encode(""),
            "6": sampler(),
        }
        controls = [wt.Control("System", "1", "value"), wt.Control("User", "2", "value")]
        found = ct.roles(wt.Workflow(prompt, controls))
        self.assertEqual(found["positive"].node, "2")

    def test_a_template_the_prompt_is_substituted_into_is_not_the_prompt(self):
        prompt = {
            "1": text("Enhance: {input text}"),
            "2": text("a fox"),
            "3": {
                "class_type": "StringReplace",
                "inputs": {"string": ["1", 0], "find": "{input text}", "replace": ["2", 0]},
            },
            "4": encode(["3", 0]),
            "5": encode(""),
            "6": sampler(),
        }
        controls = [wt.Control("Template", "1", "value"), wt.Control("Caption", "2", "value")]
        self.assertEqual(ct.roles(wt.Workflow(prompt, controls))["positive"].node, "2")

    def test_an_unpromoted_layout_prompt_receives_the_prompt(self):
        prompt = {
            "1": {"class_type": "Flux3LayoutPrompt", "inputs": {"prompt": "a red dress"}},
            "2": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
            "4": encode(["2", 0]),
            "5": encode(""),
            "6": sampler(),
        }
        found = ct.roles(wt.Workflow(prompt, []))
        self.assertEqual((found["positive"].node, found["positive"].widget), ("1", "prompt"))
