"""Official ComfyUI templates convert into prompts ComfyUI's own validator accepts."""

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

from ruinedfooocus.backends.comfy import workflow_templates as wt

ROOT = Path(__file__).resolve().parents[1]
COMFY_SOURCE = Path(os.environ.get("RF_TEST_COMFY_SOURCE", ROOT / "repositories/ComfyUI"))


class FakeNode:
    def __init__(self, required=None, optional=None):
        self.spec = {"required": required or {}, "optional": optional or {}}

    def INPUT_TYPES(self):
        return self.spec


SAMPLER = FakeNode(
    {
        "model": ("MODEL",),
        "seed": ("INT", {"control_after_generate": True}),
        "steps": ("INT",),
        "sampler_name": (["euler", "dpmpp_2m"],),
    }
)
DYNAMIC = FakeNode(
    {
        "mode": (
            "COMFY_DYNAMICCOMBO_V3",
            {
                "options": [
                    {"key": "off", "inputs": {}},
                    {
                        "key": "on",
                        "inputs": {
                            "required": {
                                "temperature": ("FLOAT",),
                                "seed": ("INT", {"control_after_generate": True}),
                            }
                        },
                    },
                ]
            },
        ),
        "max_length": ("INT",),
    }
)


class WidgetNameTests(unittest.TestCase):
    def test_control_entries_and_dynamic_choices_line_up_with_values(self):
        values = [42, "randomize", 20, "euler"]
        self.assertEqual(wt.widget_names(SAMPLER, values), ["seed", None, "steps", "sampler_name"])
        self.assertEqual(
            wt.widget_names(SAMPLER, [42, 20, "euler"]), ["seed", "steps", "sampler_name"]
        )
        values = ["on", 0.8, 5, "fixed", 256]
        self.assertEqual(
            wt.widget_names(DYNAMIC, values),
            ["mode", "mode.temperature", "mode.seed", None, "max_length"],
        )
        self.assertEqual(wt.widget_names(DYNAMIC, ["off", 256]), ["mode", "max_length"])


def document():
    """A root graph with one subgraph: Loader -> Sampler -> SaveImage, seed promoted."""
    subgraph = {
        "id": "sg",
        "inputs": [{"name": "seed", "linkIds": [10]}, {"name": "model_name", "linkIds": [11]}],
        "outputs": [{"name": "IMAGE", "linkIds": [12]}],
        "nodes": [
            {
                "id": 1,
                "type": "Loader",
                "widgets_values": ["a.safetensors"],
                "inputs": [{"name": "name", "widget": {"name": "name"}, "link": 11}],
            },
            {
                "id": 2,
                "type": "Sampler",
                "widgets_values": [7, "fixed", 20, "euler"],
                "inputs": [
                    {"name": "model", "link": 13},
                    {"name": "seed", "widget": {"name": "seed"}, "link": 10},
                ],
            },
        ],
        "links": [
            {"id": 10, "origin_id": -10, "origin_slot": 0, "target_id": 2, "target_slot": 1},
            {"id": 11, "origin_id": -10, "origin_slot": 1, "target_id": 1, "target_slot": 0},
            {"id": 12, "origin_id": 2, "origin_slot": 0, "target_id": -20, "target_slot": 0},
            {"id": 13, "origin_id": 1, "origin_slot": 0, "target_id": 2, "target_slot": 0},
        ],
    }
    return {
        "nodes": [
            {
                "id": 5,
                "type": "sg",
                "inputs": [{"name": "seed", "widget": {"name": "seed"}, "link": None}],
            },
            {
                "id": 6,
                "type": "SaveImage",
                "widgets_values": ["RF"],
                "inputs": [{"name": "images", "link": 20}],
            },
            {"id": 7, "type": "MarkdownNote", "widgets_values": ["notes"]},
        ],
        "links": [[20, 5, 0, 6, 0, "IMAGE"]],
        "definitions": {"subgraphs": [subgraph]},
    }


CLASSES = {
    "Loader": FakeNode({"name": (["a.safetensors", "b.safetensors"],)}),
    "Sampler": SAMPLER,
    "SaveImage": FakeNode({"images": ("IMAGE",), "filename_prefix": ("STRING",)}),
}


class ConversionTests(unittest.TestCase):
    def test_subgraphs_are_inlined_and_their_inputs_become_controls(self):
        workflow = wt.convert(document(), CLASSES)
        self.assertEqual(workflow.outputs, ["6"])
        self.assertEqual(workflow.prompt["6"]["inputs"]["images"], ["5:2", 0])
        self.assertEqual(
            workflow.prompt["5:2"]["inputs"],
            {"seed": 7, "steps": 20, "sampler_name": "euler", "model": ["5:1", 0]},
        )
        self.assertNotIn("7", workflow.prompt)
        self.assertEqual(
            [(c.name, c.node, c.widget, c.default) for c in workflow.controls],
            [("seed", "5:2", "seed", 7), ("model_name", "5:1", "name", "a.safetensors")],
        )
        bound = wt.bind(workflow, {"seed": 99, "model_name": "b.safetensors", "unknown": 1})
        self.assertEqual(bound["5:2"]["inputs"]["seed"], 99)
        self.assertEqual(bound["5:1"]["inputs"]["name"], "b.safetensors")
        self.assertEqual(workflow.prompt["5:2"]["inputs"]["seed"], 7)

    def test_advanced_save_nodes_run_as_a_plain_save_image(self):
        doc = document()
        save = next(node for node in doc["nodes"] if node["type"] == "SaveImage")
        save.update(type="SaveImageAdvanced", widgets_values=["RF", {"format": "png"}])
        classes = {**CLASSES, "SaveImageAdvanced": CLASSES["SaveImage"]}
        workflow = wt.convert(doc, classes)
        self.assertEqual(
            workflow.prompt["6"],
            {
                "class_type": "SaveImage",
                "inputs": {"images": ["5:2", 0], "filename_prefix": "ComfyUI"},
            },
        )

    def test_unknown_nodes_and_missing_outputs_are_reported(self):
        with self.assertRaisesRegex(wt.TemplateError, "not available"):
            wt.convert(document(), {k: v for k, v in CLASSES.items() if k != "Sampler"})
        with self.assertRaisesRegex(wt.TemplateError, "no image output"):
            wt.convert({"nodes": [{"id": 1, "type": "MarkdownNote"}], "links": []}, CLASSES)

    def test_switches_with_a_constant_choice_drop_the_unused_branch(self):
        prompt = {
            "1": {"class_type": "Loader", "inputs": {"name": "a"}},
            "2": {
                "class_type": "LoraLoader",
                "inputs": {"model": ["1", 0], "lora_name": "missing"},
            },
            "3": {"class_type": "PrimitiveBoolean", "inputs": {"value": False}},
            "4": {
                "class_type": "ComfySwitchNode",
                "inputs": {"switch": ["3", 0], "on_false": ["1", 0], "on_true": ["2", 0]},
            },
            "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0]}},
        }
        self.assertEqual(sorted(wt.prune(prompt, ["5"])), ["1", "5"])
        self.assertEqual(wt.prune(prompt, ["5"])["5"]["inputs"]["images"], ["1", 0])
        prompt["3"]["inputs"]["value"] = True
        self.assertEqual(sorted(wt.prune(prompt, ["5"])), ["1", "2", "5"])


CHECK = r"""
import asyncio, inspect, json, sys
sys.path.insert(0, sys.argv[1]); sys.argv = ["main.py", "--cpu"]
import comfy.options; comfy.options.enable_args_parsing()
import comfy.cli_args, nodes, execution
result = nodes.init_extra_nodes(init_custom_nodes=False)
if inspect.isawaitable(result): asyncio.run(result)
from ruinedfooocus.backends.comfy import workflow_templates as wt
counts = {"ok": 0, "invalid": [], "crash": []}
LOCAL = ("_name", "ckpt", "lora", ".safetensors", ".gguf", ".pth", "Invalid image file", "Invalid video file")
for path in sorted(wt.templates_root().glob("image_*.json")):
    try:
        workflow = wt.load(path)
    except wt.TemplateError:
        continue
    except Exception as error:
        counts["crash"].append(f"{path.stem}: {type(error).__name__}: {error}")
        continue
    prompt = wt.bind(workflow, {})
    valid, _, _, errors = asyncio.run(execution.validate_prompt("t", prompt, workflow.outputs))
    real = [e for d in (errors or {}).values() for e in d.get("errors", []) if not any(s in e.get("details", "") for s in LOCAL)]
    if valid or not real:
        counts["ok"] += 1
    else:
        counts["invalid"].append(path.stem)
print(json.dumps(counts))
"""


@unittest.skipIf(wt.templates_root() is None, "official template data is not installed")
class InstalledTemplateTests(unittest.TestCase):
    def test_installed_image_templates_convert_and_validate(self):
        environment = dict(
            os.environ, CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", PYTHONPATH=str(ROOT)
        )
        result = subprocess.run(
            [sys.executable, "-c", CHECK, str(COMFY_SOURCE)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
            cwd=ROOT,
            env=environment,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        counts = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(counts["crash"], [])
        total = counts["ok"] + len(counts["invalid"])
        # New templates that the converter cannot handle yet show up here first.
        self.assertGreaterEqual(counts["ok"], int(total * 0.85), counts["invalid"])


if __name__ == "__main__":
    unittest.main()
