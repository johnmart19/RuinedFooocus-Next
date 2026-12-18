import unittest
from types import SimpleNamespace

from ruinedfooocus.backends.comfy.openvino_image import NODE, accelerated_prompt, retry_on_cpu
from ruinedfooocus.packaging.backend_preferences import openvino_selected, torch_switch_decision


class OpenVINOImageTests(unittest.TestCase):
    def test_switch_linked_sampling_reads_the_default_branch(self):
        from ruinedfooocus.features.generation.comfy_templates import roles

        flow = SimpleNamespace(
            controls=[],
            outputs=["4"],
            prompt={
                "1": {"class_type": "PrimitiveInt", "inputs": {"value": 30}},
                "2": {"class_type": "PrimitiveInt", "inputs": {"value": 8}},
                "3": {
                    "class_type": "ComfySwitchNode",
                    "inputs": {"switch": False, "on_false": ["1", 0], "on_true": ["2", 0]},
                },
                "4": {"class_type": "KSampler", "inputs": {"steps": ["3", 0]}},
            },
        )
        # Any template's switch-linked sampling (a Turbo/Lightning toggle) reads the
        # default branch, as ComfyUI runs it.
        self.assertNotIn("steps", roles(flow, linked_sampling=False))
        steps = roles(flow)["steps"]
        self.assertEqual((steps.node, steps.widget, steps.default), ("4", "steps", 30))

    def test_template_keeps_the_sampler_and_original_model_link(self):
        original = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima.safetensors"}},
            "2": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512}},
            "3": {
                "class_type": "KSampler",
                "inputs": {"model": ["1", 0], "latent_image": ["2", 0]},
            },
        }
        graph, handled = accelerated_prompt(original)
        self.assertEqual(graph["4"], {"class_type": NODE, "inputs": {"model": ["1", 0]}})
        self.assertEqual(graph["3"]["inputs"]["model"], ["4", 0])
        self.assertEqual(graph["3"]["inputs"]["latent_image"], ["2", 0])
        self.assertEqual(original["3"]["inputs"]["model"], ["1", 0])
        self.assertEqual(handled, {"3", "4"})
        # Image-to-image and edits are accelerated too (any model, any latent).
        original["2"]["class_type"] = "VAEEncode"
        self.assertIsNotNone(accelerated_prompt(original))
        self.assertIsNone(accelerated_prompt({"1": original["1"]}))

    def test_every_sampler_and_guider_gets_its_model_compiled_once(self):
        prompt = {
            "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "high.safetensors"}},
            "2": {"class_type": "UNETLoader", "inputs": {"unet_name": "low.safetensors"}},
            "3": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["1", 0]}},
            "4": {"class_type": "KSamplerAdvanced", "inputs": {"model": ["2", 0]}},
            "5": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0]}},
        }
        graph, handled = accelerated_prompt(prompt)
        wrappers = {k: v for k, v in graph.items() if v["class_type"] == NODE}
        self.assertEqual(sorted(w["inputs"]["model"][0] for w in wrappers.values()), ["1", "2"])
        self.assertEqual(graph["3"]["inputs"]["model"], graph["5"]["inputs"]["model"])
        self.assertEqual(handled, {"3", "4", "5", *wrappers})

    def test_cancellation_and_unrelated_failures_do_not_retry(self):
        result = SimpleNamespace(success=False, status_messages=[])
        for event, node, retry in (
            ("execution_error", "4", True),
            ("execution_error", "7", False),
            ("execution_interrupted", "4", False),
        ):
            result.status_messages = [(event, {"node_id": node})]
            self.assertEqual(retry_on_cpu(result, {"4"}), retry)

    def test_openvino_leaves_torch_switching_and_respects_cpu_override(self):
        settings = {"image_backend": "openvino"}
        args = SimpleNamespace(_user_torch_platform=None, _compute_status={"cli": []})
        self.assertTrue(openvino_selected(args, settings))
        self.assertFalse(openvino_selected(args, settings | {"cpu_everywhere": True}))
        args._compute_status["cli"].append("--cpu")
        self.assertFalse(openvino_selected(args, settings))
        self.assertEqual(
            torch_switch_decision(settings, "cuda", reinstall_pending=True)["action"], "none"
        )
