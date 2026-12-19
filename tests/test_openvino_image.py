import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.comfy.openvino_image import NODE, accelerated_prompt, retry_on_cpu
from ruinedfooocus.packaging.backend_preferences import openvino_selected, torch_switch_decision


class OpenVINOImageTests(unittest.TestCase):
    def test_static_denoiser_reuses_shape_and_rejects_invalid_predictions(self):
        import torch
        from ruinedfooocus.backends.comfy import openvino_static

        mm = SimpleNamespace(throw_exception_if_processing_interrupted=lambda: None)
        modules = {"comfy": SimpleNamespace(model_management=mm), "comfy.model_management": mm}

        def forward(x, timesteps, context, fps=None, transformer_options=None, **kwargs):
            raise AssertionError("PyTorch must not run")

        class Executor:
            class_obj = SimpleNamespace(_forward=forward)

            def __call__(self, *args, **kwargs):
                return "pytorch"

        executor = Executor()
        denoise = openvino_static._Denoiser("a.safetensors", "Anima")
        x = torch.randn(2, 16, 1, 4, 4)
        t = torch.tensor([0.5])
        context = torch.randn(2, 5, 8)
        with patch.dict("sys.modules", modules), patch.object(openvino_static, "_compile") as build:
            gpu = build.return_value
            gpu.get_property.return_value = ["GPU.0"]
            gpu.side_effect = lambda inputs: [inputs[0] + inputs[1].item()]
            self.assertTrue(torch.allclose(denoise(executor, x, t, context), x + 0.5))
            denoise(executor, x[:1], t, context[:1])
            self.assertEqual(build.call_count, 1)
            path, family, sample, scalars, loras = build.call_args.args
            self.assertEqual((path, family, scalars, loras), ("a.safetensors", "Anima", {}, ()))
            self.assertEqual(
                [tuple(v.shape) for _, v in sample], [(1, 16, 1, 4, 4), (1,), (1, 5, 8)]
            )
            self.assertEqual(gpu.call_count, 3)
            denoise(executor, x, t, context[:, :3])
            self.assertEqual(build.call_count, 2)
            gpu.side_effect = lambda inputs: [inputs[0] * float("nan")]
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                denoise(executor, x, t, context)
            self.assertIsNone(denoise.compiled)
            # A call the saved model cannot take (here a patched transformer) runs in
            # PyTorch; with merged LoRAs RF's own copy is unpatched, so it fails and
            # the runner redoes the job on CPU.
            patched = {"transformer_options": {"patches": {"post_input": [print]}}}
            self.assertEqual(denoise(executor, x, t, context, **patched), "pytorch")
            merged = openvino_static._Denoiser("a.safetensors", "Anima", [("t.safetensors", 1.0)])
            with self.assertRaisesRegex(RuntimeError, "LoRAs"):
                merged(executor, x, t, context, **patched)

    def test_call_spec_keeps_scalars_and_refuses_control(self):
        import torch
        from ruinedfooocus.backends.comfy.openvino_static import call_spec

        def lumina(
            x, timesteps, context, num_tokens, attention_mask=None, transformer_options=None
        ):
            pass

        x, t, context = torch.zeros(1, 16, 8, 8), torch.zeros(1), torch.zeros(1, 7, 4)
        tensors, scalars = call_spec(lumina, (x, t, context, 7), {"transformer_options": {}})
        self.assertEqual([name for name, _ in tensors], ["x", "timesteps", "context"])
        self.assertEqual(scalars, {"num_tokens": 7})

        def sdxl(x, timesteps=None, context=None, y=None, control=None, transformer_options=None):
            pass

        self.assertIsNone(call_spec(sdxl, (x, t, context), {"control": {"output": [x]}}))
        tensors, _ = call_spec(sdxl, (x, t, context), {"y": torch.zeros(1, 2816)})
        self.assertEqual([name for name, _ in tensors], ["x", "timesteps", "context", "y"])

    def test_saved_denoisers_keep_the_most_recently_used(self):
        import os
        import tempfile
        from pathlib import Path

        from ruinedfooocus.backends.comfy import openvino_static

        with tempfile.TemporaryDirectory() as root:
            names = ["old", "older", "recent", "tmp-export", "current"]
            for age, name in enumerate(reversed(names)):
                (Path(root) / name).mkdir()
                os.utime(Path(root) / name, (1000 - age, 1000 - age))
            openvino_static._prune(Path(root) / "older")
            # The entry in use and one other survive; an export in progress is never touched.
            self.assertEqual(sorted(os.listdir(root)), ["current", "older", "tmp-export"])
            # A folder that lost its model files (only compiled kernels left) is not
            # ready, so the next run prepares it again instead of failing to load it.
            broken = Path(root) / "current"
            (broken / "kernels").mkdir()
            self.assertFalse(openvino_static.ready(broken))
            (broken / "model.xml").write_text("<net/>")
            (broken / "model.bin").write_bytes(b"")
            self.assertTrue(openvino_static.ready(broken))

    def test_compiler_log_moves_from_the_app_folder_into_the_saved_model(self):
        import os
        import tempfile
        import time
        from pathlib import Path

        from ruinedfooocus.backends.comfy import openvino_static

        with tempfile.TemporaryDirectory() as root:
            app, saved = Path(root) / "app", Path(root) / "saved"
            app.mkdir()
            saved.mkdir()
            previous = os.getcwd()
            os.chdir(app)
            try:
                old = app / openvino_static.COMPILER_LOG
                old.write_text("from an earlier run")
                os.utime(old, (1000, 1000))
                openvino_static._keep_compiler_log(saved, since=time.time())
                self.assertTrue(old.exists())  # not this compile's: left alone
                old.write_text("this compile")
                openvino_static._keep_compiler_log(saved, since=time.time() - 60)
                self.assertFalse(old.exists())
                self.assertEqual((saved / openvino_static.COMPILER_LOG).read_text(), "this compile")
            finally:
                os.chdir(previous)

    def test_static_anima_uses_only_direct_unmodified_weights(self):
        from ruinedfooocus.backends.comfy.openvino_image import CHECKPOINT_NODE
        from ruinedfooocus.backends.comfy.openvino_image import STATIC_NODE as ANIMA_NODE
        from ruinedfooocus.features.generation import comfy_templates

        prompt = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "a.safetensors"}},
            "2": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}},
        }
        folders = SimpleNamespace(get_full_path=lambda folder, name: name)
        with (
            patch.dict("sys.modules", folder_paths=folders),
            patch.object(comfy_templates, "native_class", return_value="Anima") as detect,
            patch(
                "ruinedfooocus.features.models.model_identity.cached_safetensors_header",
                return_value={"weight": {"dtype": "BF16"}},
            ) as header,
        ):
            graph, handled = accelerated_prompt(prompt)
            self.assertEqual(graph["3"]["class_type"], ANIMA_NODE)
            self.assertEqual(
                graph["3"]["inputs"], {"folder": "checkpoints", "name": "a.safetensors"}
            )
            self.assertEqual(handled, {"2", "3"})
            self.assertEqual(prompt["2"]["inputs"]["model"], ["1", 0])
            # The checkpoint's own denoiser is no longer used: it loads only CLIP and VAE.
            self.assertEqual(graph["1"]["class_type"], CHECKPOINT_NODE)
            self.assertEqual(prompt["1"]["class_type"], "CheckpointLoaderSimple")
            detect.return_value = "Flux"
            self.assertEqual(accelerated_prompt(prompt)[0]["3"]["class_type"], NODE)
            detect.return_value = "Anima"
            header.return_value = {"weight": {"dtype": "F32"}}
            self.assertEqual(accelerated_prompt(prompt)[0]["3"]["class_type"], NODE)
            header.return_value = {"weight": {"dtype": "BF16"}}
            prompt["1"] = {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": "a.safetensors", "weight_dtype": "default"},
            }
            self.assertEqual(accelerated_prompt(prompt)[0]["3"]["class_type"], ANIMA_NODE)
            prompt["1"]["inputs"]["weight_dtype"] = "fp8_e4m3fn"
            self.assertEqual(accelerated_prompt(prompt)[0]["3"]["class_type"], NODE)
            prompt["1"] = {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["0", 0]}}
            self.assertEqual(accelerated_prompt(prompt)[0]["3"]["class_type"], NODE)

    def test_traceable_rotation_matches_comfy_kitchen(self):
        import torch
        from ruinedfooocus.backends.comfy.openvino_export import traceable_rms_rope_split_half

        def eager(x, freqs, scale):
            # comfy_kitchen's eager rms_rope_split_half (diagonal + in-place updates),
            # written out here: importing comfy_kitchen loads torch._dynamo, which the
            # isolated CPU test runner cannot load.
            t = torch.nn.functional.rms_norm(x, (x.shape[-1],), weight=scale, eps=1e-6)
            diagonal = freqs.diagonal(dim1=-2, dim2=-1).movedim(-1, -2)
            out = t.unflatten(-1, (2, -1)) * diagonal
            half = x.shape[-1] // 2
            out[..., 0, :].addcmul_(t[..., half:], freqs[..., 0, 1])
            out[..., 1, :].addcmul_(t[..., :half], freqs[..., 1, 0])
            return out.reshape(x.shape)

        q, k = torch.randn(2, 1, 4, 8, 16)
        freqs, q_scale, k_scale = torch.randn(1, 4, 1, 8, 2, 2), torch.randn(16), torch.randn(16)
        actual = traceable_rms_rope_split_half(q, k, freqs, q_scale, k_scale)
        expected = (eager(q, freqs, q_scale), eager(k, freqs, k_scale))
        # torch.allclose, not torch.testing.assert_close: the latter imports
        # torch.distributed, which the isolated CPU test runner cannot load.
        for a, b in zip(actual, expected, strict=True):
            self.assertTrue(torch.allclose(a, b, rtol=1e-5, atol=1e-5))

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
