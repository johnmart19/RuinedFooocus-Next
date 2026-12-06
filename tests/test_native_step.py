"""ComfyUI's per-node cleanup runs after every job and before a model is replaced.

The native modules are stand-ins; these checks do not allocate GPU memory. The
leak they guard against was measured on a GPU (see native_step.py).
"""

from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import native_step

ROOT = Path(__file__).resolve().parents[1]


class NativeStepTests(unittest.TestCase):
    def modules(self, enabled, calls):
        return {
            "comfy.memory_management": NS(aimdo_enabled=enabled),
            "comfy.model_management": NS(reset_cast_buffers=lambda: calls.append("reset")),
            "comfy.model_prefetch": NS(cleanup_prefetch_queues=lambda: calls.append("prefetch")),
            "comfy_aimdo.model_vbar": NS(
                vbars_reset_watermark_limits=lambda: calls.append("watermarks")
            ),
        }

    def test_upstream_order_with_dynamic_vram_and_nothing_without_it(self):
        calls = []
        stand_ins = self.modules(True, calls)
        with patch.dict(sys.modules, stand_ins):
            # `import a.b as c` resolves through the parent package attribute.
            with (
                patch.dict(
                    sys.modules,
                    {
                        "comfy": NS(
                            **{
                                k.split(".")[1]: v
                                for k, v in stand_ins.items()
                                if k.startswith("comfy.")
                            }
                        )
                    },
                ),
                patch.dict(
                    sys.modules, {"comfy_aimdo": NS(model_vbar=stand_ins["comfy_aimdo.model_vbar"])}
                ),
            ):
                self.assertTrue(native_step.end_native_step())
        # Same order as ComfyUI's execution.py after each node.
        self.assertEqual(calls, ["prefetch", "reset", "watermarks"])
        calls.clear()
        disabled = self.modules(False, calls)
        with (
            patch.dict(sys.modules, disabled),
            patch.dict(
                sys.modules, {"comfy": NS(memory_management=disabled["comfy.memory_management"])}
            ),
        ):
            self.assertFalse(native_step.end_native_step())
        self.assertEqual(calls, [])

    def test_model_replacement_clears_the_reference_before_collecting(self):
        from ruinedfooocus.features.generation import image_model_lifecycle

        order = []
        memory = NS(
            cleanup_models=lambda: order.append("cleanup_models"),
            soft_empty_cache=lambda: order.append("soft_empty_cache"),
        )
        with (
            patch.object(native_step, "end_native_step", lambda: order.append("end_native_step")),
            patch("gc.collect", lambda generation=2: order.append("gc")),
        ):
            image_model_lifecycle.collect_image_models(memory)
        self.assertEqual(order, ["end_native_step", "gc", "cleanup_models", "soft_empty_cache"])

    def test_every_worker_job_ends_with_the_cleanup(self):
        from concurrent.futures import CancelledError
        from contextlib import nullcontext
        import threading
        from unittest.mock import Mock

        from ui_test_helpers import function_from

        class Stop(BaseException):
            pass

        order = []
        memory = Mock(InterruptProcessingException=InterruptedError)

        def job(task_id, task):
            item = NS(
                task_id=task_id,
                check=lambda: None,
                external=None,
                terminal=True,
                state={},
                cancelled=threading.Event(),
            )
            return item, task

        succeeding = NS(
            operation=NS(compute_required=False),
            run=lambda task_id: order.append(("ran", task_id)),
        )
        queue = [
            job(1, {"task_type": "external_api", "task_id": 1, "_api_job": succeeding}),
            job(2, {"task_type": "not a task", "task_id": 2}),
        ]

        def take():
            if not queue:
                raise Stop
            return queue.pop(0)

        scope = dict(
            shared=NS(state={}),
            registry=NS(take=take, finish=Mock(), publish=Mock()),
            job_scope=lambda item: nullcontext(),
            validate_editor_data=lambda task: None,
            model_management=memory,
            CancelledError=CancelledError,
            discard_editor_result=Mock(),
            add_result=lambda task_id, kind, value: order.append((kind, task_id)),
            describe_error=str,
            traceback=NS(print_exc=lambda: None),
            cleanup_interrupt=lambda item: order.append(("cleanup", item.task_id)),
            api_jobs={},
        )
        worker = function_from("ruinedfooocus/app/async_worker.py", "worker", scope)
        import torch

        probe = AssertionError("the worker must not probe CUDA devices")
        with (
            patch.object(native_step, "end_native_step", lambda: order.append(("end step",))),
            patch.object(torch.cuda, "is_available", side_effect=probe),
            patch.object(torch.cuda, "device_count", side_effect=probe),
            self.assertRaises(Stop),
        ):
            worker()
        # Models stay loaded between jobs; only the owner of a change evicts them.
        memory.soft_empty_cache.assert_not_called()
        memory.unload_all_models.assert_not_called()
        # A job that succeeded and one that failed both end with the per-node cleanup.
        self.assertEqual(
            order,
            [
                ("ran", 1),
                ("cleanup", 1),
                ("end step",),
                ("error", 2),
                ("results", 2),
                ("cleanup", 2),
                ("end step",),
            ],
        )

    def test_release_native_runs_cleanup_before_unloading_models(self):
        from ruinedfooocus.app import resource_lifecycle

        order = []
        memory = NS(
            unload_all_models=lambda: order.append("unload_all_models"),
            soft_empty_cache=lambda: order.append("soft_empty_cache"),
        )
        with (
            patch.dict(sys.modules, {"comfy.model_management": memory}),
            patch.object(native_step, "end_native_step", lambda: order.append("end_native_step")),
        ):
            resource_lifecycle._release_native()
        self.assertEqual(order, ["end_native_step", "unload_all_models", "soft_empty_cache"])

    def test_vae_decode_oom_retry_runs_cleanup_before_unloading_unet(self):
        from ruinedfooocus.backends.comfy import vae_decode

        order = []
        attempts = [0]

        class OOMError(RuntimeError):
            pass

        class FakeVAEDecode:
            def decode(self, vae, samples):
                attempts[0] += 1
                if attempts[0] == 1:
                    raise OOMError("out of memory")
                return ("decoded",)

        memory = NS(
            raise_non_oom=lambda error: None,
            unload_model_and_clones=lambda unet: order.append(("unload", unet)),
            soft_empty_cache=lambda: order.append("soft_empty_cache"),
        )
        fake_nodes = NS(VAEDecode=FakeVAEDecode, VAEDecodeTiled=FakeVAEDecode)
        models = NS(
            unet="unet-model",
            vae=NS(device=NS(type="cpu")),
        )
        samples = {"samples": NS(is_nested=False, ndim=4)}
        with (
            patch.dict(
                sys.modules,
                {
                    "comfy": NS(model_management=memory),
                    "comfy.model_management": memory,
                    "nodes": fake_nodes,
                },
            ),
            patch.object(native_step, "end_native_step", lambda: order.append("end_native_step")),
        ):
            result = vae_decode.decode_image_vae(models, samples)
        self.assertEqual(result, "decoded")
        self.assertEqual(order, ["end_native_step", ("unload", "unet-model"), "soft_empty_cache"])

    def test_reset_image_models_clears_powerup_and_depth_caches(self):
        from ruinedfooocus.features.generation import image_model_lifecycle

        owner = NS(
            depth_model="da3",
            depth_model_signature=("sig", "fp16"),
            depth_model_name="depth_anything_3_base.safetensors",
            _lotus_depth=("sig", "lotus", "vae"),
            native_model_patch_cache=("id", ("patch", "vision")),
        )
        image_model_lifecycle.reset_image_models(owner)
        for attr in (
            "depth_model",
            "depth_model_signature",
            "depth_model_name",
            "_lotus_depth",
            "native_model_patch_cache",
        ):
            self.assertIsNone(getattr(owner, attr))


if __name__ == "__main__":
    unittest.main()
