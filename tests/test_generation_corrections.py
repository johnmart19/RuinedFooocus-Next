"""Batches, forever runs and transparent output behave as the request says."""

from pathlib import Path
import unittest

from ruinedfooocus.features.generation import transparent_output

ROOT = Path(__file__).resolve().parents[1]


class BatchTests(unittest.TestCase):
    # Batch sizes and Generate Forever run in test_worker_batch_behaviour.py.

    def test_amd_fsr_input_upscaling_uses_the_selected_factor(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        import numpy as np
        import torch
        from PIL import Image

        from ruinedfooocus.features.generation.automatic_upscale import resolve
        from test_model_cache import method

        self.assertEqual(resolve("4× AMD FSR 1"), ("amd-fsr:fsr1", 4))
        self.assertEqual(resolve("amd-fsr:fsr1"), ("amd-fsr:fsr1", 2))
        process = method(
            "ruinedfooocus/features/image_processing/upscale_pipeline.py",
            "process",
            dict(
                worker=Mock(),
                controlnet=SimpleNamespace(get_settings=lambda data: {"upscaler": "amd-fsr:fsr1"}),
                torch=torch,
                np=np,
            ),
        )
        upscale = Mock(side_effect=lambda version, image, width, height, **_: (width, height))
        with (
            patch("ruinedfooocus.features.image_processing.amd_fsr.upscale", upscale),
            patch(
                "ruinedfooocus.features.image_processing.native_image_formats.pipeline_images",
                side_effect=lambda decoded, data: decoded,
            ),
        ):
            for selection, factor in (("4× AMD FSR 1", 4), ("2× AMD FSR 1", 2), ("Off", 2)):
                with self.subTest(selection=selection):
                    data = dict(
                        input_image=Image.new("RGB", (16, 8)),
                        task_id=1,
                        automatic_upscale=selection,
                    )
                    self.assertEqual(process(SimpleNamespace(), data), (16 * factor, 8 * factor))
                    self.assertEqual(upscale.call_args.args[0], "fsr1")


class TransparentRequestTests(unittest.TestCase):
    def test_a_prompt_batch_asks_when_any_entry_asks(self):
        asks = transparent_output.requested
        self.assertTrue(asks({"prompt": ["a cat", "a dog, transparent background"]}))
        self.assertFalse(asks({"prompt": ["a cat", "a dog"]}))
        self.assertFalse(asks({"prompt": []}))

    def test_output_that_cannot_carry_alpha_is_left_as_generated(self):
        data = {"prompt": "x, transparent background", "rembg_native_model": ""}
        self.assertTrue(transparent_output.applies(data))
        self.assertFalse(transparent_output.applies(dict(data, output_format="avif")))
        self.assertFalse(transparent_output.applies({"prompt": "x"}))

    def test_an_engine_that_did_not_prepare_the_model_does_not_cut_out(self):
        from ruinedfooocus.features.generation.image_preparation import KEY, ImageAssets

        class Artifact:
            def __init__(self, role):
                self.role = role

        data = {"prompt": "x, transparent background", "rembg_native_model": "birefnet.safetensors"}
        with_model = ImageAssets((Artifact("checkpoints"), Artifact("background-removal")), False)
        without = ImageAssets((Artifact("checkpoints"),), False)
        self.assertTrue(transparent_output.applies(dict(data, **{KEY: with_model})))
        # The prompt is then not rewritten either: the image is what the user typed.
        self.assertFalse(transparent_output.applies(dict(data, **{KEY: without})))
        self.assertTrue(transparent_output.applies(data))


class EarlyRefusalTests(unittest.TestCase):
    def test_amd_fsr_that_cannot_run_is_refused_before_sampling(self):
        from unittest.mock import patch

        from ruinedfooocus.backends.amd_fsr import runtime
        from ruinedfooocus.features.image_processing import amd_fsr, amd_fsr4

        with self.assertRaisesRegex(ValueError, "unavailable in CPU mode"):
            amd_fsr.check_runtime("fsr4", cpu=True)
        amd_fsr.check_runtime("fsr1", cpu=True)  # FSR 1 runs anywhere.
        with (
            patch.object(amd_fsr4, "unavailable_reason", return_value="missing"),
            patch.object(runtime, "acquisition_blocker", return_value="Offline mode."),
            self.assertRaisesRegex(ValueError, "Offline mode. FSR 1 needs no runtime."),
        ):
            amd_fsr.check_runtime("fsr3", cpu=False)
        with patch.object(amd_fsr4, "unavailable_reason", return_value=None):
            amd_fsr.check_runtime("fsr2", cpu=False)

    def test_every_fsr_route_is_refused_at_capture(self):
        from unittest.mock import Mock, patch

        from PIL import Image

        from ruinedfooocus.features.image_processing import amd_fsr
        import test_worker_batch_behaviour as worker

        import sys
        from types import SimpleNamespace

        harness = worker.WorkerBatchBehaviourTests(methodName="run")
        harness.setUp()
        self.addCleanup(harness.doCleanups)
        # A GPU launch, whichever arguments an earlier test left loaded.
        gpu = SimpleNamespace(args=SimpleNamespace(_compute_status={}))
        self.enterContext(patch.dict(sys.modules, {"ruinedfooocus.app.arguments": gpu}))
        routes = {
            "automatic upscale": dict(automatic_upscale="2× AMD FSR 1"),
            "hires upscaler": dict(hires_enabled=True, hires_upscaler="2× AMD FSR 1"),
            "input upscaling": dict(
                controlnet={"type": "upscale", "upscaler": "amd-fsr:fsr1"},
                input_image=Image.new("RGB", (8, 8)),
            ),
        }
        for route, changes in routes.items():
            with self.subTest(route=route):
                refuse = Mock(side_effect=ValueError("FSR cannot run here"))
                with patch.object(amd_fsr, "check_runtime", refuse):
                    with self.assertRaisesRegex(ValueError, "FSR cannot run here"):
                        harness.request(image_number=1, **changes)
                allow = Mock()
                with patch.object(amd_fsr, "check_runtime", allow):
                    harness.request(image_number=1, **changes)
                allow.assert_called_once_with("fsr1", cpu=False)

    def test_an_edit_that_keeps_its_sources_shape_drops_the_target_plan(self):
        import ast
        from types import SimpleNamespace

        from PIL import Image
        import torch

        from ruinedfooocus.features.generation.size_plan import KEY, SizePlan
        from ruinedfooocus.features.image_editing.image_geometry import prepare_reference

        path = ROOT / "ruinedfooocus/features/generation/image_pipeline.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        process = next(
            n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "process"
        )
        block = next(
            n
            for n in ast.walk(process)
            if isinstance(n, ast.If) and ast.unparse(n.test) == "input_image"
        )
        code = compile(ast.Module(body=[block], type_ignores=[]), str(path), "exec")

        def run(**flags):
            plan = SizePlan.create((64, 64), 2, alignment=8)
            gen_data = {"width": 64, "height": 64, KEY: plan}
            scope = (
                dict(
                    size_plan=plan,
                    SizePlan=SizePlan,
                    architecture="SDXL",
                    gen_data=gen_data,
                    input_image=Image.new("RGB", (48, 32)),
                    cascade_model=False,
                    pid_model=False,
                    sd4x_model=False,
                    ordered_recipe=None,
                    image_edit=False,
                    refiner_model=False,
                    hidream_edit=False,
                    instruct_model=False,
                    guided_edit=False,
                    control_type="",
                    guidance={"image_resize_mode": "preserve"},
                    cascade_latents=None,
                    prepare_reference=prepare_reference,
                    reference_tensor=lambda image: torch.zeros(1, image.height, image.width, 3),
                    ImageOps=__import__("PIL.ImageOps", fromlist=["ImageOps"]),
                    np=__import__("numpy"),
                    torch=torch,
                    SIZE_PLAN_KEY=KEY,
                    ImageScaleToTotalPixels=lambda: SimpleNamespace(
                        execute=lambda image, **_: (image,)
                    ),
                )
                | flags
            )
            exec(code, scope)
            return gen_data

        # PiD keeps its source's geometry; an area-scaled source keeps its own shape.
        self.assertNotIn(KEY, run(pid_model=True))
        self.assertNotIn(KEY, run())
        # A framed edit fits the requested canvas, so its plan stays.
        self.assertIn(KEY, run(image_edit=True))


class CheckpointMessageTests(unittest.TestCase):
    def test_an_unverified_pickle_checkpoint_says_how_to_verify_it(self):
        import tempfile
        from types import SimpleNamespace

        from ruinedfooocus.features.models.image_components import inventory

        with tempfile.TemporaryDirectory() as folder:
            paths = SimpleNamespace(
                model_paths={"cache_path": Path(folder)}, get_model_folders=lambda _: []
            )
            for name, message in (
                ("model.ckpt", "Checkpoint tools and Inspect"),
                ("model.bin", "Checkpoint tools and Inspect"),
                # Other unreadable files keep the general message.
                ("model.onnx", "Component inspection supports safetensors"),
            ):
                with self.subTest(name=name):
                    path = Path(folder) / name
                    path.write_bytes(b"not a safetensors header")
                    with self.assertRaisesRegex(ValueError, message):
                        inventory(path, "SDXL", {}, paths)


if __name__ == "__main__":
    unittest.main()
