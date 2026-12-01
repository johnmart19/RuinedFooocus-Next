"""Batches, forever runs and transparent output behave as the request says."""

from pathlib import Path
import unittest

from ruinedfooocus.features.generation import transparent_output

ROOT = Path(__file__).resolve().parents[1]


def source(path):
    return (ROOT / path).read_text(encoding="utf-8")


class BatchTests(unittest.TestCase):
    def test_every_image_of_a_batch_starts_from_the_requested_size(self):
        worker = source("ruinedfooocus/app/async_worker.py")
        loop = worker[worker.index("    for i in range(max(image_number, 1)):") :]
        loop = loop[: loop.index("with TimeIt(")]
        # Latent hires fix enlarges the size and drops the plan for the image it made.
        self.assertIn('gen_data["width"], gen_data["height"] = base_size', loop)
        self.assertIn("gen_data[SIZE_PLAN_KEY] = size_plan", loop)
        before = worker[: worker.index("    for i in range(max(image_number, 1)):")]
        self.assertIn('base_size = gen_data["width"], gen_data["height"]', before)

    def test_generate_forever_stops_after_a_failure(self):
        worker = source("ruinedfooocus/app/async_worker.py")
        failure = worker[worker.index("except Exception as iex:") :]
        failure = failure[: failure.index("if not stop_batch:")]
        # Preparation replaces gen_data, so the flag also goes on the incoming request.
        self.assertIn(
            'gen_data["_generation_failed"] = request["_generation_failed"] = True', failure
        )
        start = worker[worker.index("def _process(gen_data):") :]
        self.assertIn("    request = gen_data\n", start[:300])
        forever = worker[worker.index("            while True:\n                reset_preview()") :]
        forever = forever[: forever.index("# Prepend preview-grid")]
        self.assertIn(
            'if gen_data.pop("_generation_failed", False):\n                    break', forever
        )
        self.assertIn('tmp_data.pop("_generation_failed", False)', forever)

    def test_amd_fsr_input_upscaling_uses_the_selected_factor(self):
        from ruinedfooocus.features.generation.automatic_upscale import resolve

        self.assertEqual(resolve("4× AMD FSR 1"), ("amd-fsr:fsr1", 4))
        self.assertEqual(resolve("amd-fsr:fsr1"), ("amd-fsr:fsr1", 2))
        upscale = source("ruinedfooocus/features/image_processing/upscale_pipeline.py")
        branch = upscale[upscale.index("if fsr_version is not None:") :]
        branch = branch[: branch.index("else:")]
        self.assertIn('resolve(gen_data.get("automatic_upscale"))', branch)
        self.assertIn("int(input_image.shape[2]) * factor", branch)
        self.assertNotIn("* 2", branch)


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
        worker = source("ruinedfooocus/app/async_worker.py")
        self.assertIn("cuts_out = sampling and transparent_output.applies(gen_data)", worker)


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
        capture = source("ruinedfooocus/features/generation/image_preparation.py")
        # Input upscaling, automatic upscaling and the hires upscaler are all checked.
        self.assertEqual(capture.count("_check_fsr(fsr_version_for("), 3)

    def test_an_edit_that_keeps_its_sources_shape_drops_the_target_plan(self):
        pipeline = source("ruinedfooocus/features/generation/image_pipeline.py")
        restore = pipeline[pipeline.index("            elif pid_model:") :]
        self.assertLess(
            restore.index("gen_data.pop(SIZE_PLAN_KEY, None)"), restore.index("reference_tensor(")
        )
        scaled = pipeline[: pipeline.index('megapixels = float(gen_data["width"])')]
        self.assertIn("gen_data.pop(SIZE_PLAN_KEY, None)", scaled[-700:])


class CheckpointMessageTests(unittest.TestCase):
    def test_an_unverified_pickle_checkpoint_says_how_to_verify_it(self):
        components = source("ruinedfooocus/features/models/image_components.py")
        refusal = components[
            components.index("        if checkpoint.suffix.lower() in NATIVE_TORCH") :
        ]
        refusal = refusal[: refusal.index("names = list(tensors or {})")]
        self.assertIn("NATIVE_TORCH_SUFFIXES", refusal)
        self.assertIn("Checkpoint tools and Inspect", refusal)
        # Other unreadable files keep the general message.
        self.assertIn("Component inspection supports safetensors", refusal)


if __name__ == "__main__":
    unittest.main()
