"""The real worker loop restores each batch image's size and stops Forever on failure."""

from pathlib import Path
import unittest
from unittest.mock import Mock

import test_image_worker_prompt_batches as fixture


class WorkerBatchBehaviourTests(unittest.TestCase):
    def setUp(self):
        self.harness = fixture.WorkerPromptBatchTests(methodName="run")
        self.harness.setUp()
        self.addCleanup(self.harness.doCleanups)
        self.scope = self.harness.scope

    def request(self, **changes):
        values = dict(
            task_type="process",
            task_id=1,
            base_model_name=self.harness.checkpoint.name,
            base_model_hash="inert checkpoint hash",
            prompt="a fox",
            negative="",
            loras=[],
            style_selection=[],
            performance_selection="Own settings",
            custom_steps=4,
            cfg=3.5,
            sampler_name="euler",
            scheduler="normal",
            clip_skip=1,
            aspect_ratios_selection="Custom...",
            custom_width=64,
            custom_height=64,
            image_number=2,
            image_total=2,
            seed=17,
            controlnet={},
            automatic_upscale="Off",
            generate_forever=False,
            silent=True,
        )
        return self.scope["capture_image_data"](values | changes)

    def pipeline(self, process):
        owner = Mock(pipeline_type=["sdxl"])
        owner.parse_gen_data = lambda data: data
        owner.process = Mock(side_effect=process)
        self.scope["pipelines"] = Mock(update=Mock(return_value=owner))
        return owner

    def test_every_image_of_a_batch_starts_from_the_requested_size(self):
        from ruinedfooocus.features.generation.size_plan import KEY, SizePlan

        seen = []

        def process(*, gen_data, callback):
            seen.append((gen_data["width"], gen_data["height"], KEY in gen_data))
            # Latent hires fix enlarges the size and drops the plan for its own image.
            gen_data["width"], gen_data["height"] = 128, 128
            gen_data.pop(KEY, None)
            return []

        self.pipeline(process)
        for planned in (False, True):
            with self.subTest(planned=planned):
                seen.clear()
                request = self.request()
                if planned:
                    request[KEY] = SizePlan.create((64, 64), 2, alignment=8)
                self.scope["process"](request)
                # The second image starts exactly as the first: requested size, same plan.
                self.assertEqual(len(seen), 2)
                # A 2x plan for 64x64 samples its 32x32 content.
                self.assertEqual(seen[0], (32, 32, True) if planned else (64, 64, False))
                self.assertEqual(seen[1], seen[0])

    def test_a_failing_parse_stops_the_job_before_sampling(self):
        owner = self.pipeline(lambda **kw: [])
        owner.parse_gen_data = Mock(side_effect=ValueError("bad utility request"))
        try:
            self.scope["process"](self.request(image_number=1))
        except ValueError as error:
            self.assertIn("bad utility request", str(error))
        owner.parse_gen_data.assert_called_once()
        owner.process.assert_not_called()

    def test_a_pipeline_without_parse_gen_data_still_samples(self):
        owner = self.pipeline(lambda **kw: [])
        del owner.parse_gen_data
        self.scope["process"](self.request(image_number=1))
        owner.process.assert_called_once()

    def test_generate_forever_stops_after_a_failure(self):
        calls = []

        def process(*, gen_data, callback):
            calls.append(gen_data["seed"])
            if len(calls) > 3:
                raise SystemExit("Generate Forever kept running after a failure")
            raise RuntimeError("sampling failed")

        self.pipeline(process)
        for prompt in ("a fox", ["a fox", "a cat"]):
            with self.subTest(prompt=prompt):
                calls.clear()
                self.scope["process"](
                    self.request(prompt=prompt, generate_forever=True, image_number=1)
                )
                self.assertEqual(len(calls), 1)

    def test_generate_forever_keeps_going_while_images_succeed(self):
        calls = []

        def process(*, gen_data, callback):
            calls.append(gen_data["seed"])
            if len(calls) == 3:
                self.harness.shared.state["interrupted"] = True
            return []

        self.pipeline(process)
        self.scope["process"](self.request(generate_forever=True, image_number=1))
        self.assertEqual(len(calls), 3)

    def test_transparency_prepares_the_remover_rewrites_the_prompt_and_cuts_out(self):
        from unittest.mock import patch

        from ruinedfooocus.features.generation import transparent_output
        from ruinedfooocus.features.generation.image_preparation import KEY

        # Asking for transparency makes the background remover part of the request.
        with self.assertRaisesRegex(FileNotFoundError, "background-removal"):
            self.request(
                prompt="a fox, transparent background", rembg_native_model="birefnet.safetensors"
            )
        plain = self.request(
            prompt="a fox", rembg_native_model="birefnet.safetensors", image_number=1
        )
        self.assertEqual([item.role for item in plain[KEY].artifacts], [])
        prompts, sampled = [], []

        def process(*, gen_data, callback):
            prompts.append(gen_data["positive_prompt"])
            return list(sampled)

        self.pipeline(process)
        for applies in (True, False):
            with (
                self.subTest(applies=applies),
                patch.object(transparent_output, "applies", return_value=applies),
                patch.object(transparent_output, "cut_out", return_value=[]) as cut_out,
            ):
                prompts.clear()
                # Without a cut-out the image would be saved; none is needed here.
                sampled[:] = ["sampled image"] if applies else []
                self.scope["process"](plain)
                self.assertEqual(
                    prompts,
                    [transparent_output.model_prompt("a fox") if applies else "a fox"],
                )
                if applies:
                    self.assertEqual(cut_out.call_args.args[1], ["sampled image"])
                else:
                    cut_out.assert_not_called()

    def test_an_image_tool_run_receives_the_pipeline_error_itself(self):
        def process(*, gen_data, callback):
            raise RuntimeError("the checkpoint needs a source image")

        self.pipeline(process)
        request = self.request(image_number=1)
        with self.assertRaisesRegex(RuntimeError, "needs a source image"):
            self.scope["_process"](dict(request, _raise_errors=True))
        # A UI run reports the error as a result and keeps serving.
        self.scope["_process"](dict(request))
        self.assertIn(("error",), {call.args[1:2] for call in self.harness.events.call_args_list})

    def saving(self):
        """Let process() save real PNG files into a temporary output folder."""
        import itertools
        import json
        import pathlib
        import tempfile

        from PIL import Image
        from PIL.PngImagePlugin import PngInfo
        from ui_test_helpers import function_from

        output = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.harness.manager.model_paths["temp_outputs_path"] = output
        self.harness.shared.shared_cache = {}
        names = itertools.count()
        self.scope.update(
            Image=Image,
            PngInfo=PngInfo,
            json=json,
            pathlib=pathlib,
            generate_temp_filename=lambda **values: str(
                output / f"image-{next(names)}.{values['extension']}"
            ),
        )
        function_from("ruinedfooocus/app/async_worker.py", "_pixel_size", self.scope)
        return output

    def test_hires_output_saves_the_first_pass_size_for_replay(self):
        import json

        from PIL import Image

        output = self.saving()

        def process(*, gen_data, callback):
            # Latent Hires Fix doubled the first pass.
            gen_data["_hires_base_size"] = (64, 64)
            gen_data["width"], gen_data["height"] = 128, 128
            return [Image.new("RGB", (128, 128))]

        self.pipeline(process)
        self.scope["process"](self.request(image_number=1))
        (saved,) = output.glob("*.png")
        with Image.open(saved) as image:
            metadata = json.loads(image.info["parameters"])
        self.assertEqual((metadata["width"], metadata["height"]), (128, 128))
        self.assertEqual((metadata["generation_width"], metadata["generation_height"]), (64, 64))
        from ruinedfooocus.features.generation.size_plan import replay_size

        self.assertEqual(replay_size(metadata), (64, 64))

    def test_a_request_no_pipeline_accepts_is_an_error(self):
        self.scope["pipelines"] = Mock(update=Mock(return_value=None))
        with self.assertRaisesRegex(RuntimeError, "No generation pipeline was selected."):
            self.scope["_process"](dict(self.request(image_number=1), _raise_errors=True))

    def test_an_image_the_library_cannot_index_is_kept_and_reported(self):
        from unittest.mock import patch

        from PIL import Image

        output = self.saving()
        browser = Mock()
        browser.add_image.side_effect = OSError("database is locked")
        self.harness.shared.shared_cache["browser"] = browser
        self.pipeline(lambda *, gen_data, callback: [Image.new("RGB", (64, 64))])
        with patch("builtins.print") as printed:
            self.scope["process"](self.request(image_number=1))
        (saved,) = output.glob("*.png")
        browser.add_image.assert_called_once()
        self.assertIn(
            f"Could not add {saved.name} to the Library: database is locked",
            str(printed.mock_calls),
        )

    def test_the_applied_guidance_recipe_is_saved_for_replay(self):
        import json

        from PIL import Image

        output = self.saving()
        guidance = {"cfg_norm_strength": 0.5, "sampling_shift": 3.0}

        def process(*, gen_data, callback):
            # The pipeline records the recipe it actually applied.
            gen_data["image_guidance"] = dict(guidance)
            gen_data["reference_image_count"] = 2
            return [Image.new("RGB", (64, 64))]

        self.pipeline(process)
        self.scope["process"](self.request(image_number=1))
        (saved,) = output.glob("*.png")
        with Image.open(saved) as image:
            metadata = json.loads(image.info["parameters"])
        # Flat fields import back into the controls; the group names the recipe.
        self.assertEqual({key: metadata[key] for key in guidance}, guidance)
        self.assertEqual(metadata["image_guidance"], guidance)
        self.assertEqual(metadata["reference_image_count"], 2)


if __name__ == "__main__":
    unittest.main()
