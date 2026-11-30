"""A prompt that asks for a transparent background gets a real alpha channel."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ruinedfooocus.features.generation import transparent_output

ROOT = Path(__file__).resolve().parents[1]
NATIVE = "ruinedfooocus.features.image_processing.native_background.remove_background"


def half_mask(owner, image, data, manager, check_cancelled):
    """Stand-in model: the left half of the image is foreground."""
    assert data["rembg_force"] is True and image.mode == "RGB"
    result = image.convert("RGBA")
    alpha = Image.new("L", image.size, 0)
    alpha.paste(255, (0, 0, image.width // 2, image.height))
    result.putalpha(alpha)
    data["native_background_source"] = {"name": "stand-in"}
    return result


class TransparentOutputTests(unittest.TestCase):
    def test_only_the_positive_prompt_asks_for_transparency(self):
        asks = transparent_output.requested
        self.assertTrue(asks({"prompt": "1girl, Transparent Background, smile"}))
        self.assertTrue(asks({"prompt": "1girl, transparent_background"}))
        self.assertFalse(asks({"prompt": "1girl, simple background"}))
        self.assertFalse(asks({"prompt": "1girl", "negative": "transparent background"}))
        self.assertFalse(asks({"prompt": None}))
        self.assertFalse(asks(None))

    def test_the_model_is_asked_for_a_plain_backdrop_it_can_draw(self):
        self.assertEqual(
            transparent_output.model_prompt("1girl, Transparent background, smile"),
            "1girl, simple background, white background, smile",
        )
        self.assertEqual(transparent_output.model_prompt("1girl"), "1girl")

    def test_images_come_back_with_the_models_mask_as_alpha(self):
        data = {"prompt": "x, transparent background", "rembg_native_model": "birefnet.safetensors"}
        picture = np.full((8, 8, 3), 200, np.uint8)
        messages = []
        with patch(NATIVE, side_effect=half_mask):
            (result,) = transparent_output.cut_out(
                object(), [picture], data, None, lambda: None, messages.append
            )
        # An array like the pipelines return: the worker reads its shape for the recipe.
        self.assertEqual((result.shape, result.dtype), ((8, 8, 4), np.uint8))
        self.assertEqual(tuple(result[0, 0]), (200, 200, 200, 255))
        self.assertEqual(result[0, 7, 3], 0)
        self.assertEqual(Image.fromarray(result).mode, "RGBA")
        self.assertEqual(messages, ["Removing background ..."])
        self.assertIn("transparent_output", data)
        self.assertEqual(data["native_background_source"], {"name": "stand-in"})
        # The request's own settings are not rewritten for the saved recipe.
        self.assertNotIn("rembg_force", data)

    def test_precise_exports_keep_their_values_and_gain_an_alpha_channel(self):
        data = {"prompt": "transparent background", "rembg_native_model": "birefnet.safetensors"}
        picture = np.full((4, 4, 3), 0.25, np.float32)
        with patch(NATIVE, side_effect=half_mask):
            (result,) = transparent_output.cut_out(object(), [picture], data, None, lambda: None)
        self.assertEqual((result.shape, result.dtype), ((4, 4, 4), np.float32))
        self.assertTrue(np.array_equal(result[..., :3], picture))
        self.assertEqual((result[0, 0, 3], result[0, 3, 3]), (1.0, 0.0))

    def test_a_failed_removal_keeps_the_generated_images_and_says_why(self):
        data = {"prompt": "transparent background", "rembg_native_model": "birefnet.safetensors"}
        pictures = [np.zeros((4, 4, 3), np.uint8)]
        messages = []
        with (
            patch(NATIVE, side_effect=FileNotFoundError("Prepare image background-removal")),
            self.assertLogs(level="WARNING"),
        ):
            result = transparent_output.cut_out(
                object(), pictures, data, None, lambda: None, messages.append
            )
        self.assertIs(result, pictures)
        self.assertIn("The background was not removed", messages[-1])
        self.assertNotIn("transparent_output", data)

    def test_stop_ends_the_run_instead_of_keeping_the_image(self):
        class InterruptProcessingException(Exception):
            pass

        data = {"prompt": "transparent background", "rembg_native_model": "birefnet.safetensors"}
        with patch(NATIVE, side_effect=InterruptProcessingException()):
            with self.assertRaises(InterruptProcessingException):
                transparent_output.cut_out(
                    object(), [np.zeros((4, 4, 3), np.uint8)], data, None, lambda: None
                )

    def test_the_hardware_choice_uses_the_onnx_remover(self):
        class Remover:
            def remove_background(self, image, force=False, check_cancelled=None):
                assert force
                return image.convert("RGBA")

        owner = type("Owner", (), {})()
        module = type("Module", (), {"pipeline": Remover})
        name = "ruinedfooocus.features.image_processing.rembg_pipeline"
        with patch.dict("sys.modules", {name: module}):
            (result,) = transparent_output.cut_out(
                owner,
                [np.zeros((4, 4, 3), np.uint8)],
                {"prompt": "transparent background", "rembg_native_model": ""},
                None,
                lambda: None,
            )
        self.assertEqual(result.shape, (4, 4, 4))
        self.assertIsInstance(owner._transparent_output_onnx, Remover)

    def test_the_worker_cuts_out_sampled_images_and_the_model_is_prepared(self):
        worker = (ROOT / "ruinedfooocus/app/async_worker.py").read_text(encoding="utf-8")
        generated = worker[worker.index("imgs = pipeline.process(") :]
        generated = generated[: generated.index("except model_management")]
        before = worker[: worker.index("imgs = pipeline.process(")]
        self.assertIn("cuts_out = sampling and transparent_output.requested(gen_data)", before)
        self.assertIn("transparent_output.model_prompt(p_txt) if cuts_out else p_txt", before)
        self.assertIn("if cuts_out and", generated)
        # Layered outputs are a batch type of their own and already carry alpha.
        self.assertIn("isinstance(imgs, (list, tuple))", generated)
        capture = (ROOT / "ruinedfooocus/features/generation/image_preparation.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("transparent_output.requested(result)", capture)


if __name__ == "__main__":
    unittest.main()
