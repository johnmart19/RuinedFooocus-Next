"""InstructPix2Pix combines text and source-image guidance through the native dual guider."""

import unittest
from unittest.mock import Mock, patch

import torch

from ruinedfooocus.features.generation.image_sampling import sample_instruct_pix2pix
from ruinedfooocus.features.image_editing.native_conditioning import INSTRUCT_IMAGE_GUIDANCE
import test_omnigen2_native as omnigen

PREDICTIONS = {"positive": 3.0, "source": 1.0, "negative": 0.5}


class InstructPix2PixGuidanceTests(unittest.TestCase):
    def runtime(self):
        harness = omnigen.OmniGen2NativeTests(methodName="runTest")
        modules, calculate, sampler_object, _, samplers, _, _ = harness.runtime()
        shape = (1, 2, 2, 2)
        samplers.calc_cond_batch = lambda model, conds, x, timestep, options: [
            None
            if value is None
            else torch.full(shape, PREDICTIONS[value[0][1]["role"]], dtype=torch.float64)
            for value in conds
        ]
        return modules, calculate, sampler_object

    def request(self, model, **changes):
        values = dict(
            model=model,
            noise=torch.ones(1, 2, 2, 2, dtype=torch.float64),
            steps=10,
            cfg=7.5,
            image_guidance=INSTRUCT_IMAGE_GUIDANCE,
            sampler_name="euler_ancestral",
            scheduler="normal",
            positive=[["instruction+source", dict(role="positive")]],
            source=[["negative+source", dict(role="source")]],
            negative=[["negative", dict(role="negative")]],
            latent_image=torch.zeros(1, 2, 2, 2),
            denoise=None,
            noise_mask=None,
            callback=Mock(),
            seed=11,
            disable_pbar=True,
        )
        return values | changes

    def test_publisher_image_guidance_is_one_and_a_half_and_saved_with_the_image(self):
        from ruinedfooocus.features.gallery.image_metadata import RENDER_FIELDS

        self.assertEqual(INSTRUCT_IMAGE_GUIDANCE, 1.5)
        self.assertIn("native_instruct_guidance", RENDER_FIELDS)

    def test_text_and_image_guidance_follow_the_publishers_three_branch_formula(self):
        modules, calculate, sampler_object = self.runtime()
        model = omnigen.FakeModel()
        request = self.request(model)
        with patch.dict("sys.modules", modules):
            result = sample_instruct_pix2pix(**request)
        call = model.calls[0]
        self.assertEqual((call["cfg1"], call["cfg2"]), (7.5, 1.5))
        self.assertEqual(call["conds"]["middle"][0][1]["role"], "source")
        self.assertEqual(call["conds"]["negative"][0][1]["role"], "negative")
        self.assertIs(call["latent"], request["latent_image"])
        self.assertEqual(call["seed"], 11)
        calculate.assert_called_once()
        sampler_object.assert_called_once_with("euler_ancestral")
        # negative + image * (source - negative) + text * (positive - source)
        expected = 0.5 + 1.5 * (1.0 - 0.5) + 7.5 * (3.0 - 1.0)
        torch.testing.assert_close(result, torch.full((1, 2, 2, 2), expected))


if __name__ == "__main__":
    unittest.main()
