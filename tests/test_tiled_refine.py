"""Pictures beyond a model's size are refined in overlapping, blended tiles."""

from types import SimpleNamespace
import unittest

import torch

from ruinedfooocus.backends.comfy.rf_nodes import RFTiledModel, tile_starts


class Model:
    def __init__(self):
        self.model = SimpleNamespace(latent_format=SimpleNamespace(spacial_downscale_ratio=8))
        self.model_options = {}

    def clone(self):
        return self

    def set_model_unet_function_wrapper(self, wrapper):
        self.wrapper = wrapper


class TiledRefineTests(unittest.TestCase):
    def run_tiled(self, shape, whole=1.0, **conditions):
        model = Model()
        RFTiledModel().patch(model, 1024, 128, whole)
        seen = []

        def apply_model(latent, _timestep, **values):
            seen.append((tuple(latent.shape[-2:]), {k: tuple(v.shape) for k, v in values.items()}))
            return latent * 2

        latent = torch.rand(shape)
        result = model.wrapper(
            apply_model, {"input": latent, "timestep": torch.zeros(1), "c": conditions}
        )
        return latent, result, seen

    def test_tiles_cover_the_whole_length(self):
        for length in (128, 129, 200, 384, 512, 777):
            starts = tile_starts(length, 128, 16)
            self.assertEqual((starts[0], starts[-1] + min(128, length)), (0, length))
            for one, two in zip(starts, starts[1:], strict=False):
                self.assertLessEqual(two, one + 128 - 16)

    def test_blended_tiles_give_the_same_result_as_the_whole(self):
        for shape in ((2, 16, 384, 512), (1, 16, 1, 300, 420)):
            latent, result, seen = self.run_tiled(shape)
            self.assertGreater(len(seen), 4)
            self.assertTrue(all(max(size) <= 128 for size, _ in seen))
            self.assertTrue(torch.allclose(result, latent * 2, atol=1e-4))

    def test_a_picture_the_model_can_draw_stays_whole(self):
        _latent, _result, seen = self.run_tiled((1, 16, 128, 128))
        self.assertEqual(len(seen), 1)

    def test_picture_sized_conditions_are_cut_like_the_picture(self):
        _latent, _result, seen = self.run_tiled(
            (1, 16, 256, 256), concat=torch.rand(1, 1, 256, 256), text=torch.rand(1, 77, 64)
        )
        for size, conditions in seen:
            self.assertEqual(conditions["concat"][-2:], size)
            self.assertEqual(conditions["text"], (1, 77, 64))


if __name__ == "__main__":
    unittest.main()
