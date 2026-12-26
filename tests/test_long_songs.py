"""Songs longer than 82 seconds on AMD: a sum over all layers without one huge matrix."""

import unittest

import torch

from ruinedfooocus.backends.comfy import comfy_compat


class LongSongTests(unittest.TestCase):
    def test_the_sum_layer_by_layer_is_the_same(self):
        tensor, weights = torch.randn(2, 8, 16, 30), torch.softmax(torch.randn(8), 0)
        equation = "blht,l->bht"
        axis = comfy_compat.weighted_sum_axis(equation, tensor, weights)
        self.assertEqual(axis, 1)
        expected = torch.einsum(equation, tensor, weights)
        torch.testing.assert_close(comfy_compat.weighted_sum(tensor, weights, axis), expected)

    def test_other_sums_are_left_alone(self):
        tensor, weights = torch.zeros(2, 8, 4), torch.zeros(8)
        for equation in ("blh,l->hb", "blh,l->blh", "blh,l", "...lh,l->...h", "blh,hk->blk"):
            self.assertIsNone(comfy_compat.weighted_sum_axis(equation, tensor, weights), equation)
        self.assertIsNone(comfy_compat.weighted_sum_axis("blh,lk->bhk", tensor, torch.zeros(8, 2)))

    def test_a_filter_in_strips_gives_the_same_picture(self):
        conv2d = torch.nn.functional.conv2d
        for kernel, padding in (((7, 7), (3, 3)), ((3, 5), (1, 0)), ((4, 3), (0, 1))):
            picture, weight, bias = torch.randn(2, 6, 41, 23), torch.randn(3, 6, *kernel), None
            whole = conv2d(picture, weight, bias, 1, padding)
            for strips in (2, 3, 7):
                parts = comfy_compat.conv2d_in_strips(
                    conv2d, strips, picture, weight, bias, padding
                )
                torch.testing.assert_close(parts, whole)

    def test_only_a_filter_that_lays_out_too_much_is_cut(self):
        def strips(size, kernel=7, stride=(1, 1), channels=128):
            picture = torch.empty(1, channels, *size, dtype=torch.float16, device="meta")
            weight = torch.empty(2, channels, kernel, kernel, device="meta")
            return comfy_compat.conv2d_strips(picture, weight, stride, (3, 3), (1, 1), 1)

        self.assertEqual(strips((512, 2048)), 9)  # 12.25 GB at once.
        self.assertEqual(strips((64, 64)), 1)
        self.assertEqual(strips((512, 2048), stride=(2, 2)), 1)
        self.assertEqual(strips((4096, 4096), kernel=1), 1)

    @unittest.skipUnless(torch.version.hip, "for AMD cards")
    def test_it_is_in_place_on_amd(self):
        comfy_compat.configure_rocm_einsum()
        self.assertTrue(torch.einsum._rf_rocm)
        self.assertFalse(comfy_compat.configure_rocm_einsum())


if __name__ == "__main__":
    unittest.main()
