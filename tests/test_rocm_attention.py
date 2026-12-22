"""AMD attention gets contiguous k/v once strided views would slow it down."""

import unittest

import torch

from ruinedfooocus.backends.comfy import comfy_compat as compat
from ruinedfooocus.backends.comfy.comfy_compat import contiguous_strided_kv


def views(tokens, heads=16, dim=128):
    """k and v as ComfyUI hands them over: (B,S,H,D) transposed to (B,H,S,D)."""
    make = lambda: torch.zeros(1, tokens, heads, dim, dtype=torch.bfloat16).transpose(1, 2)  # noqa: E731
    return make(), make()


class StridedKvTests(unittest.TestCase):
    def test_long_video_sequences_are_copied(self):
        key, value = views(38160)  # Cosmos Predict2 480p video, 24 latent frames
        new_key, new_value = contiguous_strided_kv(key, value)
        self.assertTrue(new_key.is_contiguous() and new_value.is_contiguous())
        self.assertTrue(torch.equal(new_key, key))

    def test_short_or_already_contiguous_inputs_are_left_alone(self):
        key, value = views(1024)  # One head's k and v: 0.5 MiB, fits in L2.
        self.assertIs(contiguous_strided_kv(key, value)[0], key)
        key, value = (t.contiguous() for t in views(38160))
        self.assertIs(contiguous_strided_kv(key, value)[0], key)


class LongAttentionTests(unittest.TestCase):
    """A desktop GPU draws between operations: long ones are split, exactly."""

    def test_video_attention_is_split_and_images_are_not(self):
        shape = lambda tokens, batch=1: torch.empty(batch, 24, tokens, 128, device="meta")  # noqa: E731
        self.assertEqual(compat.attention_parts(shape(4096), shape(4096)), 1)  # 1024x1024 image
        video = shape(27280, 2)  # 5 s at 1280x704, both guidance passes
        self.assertEqual(compat.attention_parts(video, video), 46)
        # A card with a third of the units gets three times as many parts.
        self.assertEqual(compat.attention_parts(video, video, units=32), 137)

    def test_the_parts_give_the_same_result(self):
        attention = torch.nn.functional.scaled_dot_product_attention
        q, k, v = (torch.randn(2, 3, 50, 8, dtype=torch.float64) for _ in range(3))
        split = compat.attention_in_parts(attention, 7, q, k, v)
        self.assertTrue(torch.allclose(split, attention(q, k, v)))


class Conv3dTests(unittest.TestCase):
    def test_2d_convolutions_give_the_same_result(self):
        functional = torch.nn.functional
        x = torch.randn(2, 4, 6, 9, 10, dtype=torch.float64)
        for kernel, padding in (((3, 3, 3), (0, 1, 1)), ((2, 3, 1), (0, 1, 0))):
            weight = torch.randn(5, 4, *kernel, dtype=torch.float64)
            bias = torch.randn(5, dtype=torch.float64)
            ours = compat.conv3d_as_2d(functional.conv2d, x, weight, bias, padding)
            self.assertTrue(
                torch.allclose(ours, functional.conv3d(x, weight, bias, padding=padding))
            )

    def test_cutting_a_picture_into_patches_is_one_product(self):
        import torch
        import torch.nn.functional as functional

        from ruinedfooocus.backends.comfy import comfy_compat as compat

        x, weight, bias = torch.randn(7, 3, 2, 4, 4), torch.randn(5, 3, 2, 4, 4), torch.randn(5)
        self.assertTrue(compat.one_step(x, weight, (0, 0, 0), (1, 1, 1), 1))
        self.assertFalse(compat.one_step(x, weight[..., :2], (0, 0, 0), (1, 1, 1), 1))
        self.assertFalse(compat.one_step(x, weight, (0, 1, 1), (1, 1, 1), 1))
        self.assertTrue(
            torch.allclose(
                compat.conv3d_as_product(x, weight, bias),
                functional.conv3d(x, weight, bias, stride=(2, 4, 4)),
                atol=1e-5,
            )
        )

    def test_only_large_plain_convolutions_are_replaced(self):
        weight = torch.empty(256, 256, 3, 3, 3, device="meta")
        plain = ((1, 1, 1), (0, 1, 1), (1, 1, 1), 1)
        large = torch.empty(1, 256, 6, 352, 640, dtype=torch.bfloat16, device="meta")
        small = torch.empty(1, 256, 3, 32, 32, dtype=torch.bfloat16, device="meta")
        self.assertTrue(compat.unfolds_too_much(large, weight, *plain))
        self.assertFalse(compat.unfolds_too_much(small, weight, *plain))
        strided = ((2, 1, 1), (0, 1, 1), (1, 1, 1), 1)
        self.assertFalse(compat.unfolds_too_much(large, weight, *strided))


class LoadedModelsTests(unittest.TestCase):
    def test_a_list_that_changes_while_it_is_walked_is_walked_again(self):
        from types import SimpleNamespace

        from ruinedfooocus.backends.comfy.comfy_compat import guard_loaded_models

        calls = []

        def free_memory(amount):
            calls.append(amount)
            if len(calls) == 1:
                raise IndexError("list index out of range")
            return ["freed"]

        management = SimpleNamespace(free_memory=free_memory)
        guard_loaded_models(management)
        guard_loaded_models(management)  # Installed once, however often it is asked for.
        self.assertEqual(management.free_memory(5), ["freed"])
        self.assertEqual(calls, [5, 5])


if __name__ == "__main__":
    unittest.main()
