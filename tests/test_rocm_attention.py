"""AMD attention gets contiguous k/v once strided views would slow it down."""

import unittest

import torch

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


if __name__ == "__main__":
    unittest.main()
