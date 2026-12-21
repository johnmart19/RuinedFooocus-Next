"""Auto context: the largest window a model's KV cache can hold in the free VRAM."""

import tempfile
import unittest
from pathlib import Path

from ruinedfooocus.backends.llama.context_fit import MIN_CONTEXT, auto_context, kv_shape

GIB = 1024**3


def tiny(path, architecture, values):
    import numpy as np
    from gguf import GGUFWriter

    writer = GGUFWriter(str(path), architecture)
    for key, value in values.items():
        name = f"{architecture}.{key}"
        if isinstance(value, list):
            writer.add_array(name, value)
        else:
            writer.add_uint32(name, value)
    writer.add_tensor("token_embd.weight", np.zeros((2, 2), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


class ContextFitTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_only_full_attention_layers_grow_with_the_context(self):
        # Qwen4-like: 8 layers, every 4th attends, 2 KV heads of 256 + 256.
        hybrid = tiny(
            self.root / "hybrid.gguf",
            "qwen4exp",
            {
                "block_count": 8,
                "context_length": 1048576,
                "attention.head_count": 16,
                "attention.head_count_kv": 2,
                "attention.key_length": 256,
                "attention.value_length": 256,
                "attention.recurrent_layers": [True, True, True, False] * 2,
            },
        )
        self.assertEqual(kv_shape(hybrid), (2 * 2 * 512, 0, 1048576))
        # Sliding-window layers keep a fixed window; layers with no KV heads none.
        swa = tiny(
            self.root / "swa.gguf",
            "lfm3",
            {
                "block_count": 4,
                "context_length": 262144,
                "attention.head_count": 16,
                "attention.head_count_kv": [0, 4, 4, 4],
                "attention.key_length": 128,
                "attention.value_length": 128,
                "attention.sliding_window_pattern": [False, True, True, False],
                "attention.sliding_window": 256,
            },
        )
        self.assertEqual(kv_shape(swa), (4 * 256, 2 * 4 * 256 * 256, 262144))

    def test_the_context_fits_the_free_memory_and_the_model(self):
        model = tiny(
            self.root / "plain.gguf",
            "llama",
            {
                "block_count": 10,
                "context_length": 131072,
                "embedding_length": 4096,
                "attention.head_count": 32,
                "attention.head_count_kv": 8,
            },
        )
        # 10 layers x 8 heads x (128 + 128) x 2 bytes = 40 KiB per token at f16.
        context, facts = auto_context(model, free_bytes=20 * GIB, weight_bytes=16 * GIB)
        self.assertEqual(facts["kv_bytes_per_token"], 40960)
        room = 20 * GIB - 16 * GIB - int(0.5 * GIB) - 768 * 1024**2
        self.assertEqual(context, room // 40960 // 1024 * 1024)
        # q8_0 nearly doubles it; plenty of room stops at the trained context.
        larger, _ = auto_context(model, free_bytes=20 * GIB, weight_bytes=16 * GIB, kv_type="q8_0")
        self.assertGreater(larger, context * 1.8)
        self.assertEqual(auto_context(model, free_bytes=200 * GIB, weight_bytes=1)[0], 131072)
        # No room: the smallest useful window, never 0 (llama.cpp's "whole model").
        self.assertEqual(auto_context(model, free_bytes=GIB, weight_bytes=16 * GIB)[0], MIN_CONTEXT)


if __name__ == "__main__":
    unittest.main()


class ExpertOffloadTests(unittest.TestCase):
    def test_the_first_layers_experts_cover_the_deficit(self):
        from unittest import mock

        from ruinedfooocus.backends.llama import context_fit

        layers = {0: 400, 1: 400, 2: 400, 3: 400}
        with mock.patch.object(context_fit, "expert_bytes_by_layer", return_value=layers):
            self.assertEqual(context_fit.cpu_expert_layers("m.gguf", 0), (0, 0))
            self.assertEqual(context_fit.cpu_expert_layers("m.gguf", 401), (2, 800))
            # More than every expert: all of them, no more.
            self.assertEqual(context_fit.cpu_expert_layers("m.gguf", 10_000), (4, 1600))
        with mock.patch.object(context_fit, "expert_bytes_by_layer", return_value={}):
            self.assertEqual(context_fit.cpu_expert_layers("dense.gguf", 500), (0, 0))
