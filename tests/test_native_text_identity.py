"""The encoder type read from ComfyUI's sources is the one ComfyUI itself would give."""

import ast
import unittest

from ruinedfooocus.features.models import native_text_identity

LAYER = "model.layers.{}.{}"
NORM, Q_NORM = "post_attention_layernorm.weight", "self_attn.q_norm.weight"


def layers(*numbers, name=Q_NORM):
    return {LAYER.format(number, name): (128,) for number in numbers}


GEMMA = {LAYER.format(0, "post_feedforward_layernorm.weight"): (1152,)}
QWEN35 = "model.language_model.layers.0."
VISUAL = {"model.visual.deepstack_merger_list.0.norm.weight": (4096,)}
MERGER = "model.visual.merger.linear_fc2.weight"


def qwen3(width):
    return {LAYER.format(0, NORM): (width,), **layers(0)}


def qwen35(width):
    return {QWEN35 + "linear_attn.A_log": (8,), QWEN35 + "input_layernorm.weight": (width,)}


SHAPES = {
    "MING_IMAGE": {"thinker.layers.1.mlp.image_gate.proj.weight": (8, 8)},
    "CLIP_G": {"text_model.encoder.layers.30.mlp.fc1.weight": (5120, 1280)},
    "CLIP_H": {"text_model.encoder.layers.22.mlp.fc1.weight": (4096, 1024)},
    "CLIP_L": {"text_model.encoder.layers.0.mlp.fc1.weight": (3072, 768)},
    "JINA_CLIP_2": {"model.encoder.layers.0.mixer.Wqkv.weight": (8, 8)},
    "T5_XXL": {"encoder.block.23.layer.1.DenseReluDense.wi_1.weight": (10240, 4096)},
    "T5_XL": {"encoder.block.23.layer.1.DenseReluDense.wi_1.weight": (5120, 2048)},
    "T5_XXL_OLD": {"encoder.block.23.layer.1.DenseReluDense.wi.weight": (10240, 4096)},
    "BYT5_SMALL_GLYPH": {"encoder.block.0.layer.0.SelfAttention.k.weight": (384, 1472)},
    "T5_BASE": {"encoder.block.0.layer.0.SelfAttention.k.weight": (768, 768)},
    "T5_GEMMA": {"model.encoder.layers.0.pre_self_attn_layernorm.weight": (768,)},
    "MUSE_GLIMMER_30B": {
        "model.language_model.layers.0.self_attn.gate_proj.weight": (8, 8),
        "model.language_model.layers.0.post_feedforward_layernorm.weight": (8,),
        "model.language_model.norm.weight": (8,),
    },
    "GEMMA_4_31B": GEMMA | layers(59),
    "GEMMA_4_12B": GEMMA | layers(47),
    "GEMMA_4_E4B": GEMMA | layers(41),
    "GEMMA_4_E2B": GEMMA | layers(34),
    "GEMMA_3_12B": GEMMA | layers(47) | {LAYER.format(5, "self_attn.v_proj.weight"): (8, 8)},
    "GEMMA_3_4B": GEMMA | layers(0),
    "GEMMA_3_4B_VISION": GEMMA
    | layers(0)
    | {"vision_model.embeddings.patch_embedding.weight": (1152, 3, 14, 14)},
    "GEMMA_2_2B": GEMMA,
    "GPT_OSS_20B": {
        "layers.0.self_attn.sinks": (64,),
        "layers.0.mlp.experts.gate_up_proj.weight": (32, 8, 8),
    },
    "QWEN25_3B": {LAYER.format(0, "self_attn.k_proj.bias"): (256,)},
    "QWEN25_7B": {LAYER.format(0, "self_attn.k_proj.bias"): (512,)},
    "QWEN35_08B": qwen35(1024),
    "QWEN35_2B": qwen35(2048),
    "QWEN35_4B": qwen35(2560),
    "QWEN35_9B": qwen35(4096),
    "QWEN35_27B": qwen35(5120),
    "WEVISONE_2B": {"mask_decoder.query_builder.content_proj.weight": (8, 8), MERGER: (2048, 8)},
    "WEVISONE_4B": {"mask_decoder.query_builder.content_proj.weight": (8, 8), MERGER: (2560, 8)},
    "QWEN3VL_2B": VISUAL | {MERGER: (2048, 8)},
    "QWEN3VL_4B": VISUAL | {MERGER: (2560, 8)},
    "QWEN3VL_8B": VISUAL | {MERGER: (4096, 8)},
    "QWEN3VL_32B": {
        "visual.deepstack_merger_list.0.norm.weight": (8,),
        LAYER.format(49, "self_attn.q_proj.weight"): (8, 8),
    },
    "QWEN3_06B": qwen3(1024),
    "QWEN3_2B": qwen3(2048),
    "QWEN3_4B": qwen3(2560),
    "QWEN3_8B": qwen3(4096),
    "MISTRAL3_24B": layers(0, 39, name=NORM) | {LAYER.format(0, NORM): (5120,)},
    "MISTRAL3_24B_PRUNED_FLUX2": {LAYER.format(0, NORM): (5120,)},
    "MINISTRAL_3_3B": {LAYER.format(0, NORM): (3072,)},
    "LLAMA3_8": {LAYER.format(0, NORM): (4096,)},
}


@unittest.skipUnless(native_text_identity._source().is_file(), "needs the ComfyUI checkout")
class EncoderTypeTests(unittest.TestCase):
    def test_every_type_comfyui_knows_is_named(self):
        # A new ComfyUI may call something the two functions do not bring along: every type
        # behind that line would silently be unknown.
        tree = ast.parse(native_text_identity._source().read_text(encoding="utf-8"))
        kinds = next(n for n in tree.body if getattr(n, "name", None) == "TEModel")
        self.assertEqual({n.targets[0].id for n in kinds.body}, set(SHAPES))
        for name, shapes in SHAPES.items():
            with self.subTest(name):
                self.assertEqual(native_text_identity.passive_native_text_type(shapes), name)

    def test_other_files_have_no_type(self):
        for shapes in ({}, {"decoder.conv_in.weight": (512, 4, 3, 3)}, VISUAL, {"a": (-1,)}):
            self.assertIsNone(native_text_identity.passive_native_text_type(shapes))


if __name__ == "__main__":
    unittest.main()
