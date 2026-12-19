"""Progress text and percentage: plain stage words, samplers sharing one bar."""

import unittest

from ruinedfooocus.backends.comfy import stage_labels


class StageLabelTests(unittest.TestCase):
    def test_common_nodes_get_plain_words(self):
        for kind, words in (
            ("UNETLoader", "Loading the model"),
            ("CLIPLoader", "Loading the text encoder"),
            ("LoraLoaderModelOnly", "Loading LoRAs"),
            ("CLIPTextEncode", "Encoding the prompt"),
            ("VAEDecode", "Decoding"),
            ("VAEDecodeAudio", "Decoding the audio"),
            ("ImageUpscaleWithModel", "Upscaling"),
            ("SaveVideo", "Saving the video"),
            ("RemeshMesh", "Rebuilding the mesh"),
        ):
            self.assertEqual(stage_labels.describe(kind), words, kind)

    def test_other_nodes_keep_comfyuis_own_name(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        nodes = SimpleNamespace(
            NODE_DISPLAY_NAME_MAPPINGS={"Pixal3DConditioning": "Pixal3D Conditioning"}
        )
        with patch.dict(sys.modules, {"nodes": nodes}):
            self.assertEqual(stage_labels.describe("Pixal3DConditioning"), "Pixal3D Conditioning")
            self.assertEqual(stage_labels.describe("NewNode"), "NewNode")

    def test_instant_nodes_are_not_named(self):
        for kind in (
            "Float",
            "Int",
            "PrimitiveInt",
            "EmptyLatentImage",
            "ModelSamplingSD3",
            "CFGOverride",
            "PreviewImage",
        ):
            self.assertTrue(stage_labels.is_quiet(kind), kind)
        for kind in ("VAEDecode", "KSampler", "Pixal3DConditioning", "UNETLoader"):
            self.assertFalse(stage_labels.is_quiet(kind), kind)

    def test_samplers(self):
        self.assertTrue(stage_labels.is_sampler("SamplerCustomAdvanced"))
        self.assertFalse(stage_labels.is_sampler("VAEDecode"))


if __name__ == "__main__":
    unittest.main()
