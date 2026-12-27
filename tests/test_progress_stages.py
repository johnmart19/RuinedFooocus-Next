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


class SongStageTests(unittest.TestCase):
    """A song is written token by token before it gets its sound: minutes, in plain words."""

    def test_what_each_node_of_a_song_does(self):
        from ruinedfooocus.backends.comfy import stage_labels

        for kind, words in {
            "RFAceMusicPlan": "Planning the song",
            "RFSongPlan": "Planning the melody",
            "RFYuE2Music": "Writing the song",
            "TextEncodeAceMusicFlash": "Writing the song",
            "RFTextEncodeAceStepAudio": "Writing the song",
            "TextEncodeAceStepAudio": "Encoding the prompt",
        }.items():
            self.assertEqual(stage_labels.describe(kind), words, kind)
        self.assertTrue(stage_labels.is_quiet("ConditioningZeroOut"))
        self.assertTrue(stage_labels.is_quiet("RFSongGuidance"))

    def test_tokens_count_as_time(self):
        from ruinedfooocus.backends.comfy import stage_labels

        self.assertEqual(stage_labels.song_tokens("RFYuE2Music"), 1)
        # ACE-Step writes 5 tokens for a second of music, the others 25.
        self.assertEqual(stage_labels.song_tokens("RFTextEncodeAceStepAudio"), 5)
        self.assertEqual(stage_labels.song_tokens("SheetSage2AudioToABC"), 1)
        self.assertEqual(stage_labels.song_tokens("KSampler"), 0)
        self.assertEqual(stage_labels.song_tokens("TextGenerate"), 0)


if __name__ == "__main__":
    unittest.main()
