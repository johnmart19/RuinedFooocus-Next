"""Multi-speaker audio.cpp models: per-speaker voices and speaker-tagged text."""

import unittest

from ruinedfooocus.backends.audiocpp import models

MOSS = {
    "family": "moss_ttsd",
    "capabilities": {"tts": ["multi_speaker"]},
    "options": {
        "request": [
            {
                "name": "voice_samples",
                "type": "string",
                "description": "the first is [S1], the second [S2].",
            }
        ]
    },
}
VIBE = {
    "family": "vibevoice",
    "capabilities": {"tts": ["multi_speaker", "long_form"]},
    "options": {
        "request": [
            {"name": "voice_samples", "type": "string", "description": "ordered by speaker ID"}
        ]
    },
}
FISH = {
    "family": "fish_audio",
    "capabilities": {"tts": []},
    "options": {
        "request": [{"name": "multi_reference_cond", "type": "string", "description": "pairs"}]
    },
}
KOKORO = {"family": "kokoro_tts", "capabilities": {"tts": []}, "options": {"request": []}}


class SpeakerTagTests(unittest.TestCase):
    def test_each_family_names_its_speakers_its_own_way(self):
        self.assertEqual(models.speaker_tag(MOSS), "[S{n}]")
        self.assertEqual(models.speaker_tag(VIBE), "Speaker {n}:")
        self.assertEqual(models.speaker_tag(FISH), "<|speaker:{i}|>")

    def test_dialogue_examples_use_those_tags(self):
        self.assertTrue(models.dialogue_example(MOSS).startswith("[S1] "))
        self.assertIn("[S2]", models.dialogue_example(MOSS))
        self.assertIn("\nSpeaker 2:", models.dialogue_example(VIBE))
        fish = models.dialogue_example(FISH)
        self.assertTrue(fish.startswith("<|speaker:0|>"))
        self.assertIn("<|speaker:1|>", fish)

    def test_speaker_limits_come_from_the_spec(self):
        drama = {
            "family": "fish_drama3",
            "options": {
                "request": [
                    {
                        "name": "multi_reference_cond",
                        "description": "Speaker tags 0..15 select voices.",
                    }
                ]
            },
        }
        vibe = dict(VIBE, description="podcasts with as many as four speakers")
        self.assertEqual(models.max_speakers(drama), 16)
        self.assertEqual(models.max_speakers(vibe), 4)
        self.assertEqual(models.max_speakers(MOSS), models.MAX_SPEAKERS)

    def test_single_speaker_models_have_no_dialogue(self):
        self.assertIsNone(models.dialogue_example(KOKORO))


if __name__ == "__main__":
    unittest.main()
