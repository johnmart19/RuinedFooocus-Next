"""Voice chat: what is read aloud, in which voice, and where the models run."""

import unittest
from unittest.mock import patch

from ruinedfooocus.features.chat import voice


class SpeakableTests(unittest.TestCase):
    def test_only_the_words_of_a_reply_are_read(self):
        reply = (
            "<think>plan</think># Done\n"
            "Here is **your** fox:\n![Image](/api/v1/media/file?path=x.png)\n"
            "- see [the docs](https://example.com)\n```python\nprint(1)\n```\n[[rf-job:12]]"
        )
        self.assertEqual(voice.speakable(reply), "Done Here is your fox: see the docs")
        shown = "Here it is.\n*photo of a red fox, golden hour*\n\n![Image](/x.png)\nReview: ok."
        self.assertEqual(voice.speakable(shown), "Here it is. Review: ok.")


class VoiceChoiceTests(unittest.TestCase):
    def test_kokoro_gets_a_voice_of_the_language(self):
        kokoro = {"family": "kokoro_tts"}
        self.assertEqual(voice._language(kokoro, "fr"), ("fr", "ff_siwis"))
        self.assertEqual(voice._language(kokoro, "en-gb"), ("en-gb", "bf_emma"))
        self.assertEqual(voice._language(kokoro, "pt-br"), ("pt-br", "pf_dora"))
        # A language Kokoro lacks is read in American English, not refused.
        self.assertEqual(voice._language(kokoro, "de"), ("en-us", "af_heart"))
        self.assertEqual(voice._language({"family": "pocket_tts"}, "fr"), ("fr", None))

    def test_the_cpu_is_used_when_the_chat_model_fills_the_gpu(self):
        from ruinedfooocus.app import resource_monitor
        from ruinedfooocus.backends.audiocpp import models, server

        def sample(free):
            return {"vram": {"free": free, "rf_by_role": {"chat": 20 * 1024**3}}}

        with (
            patch.object(server, "backend", return_value="vulkan"),
            patch.object(models, "vram_estimate", return_value=1400 * 1024**2),
            patch.object(resource_monitor, "sample", return_value=sample(1 * 1024**3)),
        ):
            self.assertEqual(voice._backend("whisper"), "cpu")
        with (
            patch.object(server, "backend", return_value="vulkan"),
            patch.object(models, "vram_estimate", return_value=1400 * 1024**2),
            patch.object(resource_monitor, "sample", return_value=sample(8 * 1024**3)),
        ):
            self.assertIsNone(voice._backend("whisper"))


class PreferenceTests(unittest.TestCase):
    def test_whisper_turbo_and_kokoro_come_first(self):
        from ruinedfooocus.backends.audiocpp import models

        rows = [
            {"task": "asr", "package_id": "moonshine_streaming_tiny_q8_0", "name": "Moonshine"},
            {"task": "asr", "package_id": "whisper_large_v3_turbo_q8_0", "name": "Whisper"},
        ]
        with patch.object(models, "installed_models", return_value=rows):
            self.assertEqual(voice._pick("asr", voice.ASR_PREFERENCE)["name"], "Whisper")


if __name__ == "__main__":
    unittest.main()
