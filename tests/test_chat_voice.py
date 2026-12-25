"""Voice chat: what is read aloud, in which languages and voices, and where the
models run."""

import unittest
from unittest.mock import patch

from ruinedfooocus.features.chat import voice


class SpeakableTests(unittest.TestCase):
    def test_only_the_words_of_a_reply_are_read(self):
        reply = (
            "<think>plan</think># Done\n"
            "Here is **your** fox:\n![Image](/api/v1/media/file?path=x.png)\n"
            "- see [the docs](https://example.com)\n```python\nprint(1)\n```\n[[rf-job:-12]]"
        )
        self.assertEqual(voice.speakable(reply), "Done Here is your fox: see the docs")
        shown = "Here it is.\n*photo of a red fox, golden hour*\n\n![Image](/x.png)\nReview: ok."
        self.assertEqual(voice.speakable(shown), "Here it is. Review: ok.")
        # A thought the model closed without opening it is not read either.
        self.assertEqual(voice.speakable("9 or 10?</think>9 boats."), "9 boats.")

    def test_recognised_text_has_no_times_or_speaker_marks(self):
        moss = "[0.00][S01] Сделай мне картинку.[1.56][2.52][S01] With neon lights.[5.10]"
        self.assertEqual(voice.clean_transcript(moss), "Сделай мне картинку. With neon lights.")
        self.assertEqual(voice.clean_transcript("<|ru|><|NEUTRAL|>привет"), "привет")


class LanguageRunTests(unittest.TestCase):
    def test_a_mixed_message_is_read_in_each_of_its_languages(self):
        runs = voice.language_runs(
            "Сделай мне картинку with a cyberpunk city at night, і додай трохи дощу.", "ru"
        )
        self.assertEqual([code for code, _ in runs], ["ru", "en", "uk"])
        latin = voice.language_runs(
            "Mach bitte ein Foto. Then add rain. Zrób proszę zdjęcie. Fais une photo du chat."
        )
        self.assertEqual([code for code, _ in latin], ["de", "en", "pl", "fr"])
        self.assertEqual(
            [code for code, _ in voice.language_runs("東京の夜景を作って、with neon lights。")],
            ["ja", "en"],
        )
        self.assertEqual(voice.language_runs("请画一只猫")[0][0], "zh")
        self.assertEqual(voice.language_runs("안녕하세요")[0][0], "ko")

    def test_cyrillic_without_its_own_letters_follows_the_text_then_the_main_language(self):
        self.assertEqual(voice.language_runs("Привет! Это просто тест.", "uk"), [
            ("ru", "Привет! Это просто тест.")
        ])  # fmt: skip
        self.assertEqual(voice.language_runs("Привіт! Дякую.", "ru")[0][0], "uk")
        self.assertEqual(voice.language_runs("Привет", "uk")[0][0], "ru")  # Russian word.
        self.assertEqual(voice.language_runs("Мама", "uk")[0][0], "uk")  # Both: main.
        # Dots inside numbers and addresses end no sentence, and a number is read in the
        # language around it.
        for language, text in (
            ("en", "It costs 3.50 dollars, version 2.5.1, see example.com today. Good!"),
            ("ru", "Это стоит 3.5 евро и всё. 5 штук ещё есть."),
        ):
            self.assertEqual(voice.language_runs(text, "en"), [(language, text)])
        # An English word with no clue inside Russian is read as English.
        self.assertEqual(voice.language_runs("Сделай prompt", "ru")[1][0], "en")


class JoinTests(unittest.TestCase):
    def test_a_part_loses_its_padding_but_keeps_a_short_margin(self):
        import numpy as np

        pcm = np.zeros(24000, dtype=np.int16)
        pcm[6000:12000] = 8000
        trimmed = np.frombuffer(voice._trim(pcm.tobytes(), 24000), dtype=np.int16)
        self.assertEqual(len(trimmed), 6000 + 2 * 960)  # 40 ms each side at 24 kHz.
        silent = np.zeros(100, dtype=np.int16).tobytes()
        self.assertEqual(voice._trim(silent, 24000), silent)


class VoiceChoiceTests(unittest.TestCase):
    def test_a_voice_of_the_language_and_gender(self):
        kokoro = {"family": "kokoro_tts", "package_id": "kokoro_82m_q8_0"}
        supertonic = {"family": "supertonic", "package_id": "supertonic_3_f16"}
        with patch.object(voice, "_voices", return_value=["F1", "F2", "M1", "M2"]):
            self.assertEqual(voice._voice_for(kokoro, "fr", "female"), ("fr", "ff_siwis"))
            self.assertEqual(voice._voice_for(kokoro, "zh", "male"), ("zh", "zm_yunxi"))
            self.assertEqual(voice._voice_for(supertonic, "uk", "male"), ("uk", "M1"))
            self.assertEqual(voice._voice_for(supertonic, "ru", "F2"), ("ru", "F2"))

    def test_each_language_goes_to_a_model_that_speaks_it(self):
        installed = [
            {"package_id": "kokoro_82m_q8_0", "family": "kokoro_tts", "languages": ["en-us", "zh"]},
            {"package_id": "supertonic_3_f16", "family": "supertonic", "languages": ["en", "uk"]},
        ]
        with patch.object(voice, "_installed", side_effect=lambda task: list(installed)):
            self.assertEqual(voice._tts_models("uk", "Auto")[0]["family"], "supertonic")
            self.assertEqual(voice._tts_models("zh", "supertonic_3_f16")[0]["family"], "kokoro_tts")
            self.assertEqual(voice._tts_models("en", "kokoro_82m_q8_0")[0]["family"], "kokoro_tts")
            self.assertEqual(voice._tts_models("ko", "Auto"), [])

    def test_recognition_prefers_a_model_that_finds_the_language_and_a_light_one_on_cpu(self):
        installed = [
            {"package_id": "whisper_large_v3_turbo_q8_0", "family": "crisperwhisper", "languages": ["en", "ru"]},
            {"package_id": "moss_transcribe_diarize_q8_0", "family": "moss_transcribe_diarize", "languages": ["auto"]},
            {"package_id": "moonshine_streaming_small_q8_0", "family": "moonshine_asr", "languages": ["en"]},
        ]  # fmt: skip
        with patch.object(voice, "_installed", side_effect=lambda task: list(installed)):
            with patch.object(voice, "_backend", return_value=None):
                self.assertEqual(
                    voice._pick_asr("Auto", None)[0]["family"], "moss_transcribe_diarize"
                )
            with patch.object(voice, "_backend", return_value="cpu"):
                # A light model only for a language it has.
                self.assertEqual(voice._pick_asr("Auto", "en")[0]["family"], "moonshine_asr")
                self.assertEqual(
                    voice._pick_asr("Auto", "ru")[0]["family"], "moss_transcribe_diarize"
                )
                self.assertEqual(
                    voice._pick_asr("Auto", None)[0]["family"], "moss_transcribe_diarize"
                )
                chosen = voice._pick_asr("whisper_large_v3_turbo_q8_0", None)
                self.assertEqual(chosen, (installed[0], "cpu"))

    def test_the_free_vram_decides_where_and_how_the_voice_models_run(self):
        from ruinedfooocus.app import resource_monitor
        from ruinedfooocus.backends.audiocpp import models, server

        gib = 1024**3
        installed = {"asr": [{"package_id": "asr"}], "tts": [{"package_id": "tts"}]}
        sizes = {"asr": int(1.5 * gib), "tts": int(0.8 * gib)}
        # Free VRAM in GiB -> (backend, models loaded together).
        for free, expected in (
            (8, (None, 3)),
            (2.2, (None, 1)),
            (1, ("cpu", 3)),
            (None, ("cpu", 3)),
        ):
            sample = {"vram": {"free": free and int(free * gib), "rf_by_role": {}}}
            with (
                self.subTest(free=free),
                patch.dict(voice._USED, {"at": None, "bytes": 0, "keep": 3}),
                patch.object(voice, "_installed", side_effect=installed.get),
                patch.object(server, "backend", return_value="vulkan"),
                patch.object(models, "vram_estimate", side_effect=sizes.get),
                patch.object(resource_monitor, "sample", return_value=sample),
            ):
                self.assertEqual(voice.room_bytes(), (0, 0))  # Voice not used yet.
                self.assertEqual((voice._backend("asr"), voice._USED["keep"]), expected)
                self.assertGreater(voice.room_bytes()[0], int(2.3 * gib))


class CatalogueTests(unittest.TestCase):
    def test_a_model_that_finds_the_language_says_so(self):
        """The voice settings tell which speech models need the language chosen."""
        from ruinedfooocus.backends.audiocpp import models

        families = [
            {
                "family": family,
                "languages": ["en"],
                "packages": [{"id": family, "tasks": ["asr"], "installed": True}],
            }
            for family in ("moss_transcribe_diarize", "nemotron_asr", "sensevoice_small")
        ]
        with patch.object(models, "catalogue", return_value=families):
            rows = {row["family"]: row["auto_language"] for row in voice.catalogue()["asr"]}
        self.assertEqual(
            rows,
            {"moss_transcribe_diarize": True, "nemotron_asr": True, "sensevoice_small": False},
        )


if __name__ == "__main__":
    unittest.main()
