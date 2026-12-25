"""The small tables that fit audio.cpp's specs to its models: which find the language,
which read it, what each task can use, and what RF verified. Stand-in specs, no weights."""

import array
import base64
import os
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.audiocpp import models, preset_voices, runtime, server
from ruinedfooocus.core import translation_manager
from ruinedfooocus.features.chat import voice
from ruinedfooocus.features.generation import audiocpp_pipeline

LANGUAGE = {"name": "language", "type": "string"}


def _spec(family, tasks, request=(), languages=(), package=None):
    return {
        "family": family,
        "tasks": list(tasks),
        "languages": list(languages),
        "options": {"request": [dict(entry) for entry in request]},
        "package_defaults": {"download": {"kind": "huggingface_snapshot", "repo": "a/b"}},
        "packages": [
            {
                "id": package or f"{family}_q8_0",
                "format": "gguf",
                "target_directory": family,
                "files": [f"{family}.gguf"],
            }
        ],
    }


class RuleTestCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        paths = {"audio_cpp_path": folder.name, "cache_path": folder.name}
        self.specs = []
        for item in (
            patch(
                "ruinedfooocus.app.state.path_manager",
                SimpleNamespace(model_paths=paths),
                create=True,
            ),
            patch.object(runtime, "specs", side_effect=lambda: self.specs),
            patch.object(runtime, "status", return_value={"phase": "ready"}),
        ):
            item.start()
            self.addCleanup(item.stop)
        models._ROOT_CACHE[:] = [None, 0.0, None]

    def options(self, spec, task):
        self.specs = [spec]
        settings = models.model_settings(f"{spec['packages'][0]['id']}@{task}")
        return {option["name"]: option for option in settings["options"]}


class PackageTests(RuleTestCase):
    def test_a_sanotts_voice_is_asked_for_its_own_language_only(self):
        for package, code in (("sanotts_de_orig", "de"), ("sanotts_heart_nano_orig", "en")):
            spec = _spec("sanotts", ["tts"], [], ["en", "vi", "de"], package=package)
            option = self.options(spec, "tts")["language"]
            self.assertEqual((option["choices"], option["default"]), ([code], code))

    def test_greek_pockettts_has_no_default_voice(self):
        spec = _spec("pocket_tts", ["tts", "clone"], package="pocket_tts_greek_q8_0")
        self.assertEqual(models.package_tasks(spec, spec["packages"][0]), ["clone"])

    def test_a_model_downloaded_again_is_converted_again(self):
        spec = _spec("vibeasr", ["asr"])
        self.specs = [spec]
        package = spec["packages"][0]
        weights = models.package_files(package)[0]
        build = models.models_root() / "build"
        tool = build / "tools" / "gguf" / "vibeasr_convert.py"
        tool.parent.mkdir(parents=True)
        tool.touch()
        done = SimpleNamespace(returncode=0, stdout="", stderr="")
        with (
            patch.object(runtime, "installed", return_value={"directory": str(build)}),
            patch("subprocess.run", return_value=done) as run,
        ):
            for expected in (2, 4):  # --check and --in-place, for each download.
                weights.parent.mkdir(exist_ok=True)
                weights.write_bytes(b"gguf")
                for _ in range(2):
                    models.convert_downloaded(package["id"], report=lambda _text: None)
                self.assertEqual(run.call_count, expected)
                models.remove(package["id"])
                self.assertFalse(weights.parent.exists())


class LanguageRuleTests(RuleTestCase):
    def test_a_model_that_needs_the_language_sends_the_one_the_page_shows(self):
        spec = _spec("crisperwhisper", ["asr"], [{**LANGUAGE, "default": "en"}], ["en", "ru"])
        with patch.object(translation_manager, "request_locale", return_value="ru"):
            option = self.options(spec, "asr")["language"]
        # The page sends a required option's default as it stands.
        self.assertEqual((option["default"], option["required"]), ("ru", True))
        self.assertIs(option["finds_language"], False)
        with patch.object(translation_manager, "request_locale", return_value="uk"):
            self.assertEqual(self.options(spec, "asr")["language"]["default"], "en")
        # A job from elsewhere may leave it out.
        ref = "crisperwhisper_q8_0@asr"
        self.assertEqual(models.validate(ref, {}, check_install=False), [])

    def test_a_model_that_finds_the_language_keeps_auto(self):
        for family, default, sent in (
            ("qwen3_asr", None, {}),
            ("confucius4_r2t2", "Auto", {}),
            ("owsm", "eng", {"language": "auto"}),
        ):
            with self.subTest(family=family):
                spec = _spec(family, ["asr"], [{**LANGUAGE, "default": default}], ["en", "ru"])
                option = self.options(spec, "asr")["language"]
                self.assertNotIn("finds_language", option)
                self.assertFalse(option["required"])
                settings = models.model_settings(f"{family}_q8_0@asr")
                self.assertEqual(audiocpp_pipeline.request_options({}, settings), sent)

    def test_only_families_that_read_the_language_field_show_it(self):
        reads = self.options(_spec("supertonic", ["tts"], (), ["en", "uk"]), "tts")
        self.assertEqual(reads["language"]["field"], "language")
        self.assertNotIn("language", self.options(_spec("vibevoice", ["tts"], (), ["en"]), "tts"))
        ignores = _spec("parakeet_tdt", ["asr"], (), ["en", "ru"])
        self.assertNotIn("language", self.options(ignores, "asr"))
        aligner = _spec("qwen3_forced_aligner", ["align"], (), ["en", "ru"])
        self.assertTrue(self.options(aligner, "align")["language"]["required"])

    def test_regions_and_language_names_are_offered(self):
        magpie = _spec("magpie_tts", ["tts"], [LANGUAGE], ["ar-AE", "ar-MSA", "en", "pt-BR"])
        self.assertEqual(
            self.options(magpie, "tts")["language"]["suggestions"],
            ["ar-AE", "ar-MSA", "en", "pt-BR"],
        )
        fire = _spec("fireredtts3", ["clone"], [LANGUAGE], ["Chinese", "English", "ZH_Sichuan"])
        option = self.options(fire, "clone")["language"]
        self.assertEqual(option["choices"], ["Chinese", "English", "ZH_Sichuan"])
        self.assertEqual(option["choice_labels"], {"ZH_Sichuan": "Chinese (Sichuan)"})
        moss = _spec("moss_ttsd", ["tts"], [LANGUAGE], ["en", "zh"])
        self.assertEqual(self.options(moss, "tts")["language"]["choices"], ["English", "Chinese"])
        granite = _spec(
            "granite_speech5", ["asr"], [{"name": "target_language", "type": "string"}], ["en"]
        )
        self.assertEqual(
            self.options(granite, "asr")["target_language"]["suggestions"], ["en", "it", "zh"]
        )

    def test_kokoro_q8_speaks_every_language_but_japanese(self):
        voices = ["af_heart", "ef_dora", "jf_alpha", "zf_xiaoxiao"]
        spec = _spec(
            "kokoro_tts",
            ["tts"],
            [
                {"name": "voice_id", "type": "enum", "values": voices, "default": "af_heart"},
                LANGUAGE,
            ],
            ["en-us", "es", "ja", "zh"],
            package="kokoro_82m_q8_0",
        )
        spec["ui"] = {"builtin_voices": voices}
        options = self.options(spec, "tts")
        kept = ["af_heart", "ef_dora", "zf_xiaoxiao"]
        self.assertEqual(options["voice_id"]["choices"], kept)
        self.assertIsNone(options["language"]["default"])  # The voice's own language.
        self.assertIn("es", options["language"]["choices"])
        self.assertNotIn("ja", options["language"]["choices"])
        with patch.object(preset_voices, "kokoro", return_value="kokoro_82m_q8_0@tts"):
            self.assertEqual(
                [c["value"] for c in preset_voices.choices()], [f"preset:{v}" for v in kept]
            )

    def test_voice_chat_names_the_language_where_the_model_reads_it(self):
        sent = {}

        def run_task(_model, request, **_):
            sent.update(request)
            return {"text": "ok"}

        cases = (
            (_spec("parakeet_tdt", ["asr"], (), ["ru"]), "ru", {"language": "ru"}),
            (_spec("crisperwhisper", ["asr"], [LANGUAGE], ["ru"]), "ru",
             {"options": {"language": "ru"}}),
            (_spec("qwen3_asr", ["asr"], [LANGUAGE], ["ru"]), None, {}),
            (_spec("owsm", ["asr"], [LANGUAGE], ["rus"]), None, {"options": {"language": "auto"}}),
        )  # fmt: skip
        for spec, language, expected in cases:
            self.specs = [spec]
            package = spec["packages"][0]["id"]
            entry = dict(
                id=f"{package}@asr", package_id=package, family=spec["family"], name="Model"
            )
            sent.clear()
            with (
                self.subTest(family=spec["family"]),
                patch.object(voice, "_pick_asr", return_value=(entry, None)),
                patch.object(server, "to_wav", return_value=(Path("clip.wav"), False)),
                patch.object(server, "run_task", side_effect=run_task),
                patch.object(server, "busy", return_value=False),
                patch.object(server, "backend", return_value="vulkan"),
            ):
                voice.transcribe("clip.wav", language, fallback="uk")
                sent.pop("audio")
                self.assertEqual(sent, expected)


class TaskRuleTests(RuleTestCase):
    def test_editing_uses_the_recording(self):
        route = {
            "name": "route",
            "type": "enum",
            "default": "text2music",
            "values": ["text2music", "complete", "cover", "cover-nofsq", "repaint"],
        }
        ace = _spec("ace_step", ["music", "edit"], [route])
        edit = self.options(ace, "edit")["route"]
        self.assertEqual(
            (edit["default"], edit["choices"]),
            ("cover-nofsq", ["complete", "cover", "cover-nofsq", "repaint"]),
        )
        self.assertEqual(self.options(ace, "music")["route"]["choices"], ["text2music", "complete"])
        level = {"name": "init_noise_level", "type": "float", "default": 1}
        stable = _spec("stable_audio", ["edit"], [level])
        self.assertEqual(self.options(stable, "edit")["init_noise_level"]["default"], 0.45)
        settings = models.model_settings("stable_audio_q8_0@edit")
        self.assertEqual(settings["source_duration_option"], "duration_sec")

    def test_a_length_is_kept_and_templates_without_their_input_are_not(self):
        length = {
            "name": "duration_sec",
            "type": "float",
            "description": "For masked input only; cannot accompany audio_input.",
        }
        magenta = _spec("magenta_realtime_3", ["music"], [length])
        self.assertIn("duration_sec", self.options(magenta, "music"))
        dots = _spec(
            "dots_tts",
            ["tts"],
            [
                {"name": "template_name", "type": "enum", "values": ["tts", "edit"]},
                {"name": "source_text", "type": "string"},
            ],
        )
        options = self.options(dots, "tts")
        self.assertEqual(options["template_name"]["choices"], ["tts"])
        self.assertNotIn("source_text", options)

    def test_cloning_asks_for_the_transcript_a_model_needs(self):
        text = {"name": "reference_text", "type": "string"}
        self.assertTrue(
            self.options(_spec("reverb", ["clone"], [text]), "clone")["reference_text"]["required"]
        )
        # Fish clones from a list of speaker voices, Qwen3-TTS from the voice alone:
        # their jobs are checked when they are sent.
        fish = _spec(
            "fish_audio", ["clone"], [text, {"name": "multi_reference_cond", "type": "string"}]
        )
        self.assertFalse(self.options(fish, "clone")["reference_text"]["required"])
        qwen = _spec("qwen3_tts", ["clone"], [text], package="qwen3_tts_base")
        self.assertFalse(self.options(qwen, "clone")["reference_text"]["required"])
        self.assertFalse(
            self.options(_spec("cosyvoice3", ["clone"], [text]), "clone")["reference_text"][
                "required"
            ]
        )

    def test_auk_flash_q8_only_clones_and_edits(self):
        tasks = ["tts", "clone", "edit"]
        for package, expected in (
            ("auk_flash_q8_0", ["clone", "edit"]),
            ("auk_base_q8_0", tasks),
        ):
            spec = _spec("auk", tasks, package=package)
            self.assertEqual(models.package_tasks(spec, spec["packages"][0]), expected)

    def test_auk_takes_a_voice_description_only_for_plain_speech(self):
        auk = _spec("auk", ["tts", "clone", "edit"], [{"name": "instruct", "type": "string"}])
        self.assertIn("instruct", self.options(auk, "tts"))
        self.assertEqual(self.options(auk, "clone"), {})
        self.assertEqual(self.options(auk, "edit"), {})

    def test_switches_without_effect_are_hidden(self):
        for text in (
            "Accepted for CLI --words-out compatibility. Word timestamps are always returned.",
            "Compatibility-only; ignored in offline and streaming modes.",
            "Compatibility option; word timestamps are always returned.",
            "Silence at segment edges. Currently validated but not applied to generated audio.",
        ):
            entry = {"name": "x", "type": "bool", "description": text}
            self.assertIsNone(models._option(entry), text)
        json_or_midi = {"name": "output_format", "type": "enum", "values": ["midi", "json"]}
        self.assertEqual(self.options(_spec("muscriptor", ["midi"], [json_or_midi]), "midi"), {})
        voices = [
            {"name": "voice_id", "type": "enum", "values": ["aiden"]},
            {"name": "instruct", "type": "string"},
        ]
        base = _spec("qwen3_tts", ["clone"], voices, package="qwen3_tts_base")
        self.assertEqual(self.options(base, "clone"), {})

    def test_files_named_in_plain_text_options_are_uploaded(self):
        for name, text, purpose, accept in (
            ("melody_file", "Melody MIDI file path.", "data", ".mid,.midi"),
            ("abc_file", "Path to an external ABC score file.", "data", ".abc,.txt"),
            ("reference_audio", "WAV path for timbre.", "media", "audio/*"),
        ):
            option = models._option({"name": name, "type": "string", "description": text})
            self.assertEqual(
                (option["kind"], option["purpose"], option["accept"]), ("FILE", purpose, accept)
            )
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "a.mid"
            clip.write_bytes(b"RIFF")
            self.assertIn("MIDI", models.data_file_problem(clip, ".mid"))
            clip.write_bytes(b"MThd\0\0\0\6")
            self.assertIsNone(models.data_file_problem(clip, ".mid"))

    def test_conversation_models_are_named_so(self):
        self.specs = [_spec("personaplex", ["s2s"]), _spec("sidon", ["s2s"])]
        labels = [models.model_settings(f"{f}_q8_0@s2s")["task_label"] for f in ("personaplex", "sidon")]  # fmt: skip
        self.assertEqual(labels, ["Voice Conversation", "Audio Enhancement"])


class SpeakerAndBeatTests(RuleTestCase):
    def test_two_recordings_are_compared_by_their_voices(self):
        limits = models.SAME_VOICE["wespeaker"]
        same = server.same_voice([1.0, 0.0], [0.9, 0.436], limits)
        self.assertEqual(same, "Probably the same voice. Similarity: 90%.")
        self.assertIn("different", server.same_voice([1.0, 0.0], [-0.1, 0.99], limits))
        self.assertIn("Not certain", server.same_voice([1.0, 0.0], [0.5, 0.866], limits))
        payload = base64.b64encode(array.array("f", [0.6, 0.8]).tobytes()).decode()
        result = {"artifacts": [{"kind": "speaker_embedding", "payload": payload}]}
        self.assertAlmostEqual(server.voice_embedding(result)[1], 0.8, places=5)
        with self.assertRaisesRegex(RuntimeError, "too short"):
            server.voice_embedding({"artifacts": []})
        self.specs = [_spec("wespeaker", ["speaker"])]
        settings = models.model_settings("wespeaker_q8_0@speaker")
        self.assertEqual((settings["route"], settings["needs_voice_ref"]), ("spk", True))

    def test_only_the_start_of_a_long_recording_is_compared(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "clip.wav"
            with wave.open(str(clip), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(100)
                out.writeframes(b"\0\0" * 500)
            self.assertIsNone(server.first_seconds(clip, 5, Path(folder)))
            with wave.open(str(server.first_seconds(clip, 2, Path(folder)))) as short:
                self.assertEqual(short.getnframes(), 200)

    def test_beats_are_read_as_a_tempo_and_bars(self):
        self.specs = [_spec("beat_this", ["midi"])]
        self.assertEqual(
            models.package_tasks(self.specs[0], self.specs[0]["packages"][0]), ["beats"]
        )
        output = {
            "schema": "beat_this.beats.v1",
            "data": {"beats": [0.5, 1.0, 1.5, 2.0], "downbeats": [0.5, 1.5]},
        }
        self.assertEqual(
            server.readable(None, {"output": output}),
            "Tempo: about 120 BPM. A line per bar, in seconds:\n0.50  1.00\n1.50  2.00",
        )

    def test_turn_decisions_are_read_as_timed_lines(self):
        speech = "background_user_speak"
        chunks = [
            {"decoded": f"<|{step}|>", "t_end_s": 0.32 * (index + 1)}
            for index, step in enumerate(
                ("background_user_silent", speech, speech, "user_turn_end")
            )
        ]
        output = {"schema": "fish_atd.v1", "data": {"chunks": chunks}}
        self.assertEqual(
            server.readable(None, {"output": output}),
            "[00:00.32–00:00.96] Speech\n[00:00.96–00:01.28] The turn ends",
        )
        silent = {"schema": "fish_atd.v1", "data": {"chunks": chunks[:1]}}
        self.assertEqual(server.readable(None, {"output": silent}), "")

    def test_a_model_that_answers_speech_is_not_speech_recognition(self):
        self.specs = [_spec("fish_realtime", ["asr"])]
        settings = models.model_settings("fish_realtime_q8_0@reply")
        self.assertEqual((settings["route"], settings["task_label"]), ("asr", "Voice Conversation"))
        package = self.specs[0]["packages"][0]
        self.assertEqual(models.package_tasks(self.specs[0], package), ["reply"])

    def test_a_family_rf_has_no_use_for_is_not_listed(self):
        self.specs = [_spec("new", ["unknown_task"]), _spec("sidon", ["s2s"])]
        with (
            patch.object(runtime, "installed", return_value={"backend": "vulkan"}),
            patch.object(runtime, "rocm_possible", return_value=False),
        ):
            self.assertEqual([row["family"] for row in models.catalogue()], ["sidon"])

    def test_each_file_of_a_package_downloads_into_its_own_folder(self):
        spec = _spec("voices", ["tts"])
        spec["packages"][0]["files"] = ["model.gguf", "voice.safetensors"]
        self.specs = [spec]

        def transfer(url, staging, _progress, _event):
            # As the real transfer: other finished files in its folder are stale.
            for stale in Path(staging).glob("*.complete"):
                stale.unlink()
            path = Path(staging) / f"{url.rsplit('/', 1)[1]}.complete"
            path.write_bytes(b"data")
            return str(path)

        with (
            patch.object(models, "missing_files", return_value=[]),
            patch("ruinedfooocus.core.hub_download._transfer_hub_file", side_effect=transfer),
        ):
            models.install("voices_q8_0")
        self.assertTrue(models.is_installed(spec["packages"][0]))
        self.addCleanup(models._DOWNLOADS.pop, "voices_q8_0", None)


class LeftoverServerTests(unittest.TestCase):
    def test_a_server_of_another_running_rf_is_left_alone(self):
        import psutil

        real = psutil.Process
        parent = real(os.getppid())
        running = f"{parent.pid} {parent.create_time():.0f}"
        for owner, stopped in (
            (running, False),
            (f"{parent.pid} 1", True),  # The id was used again by another program.
            (server._owner(), True),
            ("", True),  # Written before markers named their owner.
        ):
            stops = []
            process = SimpleNamespace(
                name=lambda: "audiocpp_server.exe",
                terminate=lambda stops=stops: stops.append(True),
                wait=lambda timeout: None,
            )
            with (
                self.subTest(owner=owner),
                tempfile.TemporaryDirectory() as folder,
                patch.object(server, "_cache", return_value=Path(folder)),
                patch.object(
                    psutil,
                    "Process",
                    side_effect=lambda *a, p=process: p if a == (987654,) else real(*a),
                ),
            ):
                marker = Path(folder) / "server.pid"
                marker.write_text(f"987654 {owner}", encoding="utf-8")
                server._stop_leftover()
                self.assertEqual((bool(stops), marker.exists()), (stopped, not stopped))


class VerifiedTests(unittest.TestCase):
    def test_only_the_recorded_gpu_builds_and_families_are_verified(self):
        record = {"gpu_vendor": "amd", "backends": ["vulkan"], "families": ["fam", "vibeasr"]}
        for vendor, backend, family, expected in (
            ("amd", "vulkan", "fam", True),
            ("amd", "vulkan", "new_family", False),
            ("amd", "vulkan", "vibeasr", True),  # Runs on the CPU everywhere.
            ("nvidia", "vulkan", "fam", False),
            ("amd", "cpu", "fam", False),
        ):
            with (
                self.subTest(vendor=vendor, backend=backend, family=family),
                patch.object(models, "_verification", return_value=record),
                patch.object(runtime, "gpu_vendor", return_value=vendor),
                patch.object(runtime, "installed", return_value={"backend": backend}),
                patch.object(runtime, "rocm_possible", return_value=False),
            ):
                self.assertIs(models.verified({"family": family}), expected)

    def test_the_rocm_build_comes_from_the_installed_release(self):
        asked = []

        def read(url):
            asked.append(url)
            return {"tag_name": "v1", "assets": []}

        with (
            patch.object(runtime, "installed", return_value={"tag": "v1", "backend": "vulkan"}),
            patch.object(runtime.platform, "system", return_value="Windows"),
            patch.object(runtime, "_read_release", side_effect=read),
            self.assertRaisesRegex(RuntimeError, "no ROCm build"),
        ):
            runtime.install_rocm()
        self.assertEqual(asked, [f"{runtime.RELEASES_API}/tags/v1"])


class MemoryEstimateTests(unittest.TestCase):
    def test_every_part_a_model_loads_counts(self):
        from ruinedfooocus.backends.audiocpp import models

        gib = 1024**3
        ids = {"auk_base_f32": 7, "auk_qwen_bf16": 6, "auk_vae_f32": 1}
        packages = [{"id": name} for name in ids]
        spec = {"family": "auk", "packages": packages}
        sizes = {name: {"weight_bytes": size * gib} for name, size in ids.items()}
        found = models._estimated_vram_bytes(spec, packages[0], packages, sizes)
        self.assertGreater(found, 14 * gib)


class EmptyFolderTests(unittest.TestCase):
    def test_only_empty_folders_inside_the_models_folder_go(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from ruinedfooocus.backends.audiocpp import models

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "audio_cpp"
            (root / "Kokoro" / "voices").mkdir(parents=True)
            (root / "Whisper").mkdir()
            (root / "Whisper" / "model.gguf").write_bytes(b"x")
            outside = Path(folder) / "other"
            outside.mkdir()
            with patch.object(models, "models_root", return_value=root):
                models._drop_empty(root / "Kokoro" / "voices")
                models._drop_empty(root / "Whisper")
                models._drop_empty(outside)
                models._drop_empty(root)
            self.assertEqual([item.name for item in root.iterdir()], ["Whisper"])
            self.assertTrue(outside.is_dir())


if __name__ == "__main__":
    unittest.main()
