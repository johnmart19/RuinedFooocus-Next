"""audio.cpp: its release builds, model specs, packages, tasks, Create/Editor wiring."""

import base64
from contextlib import contextmanager
import io
import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@contextmanager
def _stand_in_module(name, module):
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = module
    try:
        yield module
    finally:
        if previous is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


from ruinedfooocus.backends.audiocpp import models, runtime, server
from ruinedfooocus.features.generation import audiocpp_pipeline

SPEC = {
    "family": "kokoro_tts",
    "display_name": "Kokoro 82M",
    "description": "Kokoro text to speech.",
    "category": "tts",
    "tasks": ["tts"],
    "options": {
        "request": [
            {"name": "voice_id", "type": "enum", "values": ["af_heart", "bm_george"]},
            {"name": "speed", "type": "float", "default": 1},
            {"name": "seed", "type": "int"},
            {"name": "phonemes", "type": "string_list"},
        ]
    },
    "package_defaults": {
        "download": {"kind": "huggingface_snapshot", "repo": "audio-cpp/audio.cpp-gguf"}
    },
    "packages": [
        {
            "id": "kokoro_82m_q8_0",
            "format": "gguf",
            "target_directory": "Kokoro-82M-GGUF",
            "files": ["Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf"],
            "strip_prefix": "Kokoro-82M-GGUF",
        },
        {
            "id": "kokoro_rknn",
            "format": "rknn",
            "target_directory": "Kokoro-82M-GGUF",
            "files": ["rk3588/generator.rknn"],
        },
    ],
}
ASR = {
    **SPEC,
    "family": "qwen3_asr",
    "display_name": "Qwen3-ASR",
    "category": "asr",
    "tasks": ["asr"],
    "options": {
        "request": [
            {"name": "language", "type": "string"},
            {"name": "return_timestamps", "type": "bool"},
        ]
    },
    "packages": [
        {
            "id": "qwen3_asr_0_6b_q8_0",
            "format": "gguf",
            "target_directory": "Qwen3-ASR-0.6B-GGUF",
            "files": ["qwen3-asr.gguf"],
        }
    ],
}
MUSIC_EDIT = {
    **SPEC,
    "family": "ace_step",
    "display_name": "ACE-Step",
    "category": "audio_generation",
    "tasks": ["music", "edit"],
    "options": {
        "request": [
            {"name": "lyrics", "type": "string"},
            {"name": "duration_sec", "type": "float", "default": 30},
            {"name": "negative_prompt", "type": "string"},
        ]
    },
    "packages": [
        {
            "id": "ace_step_turbo",
            "format": "gguf",
            "target_directory": "ace-step",
            "files": ["model.gguf"],
        }
    ],
}
SEP = {
    **SPEC,
    "family": "htdemucs",
    "display_name": "Demucs",
    "category": "audio_tools",
    "tasks": ["sep"],
    "options": {"request": []},
    "packages": [
        {
            "id": "htdemucs_f32",
            "format": "gguf",
            "target_directory": "htdemucs",
            "files": ["htdemucs.gguf"],
        }
    ],
}
VC = {
    **SPEC,
    "family": "seed_vc",
    "display_name": "Seed-VC",
    "category": "voice_conversion",
    "tasks": ["vc", "svc"],
    "options": {"request": [{"name": "semitone_shift", "type": "int", "default": 0}]},
    "packages": [
        {
            "id": "seed_vc_base",
            "format": "gguf",
            "target_directory": "seed-vc",
            "files": ["seedvc.gguf"],
        }
    ],
}


CLONE = {
    **SPEC,
    "family": "fish_drama3",
    "display_name": "Fish Audio Drama 3",
    "category": "tts",
    "tasks": ["tts", "clone"],
    "options": {
        "request": [
            {"name": "reference_text", "type": "string"},
            {
                "name": "text_chunk_mode",
                "type": "enum",
                "preset": "text_chunk_mode_full",
                "default": "tag_aware",
            },
            {"name": "seed", "type": "int"},
            {"name": "temperature", "type": "float", "min": 0},
            {"name": "top_k", "type": "int", "min": 0},
            {"name": "encode_reference_only", "type": "bool"},
        ]
    },
    "packages": [
        {
            "id": "fish_drama3_small_iq3_xxs",
            "format": "gguf",
            "target_directory": "Drama3-small-GGUF",
            "files": ["drama3-small-IQ3_XXS.gguf"],
        }
    ],
}


def _wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 160)
    return buf.getvalue()


class AudioCppTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.manager = SimpleNamespace(
            model_paths={"audio_cpp_path": str(self.root), "cache_path": str(self.root / "cache")}
        )
        patches = [
            patch("ruinedfooocus.app.state.path_manager", self.manager, create=True),
            patch.object(runtime, "specs", return_value=[SPEC, ASR, MUSIC_EDIT, SEP, VC, CLONE]),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def tearDown(self):
        self.folder.cleanup()

    def test_the_cuda_build_fits_the_card_and_its_driver(self):
        for card, capability, driver, expected in (
            ("GTX 1060, driver 582", 6.1, (13, 0), "12.4"),
            ("RTX 2060, driver 582", 7.5, (13, 0), "12.4"),
            ("RTX 2060, driver 610", 7.5, (13, 3), "13.3"),
            ("RTX 3060, driver 582", 8.6, (13, 0), "13.3"),
            ("RTX 4090, driver 566", 8.9, (12, 7), "12.4"),
            ("RTX 5090, driver 582", 12.0, (13, 0), "13.3"),
            ("RTX 5090, driver 572", 12.0, (12, 8), None),
            ("GTX 1060, driver 537", 6.1, (12, 2), None),
            ("no answer", None, None, None),
        ):
            found = ((capability,) if capability else (), driver)
            runtime.cuda_build.cache_clear()
            self.addCleanup(runtime.cuda_build.cache_clear)
            with (
                self.subTest(card),
                patch("ruinedfooocus.packaging.cuda_selection.nvidia_devices", return_value=found),
                patch.object(runtime.platform, "system", return_value="Windows"),
            ):
                self.assertEqual(runtime.cuda_build(), expected)
                self.assertEqual(runtime._nvidia_backend(), "cuda" if expected else "vulkan")

    def test_release_assets_follow_the_gpu(self):
        with patch.object(runtime.platform, "system", return_value="Windows"):
            self.assertEqual(
                runtime.asset_names("v1", "vulkan"),
                ["audio-v1-bin-windows-x64-vulkan-portable.zip"],
            )
            self.assertEqual(
                runtime.asset_names("v1", "cuda"),
                [
                    "audio-v1-bin-windows-x64-cuda13.3.zip",
                    "audio-v1-cudart-windows-x64-cuda13.3.zip",
                ],
            )
            self.assertEqual(
                runtime.asset_names("v1", "cuda", "12.4"),
                [
                    "audio-v1-bin-windows-x64-cuda12.4.zip",
                    "audio-v1-cudart-windows-x64-cuda12.4.zip",
                ],
            )
        with patch.object(runtime.platform, "system", return_value="Linux"):
            self.assertEqual(
                runtime.asset_names("v1", "cpu"), ["audio-v1-bin-ubuntu-x64-cpu-portable.tar.gz"]
            )
            # No CUDA build for Linux: NVIDIA runs, and is recorded as, the Vulkan one.
            self.assertEqual(
                runtime.asset_names("v1", "cuda"),
                ["audio-v1-bin-ubuntu-x64-vulkan-portable.tar.gz"],
            )
            self.assertEqual(runtime.build_kind("cuda"), "vulkan")
            folder = Path(self.folder.name) / "build"
            folder.mkdir()
            (folder / "audiocpp_server").write_bytes(b"")
            receipt = Path(self.folder.name) / "old.json"
            receipt.write_text(
                json.dumps({"tag": "v1", "backend": "cuda", "directory": str(folder)}), "utf-8"
            )
            with patch.object(runtime, "_receipt", return_value=receipt):
                self.assertEqual(runtime.installed()["backend"], "vulkan")

    def test_catalogue_lists_downloadable_packages_and_install_state(self):
        rows = models.catalogue(category="tts")
        self.assertEqual([row["family"] for row in rows], ["fish_drama3", "kokoro_tts"])
        self.assertEqual(len(models.catalogue()), 6)
        kokoro = next(row for row in rows if row["family"] == "kokoro_tts")
        self.assertEqual([package["id"] for package in kokoro["packages"]], ["kokoro_82m_q8_0"])
        self.assertFalse(kokoro["packages"][0]["installed"])
        target = self.root / "Kokoro-82M-GGUF" / "kokoro-82m-q8_0.gguf"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"gguf")
        kokoro = next(
            row for row in models.catalogue(category="tts") if row["family"] == "kokoro_tts"
        )
        self.assertTrue(kokoro["packages"][0]["installed"])
        installed = models.installed_models()
        self.assertEqual(installed[0]["id"], "kokoro_82m_q8_0@tts")
        self.assertEqual(installed[0]["package_id"], "kokoro_82m_q8_0")
        self.assertEqual(installed[0]["task"], "tts")
        # The package's own GGUF: a folder with several precisions is ambiguous.
        self.assertEqual(installed[0]["path"], str(target))

    def test_create_settings_come_from_the_spec_options(self):
        settings = models.model_settings("kokoro_82m_q8_0")
        options = {option["name"]: option for option in settings["options"]}
        self.assertEqual(set(options), {"voice_id", "speed"})  # seed and phonemes are RF's
        self.assertEqual(options["voice_id"]["kind"], "COMBO")
        self.assertEqual(options["voice_id"]["choices"], ["af_heart", "bm_george"])
        self.assertFalse(options["speed"]["advanced"])

        music_settings = models.model_settings("ace_step_turbo@music")
        self.assertEqual(music_settings["task"], "music")
        self.assertTrue(music_settings["needs_prompt"])
        mopts = {option["name"]: option for option in music_settings["options"]}
        self.assertTrue(mopts["lyrics"]["multiline"])
        self.assertFalse(mopts["duration_sec"]["advanced"])
        self.assertTrue(models.model_settings("seed_vc_base@vc")["needs_voice_ref"])
        self.assertTrue(models.model_settings("qwen3_asr_0_6b_q8_0@asr")["returns_text"])

        clone_settings = models.model_settings("fish_drama3_small_iq3_xxs@clone")
        copts = {option["name"]: option for option in clone_settings["options"]}
        self.assertEqual(
            copts["text_chunk_mode"]["choices"],
            ["word_budget", "tag_aware", "japanese", "endline"],
        )
        self.assertFalse(copts["reference_text"]["advanced"])
        self.assertTrue(clone_settings["needs_prompt"])
        self.assertFalse(clone_settings["needs_voice_ref"])

    def test_installed_models_register_each_task_separately(self):
        for rel in (
            Path("ace-step/model.gguf"),
            Path("htdemucs/htdemucs.gguf"),
            Path("seed-vc/seedvc.gguf"),
            Path("Qwen3-ASR-0.6B-GGUF/qwen3-asr.gguf"),
        ):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"gguf")

        create_ids = {row["id"] for row in models.installed_models(models.CREATE_TASKS)}
        self.assertEqual(create_ids, {"ace_step_turbo@music"})
        editor_ids = {row["id"] for row in models.installed_models(models.EDITOR_TASKS)}
        self.assertEqual(
            editor_ids,
            {
                "ace_step_turbo@edit",
                "htdemucs_f32@sep",
                "seed_vc_base@vc",
                "seed_vc_base@svc",
                "qwen3_asr_0_6b_q8_0@asr",
            },
        )

    def test_create_model_values(self):
        self.assertEqual(audiocpp_pipeline.model_id("audiocpp:kokoro_82m_q8_0"), "kokoro_82m_q8_0")
        self.assertEqual(
            audiocpp_pipeline.model_id("audiocpp:ace_step_turbo@music"), "ace_step_turbo@music"
        )
        self.assertEqual(
            server.resolve_server_id("kokoro_82m_q8_0"), ("kokoro_82m_q8_0@tts", "tts")
        )
        self.assertIsNone(audiocpp_pipeline.model_id("anima.safetensors"))

    def test_server_config_maps_spec_tasks_to_server_task_codes(self):
        with patch.object(runtime, "installed", return_value={"backend": "vulkan"}):
            cfg = server._config(
                8080,
                [
                    {"id": "d@clone", "family": "fish_drama3", "path": "D:/m", "task": "clone"},
                    {"id": "a@music", "family": "ace_step", "path": "D:/m", "task": "music"},
                    {"id": "a@edit", "family": "ace_step", "path": "D:/m", "task": "edit"},
                    {"id": "k@tts", "family": "kokoro_tts", "path": "D:/m", "task": "tts"},
                    {"id": "q@asr", "family": "qwen3_asr", "path": "D:/m", "task": "asr"},
                    {"id": "s@sep", "family": "htdemucs", "path": "D:/m", "task": "sep"},
                    {"id": "v@vc", "family": "seed_vc", "path": "D:/m", "task": "vc"},
                    {"id": "v@svc", "family": "seed_vc", "path": "D:/m", "task": "svc"},
                ],
            )
        self.assertEqual(
            [m["task"] for m in cfg["models"]],
            ["clon", "gen", "gen", "tts", "asr", "sep", "vc", "svc"],
        )

    def test_to_wav_and_decode_stems_and_pipeline_tasks(self):
        import av

        # Encode a real tiny MP3 clip and verify PyAV converts it to 16-bit PCM WAV.
        mp3_path = self.root / "clip.mp3"
        with av.open(str(mp3_path), mode="w") as container:
            stream = container.add_stream("mp3", rate=24000, layout="mono")
            frame = av.AudioFrame(format="fltp", layout="mono", samples=1152)
            for p in frame.planes:
                p.update(bytes(p.buffer_size))
            frame.sample_rate = 24000
            for pkt in stream.encode(frame):
                container.mux(pkt)
            for pkt in stream.encode(None):
                container.mux(pkt)

        wav_path, created = server.to_wav(mp3_path, self.root / "cache")
        self.assertTrue(created)
        self.assertTrue(wav_path.is_file())
        with wave.open(str(wav_path), "rb") as w:
            self.assertEqual(w.getsampwidth(), 2)
        same_path, same_created = server.to_wav(wav_path, self.root / "cache")
        self.assertFalse(same_created)
        self.assertEqual(same_path, wav_path)

        b64 = base64.b64encode(_wav_bytes()).decode("ascii")
        stems, text = server.decode_task_outputs(
            {"named_audio_outputs": {"vocals": b64, "drums": b64}, "text": "ok"},
            self.root / "cache",
            prefix="sep",
        )
        self.assertEqual(len(stems), 2)
        self.assertTrue(all(p.is_file() for p in stems))
        self.assertEqual(text, "ok")

        from ruinedfooocus.core import media_files

        pipe = audiocpp_pipeline.pipeline()
        events = []
        worker_stub = SimpleNamespace(add_result=lambda *a: events.append(a))
        with (
            _stand_in_module("ruinedfooocus.app.async_worker", worker_stub),
            patch("ruinedfooocus.app.async_worker", worker_stub, create=True),
            patch.object(
                server,
                "run_task",
                side_effect=[
                    {"named_audio_outputs": {"vocals": b64, "other": b64}},
                    {"audio": b64},
                    {"audio": b64},
                    {
                        "text": "hello world",
                        "sample_rate": 16000,
                        "segments": [
                            {
                                "start_sample": 0,
                                "end_sample": 16000,
                                "confidence": 1,
                                "text": "hello world",
                            }
                        ],
                    },
                ],
            ) as mock_run,
            patch.object(media_files, "audio_info", return_value={"duration": 0.01}),
            patch.object(models, "is_installed", return_value=True),
        ):
            sep_res = pipe.process(
                {
                    "task_id": 1,
                    audiocpp_pipeline.MODEL_KEY: "htdemucs_f32@sep",
                    "media_audio_path": str(wav_path),
                    "seed": 42,
                }
            )
            self.assertEqual(len(sep_res), 2)
            vc_res = pipe.process(
                {
                    "task_id": 2,
                    audiocpp_pipeline.MODEL_KEY: "seed_vc_base@vc",
                    "media_audio_path": str(wav_path),
                    "media_voice_path": str(wav_path),
                    "seed": 42,
                }
            )
            self.assertEqual(len(vc_res), 1)
            self.assertEqual(
                mock_run.call_args_list[1].args[1]["voice_ref"], str(wav_path.resolve())
            )
            clone_res = pipe.process(
                {
                    "task_id": 4,
                    audiocpp_pipeline.MODEL_KEY: "fish_drama3_small_iq3_xxs@clone",
                    "prompt": "Speak with warmth.",
                    "media_audio_path": str(wav_path),
                    # Drama 3 refuses a recording without its words.
                    "comfy_template_options": {"audiocpp": {"reference_text": "Hello."}},
                    "seed": 42,
                }
            )
            self.assertEqual(len(clone_res), 1)
            clone_req = mock_run.call_args_list[2].args[1]
            self.assertEqual(clone_req["voice_ref"], str(wav_path.resolve()))
            self.assertNotIn("audio", clone_req)
            self.assertEqual(clone_req["text"], "Speak with warmth.")
            asr_res = pipe.process(
                {
                    "task_id": 3,
                    audiocpp_pipeline.MODEL_KEY: "qwen3_asr_0_6b_q8_0@asr",
                    "media_video_path": str(mp3_path),
                    "comfy_template_options": {
                        "audiocpp": {"language": "en", "return_timestamps": True}
                    },
                    "seed": 42,
                }
            )
            self.assertEqual(asr_res, [])
            # Every ASR option reaches the server, not only the language.
            asr_req = mock_run.call_args_list[3].args[1]
            self.assertEqual(asr_req["options"], {"language": "en", "return_timestamps": True})
            self.assertIn((3, "text", "hello world\n\n[00:00.00–00:01.00] hello world"), events)

    def test_editor_media_workflows_include_audiocpp_for_audio_and_video(self):
        from ruinedfooocus.server.routes import editor as editor_routes

        for rel in (
            Path("htdemucs/htdemucs.gguf"),
            Path("seed-vc/seedvc.gguf"),
            Path("Qwen3-ASR-0.6B-GGUF/qwen3-asr.gguf"),
            Path("Drama3-small-GGUF/drama3-small-IQ3_XXS.gguf"),
        ):
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"gguf")

        with patch(
            "ruinedfooocus.features.generation.comfy_templates.template_index", return_value={}
        ):
            audio_rows = editor_routes.get_media_workflows("audio")["workflows"]
            video_rows = editor_routes.get_media_workflows("video")["workflows"]

        by_id = {r["template"]: r for r in audio_rows}
        self.assertIn("audiocpp:htdemucs_f32@sep", by_id)
        self.assertEqual(by_id["audiocpp:htdemucs_f32@sep"]["makes"], "audio")
        self.assertTrue(by_id["audiocpp:seed_vc_base@vc"]["voice_ref"])
        self.assertIn("audiocpp:fish_drama3_small_iq3_xxs@clone", by_id)
        self.assertFalse(by_id["audiocpp:fish_drama3_small_iq3_xxs@clone"]["voice_ref"])
        self.assertEqual(by_id["audiocpp:fish_drama3_small_iq3_xxs@clone"]["makes"], "audio")
        self.assertEqual(by_id["audiocpp:qwen3_asr_0_6b_q8_0@asr"]["makes"], "text")
        self.assertEqual([r["template"] for r in video_rows], ["audiocpp:qwen3_asr_0_6b_q8_0@asr"])
        # Every option says where its value goes: the group the pipeline reads.
        for row in audio_rows:
            for option in row["options"]:
                self.assertEqual(
                    option["targets"], [{"template": "audiocpp", "key": option["name"]}]
                )

    def test_editor_values_reach_the_audiocpp_request_body(self):
        # The values the frontend test sends for a Drama 3 clone row, as
        # job_settings passes them through: explicit 0 and false are kept.
        from ruinedfooocus.core import media_files

        wav = self.root / "voice.wav"
        wav.write_bytes(_wav_bytes())
        sent = []

        class Response:
            ok = True
            status_code = 200

            def json(self):
                return {"result": {"audio": base64.b64encode(_wav_bytes()).decode("ascii")}}

        worker_stub = SimpleNamespace(add_result=lambda *a: None)
        with (
            _stand_in_module("ruinedfooocus.app.async_worker", worker_stub),
            patch.object(server, "ensure_running", return_value=1234),
            patch(
                "requests.post",
                side_effect=lambda url, json, timeout: sent.append((url, json)) or Response(),
            ),
            patch.object(media_files, "audio_info", return_value={"duration": 0.01}),
            patch.object(models, "is_installed", return_value=True),
        ):
            audiocpp_pipeline.pipeline().process(
                {
                    "task_id": 7,
                    audiocpp_pipeline.MODEL_KEY: "fish_drama3_small_iq3_xxs@clone",
                    "prompt": "Hello there.",
                    "media_audio_path": str(wav),
                    "seed": 5,
                    "comfy_template_options": {
                        "audiocpp": {
                            "reference_text": "Spoken words.",
                            "top_k": 0,
                            "encode_reference_only": False,
                            "temperature": 0.7,
                        }
                    },
                }
            )
        url, body = sent[0]
        self.assertTrue(url.endswith("/v1/tasks/run"))
        self.assertEqual(body["model"], "fish_drama3_small_iq3_xxs@clone")
        self.assertEqual(
            body["request"]["options"],
            {
                "reference_text": "Spoken words.",
                "top_k": 0,
                "encode_reference_only": False,
                "temperature": 0.7,
            },
        )

    def test_catalogue_includes_vram_estimate_including_companion_component(self):
        spec = {
            "family": "yue2",
            "display_name": "YuE 2",
            "category": "audio_generation",
            "tasks": ["music"],
            "package_defaults": {
                "download": {"kind": "huggingface_snapshot", "repo": "owner/yue2-gguf"}
            },
            "packages": [
                {
                    "id": "yue2_main_q8_0",
                    "format": "gguf",
                    "target_directory": "YuE2",
                    "files": ["yue2-q8_0.gguf"],
                },
                {
                    "id": "yue2_vae_f16",
                    "format": "gguf",
                    "target_directory": "YuE2",
                    "files": ["yue2-vae-f16.gguf"],
                },
            ],
        }
        fake_sizes = {
            "owner/yue2-gguf@main": {
                "yue2-q8_0.gguf": 4 * 1024**3,
                "yue2-vae-f16.gguf": 256 * 1024**2,
            }
        }
        with (
            patch.object(runtime, "specs", return_value=[spec]),
            patch.object(models, "_catalogue_file_sizes", return_value=fake_sizes),
        ):
            rows = models.catalogue()
        self.assertEqual(len(rows), 1)
        by_id = {pkg["id"]: pkg for pkg in rows[0]["packages"]}
        self.assertTrue(by_id["yue2_vae_f16"]["component"])
        self.assertIsNone(by_id["yue2_vae_f16"]["vram_bytes"])
        self.assertFalse(by_id["yue2_main_q8_0"]["component"])
        # 4 GiB weights + 256 MiB companion + 20% runtime buffer
        expected_vram = 4 * 1024**3 + 256 * 1024**2 + int(4 * 1024**3 * 0.2)
        self.assertEqual(by_id["yue2_main_q8_0"]["vram_bytes"], expected_vram)


if __name__ == "__main__":
    unittest.main()
