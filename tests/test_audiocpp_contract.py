"""audio.cpp model contract: package variants, exact model files, options and their
scopes, adapters and reloads, validation, structured results and package files.
Fixtures stand in for specs and weights; nothing here needs installed models."""

import base64
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ruinedfooocus.backends.audiocpp import models, runtime, server
from ruinedfooocus.features.generation import audiocpp_pipeline, template_options

HF = {"download": {"kind": "huggingface_snapshot", "repo": "audio-cpp/audio.cpp-gguf"}}


def _package(package_id, directory, filename):
    return {
        "id": package_id,
        "format": "gguf",
        "target_directory": directory,
        "files": [f"{directory}/{filename}"],
        "strip_prefix": directory,
    }


QWEN3_TTS = {
    "family": "qwen3_tts",
    "display_name": "Qwen3 TTS",
    "tasks": ["tts", "clone", "design"],
    "options": {
        "request": [
            {"name": "instruct", "type": "string", "required": False},
            {"name": "temperature", "type": "float", "min": 0, "max": 2, "required": False},
            {"name": "reference_text", "type": "string", "required": False},
        ],
        "session": [
            {"name": "lora", "type": "path", "required": False},
            {"name": "lora_scale", "type": "float", "default": 1.0, "required": False},
            {"name": "mem_saver", "type": "bool", "required": False},
            {"name": "talker_graph_arena_mb", "type": "int", "required": False},
        ],
    },
    "package_defaults": HF,
    "packages": [
        _package("qwen3_tts_1_7b_base_q8_0", "Qwen3-TTS-Base", "base-q8_0.gguf"),
        _package("qwen3_tts_1_7b_base_bf16", "Qwen3-TTS-Base", "base-bf16.gguf"),
        _package("qwen3_tts_1_7b_customvoice_q8_0", "Qwen3-TTS-Custom", "custom.gguf"),
        _package("qwen3_tts_1_7b_voicedesign_q8_0", "Qwen3-TTS-Design", "design.gguf"),
    ],
}
YUE2_ROOT = "Yue2-3B-GGUF"
YUE2_RS = f"{YUE2_ROOT}/rs-ftw-4.6b"
YUE2_SIDECARS = [
    f"{YUE2_ROOT}/sidecars/{name}"
    for name in (
        "yue2-model-config.json",
        "yue2-generation-config.json",
        "yue2-qwen.tiktoken",
        "yue2-vae-config.json",
    )
]
YUE2 = {
    "family": "yue2",
    "tasks": ["music"],
    "options": {
        "request": [
            {"name": "style", "type": "string", "required": True},
            {"name": "lyrics", "type": "string"},
            {"name": "num_inference_steps", "type": "int", "min": 1, "default": 8},
            {"name": "stop_after", "type": "enum", "values": ["abc", "semantic", "audio"]},
        ],
        "session": [
            {"name": "model_gguf", "type": "string", "default": "yue2-3b-q8_0.gguf"},
            {"name": "vae_gguf", "type": "string", "default": "yue2-vae-f16.gguf"},
            {"name": "ar_lora", "type": "string"},
            {"name": "ar_lora_scale", "type": "float", "default": 1.0},
            {"name": "nar_lora", "type": "string"},
            {"name": "nar_lora_scale", "type": "float", "default": 1.0},
        ],
    },
    "package_defaults": HF,
    "packages": [
        {
            **_package(
                f"yue2_rs_ftw_4_6b_{precision}", YUE2_RS, f"yue2-rs-ftw-4.6b-{precision}.gguf"
            ),
            "files": [f"rs-ftw-4.6b/yue2-rs-ftw-4.6b-{precision}.gguf"],
            "strip_prefix": "rs-ftw-4.6b",
        }
        for precision in ("bf16", "q8_0")
    ]
    + [
        {
            **_package(package, YUE2_ROOT, filename),
            "files": [f"{YUE2_ROOT}/{filename}", *YUE2_SIDECARS],
        }
        for package, filename in (
            ("yue2_main_bf16", "yue2-3b-bf16.gguf"),
            ("yue2_vae_f16", "yue2-vae-f16.gguf"),
        )
    ],
}
LATENTSYNC = {
    "family": "latentsync",
    "tasks": ["sfx"],
    "options": {
        "request": [{"name": "reference_video_file", "type": "path", "required": True}],
    },
    "package_defaults": HF,
    "packages": [_package("latentsync_q8_0", "LatentSync", "latentsync.gguf")],
}
DIAR = {
    "family": "sortformer_diar",
    "tasks": ["diar"],
    "options": {"request": []},
    "package_defaults": HF,
    "packages": [_package("sortformer_q8_0", "Sortformer", "sortformer.gguf")],
}
MIDI = {
    "family": "muscriptor",
    "tasks": ["midi"],
    "options": {"request": [{"name": "words_file", "type": "path_list"}]},
    "package_defaults": HF,
    "packages": [_package("muscriptor_q8_0", "Muscriptor", "muscriptor.gguf")],
}
AUK = {
    "family": "auk",
    "tasks": ["tts"],
    "options": {"request": []},
    "package_defaults": HF,
    "packages": [
        {
            "id": "auk_small",
            "format": "gguf",
            "target_directory": "AuK",
            "files": ["AuK/auk-small.gguf", "AuK/tokenizer.json"],
            "strip_prefix": "AuK",
        },
        {
            "id": "auk_large",
            "format": "gguf",
            "target_directory": "AuK",
            "files": ["AuK/auk-large.gguf", "AuK/tokenizer.json"],
            "strip_prefix": "AuK",
        },
    ],
}
QWEN3_ASR = {
    "family": "qwen3_asr",
    "tasks": ["asr"],
    "options": {
        "request": [
            {
                "name": "return_timestamps",
                "type": "bool",
                "description": "Word timestamps; requires forced_aligner_path when enabled.",
            }
        ],
        "session": [{"name": "forced_aligner_path", "type": "path", "description": "Aligner."}],
    },
    "package_defaults": HF,
    "packages": [_package("qwen3_asr_q8_0", "Qwen3-ASR", "asr.gguf")],
}
ALIGNER = {
    "family": "qwen3_forced_aligner",
    "tasks": ["align"],
    "options": {"request": []},
    "package_defaults": HF,
    "packages": [_package("aligner_q8_0", "Aligner", "aligner.gguf")],
}
SPECS = [QWEN3_TTS, YUE2, LATENTSYNC, DIAR, MIDI, AUK, QWEN3_ASR, ALIGNER]


def _outcome(function, *args):
    try:
        function(*args)
        return "ok"
    except Exception as error:
        return type(error).__name__


class AudioCppContractTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        manager = SimpleNamespace(
            model_paths={"audio_cpp_path": str(self.root), "cache_path": str(self.root / "cache")}
        )
        for item in (
            patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            patch.object(runtime, "specs", return_value=SPECS),
            patch.object(runtime, "installed", return_value={"backend": "vulkan"}),
            # The repository listing: every file the stand-in specs name is published.
            patch.object(
                models,
                "_repo_files",
                side_effect=lambda repo, revision: self.published,
            ),
        ):
            item.start()
            self.addCleanup(item.stop)
        self.published = frozenset(
            name for spec in SPECS for package in spec["packages"] for name in package["files"]
        )
        models._AVAILABILITY.clear()
        self.addCleanup(models._AVAILABILITY.clear)
        server._SESSIONS.clear()
        self.addCleanup(server._SESSIONS.clear)

    def tearDown(self):
        self.folder.cleanup()

    def install(self, *paths):
        for relative in paths:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"gguf")

    def test_options_a_task_cannot_use_are_not_shown(self):
        stable_audio = {
            "family": "stable_audio",
            "tasks": ["music", "edit"],
            "languages": ["en"],
            "options": {
                "request": [
                    {
                        "name": "prompt",
                        "type": "string",
                        "description": "Fallback text prompt when text_input is absent.",
                    },
                    {
                        "name": "init_noise_level",
                        "type": "float",
                        "description": "Audio-conditioned generation strength.",
                    },
                    {
                        "name": "audio_input_kind",
                        "type": "enum",
                        "values": ["init_audio"],
                        "description": "How to use audio_input.",
                    },
                    {
                        "name": "inpaint_mask_start_sec",
                        "type": "string",
                        "description": "Inpaint region starts.",
                    },
                    {"name": "duration_sec", "type": "float", "description": "Length."},
                ],
            },
            "package_defaults": HF,
            "packages": [_package("stable_audio_q8_0", "StableAudio", "sa.gguf")],
        }
        with patch.object(runtime, "specs", return_value=[*SPECS, stable_audio]):
            music = models.model_settings("stable_audio_q8_0@music")
            edit = models.model_settings("stable_audio_q8_0@edit")
        names = lambda settings: [o["name"] for o in settings["options"]]  # noqa: E731
        # No input audio in Create, RF sends the text itself, and "en" is no choice.
        self.assertEqual(names(music), ["duration_sec"])
        self.assertEqual(
            names(edit),
            ["init_noise_level", "audio_input_kind", "inpaint_mask_start_sec", "duration_sec"],
        )

    def test_options_the_runtime_always_ignores_are_not_shown(self):
        ignored = (
            {
                "name": "max_batch",
                "type": "int",
                "description": "Deprecated compatibility option; ignored with a warning.",
            },
            {
                "name": "language",
                "type": "string",
                "description": "Accepted and ignored. Granite has no language input.",
            },
        )
        for entry in ignored:
            self.assertIsNone(models._option(entry), entry["name"])
        kept = {
            "name": "cfg",
            "type": "float",
            "description": "Diffusion CFG; ignored by turbo checkpoints.",
        }
        self.assertIsNotNone(models._option(kept))

    def test_support_tabs_follow_the_limits_and_the_verification_record(self):
        spec = {"family": "fam"}
        packages = [{"component": False, "vram_bytes": 8 * 1024**3}]
        record = {"experimental": {"fam_x": "Works in part."}, "notes": {"fam": "A note."}}
        with (
            patch.object(models, "_verification", return_value=record),
            patch.object(models, "_gpu_total", return_value=24 * 1024**3),
        ):
            self.assertEqual(
                models.support(spec, packages, "Needs CUDA."), ("unsupported", "Needs CUDA.")
            )
            self.assertEqual(models.support(spec, packages, None), ("supported", "A note."))
            self.assertEqual(
                models.support({"family": "fam_x"}, packages, None),
                ("experimental", "Works in part."),
            )
            big = [{"component": False, "vram_bytes": 39 * 1024**3}]
            status, why = models.support(spec, big, None)
            self.assertEqual(status, "unsupported")
            self.assertIn("39 GB", why)

    def test_a_model_brings_the_other_models_it_loads(self):
        codec = {"family": "miocodec", "packages": [{"id": "miocodec_q8_0"}]}
        vad = {
            "family": "firered_vad",
            "tasks": ["vad"],
            "packages": [{"id": "firered_vad_f32"}],
        }
        miotts = {"family": "miotts", "packages": [{"id": "miotts_q8"}]}
        asr = {
            "family": "sense_asr",
            "options": {"session": [{"name": "vad_model_path"}]},
            "packages": [{"id": "sense_q8"}],
        }
        specs = [codec, vad, miotts, asr]

        def find(package_id):
            for spec in specs:
                for package in spec["packages"]:
                    if package["id"] == package_id:
                        return spec, package
            return None, None

        with (
            patch.object(models.runtime, "specs", return_value=specs),
            patch.object(models, "find_package", side_effect=find),
            patch.object(models, "is_installed", return_value=False),
        ):
            self.assertEqual([p["id"] for p in models._cross_parts(miotts)], ["miocodec_q8_0"])
            self.assertEqual([p["id"] for p in models._cross_parts(asr)], ["firered_vad_f32"])
        with (
            patch.object(models.runtime, "specs", return_value=specs),
            patch.object(models, "find_package", side_effect=find),
            patch.object(models, "is_installed", return_value=True),
        ):
            # Already installed (any VAD family will do): nothing more to download.
            self.assertEqual(models._cross_parts(asr), [])

    def test_fireredtts3_instruct_edits_through_its_tts_route(self):
        spec = {
            "family": "fireredtts3",
            "tasks": ["tts", "clone", "design"],
            "packages": [{"id": "fireredtts3_instruct_q8_0"}, {"id": "fireredtts3_base_q8_0"}],
        }
        instruct, base = (models.package_tasks(spec, p) for p in spec["packages"])
        self.assertEqual(instruct, ["clone", "design", "edit"])
        self.assertEqual(base, ["clone"])
        self.assertEqual(models.task_route("fireredtts3", "edit"), "tts")
        self.assertEqual(models.task_route("fireredtts3", "tts"), "tts")
        self.assertEqual(models.task_route("stable_audio", "edit"), "gen")

    def test_package_variants_run_only_their_own_tasks(self):
        spec = QWEN3_TTS
        tasks = {p["id"]: models.package_tasks(spec, p) for p in spec["packages"]}
        self.assertEqual(tasks["qwen3_tts_1_7b_base_q8_0"], ["clone"])
        self.assertEqual(tasks["qwen3_tts_1_7b_customvoice_q8_0"], ["tts"])
        self.assertEqual(tasks["qwen3_tts_1_7b_voicedesign_q8_0"], ["design"])
        soulx = {
            "family": "soulx_singer",
            "tasks": ["music", "svc"],
            "packages": [{"id": "soulx_singer_svs_q8_0"}, {"id": "soulx_singer_svc_q8_0"}],
        }
        self.assertEqual(
            [models.package_tasks(soulx, p) for p in soulx["packages"]], [["music"], ["svc"]]
        )
        irodori = {
            "family": "irodori_tts",
            "tasks": ["tts", "clone", "design"],
            "packages": [{"id": "irodori_tts_500m_v3_q8_0"}, {"id": "irodori_tts_v4_small_q8_0"}],
        }
        self.assertEqual(
            [models.package_tasks(irodori, p) for p in irodori["packages"]],
            [["tts", "clone"], ["tts", "clone", "design"]],
        )
        self.install("Qwen3-TTS-Custom/custom.gguf", "Qwen3-TTS-Design/design.gguf")
        ids = {entry["id"]: entry["route"] for entry in models.installed_models(models.ALL_TASKS)}
        self.assertEqual(
            ids,
            {
                "qwen3_tts_1_7b_customvoice_q8_0@tts": "tts",
                "qwen3_tts_1_7b_voicedesign_q8_0@design": "vdes",
            },
        )

    def test_two_precisions_in_one_folder_load_their_own_file(self):
        self.install("Qwen3-TTS-Base/base-q8_0.gguf", "Qwen3-TTS-Base/base-bf16.gguf")
        with patch.object(server, "backend", return_value="vulkan"):
            config = server._config(1, models.installed_models(models.ALL_TASKS))
        paths = {entry["id"]: entry["path"] for entry in config["models"]}
        self.assertTrue(paths["qwen3_tts_1_7b_base_q8_0@clone"].endswith("base-q8_0.gguf"))
        self.assertTrue(paths["qwen3_tts_1_7b_base_bf16@clone"].endswith("base-bf16.gguf"))

    def test_video_families_run_as_talking_video_in_the_editor(self):
        self.install("LatentSync/latentsync.gguf")
        row = next(r for r in models.catalogue() if r["family"] == "latentsync")
        self.assertIsNone(row["limitation"])
        self.assertEqual([u["task"] for u in row["packages"][0]["uses"]], ["talking"])
        entry = next(
            e for e in models.installed_models(models.ALL_TASKS) if e["family"] == "latentsync"
        )
        self.assertEqual((entry["id"], entry["route"]), ("latentsync_q8_0@talking", "gen"))
        settings = models.model_settings("latentsync_q8_0@talking")
        self.assertEqual((settings["source"], settings["output"]), ("audio", "video"))

    def test_rgb24_frames_become_an_mp4_with_the_driving_audio(self):
        import av
        import numpy as np

        from ruinedfooocus.core import media_files

        width, height, fps = 33, 17, 25

        def chunk(index, frames, shade):
            pixels = np.full((frames, height, width, 3), shade, dtype=np.uint8)
            return {
                "id": f"video_{index}",
                "kind": "custom",
                "payload": base64.b64encode(pixels.tobytes()).decode(),
                "meta": {
                    "format": "rgb24",
                    "width": str(width),
                    "height": str(height),
                    "frames": str(frames),
                    "fps": str(fps),
                    "chunk_index": str(index),
                },
            }

        # Two seconds of audio; 15 + 10 frames at 25 fps = one second of video.
        audio = self.root / "speech.wav"
        with av.open(str(audio), mode="w") as container:
            stream = container.add_stream("pcm_s16le", rate=16000)
            stream.layout = "mono"
            frame = av.AudioFrame.from_ndarray(
                np.zeros((1, 32000), dtype=np.int16), format="s16", layout="mono"
            )
            frame.sample_rate = 16000
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        result = {"artifacts": [chunk(1, 10, 200), chunk(0, 15, 50), {"kind": "midi"}]}
        out = server.save_video(result, self.root / "out" / "talk.mp4", audio=audio)
        info = media_files.video_info(out)
        self.assertEqual((info["width"], info["height"], info["frames"]), (34, 18, 25))
        with av.open(str(out)) as container:
            kinds = sorted(s.type for s in container.streams)
            sound = next(s for s in container.streams if s.type == "audio")
            seconds = float(sound.duration * sound.time_base)
            first = next(container.decode(video=0)).to_ndarray(format="rgb24")
        self.assertEqual(kinds, ["audio", "video"])
        self.assertAlmostEqual(seconds, 1.0, delta=0.1)  # cut at the video's end
        self.assertLess(abs(int(first[5, 5, 0]) - 50), 12)  # chunk 0 comes first

        # A rate that is no whole number keeps the clip's length.
        fps = 12.5
        slow = server.save_video({"artifacts": [chunk(0, 25, 50)]}, self.root / "slow.mp4")
        self.assertAlmostEqual(media_files.video_info(slow)["duration"], 2.0, places=2)

        broken = {
            "artifacts": [dict(chunk(0, 3, 0), meta={**chunk(0, 3, 0)["meta"], "frames": "4"})]
        }
        with self.assertRaises(RuntimeError):
            server.save_video(broken, self.root / "out" / "bad.mp4")
        self.assertFalse((self.root / "out" / "bad.mp4").exists())
        with self.assertRaises(RuntimeError):
            server.save_video({"artifacts": []}, self.root / "out" / "none.mp4")

    def test_options_keep_scopes_required_flags_files_and_lists(self):
        settings = models.model_settings("qwen3_tts_1_7b_voicedesign_q8_0@design")
        self.assertEqual(settings["route"], "vdes")
        self.assertEqual([o["name"] for o in settings["session_options"]], ["mem_saver"])
        self.assertEqual(settings["adapters"][0]["name"], "lora")
        controls = template_options.audiocpp_options(settings)
        groups = {o["name"]: o["targets"][0]["template"] for o in controls}
        self.assertEqual(groups["temperature"], "audiocpp")
        self.assertEqual(groups["mem_saver"], "audiocpp_session")
        self.assertEqual(groups["lora"], "audiocpp_adapters")
        self.assertEqual(groups["lora_scale"], "audiocpp_adapters")
        yue = models.model_settings("yue2_rs_ftw_4_6b_q8_0@music")
        self.assertEqual(yue["required"], [])
        self.assertTrue(yue["needs_prompt"])
        self.assertEqual(audiocpp_pipeline.request_options({}, yue)["num_inference_steps"], 48)
        main = models.model_settings("yue2_main_bf16@music")
        self.assertEqual(audiocpp_pipeline.request_options({}, main)["num_inference_steps"], 32)
        self.assertEqual([s["part"] for s in yue["adapters"]], ["AR", "NAR"])
        midi = models.model_settings("muscriptor_q8_0@midi")
        words = next(o for o in midi["options"] if o["name"] == "words_file")
        self.assertTrue(words["list"])

    def test_validation_rejects_missing_required_and_out_of_range(self):
        self.install(f"{YUE2_RS}/yue2-rs-ftw-4.6b-q8_0.gguf", "Qwen3-TTS-Design/design.gguf")
        ref = "yue2_rs_ftw_4_6b_q8_0@music"
        self.assertEqual(models.validate(ref, {}), [])
        self.assertEqual(models.validate(ref, {"style": "pop"}), [])
        self.assertEqual(
            models.validate("qwen3_tts_1_7b_voicedesign_q8_0@design", {"temperature": 3}),
            ["'temperature' must be at most 2."],
        )
        self.assertEqual(
            models.validate("qwen3_tts_1_7b_voicedesign_q8_0@design", {"temperature": 0}), []
        )

    def test_adapters_reload_the_model_and_clearing_restores_the_base(self):
        self.install("Qwen3-TTS-Design/design.gguf")
        adapters = models.adapters_root("qwen3_tts")
        adapters.mkdir(parents=True)
        (adapters / "a.safetensors").write_bytes(b"a")
        (adapters / "b.safetensors").write_bytes(b"b")
        ref = "qwen3_tts_1_7b_voicedesign_q8_0@design"
        settings = models.model_settings(ref)

        def entry_for(chosen):
            gen_data = {"comfy_template_options": {"audiocpp_adapters": chosen}}
            session, load = audiocpp_pipeline.session_scopes(gen_data, settings)
            server.use_session(ref, session, load)
            config = server._config(1, models.installed_models(models.ALL_TASKS))
            return next(e for e in config["models"] if e["id"] == ref)

        self.assertNotIn("session_options", entry_for({}))
        a = entry_for({"lora": "a.safetensors", "lora_scale": 0.5})
        # The server only reads session options keyed by family.
        self.assertEqual(Path(a["session_options"]["qwen3_tts.lora"]).name, "a.safetensors")
        self.assertEqual(a["session_options"]["qwen3_tts.lora_scale"], 0.5)
        b = entry_for({"lora": "b.safetensors"})
        self.assertEqual(Path(b["session_options"]["qwen3_tts.lora"]).name, "b.safetensors")
        self.assertNotIn("qwen3_tts.lora_scale", b["session_options"])
        self.assertEqual(
            entry_for({"lora": "a.safetensors"})["session_options"]["qwen3_tts.lora"],
            a["session_options"]["qwen3_tts.lora"],
        )
        self.assertNotIn("session_options", entry_for({"lora": "None"}))
        with self.assertRaisesRegex(ValueError, "not installed"):
            entry_for({"lora": "gone.safetensors"})

    def test_structured_results_become_timed_text(self):
        found = server.details(
            {
                "text": "",
                "speaker_turns": [
                    {
                        "start_sample": 0,
                        "end_sample": 24000,
                        "speaker_id": "spk0",
                        "confidence": 1,
                        "text": "Hi",
                    },
                    {
                        "start_sample": 24000,
                        "end_sample": 48000,
                        "speaker_id": "spk1",
                        "confidence": 1,
                    },
                ],
            },
            sample_rate=16000,
        )
        self.assertEqual(found["speaker_turns"][1]["end"], 3.0)
        self.assertEqual(
            server.readable("", found),
            "[00:00.00–00:01.50] spk0: Hi\n[00:01.50–00:03.00] spk1",
        )
        words = server.details(
            {
                "words": [
                    {"word": "Hello", "start_sample": 0, "end_sample": 8000, "confidence": 0},
                    {"word": "there", "start_sample": 8000, "end_sample": 16000, "confidence": 0},
                ]
            },
            sample_rate=16000,
        )
        self.assertEqual(
            server.readable("Hello there", words), "Hello there\n\n[00:00.00–00:01.00] Hello there"
        )
        labels = server.details({"custom_schema_output": {"labels": [["Speech", 0.9]]}})
        self.assertEqual(json.loads(server.readable(None, labels)), {"labels": [["Speech", 0.9]]})

    def test_midi_artifacts_are_saved_as_files(self):
        payload = base64.b64encode(b"MThd").decode("ascii")
        files = server.save_artifacts(
            {"artifacts": [{"id": "notes", "kind": "midi", "payload": payload, "meta": {}}]},
            self.root / "cache",
            "midi",
            {"midi": ".mid"},
        )
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0].suffix, ".mid")
        self.assertEqual(files[0].read_bytes(), b"MThd")

    def test_removing_one_variant_keeps_files_a_sibling_uses(self):
        self.install("AuK/auk-small.gguf", "AuK/auk-large.gguf", "AuK/tokenizer.json")
        models.remove("auk_small")
        self.assertFalse((self.root / "AuK/auk-small.gguf").exists())
        self.assertTrue((self.root / "AuK/tokenizer.json").exists())
        self.assertTrue(models.is_installed(AUK["packages"][1]))
        models.remove("auk_large")
        self.assertFalse((self.root / "AuK").exists())

    def transfer(self, behaviour=None):
        """A stand-in for the streamed Hugging Face transfer: writes the file into
        staging, unless ``behaviour(name, staging, event)`` raises or returns early."""

        def fake(url, staging, progress, event, **_kwargs):
            name = url.split("/resolve/main/", 1)[1]
            self.fetched.append(name)
            if behaviour is not None:
                behaviour(name, Path(staging), event)
            target = Path(staging) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"new " + name.encode())
            progress(4, 4, 0)
            return target

        self.fetched = []
        return patch("ruinedfooocus.core.hub_download._transfer_hub_file", side_effect=fake)

    def test_minimax_precision_binds_the_package_components(self):
        session = {
            "language_model_gguf": "language_model_q4_0.gguf",
            "rvq_depth_decoder_gguf": "rvq_depth_decoder_q8_0.gguf",
            "flow_transformer_gguf": "transformer_q4_0.gguf",
        }
        spec = {
            "family": "minimax_music3",
            "tasks": ["music"],
            "package_defaults": HF,
            "options": {
                "session": [
                    {"name": key, "type": "string", "default": value}
                    for key, value in session.items()
                ]
            },
            "packages": [],
        }
        for precision in ("q4_0", "q8_0", "bf16"):
            package = {
                "id": f"minimax_{precision}",
                "format": "gguf",
                "target_directory": "MiniMax",
                "files": [
                    f"language_model_{precision}.gguf",
                    f"transformer_{precision}.gguf",
                    "rvq_depth_decoder_bf16.gguf"
                    if precision == "bf16"
                    else "rvq_depth_decoder_q8_0.gguf",
                    "vocoder.gguf",
                ],
            }
            spec["packages"].append(package)
        self.assertEqual(models.model_file_option(spec, spec["packages"][0]), {})
        with patch.object(runtime, "specs", return_value=[spec]):
            self.install("MiniMax/language_model_q8_0.gguf", "MiniMax/vocoder.gguf")
            self.assertEqual(models.installed_models(), [])
            entries = models.installed_models(include_partial=True)
            self.assertEqual([entry["package_id"] for entry in entries], ["minimax_q8_0"])
            config = server._entry(entries[0])
            self.assertEqual(
                config["session_options"],
                {
                    "minimax_music3.language_model_gguf": "language_model_q8_0.gguf",
                    "minimax_music3.flow_transformer_gguf": "transformer_q8_0.gguf",
                },
            )
        self.assertEqual(
            models.model_file_option(spec, spec["packages"][2]),
            {
                "language_model_gguf": "language_model_bf16.gguf",
                "rvq_depth_decoder_gguf": "rvq_depth_decoder_bf16.gguf",
                "flow_transformer_gguf": "transformer_bf16.gguf",
            },
        )

    def test_job_repairs_only_missing_files_and_reports_progress(self):
        self.install("AuK/tokenizer.json")
        data = {audiocpp_pipeline.MODEL_KEY: "auk_small@tts"}
        reports = []
        args = dict(
            check_cancelled=lambda: None,
            cancelled=lambda: False,
            report=lambda package, status: reports.append((package, status)),
        )
        with self.transfer():
            with self.assertRaisesRegex(ValueError, "Go online"):
                audiocpp_pipeline.prepare_packages(data, offline=True, **args)
            self.assertEqual(self.fetched, [])
            audiocpp_pipeline.prepare_packages(data, offline=False, **args)
            audiocpp_pipeline.prepare_packages(data, offline=False, **args)
        self.assertEqual(self.fetched, ["AuK/auk-small.gguf"])
        self.assertTrue(any(status.get("file") == "auk-small.gguf" for _, status in reports))
        self.assertEqual((self.root / "AuK/tokenizer.json").read_bytes(), b"gguf")

    def test_yue2_rs_ftw_loads_the_selected_bundle_without_component_overrides(self):
        for precision in ("bf16", "q8_0"):
            self.install(f"{YUE2_RS}/yue2-rs-ftw-4.6b-{precision}.gguf")
        entries = {entry["id"]: server._entry(entry) for entry in models.installed_models()}
        for precision in ("bf16", "q8_0"):
            ref = f"yue2_rs_ftw_4_6b_{precision}@music"
            config = entries[ref]
            self.assertEqual(
                Path(config["path"]), self.root / YUE2_RS / f"yue2-rs-ftw-4.6b-{precision}.gguf"
            )
            self.assertNotIn("session_options", config)
            self.assertEqual(
                audiocpp_pipeline.missing_packages({audiocpp_pipeline.MODEL_KEY: ref}), []
            )

    def test_split_yue2_repairs_the_default_vae_before_starting(self):
        self.install(f"{YUE2_ROOT}/yue2-3b-bf16.gguf", *YUE2_SIDECARS)
        ref = "yue2_main_bf16@music"
        data = {audiocpp_pipeline.MODEL_KEY: ref}
        self.assertEqual(audiocpp_pipeline.missing_packages(data), ["yue2_vae_f16"])
        self.assertIn("needs yue2_vae_f16", models.eligibility(ref)[0])
        self.assertEqual(models.eligibility(ref, allow_downloads=True), [])
        with self.transfer():
            audiocpp_pipeline.prepare_packages(
                data,
                offline=False,
                check_cancelled=lambda: None,
                cancelled=lambda: False,
                report=lambda package, status: None,
            )
        self.assertEqual(self.fetched, [f"{YUE2_ROOT}/yue2-vae-f16.gguf"])
        self.assertEqual(audiocpp_pipeline.missing_packages(data), [])
        self.assertEqual(models.eligibility(ref), [])
        entry = next(entry for entry in models.installed_models() if entry["id"] == ref)
        config = server._entry(entry)
        self.assertEqual(Path(config["path"]), self.root / YUE2_ROOT)
        self.assertEqual(config["session_options"], {"yue2.model_gguf": "yue2-3b-bf16.gguf"})

    def test_auk_flash_downloads_its_conditioner_and_vae_and_loads_the_flash_variant(self):
        # About AuK's parts: the Vulkan noise notice (BACKEND_LIMITS) is not tested here.
        self.enterContext(patch.dict(models.BACKEND_LIMITS, clear=True))
        spec = {
            "family": "auk",
            "tasks": ["clone"],
            "package_defaults": HF,
            "options": {
                "session": [
                    {"name": "model_gguf", "type": "string"},
                    {"name": "variant", "type": "enum", "values": ["base", "flash"]},
                ]
            },
            "packages": [
                _package("auk_flash_f16", "AuK", "auk-flash-f16.gguf"),
                _package("auk_qwen_bf16", "AuK", "qwen2.5-omni-3b-bf16.gguf"),
                _package("auk_vae_f32", "AuK", "auk-vae-f32.gguf"),
            ],
        }
        self.published = {name for package in spec["packages"] for name in package["files"]}
        self.install("AuK/auk-flash-f16.gguf")
        ref = "auk_flash_f16@clone"
        data = {audiocpp_pipeline.MODEL_KEY: ref}
        with patch.object(runtime, "specs", return_value=[spec]), self.transfer():
            self.assertEqual(
                audiocpp_pipeline.missing_packages(data), ["auk_qwen_bf16", "auk_vae_f32"]
            )
            self.assertTrue(models.eligibility(ref))
            self.assertEqual(models.eligibility(ref, allow_downloads=True), [])
            audiocpp_pipeline.prepare_packages(
                data,
                offline=False,
                check_cancelled=lambda: None,
                cancelled=lambda: False,
                report=lambda package, status: None,
            )
            self.assertEqual(models.eligibility(ref), [])
            self.assertEqual(models.model_settings(ref)["session_options"], [])
            self.assertEqual(
                server._entry(models.installed_models(("clone",))[0])["session_options"],
                {"auk.variant": "flash", "auk.model_gguf": "auk-flash-f16.gguf"},
            )
        self.assertEqual(self.fetched, ["AuK/qwen2.5-omni-3b-bf16.gguf", "AuK/auk-vae-f32.gguf"])

    def test_multifile_packages_load_the_selected_backbone_with_sibling_weights(self):
        cases = [
            ("lfm3_audio", "LFM3-Audio-2B-F16.gguf", "mmproj-LFM3-Audio-2B-F16.gguf"),
            ("nemotron_transcribe", "nemotron-transcribe-30b-IQ4.gguf", "mmproj-Encoder-F16.gguf"),
            ("minimax_h3", "dit_int8.gguf", "text_encoder_q4_k.gguf"),
            ("zonos2", "zonos2-q8_0.gguf", "dac.gguf"),
            ("zonos3", "gguf/backbone-ptq.gguf", "gguf/zac-keep2.gguf"),
        ]
        for family, backbone, companion in cases:
            with self.subTest(family=family):
                package = dict(target_directory=family, files=[companion, backbone])
                self.assertEqual(
                    models.model_path(package, {"family": family}), self.root / family / backbone
                )

    def test_lfm2_binds_each_file_when_multiple_precisions_share_a_folder(self):
        family = "lfm2_audio"
        spec = {"family": family, "options": {"session": [{"name": "model_gguf"}]}}
        for precision in ("Q8_0", "F16"):
            backbone = f"LFM2.5-Audio-1.5B-{precision}.gguf"
            filenames = [
                backbone,
                *(prefix + backbone for prefix in ("mmproj-", "vocoder-", "tokenizer-")),
            ]
            package = dict(target_directory=family, files=filenames)
            self.assertEqual(models.model_path(package, spec), self.root / family)
            self.assertEqual(
                models.model_file_option(spec, package),
                dict(
                    zip(
                        ("model_gguf", "mmproj_gguf", "vocoder_gguf", "detokenizer_gguf"),
                        filenames,
                        strict=True,
                    )
                ),
            )

    def test_vad_chunking_prepares_a_fallback_when_the_runtime_omits_silero(self):
        vad = {
            "family": "firered_vad",
            "tasks": ["vad"],
            "package_defaults": HF,
            "packages": [_package("firered_vad_f32", "FireRed", "vad.gguf")],
        }
        asr = {
            **QWEN3_ASR,
            "options": {
                **QWEN3_ASR["options"],
                "session": [
                    {"name": "vad_model_path", "default": "assets/framework/models/silero_vad"}
                ],
            },
        }
        ref = f"{asr['packages'][0]['id']}@asr"
        request = {"audio_chunk_mode": "vad"}
        directory = self.root / "runtime"
        build = {"backend": "vulkan", "directory": str(directory)}
        with (
            patch.object(runtime, "specs", return_value=[asr, vad]),
            patch.object(runtime, "installed", return_value=build),
        ):
            self.assertEqual(models.fallback_vad(ref, request, {}), "firered_vad_f32")
            self.assertIsNone(models.fallback_vad(ref, {"audio_chunk_mode": "fixed"}, {}))
            self.assertIsNone(models.fallback_vad(ref, request, {"vad_model_path": "custom_vad"}))
            self.assertIn("firered_vad_f32", models.missing_job_packages(ref, {}, request))
            self.install("FireRed/vad.gguf")
            self.assertNotIn("firered_vad_f32", models.missing_job_packages(ref, {}, request))
            gen_data = {"comfy_template_options": {"audiocpp": request}}
            expected = str(self.root / "FireRed/vad.gguf")
            self.assertEqual(
                audiocpp_pipeline.session_scopes(gen_data, models.model_settings(ref)),
                ({"vad_model_path": expected}, {}),
            )
            self.install("runtime/assets/framework/models/silero_vad/silero_vad_16k.safetensors")
            self.assertIsNone(models.fallback_vad(ref, request, {}))

    def test_a_live_listing_can_restore_a_previously_unpublished_download(self):
        package = _package(
            "chatterbox_turbo_f16", "Chatterbox-Turbo-GGUF", "chatterbox-turbo-f16.gguf"
        )
        spec = {
            "family": "chatterbox_turbo",
            "tasks": ["tts"],
            "package_defaults": HF,
            "packages": [package],
        }
        with patch.object(runtime, "specs", return_value=[spec]):
            self.assertFalse(models.catalogue()[0]["packages"][0]["available"])
            self.published = set(package["files"])
            self.assertEqual(models.missing_files(package["id"]), [])
            self.assertTrue(models.catalogue()[0]["packages"][0]["available"])

    def test_a_job_can_cancel_a_transfer_after_it_starts(self):
        from concurrent.futures import CancelledError

        cancelled = False

        def stop(name, staging, event):
            nonlocal cancelled
            cancelled = True
            self.assertTrue(event.is_set())
            raise CancelledError()

        with self.transfer(stop), self.assertRaises(CancelledError):
            models.prepare_package(
                "auk_small", check_cancelled=lambda: None, cancelled=lambda: cancelled
            )
        self.assertEqual(models.download_status("auk_small")["phase"], "cancelled")
        self.assertFalse(models.is_installed(AUK["packages"][0]))

    def test_a_failed_install_leaves_nothing_and_keeps_shared_files(self):
        self.install("AuK/tokenizer.json")

        def lose_connection(name, staging, event):
            raise ConnectionError("network down")

        with self.transfer(lose_connection):
            with self.assertRaises(ConnectionError):
                models.install("auk_small")
        self.assertEqual(self.fetched, ["AuK/auk-small.gguf"])  # the tokenizer is reused
        self.assertFalse((self.root / "AuK/auk-small.gguf").exists())
        self.assertEqual((self.root / "AuK/tokenizer.json").read_bytes(), b"gguf")
        self.assertEqual(models.download_status("auk_small")["phase"], "failed")
        self.assertFalse(any(p.name.startswith(".staging") for p in self.root.iterdir()))
        # A retry after the failure succeeds.
        with self.transfer():
            models.install("auk_small")
        self.assertTrue((self.root / "AuK/auk-small.gguf").is_file())
        self.assertEqual(models.download_status("auk_small")["phase"], "ready")

    def test_cancel_stops_a_download_mid_file_and_a_retry_works(self):
        import threading

        started, results = threading.Event(), []

        def wait_for_cancel(name, staging, event):
            (staging / "partial.part").write_bytes(b"half")
            started.set()
            if not event.wait(5):
                raise AssertionError("never cancelled")
            from ruinedfooocus.core.preparation import CancelledError

            raise CancelledError()

        self.assertTrue(models.claim_install("auk_small"))
        self.assertFalse(models.claim_install("auk_small"))  # a duplicate request
        with self.transfer(wait_for_cancel):
            worker = threading.Thread(
                target=lambda: results.append(_outcome(models.install, "auk_small"))
            )
            worker.start()
            self.assertTrue(started.wait(5))
            with self.assertRaises(RuntimeError):
                models.remove("auk_small")  # not while it downloads
            self.assertTrue(models.cancel_install("auk_small"))
            worker.join(5)
        self.assertEqual(results, ["CancelledError"])
        self.assertEqual(models.download_status("auk_small")["phase"], "cancelled")
        self.assertFalse(models.cancel_install("auk_small"))
        self.assertFalse((self.root / "AuK").exists())
        self.assertFalse(any(p.name.startswith(".staging") for p in self.root.iterdir()))
        with self.transfer():
            self.assertTrue(models.claim_install("auk_small"))
            models.install("auk_small")
        self.assertTrue(models.is_installed(models.find_package("auk_small")[1]))

    def test_a_file_missing_from_hugging_face_fails_before_downloading(self):
        self.published = self.published - {"AuK/auk-small.gguf"}
        self.assertIsNone(models.availability("auk_small"))
        with self.transfer():
            with self.assertRaises(FileNotFoundError) as caught:
                models.install("auk_small")
        self.assertIn("Hugging Face has no auk-small.gguf", str(caught.exception))
        self.assertEqual(self.fetched, [])
        status = models.download_status("auk_small")
        self.assertEqual((status["phase"], status["unavailable"]), ("failed", True))
        self.assertFalse(models.availability("auk_small"))
        self.assertTrue(models.availability("auk_large") is None)
        self.assertEqual(models.missing_files("auk_large"), [])
        self.assertTrue(models.availability("auk_large"))
        row = next(r for r in models.catalogue() if r["family"] == "auk")
        flags = {p["id"]: p["available"] for p in row["packages"]}
        self.assertEqual(flags, {"auk_small": False, "auk_large": True})
        self.assertFalse((self.root / "AuK").exists())

    def test_a_sibling_file_placed_meanwhile_is_kept(self):
        def sibling_finishes_first(name, staging, event):
            if name.endswith("tokenizer.json"):
                self.install("AuK/tokenizer.json")  # auk_large installed it meanwhile

        with self.transfer(sibling_finishes_first):
            models.install("auk_small")
        self.assertEqual((self.root / "AuK/tokenizer.json").read_bytes(), b"gguf")
        self.assertTrue((self.root / "AuK/auk-small.gguf").is_file())

    def test_a_failure_while_moving_files_takes_back_what_it_moved(self):
        real_replace = Path.replace
        calls = []

        def replace(path, target):
            calls.append(Path(target).name)
            if len(calls) == 2:
                raise OSError("disk full")
            return real_replace(path, target)

        with self.transfer(), patch.object(Path, "replace", replace):
            with self.assertRaises(OSError):
                models.install("auk_small")
        self.assertEqual(calls, ["auk-small.gguf", "tokenizer.json"])
        self.assertFalse((self.root / "AuK").exists())
        self.assertEqual(models.download_status("auk_small")["phase"], "failed")

    def test_midi_results_are_read_and_listed_with_audio(self):
        from ruinedfooocus.core import media_files
        from ruinedfooocus.features.gallery.index_store import KIND_ROWS

        def vlq(value):
            out = [value & 0x7F]
            while value > 0x7F:
                value >>= 7
                out.insert(0, (value & 0x7F) | 0x80)
            return bytes(out)

        # 480 ticks per beat; 120 bpm, then 240 bpm from tick 480: 0.5 s + 0.25 s.
        events = (
            vlq(0)
            + b"\xff\x51\x03"
            + (500000).to_bytes(3, "big")
            + vlq(0)
            + b"\x90\x3c\x40"  # note on
            + vlq(480)
            + b"\xff\x51\x03"
            + (250000).to_bytes(3, "big")
            + vlq(0)
            + b"\x3e\x40"  # running status: another note on
            + vlq(0)
            + b"\x3c\x00"  # note on, velocity 0 = note off
            + vlq(480)
            + b"\x80\x3e\x00"
            + vlq(0)
            + b"\xff\x2f\x00"
        )
        data = (
            b"MThd"
            + (6).to_bytes(4, "big")
            + (0).to_bytes(2, "big")
            + (1).to_bytes(2, "big")
            + (480).to_bytes(2, "big")
            + b"MTrk"
            + len(events).to_bytes(4, "big")
            + events
        )
        path = self.root / "notes.mid"
        path.write_bytes(data)
        self.assertEqual(media_files.midi_info(path), {"tracks": 1, "notes": 2, "duration": 0.75})
        self.assertEqual(media_files.kind(path), "midi")
        self.assertIn(".mid", media_files.LIBRARY_SUFFIXES)
        (self.root / "broken.mid").write_bytes(b"not midi")
        self.assertEqual(media_files.midi_info(self.root / "broken.mid"), {})
        self.assertIn("mid", str(KIND_ROWS["audio"]))

    def test_adapters_switch_a_b_a_base_with_a_reload_each_time(self):
        self.install("Qwen3-TTS-Design/design.gguf")
        root = models.adapters_root("qwen3_tts")
        root.mkdir(parents=True)
        for name in ("a.safetensors", "b.safetensors"):
            (root / name).write_bytes(b"x")
        ref = "qwen3_tts_1_7b_voicedesign_q8_0@design"
        settings = models.model_settings(ref)
        signatures = []
        for chosen in ("a.safetensors", "b.safetensors", "a.safetensors", "None"):
            gen_data = {"comfy_template_options": {"audiocpp_adapters": {"lora": chosen}}}
            self.assertEqual(models.validate(ref, {}, None, {"lora": chosen}), [])
            session, load = audiocpp_pipeline.session_scopes(gen_data, settings)
            server.use_session(ref, session, load)
            entry = server._entry(
                next(e for e in models.installed_models(models.ALL_TASKS) if e["id"] == ref)
            )
            signatures.append(json.dumps(entry.get("session_options"), sort_keys=True))
        self.assertTrue(signatures[0].endswith('a.safetensors"}'))
        self.assertNotEqual(signatures[0], signatures[1])
        self.assertEqual(signatures[0], signatures[2])  # back to A: the same session
        self.assertEqual(signatures[3], "null")  # None runs the base model
        # A missing file, a negative strength and an unknown slot are refused.
        self.assertIn("not installed", models.validate(ref, {}, None, {"lora": "gone"})[0])
        self.assertIn(
            "at least 0",
            models.validate(ref, {}, None, {"lora": "a.safetensors", "lora_scale": -1})[0],
        )
        self.assertIn("no adapter option", models.validate(ref, {}, None, {"lora_id": "x"})[0])

    def test_streaming_only_and_per_request_adapter_options_are_left_out(self):
        entries = [
            {"name": "stream_lookahead_margin", "type": "int"},
            {"name": "streaming", "type": "bool", "description": "Request a streaming run."},
            {
                "name": "speaker_segment_max_sec",
                "type": "float",
                "description": "Streaming only: close.",
            },
            {"name": "lora_root", "type": "path"},
            {"name": "lora_id", "type": "string"},
            {
                "name": "temperature",
                "type": "float",
                "description": "Sampling; streaming uses it too.",
            },
        ]
        kept = [e["name"] for e in entries if models._option(e) is not None]
        self.assertEqual(kept, ["temperature"])
        spec = {"family": "drama", "options": {"request": entries}}
        self.assertEqual(models._note(spec), models.DYNAMIC_ADAPTER_NOTE)

    def test_data_artifacts_are_saved_with_their_type(self):
        payload = base64.b64encode(b"\x00" * 8).decode()
        result = {
            "artifacts": [
                {"id": "speaker_probabilities.safetensors", "kind": "custom", "payload": payload},
                {
                    "id": "embedding",
                    "kind": "speaker_embedding",
                    "payload": payload,
                    "meta": {"extension": "npy"},
                },
                {"id": "frames", "kind": "custom", "payload": payload, "meta": {"format": "rgb24"}},
                {"id": "notes", "kind": "midi", "payload": payload},
            ]
        }
        saved = server.save_data_artifacts(result, self.root / "outputs", "2026-12-14-diar")
        self.assertEqual(sorted(p.suffix for p in saved), [".npy", ".safetensors"])
        self.assertTrue(all(p.read_bytes() == b"\x00" * 8 for p in saved))

    def test_pipeline_takes_the_worker_calls_and_ignores_image_loras(self):
        # async_worker calls these on every pipeline before process().
        pipe = audiocpp_pipeline.pipeline()
        pipe.load_base_model("sd_xl_base.safetensors", hash="abc")
        self.assertIsNone(pipe.load_loras([("image_style.safetensors", 0.8)]))

    def test_yue2_can_complete_with_a_semantic_export_and_no_waveform(self):
        self.install(f"{YUE2_RS}/yue2-rs-ftw-4.6b-bf16.gguf")
        data = {
            audiocpp_pipeline.MODEL_KEY: "yue2_rs_ftw_4_6b_bf16@music",
            "task_id": "semantic",
            "prompt": "Short verse",
            "comfy_template_options": {"audiocpp": {"style": "folk", "stop_after": "semantic"}},
        }
        result = {
            "artifacts": [
                {
                    "id": "semantic",
                    "payload": base64.b64encode(b"[1,2,3]").decode(),
                    "meta": {"extension": "json"},
                }
            ]
        }
        report = Mock()
        with (
            patch.dict(
                sys.modules, {"ruinedfooocus.app.async_worker": SimpleNamespace(add_result=report)}
            ),
            patch.object(audiocpp_pipeline, "_unload_comfy"),
            patch.object(server, "run_task", return_value=result) as run,
        ):
            self.assertEqual(audiocpp_pipeline.pipeline().process(data), [])
            self.assertEqual(run.call_args.args[1]["text"], "Short verse")
            self.assertEqual(run.call_args.args[1]["options"]["style"], "folk")
            data["comfy_template_options"]["audiocpp"] = {
                "stop_after": "semantic",
                "num_inference_steps": 12,
            }
            data["prompt"] = "Instrumental, ambient, strings"
            report.reset_mock()
            audiocpp_pipeline.pipeline().process(data)
            request = run.call_args.args[1]
            self.assertNotIn("text", request)
            self.assertEqual(request["options"]["style"], f"{data['prompt']}, no vocals")
            self.assertEqual(request["options"]["num_inference_steps"], 12)
        [said] = [args[2] for args, _ in report.call_args_list if args[:2] == ("semantic", "text")]
        name, folder = said.removeprefix("Saved ").split(" in ", 1)
        self.assertEqual((Path(folder) / name).read_text(), "[1,2,3]")

    def test_timestamps_need_an_installed_aligner_which_loads_by_file(self):
        self.install("Qwen3-ASR/asr.gguf")
        ref = "qwen3_asr_q8_0@asr"
        picker = models.model_settings(ref)["session_options"][0]
        self.assertEqual((picker["name"], picker["choices"]), ("forced_aligner_path", ["None"]))
        self.assertFalse(picker["advanced"])  # Return timestamps needs it.
        self.assertIn("forced aligner", models.validate(ref, {"return_timestamps": True})[0])
        self.assertEqual(models.validate(ref, {"return_timestamps": False}), [])
        self.install("Aligner/aligner.gguf")
        settings = models.model_settings(ref)
        self.assertEqual(settings["session_options"][0]["choices"], ["None", "aligner_q8_0"])
        chosen = {"forced_aligner_path": "aligner_q8_0"}
        self.assertEqual(models.validate(ref, {"return_timestamps": True}, chosen), [])
        session, _ = audiocpp_pipeline.session_scopes(
            {"comfy_template_options": {"audiocpp_session": chosen}}, settings
        )
        self.assertTrue(session["forced_aligner_path"].endswith("aligner.gguf"))

    def test_analysis_input_is_resampled_to_16k_mono(self):
        import wave

        clip = self.root / "clip.wav"
        with wave.open(str(clip), "wb") as out:
            out.setnchannels(2)
            out.setsampwidth(2)
            out.setframerate(24000)
            out.writeframes(bytes(4 * 2400))
        same, created = server.to_wav(clip, self.root / "cache")
        self.assertEqual((same, created), (clip, False))
        converted, created = server.to_wav(clip, self.root / "cache", rate=16000, mono=True)
        self.assertTrue(created)
        with wave.open(str(converted), "rb") as result:
            self.assertEqual((result.getframerate(), result.getnchannels()), (16000, 1))
        self.assertIn("asr", models.ANALYSIS_TASKS)
        self.assertNotIn("sep", models.ANALYSIS_TASKS)

    def test_components_are_not_models_and_named_model_files_load_their_folder(self):
        spec = {
            "family": "auk",
            "tasks": ["tts"],
            "options": {"session": [{"name": "model_gguf", "type": "string"}]},
            "packages": [
                _package("auk_base_q8_0", "AuK", "auk-base-q8_0.gguf"),
                _package("auk_vae_f32", "AuK", "auk-vae-f32.gguf"),
            ],
        }
        base, vae = spec["packages"]
        self.assertEqual(models.package_tasks(spec, vae), [])
        self.assertTrue(models.is_component(spec, vae))
        self.assertEqual(models.package_tasks(spec, base), ["tts"])
        self.assertEqual(models.model_path(base, spec), self.root / "AuK")
        self.assertEqual(models.model_file_option(spec, base), {"model_gguf": "auk-base-q8_0.gguf"})
        entry = server._entry(
            {
                "id": "auk_base_q8_0@tts",
                "family": "auk",
                "path": str(self.root / "AuK"),
                "task": "tts",
                "session": {"model_gguf": "auk-base-q8_0.gguf"},
            }
        )
        self.assertEqual(entry["session_options"], {"auk.model_gguf": "auk-base-q8_0.gguf"})

    def test_cpu_mode_keeps_audiocpp_off_the_gpu(self):
        from types import SimpleNamespace

        everywhere = SimpleNamespace(cpu=True, _compute_status={"cli": ["--cpu"], "backend": {}})
        # CPU for images only (here the automatic choice on an Intel iGPU without XPU)
        # leaves audio.cpp on its Vulkan build.
        images_only = SimpleNamespace(
            cpu=True,
            _compute_status={
                "cli": [],
                "backend": {"cpu_origin": "automatic", "cpu_scope": "image"},
            },
        )
        for args, expected in ((everywhere, "cpu"), (images_only, "vulkan")):
            modules = {"ruinedfooocus.app.arguments": SimpleNamespace(args=args)}
            with self.subTest(expected=expected), patch.dict("sys.modules", modules):
                self.assertEqual(server.backend(), expected)

    def test_vulkan_build_for_amd_and_intel_gpus_without_a_torch_gpu(self):
        from ruinedfooocus.backends.audiocpp import runtime

        iris = [{"vendor": "intel", "pci_id": "8086:9a49", "name": "Iris Xe"}]
        with (
            patch("platform.system", return_value="Windows"),
            patch("ruinedfooocus.packaging.hardware_inventory.detect_gpus", return_value=iris),
        ):
            self.assertEqual(runtime.backend(), "vulkan")
        with patch("ruinedfooocus.packaging.hardware_inventory.detect_gpus", return_value=[]):
            self.assertEqual(runtime.backend(), "cpu")

    def test_nvidia_card_beside_cpu_pytorch(self):
        from ruinedfooocus.backends.audiocpp import runtime

        card = [{"vendor": "nvidia", "pci_id": "10de:2504", "name": "RTX 3060"}]
        for found, expected in ((((8.6,), (13, 0)), "cuda"), (((), None), "cpu")):
            runtime.cuda_build.cache_clear()
            self.addCleanup(runtime.cuda_build.cache_clear)
            with (
                self.subTest(expected=expected),
                patch("platform.system", return_value="Windows"),
                patch("ruinedfooocus.packaging.hardware_inventory.detect_gpus", return_value=card),
                patch("ruinedfooocus.packaging.cuda_selection.nvidia_devices", return_value=found),
            ):
                self.assertEqual(runtime.backend(), expected)


if __name__ == "__main__":
    unittest.main()


class AudioCppBackendGroupTests(unittest.TestCase):
    """Which group (GPU CUDA/ROCm, GPU Vulkan, CPU) each family lists under."""

    def _runs_on(self, backend, family, rocm=False):
        with (
            patch.object(runtime, "installed", return_value={"backend": backend}),
            patch.object(runtime, "rocm_possible", return_value=rocm),
        ):
            return models.runs_on({"family": family}), models.unrouted({"family": family})

    def test_cuda_build_runs_everything_on_cuda_but_cpu_only_operations(self):
        self.assertEqual(self._runs_on("cuda", "auk"), ("cuda", None))
        self.assertEqual(self._runs_on("cuda", "kokoro_tts"), ("cuda", None))
        self.assertEqual(self._runs_on("cuda", "vibeasr")[0], "cpu")

    def test_amd_runs_vulkan_failures_on_the_rocm_build(self):
        for family in models.ROCM_FAMILIES:
            self.assertEqual(self._runs_on("vulkan", family, rocm=True), ("hip", None))
        self.assertEqual(self._runs_on("vulkan", "kokoro_tts", rocm=True), ("vulkan", None))
        self.assertEqual(self._runs_on("vulkan", "latentsync", rocm=True)[0], "vulkan")

    def test_vulkan_without_rocm_names_why_a_family_cannot_run(self):
        runs, reason = self._runs_on("vulkan", "auk")
        self.assertEqual(runs, "vulkan")
        self.assertIn("noise", reason)

    def test_cpu_build_lists_everything_under_cpu(self):
        self.assertEqual(self._runs_on("cpu", "kokoro_tts"), ("cpu", None))
        self.assertEqual(self._runs_on("cpu", "auk")[0], "cpu")
