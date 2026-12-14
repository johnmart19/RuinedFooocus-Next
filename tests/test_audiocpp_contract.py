"""audio.cpp model contract: package variants, exact model files, options and their
scopes, adapters and reloads, validation, structured results and package files.
Fixtures stand in for specs and weights; nothing here needs installed models."""

import base64
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
YUE2 = {
    "family": "yue2",
    "tasks": ["music"],
    "options": {
        "request": [{"name": "style", "type": "string", "required": True}],
        "session": [
            {"name": "ar_lora", "type": "string"},
            {"name": "ar_lora_scale", "type": "float", "default": 1.0},
            {"name": "nar_lora", "type": "string"},
            {"name": "nar_lora_scale", "type": "float", "default": 1.0},
        ],
    },
    "package_defaults": HF,
    "packages": [_package("yue2_q8_0", "YuE2", "yue2.gguf")],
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
SPECS = [QWEN3_TTS, YUE2, LATENTSYNC, DIAR, MIDI, AUK]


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
        ):
            item.start()
            self.addCleanup(item.stop)
        server._SESSIONS.clear()
        self.addCleanup(server._SESSIONS.clear)

    def tearDown(self):
        self.folder.cleanup()

    def install(self, *paths):
        for relative in paths:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"gguf")

    def test_package_variants_run_only_their_own_tasks(self):
        spec = QWEN3_TTS
        tasks = {p["id"]: models.package_tasks(spec, p) for p in spec["packages"]}
        self.assertEqual(tasks["qwen3_tts_1_7b_base_q8_0"], ["clone"])
        self.assertEqual(tasks["qwen3_tts_1_7b_customvoice_q8_0"], ["tts"])
        self.assertEqual(tasks["qwen3_tts_1_7b_voicedesign_q8_0"], ["design"])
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

    def test_video_families_are_listed_with_their_limit_but_not_routed(self):
        self.install("LatentSync/latentsync.gguf")
        row = next(r for r in models.catalogue() if r["family"] == "latentsync")
        self.assertEqual(row["limitation"], models.VIDEO_OUTPUT_REASON)
        self.assertEqual(row["packages"][0]["uses"], [])
        self.assertFalse(
            any(e["family"] == "latentsync" for e in models.installed_models(models.ALL_TASKS))
        )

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
        yue = models.model_settings("yue2_q8_0@music")
        self.assertEqual(yue["required"], ["style"])
        self.assertEqual([s["part"] for s in yue["adapters"]], ["AR", "NAR"])
        midi = models.model_settings("muscriptor_q8_0@midi")
        words = next(o for o in midi["options"] if o["name"] == "words_file")
        self.assertTrue(words["list"])

    def test_validation_rejects_missing_required_and_out_of_range(self):
        self.assertEqual(
            models.validate("yue2_q8_0@music", {}), ["'style' is required for this model."]
        )
        self.assertEqual(models.validate("yue2_q8_0@music", {"style": "pop"}), [])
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
        self.assertEqual(Path(a["session_options"]["lora"]).name, "a.safetensors")
        self.assertEqual(a["session_options"]["lora_scale"], 0.5)
        b = entry_for({"lora": "b.safetensors"})
        self.assertEqual(Path(b["session_options"]["lora"]).name, "b.safetensors")
        self.assertNotIn("lora_scale", b["session_options"])
        self.assertEqual(
            entry_for({"lora": "a.safetensors"})["session_options"]["lora"],
            a["session_options"]["lora"],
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

    def test_a_failed_install_leaves_nothing_and_keeps_shared_files(self):
        self.install("AuK/tokenizer.json")
        fetched = []

        def download(repo_id, filename, revision, local_dir, token):
            fetched.append(filename)
            if filename.endswith(".gguf"):
                raise OSError("network down")
            raise AssertionError("the shared tokenizer is already installed")

        with (
            patch("huggingface_hub.hf_hub_download", side_effect=download),
            patch("ruinedfooocus.core.hub_download._saved_token", return_value=None),
        ):
            with self.assertRaises(OSError):
                models.install("auk_small")
        self.assertEqual(fetched, ["AuK/auk-small.gguf"])
        self.assertFalse((self.root / "AuK/auk-small.gguf").exists())
        self.assertTrue((self.root / "AuK/tokenizer.json").exists())
        self.assertEqual(models.download_status("auk_small")["phase"], "failed")
        self.assertFalse(any(p.name.startswith(".staging") for p in self.root.iterdir()))

    def test_cpu_mode_keeps_audiocpp_off_the_gpu(self):
        with patch.dict("os.environ", {"TORCH_PLATFORM": "cpu"}):
            self.assertEqual(server.backend(), "cpu")
        with patch.dict("os.environ", {"TORCH_PLATFORM": "rocm"}):
            self.assertEqual(server.backend(), "vulkan")


if __name__ == "__main__":
    unittest.main()
