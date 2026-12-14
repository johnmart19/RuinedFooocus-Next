"""audio.cpp jobs through the real jobs API: what is refused before it is queued
(and never starts the engine), what is accepted, and how same-name options in
the request and session scopes stay separate. Stand-in specs, no weights."""

import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from ruinedfooocus.backends.audiocpp import models, runtime, server
from ruinedfooocus.features.generation import audiocpp_pipeline, template_options
from ruinedfooocus.server.app import create_server_app

HF = {"download": {"kind": "huggingface_snapshot", "repo": "audio-cpp/audio.cpp-gguf"}}


def _package(package_id, directory, filename):
    return {
        "id": package_id,
        "format": "gguf",
        "target_directory": directory,
        "files": [f"{directory}/{filename}"],
        "strip_prefix": directory,
    }


KOKORO = {
    "family": "kokoro_tts",
    "tasks": ["tts"],
    "options": {
        "request": [
            {
                "name": "speed",
                "type": "float",
                "default": 1,
                "description": "Speech speed multiplier; default 1.0. Must be finite and positive.",
            },
            {"name": "trim_silence", "type": "bool"},
            {"name": "pause_ms", "type": "int", "min": 0},
            {"name": "voice_id", "type": "enum", "values": ["af_heart", "am_adam"]},
        ]
    },
    "package_defaults": HF,
    "packages": [_package("kokoro_82m_q8_0", "Kokoro-82M-GGUF", "kokoro.gguf")],
}
QWEN3_TTS = {
    "family": "qwen3_tts",
    "tasks": ["tts", "clone", "design"],
    "options": {"request": [{"name": "instruct", "type": "string"}]},
    "package_defaults": HF,
    "packages": [
        _package("qwen3_tts_1_7b_base_q8_0", "Qwen3-TTS-Base", "base.gguf"),
        _package("qwen3_tts_1_7b_voicedesign_q8_0", "Qwen3-TTS-Design", "design.gguf"),
    ],
}
# Sortformer declares three settings in both scopes, as the installed release does.
SORTFORMER = {
    "family": "sortformer_diar",
    "tasks": ["diar"],
    "options": {
        "request": [
            {"name": "speaker_threshold", "type": "float", "min": 0, "max": 1},
            {"name": "speaker_min_frames", "type": "int", "min": 0},
        ],
        "session": [
            {"name": "speaker_threshold", "type": "float", "min": 0, "max": 1, "default": 0.5},
            {"name": "speaker_min_frames", "type": "int", "min": 0},
        ],
    },
    "package_defaults": HF,
    "packages": [_package("sortformer_diar_4spk_v1_q8_0", "Sortformer", "sortformer.gguf")],
}
ADAPTED = {
    "family": "qwen3_tts_lora",
    "tasks": ["tts"],
    "options": {
        "request": [],
        "session": [
            {"name": "lora", "type": "path"},
            {"name": "lora_scale", "type": "float", "default": 1.0, "min": 0, "max": 2},
        ],
    },
    "package_defaults": HF,
    "packages": [_package("lora_tts_q8_0", "LoraTTS", "model.gguf")],
}
SPECS = [KOKORO, QWEN3_TTS, SORTFORMER, ADAPTED]


class AudioCppPreflightTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        manager = SimpleNamespace(
            model_paths={"audio_cpp_path": str(self.root), "cache_path": str(self.root / "cache")}
        )
        for item in (
            patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            patch.object(runtime, "specs", return_value=SPECS),
        ):
            item.start()
            self.addCleanup(item.stop)
        self.token = "preflight-token"
        app = create_server_app(
            SimpleNamespace(
                auth=None,
                session_token=self.token,
                guest=False,
                api=False,
                api_key=None,
                listen=None,
                port=7860,
                frontend_dist=None,
                cpu=True,
                offline=True,
            )
        )
        self.client = TestClient(app)
        self.queued = []

    def install(self, *paths):
        for relative in paths:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"gguf")

    def post(self, model, options=None, prompt="Hello there."):
        """POST a job; returns the response. The engine must never start here."""

        def add_task(gen_data):
            self.queued.append(gen_data)
            return 42

        # The worker module needs ComfyUI; a stand-in records what would be queued.
        worker = SimpleNamespace(add_task=add_task)
        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
            patch.object(server, "ensure_running", side_effect=AssertionError("engine started")),
            patch("ruinedfooocus.server.routes.generation._ensure_ws_listener"),
        ):
            return self.client.post(
                "/api/v1/generation/jobs",
                json={
                    "checkpoint": f"audiocpp:{model}",
                    "prompt": prompt,
                    "comfy_template_options": options or {},
                },
                headers={"X-RF-Token": self.token},
            )

    def assertRejected(self, response, text):
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn(text, response.json()["detail"])

    # --- installation and variant -----------------------------------------
    def test_a_package_with_no_files_is_refused(self):
        self.assertRejected(self.post("kokoro_82m_q8_0@tts"), "is not installed")
        self.assertEqual(self.queued, [])

    def test_a_task_the_variant_does_not_run_is_refused(self):
        self.install("Qwen3-TTS-Base/base.gguf")
        self.assertRejected(
            self.post("qwen3_tts_1_7b_base_q8_0@design"), "does not run Voice Design"
        )
        self.assertEqual(self.queued, [])

    def test_an_installed_package_and_task_are_queued(self):
        self.install("Kokoro-82M-GGUF/kokoro.gguf")
        response = self.post("kokoro_82m_q8_0@tts", {"audiocpp": {"speed": 1.2}})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(len(self.queued), 1)

    # --- types, finite numbers and limits ----------------------------------
    def test_kokoro_speed_must_be_a_positive_finite_number(self):
        self.install("Kokoro-82M-GGUF/kokoro.gguf")
        for value, problem in (
            ("abc", "must be a number"),
            (0, "must be greater than 0"),
            (-1, "must be greater than 0"),
            (True, "must be a number"),
        ):
            with self.subTest(value=value):
                self.assertRejected(
                    self.post("kokoro_82m_q8_0@tts", {"audiocpp": {"speed": value}}), problem
                )
        # NaN cannot travel as JSON; checked directly.
        self.assertIn(
            "'speed' must be a finite number.",
            models.validate("kokoro_82m_q8_0@tts", {"speed": math.nan}),
        )
        self.assertEqual(self.queued, [])

    def test_explicit_zero_and_false_are_valid_values(self):
        self.install("Kokoro-82M-GGUF/kokoro.gguf")
        response = self.post(
            "kokoro_82m_q8_0@tts", {"audiocpp": {"trim_silence": False, "pause_ms": 0}}
        )
        self.assertEqual(response.status_code, 200, response.text)
        options = self.queued[0]["comfy_template_options"]["audiocpp"]
        self.assertEqual(options, {"trim_silence": False, "pause_ms": 0})

    def test_wrong_types_and_choices_are_refused(self):
        self.install("Kokoro-82M-GGUF/kokoro.gguf")
        cases = (
            ({"trim_silence": "yes"}, "must be true or false"),
            ({"pause_ms": 1.5}, "must be a whole number"),
            ({"pause_ms": -5}, "must be at least 0"),
            ({"voice_id": "nobody"}, "must be one of af_heart, am_adam"),
        )
        for options, problem in cases:
            with self.subTest(options=options):
                self.assertRejected(
                    self.post("kokoro_82m_q8_0@tts", {"audiocpp": options}), problem
                )
        self.assertEqual(self.queued, [])

    def test_unknown_or_stale_options_are_refused_with_a_reason(self):
        self.install("Kokoro-82M-GGUF/kokoro.gguf")
        response = self.post("kokoro_82m_q8_0@tts", {"audiocpp": {"old_setting": 3}})
        self.assertRejected(response, "no request option 'old_setting'")
        self.assertIn("older preset", response.json()["detail"])
        self.assertRejected(
            self.post("kokoro_82m_q8_0@tts", {"audiocpp_session": {"old_setting": 3}}),
            "no model option 'old_setting'",
        )

    # --- adapters ----------------------------------------------------------
    def test_adapter_files_and_strength_are_checked(self):
        self.install("LoraTTS/model.gguf")
        adapters = models.adapters_root("qwen3_tts_lora")
        adapters.mkdir(parents=True)
        (adapters / "warm.gguf").write_bytes(b"gguf")
        self.assertRejected(
            self.post("lora_tts_q8_0@tts", {"audiocpp_adapters": {"lora": "gone.gguf"}}),
            "Adapter 'gone.gguf' is not installed",
        )
        self.assertRejected(
            self.post(
                "lora_tts_q8_0@tts",
                {"audiocpp_adapters": {"lora": "warm.gguf", "lora_scale": 5}},
            ),
            "'lora_scale' must be at most 2",
        )
        ok = self.post(
            "lora_tts_q8_0@tts", {"audiocpp_adapters": {"lora": "warm.gguf", "lora_scale": 0}}
        )
        self.assertEqual(ok.status_code, 200, ok.text)

    # --- the same name in two scopes ---------------------------------------
    def test_same_name_options_are_separate_controls(self):
        self.install("Sortformer/sortformer.gguf")
        settings = models.model_settings("sortformer_diar_4spk_v1_q8_0@diar")
        controls = template_options.audiocpp_options(settings)
        pairs = {
            (c["targets"][0]["template"], c["targets"][0]["key"]): c["label"] for c in controls
        }
        self.assertEqual(pairs[("audiocpp", "speaker_threshold")], "Speaker threshold (this run)")
        self.assertEqual(
            pairs[("audiocpp_session", "speaker_threshold")], "Speaker threshold (model default)"
        )

    def test_a_request_override_does_not_change_or_reload_the_session(self):
        self.install("Sortformer/sortformer.gguf")
        settings = models.model_settings("sortformer_diar_4spk_v1_q8_0@diar")
        only_request = {"audiocpp": {"speaker_threshold": 0.45}}
        gen_data = {"comfy_template_options": only_request}
        self.assertEqual(
            audiocpp_pipeline.request_options(gen_data, settings), {"speaker_threshold": 0.45}
        )
        self.assertEqual(audiocpp_pipeline.session_scopes(gen_data, settings), ({}, {}))
        # Both scopes set independently, including zero.
        both = {
            "comfy_template_options": {
                "audiocpp": {"speaker_threshold": 0},
                "audiocpp_session": {"speaker_threshold": 0.7},
            }
        }
        self.assertEqual(
            audiocpp_pipeline.request_options(both, settings), {"speaker_threshold": 0}
        )
        self.assertEqual(
            audiocpp_pipeline.session_scopes(both, settings),
            ({"speaker_threshold": 0.7}, {}),
        )

    def test_server_restarts_only_when_the_session_changes(self):
        self.install("Sortformer/sortformer.gguf")
        model = "sortformer_diar_4spk_v1_q8_0@diar"
        signatures = []
        fake = self.root / "audiocpp_server.exe"
        fake.write_bytes(b"")

        def started(*_args, **_kwargs):
            signatures.append(server._SERVER["signature"])
            return SimpleNamespace(poll=lambda: None, pid=1)

        def stop():
            if server._SERVER.get("log"):
                server._SERVER["log"].close()
            server._SERVER.update(process=None, port=None, signature=None, log=None)

        self.addCleanup(stop)

        with (
            patch.object(runtime, "server_path", return_value=fake),
            patch.object(runtime, "installed", return_value={"backend": "vulkan"}),
            patch.object(server, "_healthy", return_value=True),
            patch.object(server, "running", side_effect=lambda: bool(signatures)),
            patch.object(server, "_stop_leftover"),
            patch.object(server, "stop", side_effect=stop),
            patch("subprocess.Popen", side_effect=started),
        ):
            server.use_session(model, {}, {})
            server.ensure_running()
            first = server._SERVER["signature"]
            server.use_session(model, {}, {})  # a request-only change
            server.ensure_running()
            self.assertEqual(server._SERVER["signature"], first)
            server.use_session(model, {"speaker_threshold": 0.7}, {})
            server.ensure_running()
            self.assertNotEqual(server._SERVER["signature"], first)
            server.use_session(model, {}, {})
        self.assertEqual(len(signatures), 2)


if __name__ == "__main__":
    unittest.main()
