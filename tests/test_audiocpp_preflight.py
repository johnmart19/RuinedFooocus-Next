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
# File options as the installed release declares them.
FILES = {
    "family": "file_tts",
    "tasks": ["tts"],
    "options": {
        "request": [
            {
                "name": "speaker_embedding_file",
                "type": "path",
                "description": "float32 .npy speaker embedding with shape [2048] or [1,2048].",
            },
            {
                "name": "voice_model_path",
                "type": "path",
                "description": "Optional user RVC .pth or .pt voice checkpoint path.",
            },
            {
                "name": "retrieval_index_file",
                "type": "path",
                "description": "Optional user FAISS .index retrieval path.",
            },
            {
                "name": "embeddings",
                "type": "path_list",
                "description": "CAMPPlus embedding file or list, with shape [192] or [1, 192].",
            },
            {
                "name": "export_voice_state_file",
                "type": "path",
                "description": "Export the prepared voice state during session preparation.",
            },
            {"name": "target_voice", "type": "audio_path"},
        ]
    },
    "package_defaults": HF,
    "packages": [_package("file_tts_q8_0", "FileTTS", "model.gguf")],
}
# Talking-portrait families as the release declares them: task "sfx", a portrait
# typed as text, and LatentSync's video that audio.cpp reads with FFmpeg.
DITTO = {
    "family": "ditto",
    "tasks": ["sfx"],
    "options": {
        "request": [
            {
                "name": "reference_image_file",
                "type": "string",
                "description": "Source portrait image; provide this or reference_video_file.",
            },
            {
                "name": "reference_video_file",
                "type": "string",
                "description": "Source portrait video; provide this or reference_image_file.",
            },
        ]
    },
    "package_defaults": HF,
    "packages": [_package("ditto_f16", "Ditto", "ditto.gguf")],
}
LATENTSYNC = {
    "family": "latentsync",
    "tasks": ["sfx"],
    "options": {
        "request": [
            {
                "name": "reference_video_file",
                "type": "path",
                "required": True,
                "description": "Reference video containing the face. Requires FFmpeg on PATH.",
            }
        ]
    },
    "package_defaults": HF,
    "packages": [_package("latentsync_q8_0", "LatentSync", "latentsync.gguf")],
}
# Drama 3's spec calls its transcript optional; the model refuses a reference without it.
DRAMA3 = {
    "family": "fish_drama3",
    "tasks": ["tts", "clone"],
    "options": {"request": [{"name": "reference_text", "type": "string", "required": False}]},
    "package_defaults": HF,
    "packages": [_package("fish_drama3_q8_0", "Drama 3", "drama3.gguf")],
}
SPECS = [KOKORO, QWEN3_TTS, SORTFORMER, ADAPTED, FILES, DITTO, LATENTSYNC, DRAMA3]
NPY = b"\x93NUMPY\x01\x00v\x00{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }" + b" " * 40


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
        uploads = self.root / "uploads"
        uploads.mkdir()
        for item in (
            patch(
                "ruinedfooocus.integrations.media_paths.upload_folder",
                return_value=str(uploads),
            ),
            patch(
                "ruinedfooocus.server.routes.media._allowed_roots",
                return_value=[self.root.resolve()],
            ),
        ):
            item.start()
            self.addCleanup(item.stop)

    def install(self, *paths):
        for relative in paths:
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"gguf")

    def post(self, model, options=None, prompt="Hello there.", **extra):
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
                    **extra,
                },
                headers={"X-RF-Token": self.token},
            )

    def assertRejected(self, response, text):
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn(text, response.json()["detail"])

    # --- installation and variant -----------------------------------------
    def test_a_package_with_no_files_is_refused_offline(self):
        with patch("ruinedfooocus.app.state.models.offline", True):
            self.assertRejected(self.post("kokoro_82m_q8_0@tts"), "is not installed")
        self.assertEqual(self.queued, [])

    def test_a_package_with_no_files_is_queued_for_preparation_online(self):
        with (
            patch("ruinedfooocus.app.state.models.offline", False),
            patch.object(models, "install", side_effect=AssertionError("install ran in the API")),
        ):
            response = self.post("kokoro_82m_q8_0@tts")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(audiocpp_pipeline.missing_packages(self.queued[0]), ["kokoro_82m_q8_0"])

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

    @patch("ruinedfooocus.app.state.models.offline", False)
    def test_a_drama3_clone_needs_the_reference_transcript(self):
        self.install("Drama-3/drama3.gguf")
        reference = self.root / "uploads" / "reference.wav"
        reference.write_bytes(b"RIFF")
        self.assertRejected(
            self.post("fish_drama3_q8_0@clone", media_audio=str(reference)),
            "Reference transcript",
        )
        self.assertEqual(self.queued, [])
        response = self.post(
            "fish_drama3_q8_0@clone",
            {"audiocpp": {"reference_text": "Hello, this is a test."}},
            media_audio=str(reference),
        )
        self.assertEqual(response.status_code, 200, response.text)

    @patch("ruinedfooocus.app.state.models.offline", False)
    def test_a_clone_from_the_voice_alone_needs_no_transcript(self):
        text = {"name": "reference_text", "type": "string"}
        alone = {"name": "x_vector_only_mode", "type": "bool"}
        base = {
            **QWEN3_TTS,
            "tasks": ["clone"],
            "options": {"request": [text, alone]},
            "packages": [_package("qwen3_tts_base", "Qwen3-Base", "base.gguf")],
        }
        self.install("Qwen3-Base/base.gguf")
        reference = self.root / "uploads" / "reference.wav"
        reference.write_bytes(b"RIFF")
        clip = {"media_audio": str(reference)}
        with patch.object(runtime, "specs", return_value=[base]):
            self.assertRejected(self.post("qwen3_tts_base@clone", **clip), "Reference transcript")
            options = {"audiocpp": {"x_vector_only_mode": True}}
            response = self.post("qwen3_tts_base@clone", options, **clip)
            self.assertEqual(response.status_code, 200, response.text)

    def test_a_job_records_which_page_started_it(self):
        self.install("Kokoro-82M-GGUF/kokoro.gguf")
        for origin, expected in (("create", "create"), ("editor", "editor"), (None, "api")):
            extra = {"origin": origin} if origin else {}
            response = self.post("kokoro_82m_q8_0@tts", **extra)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["origin"], expected)
        self.assertEqual(self.post("kokoro_82m_q8_0@tts", origin="other").status_code, 422)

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
        (adapters / "warm.safetensors").write_bytes(b"gguf")
        self.assertRejected(
            self.post("lora_tts_q8_0@tts", {"audiocpp_adapters": {"lora": "gone.gguf"}}),
            "Adapter 'gone.gguf' is not installed",
        )
        self.assertRejected(
            self.post(
                "lora_tts_q8_0@tts",
                {"audiocpp_adapters": {"lora": "warm.safetensors", "lora_scale": 5}},
            ),
            "'lora_scale' must be at most 2",
        )
        ok = self.post(
            "lora_tts_q8_0@tts",
            {"audiocpp_adapters": {"lora": "warm.safetensors", "lora_scale": 0}},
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

        def started(command, **_kwargs):
            self.assertEqual(command[-3:], ["--log", "--load-progress", "1"])
            signatures.append(server._SERVER["signature"])
            # start_process hands back the process and the job tying it to RF.
            return SimpleNamespace(poll=lambda: None, pid=1), None

        def stop():
            if server._SERVER.get("log"):
                server._SERVER["log"].close()
            server._SERVER.update(process=None, port=None, signature=None, log=None, job=None)

        self.addCleanup(stop)

        with (
            patch.object(runtime, "server_path", return_value=fake),
            patch.object(runtime, "installed", return_value={"backend": "vulkan"}),
            patch.object(server, "_healthy", return_value=True),
            patch.object(server, "_has_load_progress", return_value=True),
            patch.object(server, "running", side_effect=lambda: bool(signatures)),
            patch.object(server, "_stop_leftover"),
            patch.object(server, "stop", side_effect=stop),
            patch.object(server, "start_process", side_effect=started),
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

    # --- files the model reads or writes -----------------------------------
    def upload(self, option, name, data, model="file_tts_q8_0@tts"):
        return self.client.post(
            "/api/v1/audio-cpp/files",
            params={"model": model, "option": option},
            files={"file": (name, data)},
            headers={"X-RF-Token": self.token},
        )

    def test_path_options_are_media_data_or_exports(self):
        self.install("FileTTS/model.gguf")
        options = {o["name"]: o for o in models.model_settings("file_tts_q8_0@tts")["options"]}
        self.assertEqual(
            (
                options["speaker_embedding_file"]["purpose"],
                options["speaker_embedding_file"]["accept"],
            ),
            ("data", ".npy"),
        )
        self.assertEqual(options["voice_model_path"]["accept"], ".pth,.pt")
        self.assertEqual(options["retrieval_index_file"]["accept"], ".index")
        self.assertTrue(options["embeddings"]["list"])
        self.assertEqual(options["embeddings"]["kind"], "FILE")
        self.assertEqual(options["target_voice"]["accept"], "audio/*")
        export = options["export_voice_state_file"]
        self.assertEqual(
            (export["kind"], export["purpose"], export["default"]), ("BOOLEAN", "export", False)
        )
        controls = template_options.audiocpp_options(models.model_settings("file_tts_q8_0@tts"))
        upload = next(c for c in controls if c["name"] == "speaker_embedding_file")["upload"]
        self.assertIn("model=file_tts_q8_0%40tts", upload)

    def test_data_uploads_are_checked_for_their_option(self):
        self.install("FileTTS/model.gguf")
        ok = self.upload("speaker_embedding_file", "speaker.npy", NPY)
        self.assertEqual(ok.status_code, 200, ok.text)
        self.assertTrue(Path(ok.json()["path"]).is_file())
        for option, name, data, problem in (
            ("speaker_embedding_file", "speaker.wav", NPY, "takes .npy files"),
            ("speaker_embedding_file", "renamed.npy", b"RIFF....WAVE", "not a NumPy"),
            ("speaker_embedding_file", "empty.npy", b"", "empty"),
            ("voice_model_path", "voice.pth", b"hello", "not a PyTorch"),
            ("target_voice", "voice.npy", NPY, "no data file option"),
            ("old_setting", "x.npy", NPY, "no data file option"),
        ):
            with self.subTest(option=option, name=name):
                response = self.upload(option, name, data)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertIn(problem, response.json()["detail"])
        # Nothing rejected is left behind.
        kept = list((self.root / "uploads" / "audio-cpp").iterdir())
        self.assertEqual([path.name.endswith("speaker.npy") for path in kept], [True])
        # The shared media upload is not widened for data files.
        media = self.client.post(
            "/api/v1/media/upload",
            files={"file": ("speaker.npy", NPY)},
            headers={"X-RF-Token": self.token},
        )
        self.assertEqual(media.status_code, 400)

    def test_a_selected_file_reaches_the_job_and_a_missing_one_is_explained(self):
        self.install("FileTTS/model.gguf")
        path = self.upload("speaker_embedding_file", "speaker.npy", NPY).json()["path"]
        second = self.upload("embeddings", "b.npy", NPY).json()["path"]
        ok = self.post(
            "file_tts_q8_0@tts",
            {"audiocpp": {"speaker_embedding_file": path, "embeddings": [path, second]}},
        )
        self.assertEqual(ok.status_code, 200, ok.text)
        sent = self.queued[0]["comfy_template_options"]["audiocpp"]
        self.assertEqual(sent["speaker_embedding_file"], str(Path(path).resolve()))
        self.assertEqual(len(sent["embeddings"]), 2)
        Path(path).unlink()
        gone = self.post("file_tts_q8_0@tts", {"audiocpp": {"speaker_embedding_file": path}})
        self.assertRejected(gone, "speaker.npy) is gone; pick or upload it again")
        outside = self.post("file_tts_q8_0@tts", {"audiocpp": {"speaker_embedding_file": __file__}})
        self.assertRejected(outside, "outside the folders RF may read")

    def test_an_export_switch_becomes_a_destination_in_outputs(self):
        self.install("FileTTS/model.gguf")
        settings = models.model_settings("file_tts_q8_0@tts")
        outputs = self.root / "outputs"
        manager = SimpleNamespace(
            model_paths={
                "audio_cpp_path": str(self.root),
                "cache_path": str(self.root / "cache"),
                "temp_outputs_path": str(outputs),
            }
        )
        with patch("ruinedfooocus.app.state.path_manager", manager, create=True):
            on = audiocpp_pipeline.request_options(
                {"comfy_template_options": {"audiocpp": {"export_voice_state_file": True}}},
                settings,
            )
            off = audiocpp_pipeline.request_options(
                {"comfy_template_options": {"audiocpp": {"export_voice_state_file": False}}},
                settings,
            )
        target = Path(on["export_voice_state_file"])
        self.assertTrue(target.is_relative_to(outputs))
        self.assertTrue(target.name.endswith("-voice_state_file.bin"))
        self.assertEqual(off, {})

    # --- talking video -------------------------------------------------------
    def test_a_talking_video_needs_a_portrait_image_or_video(self):
        self.install("Ditto/ditto.gguf")
        settings = models.model_settings("ditto_f16@talking")
        kinds = {o["name"]: (o["kind"], o["accept"]) for o in settings["options"]}
        self.assertEqual(kinds["reference_image_file"], ("FILE", "image/*"))
        self.assertEqual(kinds["reference_video_file"], ("FILE", "video/*"))
        self.assertEqual(
            models.validate("ditto_f16@talking", {}),
            ["Add 'reference_image_file' or 'reference_video_file'."],
        )
        self.assertEqual(
            models.validate("ditto_f16@talking", {"reference_image_file": "face.png"}), []
        )

    def test_latentsync_says_when_ffmpeg_is_missing(self):
        self.install("LatentSync/latentsync.gguf")
        chosen = {"reference_video_file": "face.mp4"}
        from ruinedfooocus.backends.audiocpp import server

        # Neither a system ffmpeg nor imageio-ffmpeg's binary.
        with patch.object(server, "ffmpeg_dir", return_value=None):
            self.assertIn(
                "needs FFmpeg on PATH", models.validate("latentsync_q8_0@talking", chosen)[0]
            )
        with patch.object(server, "ffmpeg_dir", return_value="C:/ffmpeg"):
            self.assertEqual(models.validate("latentsync_q8_0@talking", chosen), [])

    # --- installs and running jobs -----------------------------------------
    def test_cancel_and_removal_routes_respect_running_work(self):
        headers = {"X-RF-Token": self.token}
        nothing = self.client.post(
            "/api/v1/audio-cpp/packages/kokoro_82m_q8_0/cancel", headers=headers
        )
        self.assertEqual(nothing.status_code, 409)
        self.install("Kokoro-82M-GGUF/kokoro.gguf")
        with server.in_use():
            self.assertTrue(server.busy())
            removing = self.client.delete(
                "/api/v1/audio-cpp/packages/kokoro_82m_q8_0", headers=headers
            )
            self.assertEqual(removing.status_code, 409)
            self.assertIn("job is running", removing.json()["detail"])
            updating = self.client.post("/api/v1/audio-cpp/runtime/install", headers=headers)
            self.assertEqual(updating.status_code, 409)
        self.assertFalse(server.busy())
        self.assertTrue((self.root / "Kokoro-82M-GGUF/kokoro.gguf").is_file())
        with patch.object(server, "stop"):
            removed = self.client.delete(
                "/api/v1/audio-cpp/packages/kokoro_82m_q8_0", headers=headers
            )
        self.assertEqual(removed.status_code, 200, removed.text)
        self.assertFalse((self.root / "Kokoro-82M-GGUF/kokoro.gguf").exists())

    def test_jobs_wait_for_a_runtime_update(self):
        self.install("Kokoro-82M-GGUF/kokoro.gguf")
        with patch.object(runtime, "status", return_value={"phase": "unpacking"}):
            self.assertRejected(self.post("kokoro_82m_q8_0@tts"), "audio.cpp is being updated")
        self.assertEqual(self.queued, [])

    def test_a_second_install_request_is_refused_while_one_runs(self):
        headers = {"X-RF-Token": self.token}
        with (
            patch.object(models, "install"),
            patch("ruinedfooocus.server.routes.audiocpp._background"),
        ):
            first = self.client.post(
                "/api/v1/audio-cpp/packages/kokoro_82m_q8_0/install", headers=headers
            )
            second = self.client.post(
                "/api/v1/audio-cpp/packages/kokoro_82m_q8_0/install", headers=headers
            )
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(second.status_code, 409)
        cancel = self.client.post(
            "/api/v1/audio-cpp/packages/kokoro_82m_q8_0/cancel", headers=headers
        )
        self.assertEqual(cancel.status_code, 200)
        models._DOWNLOADS.pop("kokoro_82m_q8_0", None)
        models._CANCEL.pop("kokoro_82m_q8_0", None)

    def test_a_model_download_brings_its_parts_and_frees_them_on_failure(self):
        headers = {"X-RF-Token": self.token}
        installed = []

        def install(package_id, **_kwargs):
            installed.append(package_id)
            if fail:
                models._DOWNLOADS[package_id] = {"phase": "failed"}
                raise RuntimeError("network")
            models._DOWNLOADS[package_id] = {"phase": "done"}

        for fail, expected in ((False, ["kokoro_82m_q8_0", "part_a"]), (True, ["kokoro_82m_q8_0"])):  # noqa: B007 (read by install)
            installed.clear()
            with (
                patch.object(models, "required_parts", return_value=[{"id": "part_a"}]),
                patch.object(models, "is_installed", return_value=False),
                patch.object(models, "install", side_effect=install),
                patch(
                    "ruinedfooocus.server.routes.audiocpp._background", side_effect=lambda f: f()
                ),
            ):
                response = self.client.post(
                    "/api/v1/audio-cpp/packages/kokoro_82m_q8_0/install", headers=headers
                )
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(installed, expected)
            # A part that never started is not left "downloading".
            self.assertNotEqual(models.download_status("part_a").get("phase"), "downloading")
            for item in ("kokoro_82m_q8_0", "part_a"):
                models._DOWNLOADS.pop(item, None)
                models._CANCEL.pop(item, None)


if __name__ == "__main__":
    unittest.main()
