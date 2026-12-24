"""Speech played while it generates: audio.cpp's /v1/tasks/stream server-sent
events, forwarded chunk by chunk, the full result saved, and a cancel that closes
the stream. A stand-in server; no weights."""

import base64
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

from ruinedfooocus.backends.audiocpp import models, runtime, server
from ruinedfooocus.features.generation import audiocpp_pipeline

HF = {"download": {"kind": "huggingface_snapshot", "repo": "audio-cpp/audio.cpp-gguf"}}


def _wav(samples=800):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)
        out.writeframes(b"\x01\x00" * samples)
    return base64.b64encode(buffer.getvalue()).decode()


def _spec(family, modes):
    return {
        "family": family,
        "tasks": ["tts"],
        "modes": modes,
        "options": {"request": [{"name": "voice_id", "type": "enum", "values": ["af_heart"]}]},
        "package_defaults": HF,
        "packages": [
            {
                "id": f"{family}_q8_0",
                "format": "gguf",
                "target_directory": family,
                "files": [f"{family}/{family}.gguf"],
                "strip_prefix": family,
            }
        ],
    }


class Interrupted(BaseException):
    """ComfyUI's interrupt, which the worker raises for a Stop, is no Exception."""


class Response:
    """requests' streamed response, from server-sent event lines."""

    def __init__(self, lines):
        self.lines, self.ok, self.status_code, self.closed = lines, True, 200, False

    def iter_lines(self, decode_unicode=False):
        yield from self.lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True


def _events(chunks):
    lines = [
        "data: "
        + json.dumps({"type": "task.stream.event", "event": {"audio": c, "is_final": False}})
        for c in chunks
    ]
    done = {"type": "task.stream.done", "result": {"audio": _wav(1600), "sample_rate": 24000}}
    return [*lines, "", "data: " + json.dumps(done), "data: [DONE]"]


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        manager = SimpleNamespace(
            model_paths={
                "audio_cpp_path": str(self.root),
                "cache_path": str(self.root / "cache"),
                "temp_outputs_path": str(self.root / "outputs"),
            }
        )
        specs = [_spec("kokoro_tts", ["offline", "streaming"]), _spec("plain_tts", ["offline"])]
        for item in (
            patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            patch.object(runtime, "specs", return_value=specs),
            patch.object(runtime, "installed", return_value={"backend": "vulkan"}),
            patch.object(runtime, "status", return_value={"phase": "ready"}),
            patch.object(server, "ensure_running", return_value=1234),
        ):
            item.start()
            self.addCleanup(item.stop)
        for family in ("kokoro_tts", "plain_tts"):
            path = self.root / family / f"{family}.gguf"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"gguf")
        self.events = []
        self.cancel = False

        def check_interrupt(_gen_data):
            if self.cancel:
                raise Interrupted("interrupted by the user")

        self.worker = SimpleNamespace(
            add_result=lambda *args: self.events.append(args), check_interrupt=check_interrupt
        )

    def run_job(self, model, stream, lines):
        sent = []

        def post(url, json=None, stream=False, timeout=None):
            sent.append((url, json))
            return Response(lines)

        gen_data = {
            "task_id": 3,
            audiocpp_pipeline.MODEL_KEY: model,
            "prompt": "Hello there.",
            "stream_audio": stream,
            "comfy_template_options": {"audiocpp": {"voice_id": "af_heart"}},
        }
        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": self.worker}),
            patch("requests.post", side_effect=post),
            patch.object(server, "speech", return_value=base64.b64decode(_wav())),
        ):
            produced = audiocpp_pipeline.pipeline().process(gen_data)
        return sent, produced

    def test_streaming_families_get_a_streaming_entry(self):
        entries = models.installed_models(models.ALL_TASKS)
        ids = [m["id"] for m in server._config(1, entries)["models"]]
        self.assertIn("kokoro_tts_q8_0@tts+stream", ids)
        self.assertNotIn("plain_tts_q8_0@tts+stream", ids)
        stream = next(
            m for m in server._config(1, entries)["models"] if m["id"].endswith("+stream")
        )
        self.assertEqual(stream["mode"], "streaming")

    def test_chunks_reach_the_page_in_order_and_the_result_is_saved(self):
        chunks = [_wav(400), _wav(500), _wav(600)]
        sent, produced = self.run_job("kokoro_tts_q8_0@tts", True, _events(chunks))
        url, body = sent[0]
        self.assertTrue(url.endswith("/v1/tasks/stream"))
        self.assertEqual(body["model"], "kokoro_tts_q8_0@tts+stream")
        self.assertEqual(body["stream_format"], "sse")
        self.assertEqual(body["request"]["text"], "Hello there.")
        self.assertEqual(body["request"]["options"], {"voice_id": "af_heart"})
        played = [e[2] for e in self.events if e[1] == "audio_chunk"]
        self.assertEqual([p["index"] for p in played], [0, 1, 2])
        self.assertEqual([p["audio"] for p in played], chunks)
        self.assertEqual([item.kind for item in produced], ["audio"])
        with wave.open(str(produced[0].path)) as result:
            self.assertEqual(result.getnframes(), 1600)  # the full result, not a chunk

    def test_without_streaming_or_support_the_speech_endpoint_runs(self):
        for model, stream in (("kokoro_tts_q8_0@tts", False), ("plain_tts_q8_0@tts", True)):
            with self.subTest(model=model):
                self.events.clear()
                sent, produced = self.run_job(model, stream, [])
                self.assertEqual(sent, [])  # server.speech, not the stream
                self.assertFalse([e for e in self.events if e[1] == "audio_chunk"])
                self.assertEqual([item.kind for item in produced], ["audio"])

    def test_cancel_closes_the_stream_and_reports_the_job_cancelled(self):
        chunks = [_wav(400), _wav(500), _wav(600)]
        lines = _events(chunks)
        response = Response(lines)

        def iter_lines(decode_unicode=False):
            for index, line in enumerate(lines):
                if index == 1:
                    self.cancel = True  # the user cancels after the first chunk
                yield line

        response.iter_lines = iter_lines
        gen_data = {
            "task_id": 3,
            audiocpp_pipeline.MODEL_KEY: "kokoro_tts_q8_0@tts",
            "prompt": "Hello there.",
            "stream_audio": True,
            "comfy_template_options": {},
        }
        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": self.worker}),
            patch("requests.post", return_value=response),
        ):
            with self.assertRaises(Interrupted) as caught:
                audiocpp_pipeline.pipeline().process(gen_data)
        self.assertIn("interrupted", str(caught.exception))
        self.assertTrue(response.closed)
        self.assertEqual(len([e for e in self.events if e[1] == "audio_chunk"]), 1)

    def test_stop_ends_a_run_that_sends_nothing_yet(self):
        # Loading the model and the first sentence take a while: Stop shuts the server
        # down, which ends the request, on the streaming and the ordinary path.
        for stream in (True, False):
            with self.subTest(stream=stream):
                self.cancel = False
                gone = threading.Event()

                def post(url, json=None, stream=False, timeout=None, gone=gone):
                    self.cancel = True
                    self.assertTrue(gone.wait(20))
                    raise requests.ConnectionError("closed")

                gen_data = {
                    "task_id": 3,
                    audiocpp_pipeline.MODEL_KEY: "kokoro_tts_q8_0@tts",
                    "prompt": "Hello there.",
                    "stream_audio": stream,
                    "comfy_template_options": {},
                }
                started = time.monotonic()
                with (
                    patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": self.worker}),
                    patch("requests.post", side_effect=post),
                    patch.object(server, "stop", side_effect=gone.set),
                    self.assertRaises(Interrupted),
                ):
                    audiocpp_pipeline.pipeline().process(gen_data)
                self.assertLess(time.monotonic() - started, 10)

    def test_a_server_that_dies_while_streaming_says_so(self):
        with (
            patch("requests.post", side_effect=requests.ConnectionError("closed")),
            self.assertRaisesRegex(RuntimeError, "audio.cpp stopped while running"),
        ):
            server.stream_task("kokoro_tts_q8_0@tts", {}, lambda *chunk: None)


if __name__ == "__main__":
    unittest.main()
