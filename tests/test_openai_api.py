"""The /v1 API as OpenAI's clients use it, with a stand-in for the models."""

import base64
import io
import queue
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from ruinedfooocus.app import api_runtime
from ruinedfooocus.integrations import openai_api
from ruinedfooocus.server import security_policy


def picture(size=(8, 8), **options):
    data = io.BytesIO()
    Image.new("RGB", size, "red").save(data, format="PNG", **options)
    return base64.b64encode(data.getvalue()).decode()


class Backend:
    """Answers every job at once with ``event``; remembers what was asked."""

    def __init__(self):
        self.event, self.asked, self.stopped = ("result", []), [], False
        self.refusal = None

    def resolve_model(self, model, kind):
        return model, {}

    def job(self, payload, *_args, **_options):
        if self.refusal is not None:
            raise self.refusal
        self.asked.append(payload)
        events, cancelled = queue.Queue(), threading.Event()
        events.put(self.event)
        if self.stopped:
            cancelled.set()
        return SimpleNamespace(events=events, cancelled=cancelled, task_id=None, owner=None)

    images = upscale = chat = job


class OpenAIApiTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(security_policy, "api_key_ok", return_value=True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.backend = Backend()
        api, _tools = openai_api.create_apps(self.backend)
        self.client = TestClient(api, raise_server_exceptions=False)

    def image(self, **fields):
        return self.client.post("/images/generations", json={"prompt": "a fox", **fields})

    def test_what_openai_clients_always_send_is_no_error(self):
        reply = self.image(
            n=None,
            size=None,
            quality="hd",
            style="vivid",
            background="auto",
            moderation="auto",
            stream=False,
            output_format="jpeg",
        )
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(self.backend.asked[0]["output_format"], "png")
        self.assertEqual(self.image(nonsense=1).status_code, 400)
        for wrong in ({"stream": True}, {"background": "transparent"}):
            reply = self.image(**wrong)
            self.assertEqual(reply.status_code, 400)
            self.assertIn("message", reply.json()["error"])

    def test_a_stopped_or_failed_job_is_not_repeated_by_the_client(self):
        self.backend.event, self.backend.stopped = ("error", "Request cancelled."), True
        reply = self.image()
        self.assertEqual(reply.status_code, 499)
        self.assertEqual(reply.headers["x-should-retry"], "false")
        self.backend.event, self.backend.stopped = ("error", "The model broke."), False
        reply = self.image()
        self.assertEqual((reply.status_code, reply.headers["x-should-retry"]), (500, "false"))
        self.assertEqual(reply.json()["error"]["type"], "server_error")

    def test_only_a_full_queue_asks_for_a_later_try(self):
        self.backend.refusal = RuntimeError("API queue is full; retry later.")
        reply = self.image()
        self.assertEqual(reply.status_code, 429)
        self.assertNotIn("x-should-retry", reply.headers)
        self.backend.refusal = RuntimeError("OpenGL is not available")
        self.assertEqual(self.image().status_code, 500)

    def test_a_result_link_works_in_every_picture_field(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "made.png"
            file.write_bytes(base64.b64decode(picture()))
            self.backend.event = ("result", [str(file)])
            link = self.image().json()["data"][0]["url"]
            from ruinedfooocus.features.image_processing.still_image_utilities import (
                ADJUSTMENT_IMAGES,
            )

            self.assertIn("mask_image", ADJUSTMENT_IMAGES)
            path = link.split("/v1")[-1]
            self.assertEqual(self.client.get(path).status_code, 200)
        self.assertEqual(self.client.get("/images/generations").status_code, 405)

    def test_errors_all_look_alike(self):
        for reply in (self.client.get("/nowhere"), self.client.post("/images/generations", json=1)):
            self.assertIn("message", reply.json()["error"], reply.text)

    def test_a_form_may_hold_every_field(self):
        names = [
            name
            for name, field in openai_api.ImageRequest.model_fields.items()
            if field.default is None and "str" in str(field.annotation)
        ][:30]
        self.assertGreater(len(names), 20)
        reply = self.client.post(
            "/images/edits",
            data={"prompt": "x", **dict.fromkeys(names, "1")},
            files={"image": ("a.png", base64.b64decode(picture()), "image/png")},
        )
        self.assertNotIn("Too many fields", reply.text)

    def test_chat_refuses_broken_tools_and_takes_nulls(self):
        ask = {"messages": [{"role": "user", "content": "hi"}]}
        self.backend.event = ("result", {"choices": []})
        ok = self.client.post("/chat/completions", json={**ask, "n": None, "stream": None})
        self.assertEqual(ok.status_code, 200, ok.text)
        for tools in (["x"], [{"type": "function", "function": {"name": None}}], "x"):
            reply = self.client.post("/chat/completions", json={**ask, "tools": tools})
            self.assertEqual(reply.status_code, 400, reply.text)

    def test_the_largest_document_fits(self):
        limit = openai_api.ChatAttachment.model_fields["data"].metadata
        largest = max(getattr(item, "max_length", 0) or 0 for item in limit)
        self.assertGreater(openai_api.MAX_CHAT_BODY_BYTES, largest)


class PictureTests(unittest.TestCase):
    def test_base64_may_have_line_breaks(self):
        text = base64.encodebytes(base64.b64decode(picture((9, 5)))).decode()
        self.assertEqual(api_runtime.decode_image(text).size, (9, 5))
        self.assertEqual(api_runtime.decode_image("data:image/png;base64," + text).size, (9, 5))

    def test_a_header_check_still_refuses_what_is_no_picture(self):
        self.assertIsNone(api_runtime.decode_image(picture(), header_only=True))
        with self.assertRaises(ValueError):
            api_runtime.decode_image(base64.b64encode(b"text").decode(), header_only=True)


class McpTests(unittest.TestCase):
    def test_a_picture_nobody_waits_for_is_stopped(self):
        import asyncio

        from ruinedfooocus.server import access

        ended = []

        async def work():
            try:
                await asyncio.sleep(30)
            finally:
                ended.append(True)

        async def gone():
            return True

        async def run():
            with self.assertRaisesRegex(RuntimeError, "has gone"):
                await access._while_connected(SimpleNamespace(is_disconnected=gone), work())

        asyncio.run(run())
        self.assertEqual(ended, [True])

    def test_a_result_comes_back_while_the_program_waits(self):
        import asyncio

        from ruinedfooocus.server import access

        async def work():
            return 7

        async def here():
            return False

        request = SimpleNamespace(is_disconnected=here)
        self.assertEqual(asyncio.run(access._while_connected(request, work())), 7)

    def test_a_wrong_request_is_the_callers_fault(self):
        from ruinedfooocus.backends.llama.llama_server import RefusedRequest
        from ruinedfooocus.features.chat.context_usage import shortened

        error = RefusedRequest("llama-server: 400: exceed_context_size_error")
        self.assertIsInstance(error, ValueError)
        chat = [{"role": role} for role in ("user", "assistant", "user")]
        self.assertEqual(len(shortened(chat, error)), 1)


if __name__ == "__main__":
    unittest.main()
