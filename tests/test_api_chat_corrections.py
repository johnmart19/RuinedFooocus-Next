"""API errors, uploads and Chat replies behave as the caller expects."""

from pathlib import Path
import threading
import unittest
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def source(path):
    return (ROOT / path).read_text(encoding="utf-8")


class ApiErrorTests(unittest.TestCase):
    def job(self):
        from ruinedfooocus.app import api_runtime

        slots = patch.object(api_runtime, "slots", threading.Semaphore(4))
        slots.start()
        self.addCleanup(slots.stop)
        return api_runtime.Job(lambda job, task_id: None)

    def test_a_request_error_during_preparation_is_the_callers_error(self):
        for error in (
            ValueError("Offline mode: image upscaler is missing: x.pth."),
            FileNotFoundError("gone"),
        ):
            job = self.job()
            job.reject(error)
            kind, value = job.events.get_nowait()
            self.assertEqual(kind, "invalid_request")
            self.assertIn(str(error), value)
        job = self.job()
        job.reject(RuntimeError("device lost"))
        self.assertEqual(job.events.get_nowait()[0], "error")
        worker = source("ruinedfooocus/app/async_worker.py")
        self.assertNotIn("api_job.fail(describe_error(error))", worker)
        self.assertNotIn('task["_api_job"].fail(describe_error(error))', worker)
        api = source("ruinedfooocus/integrations/openai_api.py")
        submit = api[api.index("    def submit(operation, *args, **kwargs):") :]
        self.assertIn(
            "except FileNotFoundError as error:\n", submit[: submit.index("async def events")]
        )

    def test_an_uploaded_transparent_image_is_shown_on_white(self):
        import base64
        from io import BytesIO

        from ruinedfooocus.app.api_runtime import decode_image

        picture = Image.new("RGBA", (4, 4), (255, 0, 0, 0))
        buffer = BytesIO()
        picture.save(buffer, "PNG")
        url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
        self.assertEqual(decode_image(url).getpixel((0, 0)), (255, 255, 255))
        kept = decode_image(url, preserve_alpha=True)
        self.assertEqual((kept.mode, kept.getpixel((0, 0))[3]), ("RGBA", 0))

    def test_edit_form_options_that_are_not_text_are_read_as_json(self):
        from ruinedfooocus.integrations.openai_api import ImageRequest, _takes_text

        fields = ImageRequest.model_fields
        for name in ("prompt", "model", "size", "response_format"):
            self.assertTrue(_takes_text(fields[name]), name)
        for name in ("steps", "seed", "transform_width", "hypernetwork_strength"):
            self.assertFalse(_takes_text(fields[name]), name)
        api = source("ruinedfooocus/integrations/openai_api.py")
        self.assertIn("field is not None and not _takes_text(field)", api)

    def test_detect_and_segment_keep_the_editor_owner(self):
        runtime = source("ruinedfooocus/app/api_runtime.py")
        self.assertNotIn("return _native_vision_operation(payload, control)\n", runtime)
        self.assertEqual(
            runtime.count("_native_vision_operation(payload, control, owner=owner)"), 2
        )


class ChatTests(unittest.TestCase):
    def test_stop_ends_a_reply_on_any_turn_and_old_logs_are_pruned(self):
        chat = source("ruinedfooocus/features/chat/llama_pipeline.py")
        callback = chat[chat.index("            def callback(chunk):") :]
        self.assertLess(
            callback.index("worker.check_interrupt(gen_data)"),
            callback.index("if attachments is not None:"),
        )
        self.assertIn("or annotation is None", chat)
        server = source("ruinedfooocus/backends/llama/llama_server.py")
        self.assertIn('log_path.parent.glob("server-*.log")', server)


if __name__ == "__main__":
    unittest.main()
