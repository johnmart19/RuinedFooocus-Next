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

    def test_a_checkpoint_not_yet_installed_accepts_a_plain_request(self):
        from ruinedfooocus.app.api_runtime import _requested_values
        from ruinedfooocus.integrations.openai_api import ImageRequest

        sent = {"model": "x", "prompt": "a cat", "input_image": "data:image/png;base64,AA=="}
        # What the API hands the runtime: the request with every default filled in.
        payload = ImageRequest.model_validate(sent).model_dump(exclude_none=True)
        with self.assertRaisesRegex(ValueError, "Composition controls"):
            ImageRequest.model_validate(payload)
        self.assertEqual(_requested_values(payload, ImageRequest), sent)
        ImageRequest.model_validate(_requested_values(payload, ImageRequest))
        runtime = source("ruinedfooocus/app/api_runtime.py")
        preflight = runtime[runtime.index("def _preflight_pending_image(") :]
        self.assertIn(
            "ImageRequest.model_validate(_requested_values(payload, ImageRequest))",
            preflight[: preflight.index("payload = _editor_payload(")],
        )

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


class VisionReviewerTests(unittest.TestCase):
    def test_observations_go_in_front_of_the_users_request(self):
        from ruinedfooocus.features.chat.llama_vision import (
            attach_reviewer_observation,
            request_text,
        )

        chat = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "what is she holding?"},
        ]
        self.assertEqual(request_text(chat), "what is she holding?")
        attach_reviewer_observation(chat, "A girl holds a red umbrella.")
        self.assertEqual(chat[1]["content"], "old")
        newest = chat[3]["content"]
        self.assertIn("A girl holds a red umbrella.", newest)
        self.assertTrue(newest.endswith("Current user request:\nwhat is she holding?"))
        parts = [{"role": "user", "content": [{"type": "text", "text": "look"}]}]
        self.assertEqual(request_text(parts), "look")
        attach_reviewer_observation(parts, "seen")
        self.assertEqual(parts[0]["content"][1], {"type": "text", "text": "look"})

    def test_a_model_without_vision_asks_the_chosen_vision_model(self):
        chat = source("ruinedfooocus/features/chat/llama_pipeline.py")
        turn = chat[chat.index("        if reference is not None and self.vision_projector:\n") :]
        turn = turn[: turn.index('print("Thinking...")')]
        self.assertIn('vision_enabled and gen_data.get("_review_preparation")', turn)
        self.assertIn("observation = self.inspect_image(", turn)
        self.assertIn('system_prompt if gen_data.get("vision_include_system") else ""', turn)
        self.assertIn('gen_data["vision_model"],', turn)
        self.assertIn("attach_reviewer_observation(chat, observation)", turn)

    def test_document_extraction_allows_for_a_busy_machine(self):
        extraction = source("ruinedfooocus/features/chat/document_extraction.py")
        self.assertIn("_TIME_LIMIT = 20", extraction)
        self.assertIn("deadline = time.monotonic() + _TIME_LIMIT", extraction)
        self.assertIn("memory_limit=_MEMORY_LIMIT", extraction)


class ChatPanelTests(unittest.TestCase):
    def test_a_downloaded_model_is_shown_selected_under_installed(self):
        panel = source("ruinedfooocus/features/chat/ui.py")
        chain = panel[panel.index("        download_candidate.click(") :]
        chain = chain[: chain.index("def cancel_model_download")]
        # Before the list refresh, or the refresh empties the Download selection.
        self.assertLess(chain.index("installed_view,"), chain.index("refresh_model_browser,"))
        self.assertIn("outputs=[llama_source, llama_selection, llama_selected_quant],", chain)
        helper = panel[panel.index("        def installed_view(source, model, value):") :]
        helper = helper[: helper.index("download_candidate.click(")]
        self.assertIn('return "Local models", name, choice', helper)
        self.assertIn("return source, model, value", helper)

    def test_include_system_prompt_follows_the_image_source_too(self):
        panel = source("ruinedfooocus/features/chat/ui.py")
        switch = panel[: panel.index("outputs=vision_include_system,")]
        self.assertIn("triggers=[enable_vision.change, image_source.change],", switch[-600:])


if __name__ == "__main__":
    unittest.main()
