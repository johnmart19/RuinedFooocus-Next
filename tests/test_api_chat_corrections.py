"""API errors, uploads and Chat replies behave as the caller expects."""

from pathlib import Path
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import Mock, patch

from PIL import Image


def png_url():
    import base64
    from io import BytesIO

    buffer = BytesIO()
    Image.new("RGB", (8, 8)).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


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

    def client(self, images):
        from fastapi.testclient import TestClient
        from ruinedfooocus.integrations.openai_api import create_apps

        backend = SimpleNamespace(
            models=Mock(return_value={"image/example": {"kind": "image"}}),
            capabilities=Mock(return_value={}),
            resolve_model=Mock(return_value=("image/example", {"kind": "image"})),
            images=images,
        )
        api, _tools = create_apps(backend)
        client = TestClient(api)
        self.addCleanup(client.close)
        return client, backend

    def test_preparation_errors_reach_the_caller_with_their_own_status(self):
        for error, status in (
            (FileNotFoundError("The listed model file is gone."), 404),
            (ValueError("Unknown sampler."), 400),
            (RuntimeError("The queue is full."), 429),
        ):
            with self.subTest(error=type(error).__name__):
                client, _ = self.client(Mock(side_effect=error))
                response = client.post("/images/generations", json={"prompt": "a cat"})
                self.assertEqual(response.status_code, status)
                self.assertIn(str(error), response.text)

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
        from test_api_live_contracts import job

        client, backend = self.client(Mock(return_value=job(("result", []))))
        response = client.post(
            "/images/edits",
            files={"image": ("image.png", b"synthetic")},
            data={"prompt": "42", "face_max_count": "3", "seed": "7", "size": "512x512"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        payload = backend.images.call_args.args[0]
        # A strict number accepts no text: the form value must be read as JSON. Text
        # fields keep their text, even when it looks numeric.
        self.assertEqual((payload["face_max_count"], payload["seed"]), (3, 7))
        self.assertEqual((payload["prompt"], payload["size"]), ("42", "512x512"))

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
        # A pending checkpoint's preflight sees the full payload and must not reject it.
        from types import SimpleNamespace as NS

        from ruinedfooocus.app.api_runtime import _preflight_pending_image

        full = ImageRequest.model_validate(dict(sent, input_image=png_url())).model_dump(
            exclude_none=True
        )
        _preflight_pending_image(full, {"family": "SDXL"}, NS(behavioral_variant=None))

    def test_native_vision_and_still_image_utilities_keep_the_editor_owner(self):
        from types import SimpleNamespace as NS

        from ruinedfooocus.app import api_runtime

        owner = ("api", "owner-1")
        runtime = (NS(default_settings={}), Mock(), Mock(), Mock(), NS(offline=True))
        with (
            patch.object(api_runtime, "_native_vision_operation", return_value="vision") as vision,
            patch(
                "ruinedfooocus.features.generation.image_preparation."
                "capture_pending_image_selection",
                return_value=None,
            ),
        ):
            # Native vision kinds and still-image utilities dispatch from different places.
            for kind in ("detect", "segment", "image-blur"):
                with self.subTest(kind=kind):
                    result = api_runtime._image_operation(
                        {"prompt": "", "input_image": png_url(), "controlnet": {"type": kind}},
                        {"name": "x.safetensors", "family": "SDXL"},
                        {},
                        owner=owner,
                        runtime=runtime,
                    )
                    self.assertEqual(result, "vision")
                    self.assertEqual(vision.call_args.kwargs, {"owner": owner})


class ApiLoraTests(unittest.TestCase):
    def built_request(self, payload, ui_checkpoint):
        """Run the API request builder up to its guided-edit capture and return the request."""
        import sys

        from ruinedfooocus.app import api_runtime
        from ruinedfooocus.features.image_editing import api_guided_edits

        class Built(Exception):
            pass

        seen = {}

        def capture(data, payload, **_):
            seen["data"] = data
            raise Built

        performance = Mock()
        performance.choices_for_model.return_value = ["Speed"]
        performance.selection_for_model.return_value = "Speed"
        performance.get_perf_options.return_value = dict(
            custom_steps=4, cfg=3.0, sampler_name="euler", scheduler="normal", clip_skip=1
        )
        runtime = ({"performance": "Speed"}, performance, Mock(), Mock(), SimpleNamespace())
        samplers = SimpleNamespace(
            KSampler=SimpleNamespace(SAMPLERS=["euler"], SCHEDULERS=["normal"])
        )
        ui = {"base_model_name": ui_checkpoint, "loras": [{"name": "style.safetensors"}]}
        with (
            patch.dict(
                sys.modules,
                {"comfy": SimpleNamespace(samplers=samplers), "comfy.samplers": samplers},
            ),
            patch.object(api_guided_edits, "capture", capture),
            patch(
                "ruinedfooocus.features.generation.image_preparation."
                "capture_pending_image_selection",
                return_value=None,
            ),
            patch.object(
                api_runtime,
                "resolve_image_loras",
                side_effect=lambda requested, models=None: [{"name": "resolved"}],
            ),
            self.assertRaises(Built),
        ):
            api_runtime._image_operation(
                {"prompt": "a fox", "size": "1024x1024"} | payload,
                {"name": "x.safetensors", "family": "SDXL"},
                ui,
                owner=("api", "owner"),
                runtime=runtime,
            )
        return seen["data"]

    def test_ui_loras_follow_only_the_ui_checkpoint(self):
        # Another checkpoint may not accept the LoRAs chosen for the UI's.
        same = self.built_request({}, "x.safetensors")
        self.assertEqual(same["loras"], [{"name": "style.safetensors"}])
        self.assertEqual(self.built_request({}, "other.safetensors")["loras"], [])
        # LoRAs named in the request replace them either way.
        for ui_checkpoint in ("x.safetensors", "other.safetensors"):
            with self.subTest(ui_checkpoint=ui_checkpoint):
                request = self.built_request({"loras": ["mine"]}, ui_checkpoint)
                self.assertEqual(request["loras"], [{"name": "resolved"}])


class ChatTests(unittest.TestCase):
    def test_old_server_logs_are_pruned_but_recent_and_current_ones_stay(self):
        import os
        import tempfile

        from ruinedfooocus.backends.llama.llama_server import (
            LOG_RETENTION_SECONDS,
            prune_server_logs,
        )

        now = 2_000_000_000
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            files = {
                name: folder / name
                for name in ("server-1.log", "server-2.log", "server-3.log", "other.log")
            }
            for path in files.values():
                path.write_text("log", encoding="utf-8")
            old = now - LOG_RETENTION_SECONDS - 60
            for name in ("server-1.log", "server-3.log", "other.log"):
                os.utime(files[name], (old, old))
            os.utime(files["server-2.log"], (now - 3600, now - 3600))
            # server-3 is old but is the log of the server starting now.
            prune_server_logs(files["server-3.log"], now=now)
            self.assertEqual(
                sorted(path.name for path in folder.iterdir()),
                ["other.log", "server-2.log", "server-3.log"],
            )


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

    def test_document_extraction_has_one_twenty_second_budget(self):
        import time

        from ruinedfooocus.features.chat import document_extraction

        calls = []

        def run(command, **limits):
            calls.append((time.monotonic(), limits))
            return '{"text": "hello", "pages": [[1, 1, 1]]}', b""

        with patch.object(document_extraction, "run_bounded", side_effect=run):
            self.assertEqual(
                document_extraction.extract_document(b"%PDF-1.7 small", ".pdf"),
                ("hello", ((1, 1, 1),)),
            )
        started, limits = calls[0]
        # Admission, child start-up and parsing share it: the deadline must not be
        # shorter than the timeout, or a busy machine still times out early.
        self.assertEqual(limits["timeout"], 20)
        self.assertGreater(limits["deadline"] - started, 19)
        self.assertEqual(limits["memory_limit"], 512 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
