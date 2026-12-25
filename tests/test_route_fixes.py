"""What the page's addresses refuse, and with which answer."""

import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from PIL import Image

from ruinedfooocus.server import access, security_policy
from ruinedfooocus.server.routes import chat, generation, media, models
from ruinedfooocus.server.schemas import GenerationJobRequest


class GuestJobTests(unittest.TestCase):
    def setUp(self):
        token = security_policy.CURRENT_GUEST.set("account:visitor")
        self.addCleanup(security_policy.CURRENT_GUEST.reset, token)

    def job(self, **fields):
        with patch.object(generation, "_check_names"):
            return generation.job_settings(
                GenerationJobRequest(checkpoint="m.safetensors", prompt="p", **fields)
            )

    def test_a_block_cannot_name_a_file_or_another_model(self):
        for block in ("guidance", "controlnet", "scheduled_lora", "gligen"):
            for key in ("media_video_path", "base_model_name", "comfy_workflow"):
                with self.subTest(block=block, key=key), self.assertRaises(HTTPException) as told:
                    self.job(**{block: {key: "D:/private.mp4"}})
                self.assertEqual(told.exception.status_code, 403)

    def test_the_pages_own_blocks_pass(self):
        made = self.job(guidance={"freeu_v2": True}, scheduled_lora={"lora_hook_mode": "ramp"})
        self.assertEqual((made["freeu_v2"], made["lora_hook_mode"]), (True, "ramp"))

    def test_a_video_workflow_is_refused(self):
        from ruinedfooocus.features.generation import comfy_templates

        with (
            patch.object(comfy_templates, "safe_template_kind", return_value="video"),
            self.assertRaises(HTTPException) as told,
        ):
            generation._refuse_guest_job(GenerationJobRequest(comfy_template="video_x"))
        self.assertEqual(told.exception.status_code, 403)


class AnswerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_private_keys_of_a_block_are_left_out(self):
        with patch.object(generation, "_check_names"):
            made = generation.job_settings(
                GenerationJobRequest(checkpoint="m", prompt="p", scheduled_lora={"_api_job": 1})
            )
        self.assertNotIn("_api_job", made)

    def test_a_file_that_is_no_picture_is_the_callers_mistake(self):
        broken = self.folder / "broken.png"
        broken.write_bytes(b"not a picture")
        with (
            patch.object(media, "_resolve_allowed_file", return_value=broken),
            self.assertRaises(HTTPException) as told,
        ):
            generation._load_pil(str(broken))
        self.assertEqual(told.exception.status_code, 400)

    def test_a_job_paused_in_the_queue_waits_again(self):
        import ruinedfooocus.app

        worker = SimpleNamespace(pause_processing=lambda *a, **k: True)
        record = generation._new_record(987654, ("ui", "local", "default"))
        request = SimpleNamespace()
        with (
            patch.dict(generation._JOBS, {987654: record}),
            patch.object(generation, "current_request_owner", return_value=record["owner"]),
            patch.object(ruinedfooocus.app, "async_worker", worker, create=True),
        ):
            generation._set_paused(987654, request, True)
            self.assertEqual(record["status"], "paused")
            generation._set_paused(987654, request, False)
            self.assertEqual(record["status"], "queued")
            record["status_text"] = "step 1/20"
            generation._set_paused(987654, request, False)
            self.assertEqual(record["status"], "running")

    def test_an_mcp_picture_in_print_colors_is_kept_as_png(self):
        import base64

        buffer = io.BytesIO()
        Image.new("CMYK", (8, 8)).save(buffer, format="JPEG")
        target = self.folder / "kept.png"
        access._keep_picture(base64.b64encode(buffer.getvalue()).decode(), target)
        with Image.open(target) as kept:
            self.assertEqual((kept.format, kept.mode), ("PNG", "RGB"))
        with self.assertRaisesRegex(RuntimeError, "not a picture"):
            access._keep_picture(base64.b64encode(b"text").decode(), target)
        self.assertFalse(target.exists())

    def test_a_blocked_address_is_saved_as_connections_give_it(self):
        saved = {"blocked_ips": []}
        request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(rf_session_info={})))
        with (
            patch.object(access.access_store, "update", side_effect=lambda change: change(saved)),
            patch.object(access, "access_state", return_value={}),
        ):
            access.block_ip(access.IpBody(ip="[FE80:0::0001]"), request)
        self.assertEqual(saved["blocked_ips"], ["fe80::1"])

    def test_a_full_queue_is_told_apart_from_a_fault(self):
        with (
            patch("ruinedfooocus.app.api_runtime.chat", side_effect=RuntimeError("queue is full")),
            patch(
                "ruinedfooocus.app.api_runtime.configured_chat_model",
                return_value=("chat/m", {"path": "m"}),
            ),
            self.assertRaises(HTTPException) as told,
        ):
            chat._start_chat(
                chat.ChatCompletionRequest(messages=[{"role": "user", "content": "hi"}]),
                ("ui", "local", "default"),
                None,
            )
        self.assertEqual(told.exception.status_code, 429)

    def test_unfinished_downloads_return_before_a_new_one_starts(self):
        state = {"restored": False, "saver": object(), "last": None}
        pending = self.folder / "pending.json"
        pending.write_text(
            json.dumps(
                [
                    dict(
                        id="old",
                        url="https://x/a",
                        destination=str(self.folder / "a"),
                        filename="a",
                    )
                ]
            ),
            encoding="utf-8",
        )
        with (
            patch.object(models, "_PENDING_STATE", state),
            patch.object(models, "_DOWNLOADS", {}),
            patch.object(models, "_DOWNLOAD_SPECS", {}),
            patch.object(models, "_pending_path", return_value=pending),
            patch.object(models, "_start_download_subscription"),
        ):
            models._enqueue_download(url="https://x/b", destination=self.folder / "b", filename="b")
            waiting = {row["id"] for row in models._pending_snapshot()}
        self.assertIn("old", waiting)
        self.assertEqual(len(waiting), 2)


class DownloadUrlTests(unittest.TestCase):
    def test_rejects_non_https_and_private_or_local_targets(self):
        import socket

        from ruinedfooocus.core.preparation import validate_public_download_url

        for url in (
            "",
            "file:///etc/passwd",
            "http://example.com/a.bin",
            "https://localhost/a.bin",
            "https://nas.local/a.bin",
            "https://meta.internal/a.bin",
            "https://127.0.0.1/a.bin",
            "https://10.0.0.1/a.bin",
            "https://169.254.169.254/latest/meta-data",
            "https://[::1]/a.bin",
            "https://[::ffff:127.0.0.1]/a.bin",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_public_download_url(url)

        private_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.5", 443))]
        with (
            patch.object(socket, "getaddrinfo", return_value=private_dns),
            self.assertRaises(ValueError),
        ):
            validate_public_download_url("https://rebind.example/a.bin")

    def test_a_proxy_a_vpn_or_a_missing_name_do_not_stop_a_download(self):
        import socket

        from ruinedfooocus.core import preparation

        def answers(address):
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, 443))]

        url = "https://example.com/a.bin"
        with patch.object(preparation, "_goes_through_a_proxy", return_value=False):
            with patch.object(socket, "getaddrinfo", return_value=answers("198.18.0.7")):
                preparation.validate_public_download_url(url)
            with patch.object(socket, "getaddrinfo", side_effect=socket.gaierror("no name")):
                preparation.validate_public_download_url(url)
            with (
                patch.object(socket, "getaddrinfo", return_value=answers("192.168.1.5")),
                self.assertRaises(ValueError),
            ):
                preparation.validate_public_download_url(url)
        with (
            patch.dict("os.environ", {"HTTPS_PROXY": "http://127.0.0.1:7890", "NO_PROXY": ""}),
            patch.object(socket, "getaddrinfo", side_effect=AssertionError("asked itself")),
        ):
            preparation.validate_public_download_url(url)

    def test_accepts_public_https_and_guards_start_download(self):
        import socket

        from ruinedfooocus.core.preparation import validate_public_download_url
        from ruinedfooocus.server.schemas import DownloadStartRequest

        validate_public_download_url("https://93.184.216.34/a.bin")
        public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        with patch.object(socket, "getaddrinfo", return_value=public_dns):
            validate_public_download_url("https://example.com/a.bin")

        with (
            patch.object(models, "_require_online"),
            patch(
                "ruinedfooocus.features.models.popular_models.resolve_civitai_download",
                return_value=None,
            ),
            self.assertRaises(HTTPException) as err,
        ):
            models.start_download(
                DownloadStartRequest(url="https://127.0.0.1/evil.bin", filename="evil.bin")
            )
        self.assertEqual(err.exception.status_code, 400)

    def test_redirect_checks_target_and_strips_authorization_cross_host(self):
        import requests
        import socket

        from ruinedfooocus.core.preparation import _open_download_response

        def reply(status, location=None):
            return SimpleNamespace(
                status_code=status,
                headers={"location": location} if location else {},
                close=lambda: None,
            )

        public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]
        seen_headers = []

        def fake_get(url, *, headers, **_kwargs):
            seen_headers.append((url, dict(headers)))
            if url.startswith("https://one.example/"):
                return reply(302, "https://two.example/file.bin")
            return reply(200)

        with (
            patch.object(socket, "getaddrinfo", return_value=public_dns),
            patch.object(requests, "get", side_effect=fake_get),
        ):
            _open_download_response("https://one.example/start", {"Authorization": "Bearer secret"})
        self.assertIn("Authorization", seen_headers[0][1])
        self.assertNotIn("Authorization", seen_headers[1][1])

        with (
            patch.object(requests, "get", return_value=reply(302, "https://127.0.0.1/secret")),
            self.assertRaises(ValueError),
        ):
            _open_download_response("https://one.example/start", {})


class OutsidePathTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.allowed = self.root / "allowed"
        self.allowed.mkdir()
        self.outside = self.root / "outside.png"
        Image.new("RGB", (4, 4)).save(self.outside)

    def test_editor_session_refuses_path_outside_allowed_roots(self):
        from ruinedfooocus.server.routes import editor
        from ruinedfooocus.server.schemas import EditorSessionCreateRequest

        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace()), headers={}, cookies={}
        )
        with (
            patch.object(media, "_allowed_roots", return_value=[self.allowed]),
            self.assertRaises(HTTPException) as err,
        ):
            editor.create_editor_session(
                EditorSessionCreateRequest(source="gallery", path=str(self.outside)), request
            )
        self.assertEqual(err.exception.status_code, 403)

    def test_gallery_item_refuses_path_outside_allowed_roots_without_probing(self):
        from ruinedfooocus.server.routes import gallery

        missing_outside = self.root / "does-not-exist.png"
        for target in (self.outside, missing_outside):
            with (
                self.subTest(target=target.name),
                patch.object(gallery, "gallery_folder_paths", return_value=[self.allowed]),
                patch.object(media, "_allowed_roots", return_value=[self.allowed]),
                self.assertRaises(HTTPException) as err,
            ):
                gallery.get_gallery_item(str(target))
            self.assertEqual(err.exception.status_code, 403)


if __name__ == "__main__":
    unittest.main()
