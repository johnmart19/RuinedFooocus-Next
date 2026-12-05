"""Regression tests for hardening follow-ups across upscalers, uploads, API, and chat URLs."""

import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from ruinedfooocus.app import api
from ruinedfooocus.features.chat import model_preparation
from ruinedfooocus.integrations import gradio_uploads, openai_api


class UpscalerIntegrityTests(unittest.TestCase):
    def test_all_catalogue_upscalers_have_verified_size_and_sha256(self):
        catalogue = Path("ruinedfooocus/resources/model_catalogue/upscalers.json")
        entries = json.loads(catalogue.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(entries), 30)
        for name, item in entries.items():
            with self.subTest(upscaler=name):
                self.assertIsInstance(item.get("size"), int)
                self.assertGreater(item["size"], 0)
                sha = item.get("sha256", "")
                self.assertEqual(len(sha), 64)
                self.assertTrue(all(c in "0123456789abcdef" for c in sha))


class GradioUploadPruningTests(unittest.TestCase):
    def test_expired_owned_uploads_are_pruned_before_quota_rejection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            owner_dir = "owner1"
            stale_dir = root / "rf-owned-uploads" / owner_dir / "oldhash"
            stale_dir.mkdir(parents=True)
            stale_file = stale_dir / "old.png"
            stale_file.write_bytes(b"x" * 100)
            old_time = time.time() - (gradio_uploads.MAX_UPLOAD_AGE_SECONDS + 60)
            os.utime(stale_file, (old_time, old_time))

            staging = root / "stage"
            (staging / "newhash").mkdir(parents=True)
            fresh = staging / "newhash" / "new.png"
            fresh.write_bytes(b"y" * 100)

            with patch.object(gradio_uploads, "MAX_OWNER_FILES", 1):
                published = gradio_uploads._publish_uploads(root, owner_dir, staging, [str(fresh)])
            self.assertEqual(len(published), 1)
            self.assertTrue(Path(published[0]).is_file())
            self.assertFalse(stale_file.exists())


class LastImageFallbackTests(unittest.TestCase):
    def test_deleted_corrupt_and_16bit_last_images_return_clean_responses(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            missing = root / "deleted.png"
            corrupt = root / "corrupt.png"
            corrupt.write_bytes(b"not-an-image")
            sixteen = root / "gray16.png"
            Image.new("I;16", (32, 32), 1000).save(sixteen)

            app = FastAPI()
            app.auth = None
            shared_stub = SimpleNamespace(
                server_app=app,
                shared_cache={"browser": None},
                path_manager=SimpleNamespace(model_paths={"cache_path": root / "cache"}),
            )
            with (
                patch.object(api, "shared", shared_stub),
                patch.object(api, "state", {"last_image": missing}),
            ):
                api.add_fastapi()
                client = TestClient(app)
                # Deleted last_image falls back to logo.png cleanly.
                self.assertEqual(client.get("/last_image").status_code, 200)

                # Corrupt image returns 400 instead of 500.
                api.state["last_image"] = corrupt
                self.assertEqual(client.get("/last_image").status_code, 400)

                # 16-bit image converts cleanly for JPEG and PNG.
                api.state["last_image"] = sixteen
                self.assertEqual(
                    client.get("/last_image", params={"format": "jpg"}).status_code, 200
                )
                self.assertEqual(
                    client.get("/last_image", params={"format": "png"}).status_code, 200
                )


class ApiAndChatHardeningTests(unittest.TestCase):
    def test_content_length_rejects_malformed_and_oversized_headers(self):
        with self.assertRaises(HTTPException) as bad:
            openai_api._check_content_length({"content-length": "-5"}, 100, "too big")
        self.assertEqual(bad.exception.status_code, 400)

        with self.assertRaises(HTTPException) as big:
            openai_api._check_content_length({"content-length": "101"}, 100, "too big")
        self.assertEqual(big.exception.status_code, 413)

        openai_api._check_content_length({"content-length": "100"}, 100, "too big")

    def test_read_remote_context_rejects_non_utf8_with_value_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "binary.txt"
            path.write_bytes(b"\xff\xfe\x00\x01")
            with self.assertRaises(ValueError):
                model_preparation.read_remote_context(path)


if __name__ == "__main__":
    unittest.main()
