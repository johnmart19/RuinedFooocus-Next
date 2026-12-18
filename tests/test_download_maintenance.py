import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.core import cache_maintenance, preparation


class RetainedDownloadTests(unittest.TestCase):
    def test_clear_publisher_artwork_only_removes_generated_cache_names(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache"
            artwork = cache / "catalogue-previews" / "popular"
            artwork.mkdir(parents=True)
            generated = artwork / f"{'a' * 24}.jpeg"
            generated.write_bytes(b"cached")
            custom = artwork / "custom.jpeg"
            custom.write_bytes(b"custom")
            manager = SimpleNamespace(model_paths={"cache_path": str(cache)})
            with patch.object(cache_maintenance, "data_path", side_effect=lambda name: root / name):
                result = cache_maintenance.clear_category("catalogue-previews", manager)
            self.assertEqual(result["removed"], 1)
            self.assertFalse(generated.exists())
            self.assertTrue(custom.exists())

    def test_cleanup_only_removes_owned_idle_part_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache"
            staging = cache / "preparation" / ("a" * 64)
            staging.mkdir(parents=True)
            part = staging / "artifact.part"
            part.write_bytes(b"partial")
            completed = staging / "finished.safetensors"
            completed.write_bytes(b"completed")
            service = preparation.PreparationService(staging_root=cache / "preparation")
            self.addCleanup(service.close)
            manager = SimpleNamespace(model_paths={"cache_path": str(cache)})
            with patch.object(cache_maintenance, "data_path", side_effect=lambda name: root / name):
                result = cache_maintenance.clear_category(
                    "retained-download-parts", manager, service=service
                )
            self.assertEqual((result["removed"], result["bytes"]), (1, 7))
            self.assertFalse(part.exists())
            self.assertTrue(completed.exists())

    def test_discard_timeout_keeps_partial_data(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            service = preparation.PreparationService(staging_root=root)
            self.addCleanup(service.close)
            request = SimpleNamespace(destination=root / "model", url="https://example.test/model")
            staging = service._staging_directory(request)
            staging.mkdir()
            part = staging / "artifact.part"
            part.write_bytes(b"in use")
            with patch.object(service, "wait_until_clear", return_value=False):
                service.discard_partial(request.url, request.destination)
            self.assertEqual(part.read_bytes(), b"in use")

    def test_managed_download_cancellation_uses_the_shared_queue(self):
        from ruinedfooocus.server.routes import models

        with (
            patch.object(models, "_DOWNLOADS", {}),
            patch.object(models, "_MANAGED_CANCEL", {}),
            patch.object(models.ws_manager, "broadcast_sync") as broadcast,
        ):
            cancelled = []
            dl_id, report = models.begin_managed_download(
                "Test package", lambda: cancelled.append(True) or True
            )
            report({"phase": "downloading", "done": 1, "total": 2})
            self.assertEqual(models.list_downloads()["downloads"][0]["progress"], 0.5)
            self.assertTrue(models.cancel_download(dl_id)["cancelled"])
            self.assertEqual(cancelled, [True])
            report({"phase": "cancelled"})
            self.assertEqual(models.list_downloads()["downloads"][0]["status"], "cancelled")
            self.assertEqual(broadcast.call_args.args[0], "download.cancelled")

    def test_hub_file_page_queues_the_binary_resolve_url(self):
        from ruinedfooocus.server.routes import models

        with (
            patch.object(models, "_DOWNLOADS", {}),
            patch.object(models, "_DOWNLOAD_SPECS", {}),
            patch.object(models, "_start_download_subscription") as submit,
        ):
            models._enqueue_download(
                url="https://huggingface.co/author/repo/blob/v1/parts/model.safetensors#details",
                destination=Path("models/loras/model.safetensors"),
                filename="model.safetensors",
            )
        self.assertEqual(
            submit.call_args.args[1]["url"],
            "https://huggingface.co/author/repo/resolve/v1/parts/model.safetensors",
        )
