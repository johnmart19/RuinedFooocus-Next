import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.core import cache_maintenance, preparation


class CacheFolderTests(unittest.TestCase):
    def test_library_caches_and_temp_go_under_rf_cache(self):
        from ruinedfooocus.core import paths

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"RF_DATA_DIR": temp}):
            environ = {"TORCH_HOME": "D:/mine"}
            changed = paths.redirect_tool_caches(environ)
            cache = Path(temp).resolve() / "cache"
            self.assertEqual(environ["TORCH_HOME"], "D:/mine")  # the user's own choice stays
            self.assertNotIn("TORCH_HOME", changed)
            self.assertEqual(Path(environ["HF_XET_CACHE"]), cache / "downloads" / "hf-xet")
            self.assertEqual(Path(environ["MIOPEN_USER_DB_PATH"]), cache / "gpu-kernels" / "miopen")
            self.assertEqual(Path(environ["TEMP"]), cache / "tmp")
            self.assertNotIn("HF_HOME", environ)  # the Hugging Face login stays put

    def test_old_temp_entries_are_pruned_new_ones_kept(self):
        import os
        import time

        from ruinedfooocus.core import paths

        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {"RF_DATA_DIR": temp}):
            tmp = Path(temp) / "cache" / "tmp"
            system = Path(temp) / "system"
            tmp.mkdir(parents=True)
            system.mkdir()
            old, new = tmp / "old.bin", tmp / "new.bin"
            leftover, foreign = system / "ruinedfooocus-bootstrap-x", system / "other-app"
            comfy = Path(temp) / "repositories" / "ComfyUI"
            preview = comfy / "temp" / "ComfyUI_temp_abc_00001_.png"
            staged, own = comfy / "input" / "rf-media-1.png", comfy / "input" / "example.png"
            stopped = Path(temp) / "cache" / "comfy-input" / "rf-edit-1.png"
            for path in (preview, staged, own, stopped):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"x")
            for path in (old, new):
                path.write_bytes(b"x")
            for path in (leftover, foreign):
                path.mkdir()
            day_ago = time.time() - 2 * 86400
            for path in (old, leftover, foreign, preview, staged, own, stopped):
                os.utime(path, (day_ago, day_ago))
            with patch.object(paths, "APP_ROOT", Path(temp)):
                self.assertEqual(paths.prune_temp(system_temp=system), 5)
            self.assertEqual([p.exists() for p in (preview, staged, stopped)], [False] * 3)
            self.assertTrue(own.exists())  # ComfyUI's own file.
            self.assertFalse(old.exists())
            self.assertTrue(new.exists())
            self.assertFalse(leftover.exists())
            self.assertTrue(foreign.exists())  # never another program's folder

    def run_tree(self, category, folders, *, active=False, age=3600, unlink=None):
        import os
        import time

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache"
            files = []
            for folder in folders:
                target = cache / folder / "deep" / "file.bin"
                target.parent.mkdir(parents=True)
                target.write_bytes(b"12345")
                written = time.time() - age
                os.utime(target, (written, written))
                files.append(target)
            if unlink is not None:
                patcher = patch.object(Path, "unlink", unlink)
                patcher.start()
                self.addCleanup(patcher.stop)
            manager = SimpleNamespace(model_paths={"cache_path": str(cache)})
            with (
                patch.object(cache_maintenance, "data_path", side_effect=lambda name: root / name),
                patch.object(cache_maintenance, "_jobs_active", return_value=active),
            ):
                listed = {
                    row["id"]: row for row in cache_maintenance.maintenance_categories(manager)
                }
                result = cache_maintenance.clear_category(category, manager)
                left = [path.exists() for path in files]
            return listed[category], result, left, cache

    def test_temporary_files_are_listed_and_cleared(self):
        row, result, left, _cache = self.run_tree(
            "temporary-files", ["tmp", "conversions", "comfy-output", "video-posters"]
        )
        self.assertEqual((row["files"], row["protected"]), (4, False))
        self.assertEqual((result["removed"], result["bytes"]), (4, 20))
        self.assertEqual(left, [False] * 4)

    def test_the_file_limit_counts_each_file_once(self):
        with tempfile.TemporaryDirectory() as temp:
            for number in range(6):
                (Path(temp) / str(number)).write_bytes(b"1")
            self.assertEqual(len(list(cache_maintenance._files((Path(temp),), limit=6))), 6)
            self.assertLessEqual(len(list(cache_maintenance._files((Path(temp),), limit=4))), 4)

    def test_temp_files_of_running_programs_are_kept_quietly(self):
        # Just written: may belong to a pip install or a model server still running.
        _row, result, left, _cache = self.run_tree("temporary-files", ["tmp"], age=5)
        self.assertEqual((result["removed"], result["skipped"], result["errors"]), (0, 1, []))
        self.assertEqual(left, [True])

        def in_use(self, missing_ok=False):
            raise PermissionError(13, "Access is denied")

        _row, result, left, _cache = self.run_tree("temporary-files", ["tmp"], unlink=in_use)
        self.assertEqual((result["removed"], result["skipped"], result["errors"]), (0, 1, []))

        def gone(self, missing_ok=False):
            raise FileNotFoundError(2, "The system cannot find the file specified")

        _row, result, left, _cache = self.run_tree("temporary-files", ["tmp"], unlink=gone)
        self.assertEqual((result["removed"], result["skipped"], result["errors"]), (0, 0, []))

    def test_server_logs_are_cleared_without_the_servers(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache"
            audio, llama = cache / "audio.cpp", cache / "llama.cpp"
            xet = cache / "downloads" / "hf-xet" / "logs"
            logs = [
                audio / "server.log",
                audio / "server.log.1",
                llama / "server-5000.log",
                xet / "xet_20261220.log",
            ]
            kept = [audio / "audiocpp-server.exe", llama / "b1" / "llama-server.exe"]
            for path in logs + kept:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"1234")
            manager = SimpleNamespace(model_paths={"cache_path": str(cache)})
            with patch.object(cache_maintenance, "data_path", side_effect=lambda name: root / name):
                rows = {row["id"]: row for row in cache_maintenance.maintenance_categories(manager)}
                result = cache_maintenance.clear_category("logs", manager)
            self.assertEqual((rows["logs"]["files"], rows["logs"]["protected"]), (4, False))
            self.assertEqual((result["removed"], result["bytes"]), (4, 16))
            self.assertEqual([path.exists() for path in logs], [False] * 4)
            self.assertEqual([path.exists() for path in kept], [True] * 2)

    def test_a_running_servers_log_is_kept(self):
        from ruinedfooocus.backends.llama import llama_server

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache"
            live, old = (
                cache / "llama.cpp" / "server-5001.log",
                cache / "llama.cpp" / "server-5000.log",
            )
            live.parent.mkdir(parents=True)
            for path in (live, old):
                path.write_bytes(b"1234")
            running = SimpleNamespace(poll=lambda: None)
            manager = SimpleNamespace(model_paths={"cache_path": str(cache)})
            with (
                patch.dict(llama_server.LIVE_LOGS, {live.resolve(): running}, clear=True),
                patch.object(cache_maintenance, "data_path", side_effect=lambda name: root / name),
            ):
                result = cache_maintenance.clear_category("logs", manager)
            # Linux would let RF unlink it under the server; it is kept on every system.
            self.assertEqual((result["removed"], result["skipped"]), (1, 1))
            self.assertTrue(live.exists())
            self.assertFalse(old.exists())

    def test_audiocpp_log_rotates_past_its_limit(self):
        from ruinedfooocus.backends.audiocpp import server

        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "server.log"
            log.write_bytes(b"x" * 10)
            server._rotate_log(log, limit=20)
            self.assertTrue(log.exists())  # under the limit: kept as it is
            log.write_bytes(b"x" * 30)
            server._rotate_log(log, limit=20)
            self.assertFalse(log.exists())
            self.assertEqual((Path(temp) / "server.log.1").stat().st_size, 30)

    def test_working_files_wait_while_a_job_runs(self):
        _row, result, left, _cache = self.run_tree(
            "gpu-kernel-caches", ["gpu-kernels"], active=True
        )
        self.assertEqual(result["removed"], 0)
        self.assertEqual(left, [True])
        _row, result, left, _cache = self.run_tree("download-chunks", ["downloads"], active=True)
        self.assertEqual(left, [False])  # finished-download chunks are never in use


class RetainedDownloadTests(unittest.TestCase):
    def test_clear_publisher_artwork_only_removes_generated_cache_names(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "cache"
            # Where popular_models.preview_path writes it.
            artwork = cache / "popular" / "catalogue-previews" / "popular"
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
