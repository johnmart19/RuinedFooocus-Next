"""Files a power cut left empty, zero-filled or cut short: RF goes on, and says so."""

import json
from pathlib import Path
import sqlite3
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.core import config_io


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()


class GalleryIndexTests(TemporaryCase):
    def _index(self):
        from ruinedfooocus.features.gallery import index_store

        path = self.root / "images.db"
        connection = index_store.connect_index(path)
        with connection:
            connection.executemany(
                "INSERT INTO images(fullpath, path, json) VALUES(?,?,?)",
                [(f"C:/{n}.png", f"{n}.png", "{}" + " " * 900) for n in range(200)],
            )
        connection.close()
        return index_store, path

    def _opens(self, damage):
        index_store, path = self._index()
        damage(path)
        connection = index_store.connect_index(path)
        try:
            count = connection.execute("SELECT count(*) FROM images").fetchone()[0]
            connection.execute("SELECT * FROM images").fetchall()
        finally:
            connection.close()
        return count

    def test_a_zero_filled_index_is_made_again(self):
        self.assertEqual(self._opens(lambda p: p.write_bytes(bytes(p.stat().st_size))), 0)

    def test_an_empty_index_is_made_again(self):
        self.assertEqual(self._opens(lambda p: p.write_bytes(b"")), 0)

    def test_an_index_of_other_bytes_is_made_again(self):
        self.assertEqual(self._opens(lambda p: p.write_bytes(b"\x07garbage" * 900)), 0)

    def test_a_cut_index_is_made_again(self):
        def cut(path):
            data = path.read_bytes()
            path.write_bytes(data[: len(data) // 2])

        self.assertEqual(self._opens(cut), 0)

    def test_an_index_with_zeroed_pages_is_made_again_after_it_is_seen(self):
        index_store, path = self._index()
        data = bytearray(path.read_bytes())
        data[-40 * 4096 :] = bytes(40 * 4096)
        path.write_bytes(data)
        browser = SimpleNamespace(_database_path=path)
        with self.assertRaises(sqlite3.DatabaseError):
            with index_store.index_connection(browser) as connection:
                connection.execute("SELECT * FROM images").fetchall()
        with index_store.index_connection(browser) as connection:
            self.assertEqual(connection.execute("SELECT * FROM images").fetchall(), [])

    def test_a_busy_index_is_kept(self):
        index_store, path = self._index()
        with self.assertRaises(sqlite3.OperationalError):
            with index_store.index_connection(SimpleNamespace(_database_path=path)) as connection:
                connection.execute("SELECT * FROM no_such_table")
        connection = index_store.connect_index(path)
        self.addCleanup(connection.close)
        self.assertEqual(connection.execute("SELECT count(*) FROM images").fetchone()[0], 200)


class NotesTests(TemporaryCase):
    def test_one_damaged_note_does_not_take_the_others(self):
        from ruinedfooocus.features.chat import memories

        good = {"id": "likes-foxes-1a2b", "text": "Likes foxes", "created": "2026"}
        with patch.object(memories, "folder", return_value=self.root):
            memories._write(self.root, good)
            (self.root / "zeros-1a2b.md").write_bytes(bytes(300))
            (self.root / "cut-1a2b.md").write_bytes(b"")
            (self.root / "ansi-1a2b.md").write_bytes(
                "---\ndescription: \xe4rger\n---\n".encode("latin-1")
            )
            self.assertEqual([row["text"] for row in memories.load()], ["Likes foxes"])

    def test_a_note_reaches_the_disk_before_it_replaces_the_old_one(self):
        from ruinedfooocus.features.chat import memories

        with patch.object(config_io.os, "fsync", wraps=config_io.os.fsync) as fsync:
            memories._write(self.root, {"id": "a-1a2b", "text": "x"})
        fsync.assert_called()


class ImageSizeTests(TemporaryCase):
    def test_a_damaged_list_is_kept_and_sizes_can_be_saved_again(self):
        from ruinedfooocus.features.models import resolutions

        manager = resolutions.ResolutionSettings.__new__(resolutions.ResolutionSettings)
        path = self.root / "image_sizes.json"
        path.write_bytes(bytes(120))
        with patch.object(resolutions.ResolutionSettings, "_custom_file", return_value=path):
            manager.__init__()
            manager.save_custom("Banner", 1536, 512, "SDXL")
        self.assertEqual(json.loads(path.read_text())["sizes"][0]["name"], "Banner")
        self.assertEqual(len(list(self.root.glob("image_sizes.json.damaged-*"))), 1)


class _Answer:
    """A web answer as requests gives it."""

    def __init__(self, status=200, body=b"", **headers):
        import io

        self.status_code = status
        self.headers = {key.replace("_", "-"): value for key, value in headers.items()}
        self.raw = io.BytesIO(body)
        read1 = self.raw.read1
        self.raw = SimpleNamespace(read1=lambda size, decode_content=True: read1(size))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class DownloadCase(TemporaryCase):
    body = bytes(range(1, 251)) * 400  # 100 kB without a zero.

    def setUp(self):
        super().setUp()
        from ruinedfooocus.core import preparation

        self.preparation = preparation
        self.staging = self.root / "staging"
        self.staging.mkdir()
        self.part = self.staging / "artifact.part"
        self.request = preparation.PreparationRequest(
            "https://models.example.org/fox.safetensors", self.root / "fox.safetensors"
        )
        offline = patch(
            "ruinedfooocus.features.models.component_status.started_offline", return_value=False
        )
        offline.start()
        self.addCleanup(offline.stop)
        self.asked = []

    def partial(self, size, total=None):
        self.part.write_bytes(self.body[:size])
        config_io.save_json(
            self.staging / "artifact.part.json",
            {
                "url": self.request.url,
                "expected_size": None,
                "etag": '"v1"',
                "total": total or len(self.body),
            },
        )

    def fetch(self, answer):
        def get(_url, headers=None, **_options):
            self.asked.append(headers)
            if isinstance(answer, Exception):
                raise answer
            return answer

        with patch("requests.get", side_effect=get), patch("time.sleep"):
            return self.preparation.transfer_file(self.request, self.staging, lambda *_: None, None)

    def rest(self, start):
        size = len(self.body)
        return _Answer(
            206,
            self.body[start:],
            content_range=f"bytes {start}-{size - 1}/{size}",
            content_length=str(size - start),
        )


class InterruptedDownloadTests(DownloadCase):
    def test_a_busy_server_does_not_cost_what_is_downloaded(self):
        for status in (403, 429, 500, 503):
            self.partial(60_000)
            with self.assertRaises(OSError):
                self.fetch(_Answer(status))
            self.assertEqual(self.part.stat().st_size, 60_000, status)
        self.assertEqual(self.fetch(self.rest(60_000)).read_bytes(), self.body)

    def test_a_sign_in_page_is_neither_a_model_nor_the_end_of_the_partial(self):
        page = dict(body=b"<html>Welcome to the train</html>", content_type="text/html")
        with self.assertRaisesRegex(OSError, "sign in first"):
            self.fetch(_Answer(**page))
        self.partial(60_000)
        with self.assertRaisesRegex(OSError, "sign in first"):
            self.fetch(_Answer(**page))
        self.assertEqual(self.part.stat().st_size, 60_000)

    def test_a_whole_file_that_was_not_moved_yet_is_not_fetched_again(self):
        self.partial(len(self.body))
        self.assertEqual(self.fetch(OSError("not asked")).read_bytes(), self.body)
        self.assertEqual(self.asked, [])

    def test_zeros_after_a_power_cut_are_fetched_again(self):
        self.partial(60_000)
        with self.part.open("ab") as stream:
            stream.write(bytes(20_000))
        with patch("psutil.boot_time", return_value=self.part.stat().st_mtime + 5):
            start = 60_000 // 4096 * 4096
            result = self.fetch(self.rest(start))
        self.assertEqual(self.asked[0]["Range"], f"bytes={start}-")
        self.assertEqual(result.read_bytes(), self.body)

    def test_zeros_of_the_file_itself_stay_while_the_pc_runs(self):
        self.part.write_bytes(bytes(50_000))
        self.assertEqual(self.preparation.trim_lost_tail(self.part), 50_000)

    def test_a_drive_without_room_is_told_before_it_is_full(self):
        self.partial(60_000)
        with (
            patch("shutil.disk_usage", return_value=SimpleNamespace(free=10)),
            self.assertRaisesRegex(OSError, "The drive is full.*\n.*needed"),
        ):
            self.fetch(self.rest(60_000))
        self.assertEqual(self.part.stat().st_size, 60_000)

    def test_a_drive_that_fills_up_keeps_the_partial(self):
        self.partial(60_000)
        full = OSError(28, "No space left on device")
        with (
            patch.object(self.preparation.DurableWriter, "write", side_effect=full),
            self.assertRaises(OSError),
        ):
            self.fetch(self.rest(60_000))
        self.assertEqual(self.part.stat().st_size, 60_000)


class HuggingFaceTests(TemporaryCase):
    def test_a_sign_in_page_is_told_from_a_renamed_model(self):
        from ruinedfooocus.core import hub_download

        url = "https://huggingface.co/a/b/resolve/" + "0" * 40 + "/fox.safetensors"

        def answer(redirect, **headers):
            return SimpleNamespace(
                is_redirect=redirect,
                headers={key.replace("_", "-"): value for key, value in headers.items()},
            )

        for page in (
            answer(False, content_type="text/html; charset=utf-8"),
            answer(True, content_type="text/html", location="https://wifi.example/login"),
        ):
            with self.assertRaisesRegex(OSError, "sign in first"):
                hub_download._check_web_page(page, url)
        hub_download._check_web_page(
            answer(True, content_type="text/html", location="/a/new/resolve/main/fox"), url
        )
        hub_download._check_web_page(answer(False, content_type="text/plain"), url)

    def test_zeros_after_a_power_cut_are_not_resumed_behind(self):
        from ruinedfooocus.core import hub_download

        part, receipt = self.root / "hub-http.part", self.root / "hub-http.json"
        identity = {"url": "u", "etag": "e", "size": 90_000}
        part.write_bytes(b"\1" * 40_960 + bytes(20_480))
        config_io.save_json(receipt, identity)
        self.assertEqual(hub_download._resume_offset(part, receipt, identity), 61_440)
        with patch("psutil.boot_time", return_value=part.stat().st_mtime + 5):
            self.assertEqual(hub_download._resume_offset(part, receipt, identity), 36_864)


class ReasonTests(unittest.TestCase):
    def test_a_failure_says_what_to_do_without_python_names(self):
        import requests

        from ruinedfooocus.backends.comfy.workflow_runner import WorkflowError
        from ruinedfooocus.core.preparation import plain_error
        from ruinedfooocus.core.task_errors import describe_error

        class OutOfMemoryError(RuntimeError):
            pass

        wrapped = RuntimeError("could not write")
        wrapped.__cause__ = OSError(28, "No space left on device")
        lost = plain_error(requests.ConnectionError("Max retries exceeded with url: /x?sig=1"))
        for error, words in (
            (wrapped, "The drive is full"),
            (OutOfMemoryError("CUDA out of memory. Tried to allocate 2 GiB"), "not enough memory"),
            (MemoryError(), "not enough memory"),
            (WorkflowError("Choose a smaller size."), "Choose a smaller size."),
            (PermissionError(13, "Permission denied"), "read-only"),
            (lost, "The connection was lost"),
            (KeyError("latent"), "The operation failed"),
        ):
            text = describe_error(error)
            self.assertIn(words, text)
            self.assertNotRegex(text, r"\b(\w*Error|sig=1)\b")


class LeftoverTests(TemporaryCase):
    def test_unfinished_copies_go_and_everything_else_stays(self):
        from ruinedfooocus.core import leftovers

        models, engines, audio = (self.root / name for name in ("models", "engines", "audio"))
        gone = [
            models / "loras/.checkpoint-ab12cd_9/weights.tmp",
            models / "loras/tmpab12cd_9.part",
            engines / ".staging-v2-vulkan-ab12cd_9/audio.zip",
        ]
        kept = [
            models / "loras/fox.safetensors",
            models / "loras/my.part",
            models / ".checkpoint-notes/readme.txt",
            engines / "v2/server.exe",
            audio / ".staging-auk_small/0/hub-http.part",
        ]
        for path in gone + kept:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        now = time.time()
        self.assertEqual(leftovers.prune([models], [engines], audio, now=now), [])
        leftovers.prune([models, models], [engines], audio, now=now + 2 * leftovers.DAY)
        self.assertEqual([path for path in gone if path.exists()], [])
        self.assertEqual([path for path in kept if not path.exists()], [])
        leftovers.prune([], [], audio, now=now + 20 * leftovers.DAY)
        self.assertFalse(kept[-1].exists())


class FullDriveTests(TemporaryCase):
    def test_a_full_drive_does_not_keep_rf_from_starting(self):
        from ruinedfooocus.core import settings as settings_module
        from ruinedfooocus.features.models.performance import PerformanceSettings

        full = OSError(28, "No space left on device")
        with (
            patch.object(config_io, "NamedTemporaryFile", side_effect=full),
            patch.object(PerformanceSettings, "PERFORMANCE_FILE", self.root / "performance.json"),
        ):
            manager = settings_module.SettingsManager("full-drive", defaults={"seed": 5})
            self.assertEqual(manager.default_settings["seed"], 5)
            self.assertEqual(PerformanceSettings(self.root).load_performance(), {})
            with self.assertRaises(OSError):  # What the user saves still says so.
                manager.save_settings()

    def test_a_job_does_not_start_without_room_for_its_result(self):
        from ruinedfooocus.core import media_files
        from ruinedfooocus.core.task_errors import describe_error

        with (
            patch("shutil.disk_usage", return_value=SimpleNamespace(free=1024)),
            self.assertRaises(OSError) as caught,
        ):
            media_files.require_result_room(self.root)
        self.assertEqual(
            describe_error(caught.exception), "The drive is full. Free some space, then try again."
        )
        media_files.require_result_room(self.root)


class AudioModelTests(TemporaryCase):
    def test_a_lost_connection_keeps_what_was_fetched_of_an_audio_model(self):
        from ruinedfooocus.backends.audiocpp import models

        package = {"id": "fox", "files": ["a.gguf", "b.gguf"]}
        folders = []

        def transfer(url, staging, _progress, _event):
            folders.append(staging)
            part = staging / "hub-http.part"
            if url.endswith("b.gguf") and not part.exists():
                part.write_bytes(b"half")
                raise ConnectionError("gone")
            whole = staging / "whole.complete"
            whole.write_bytes(b"whole")
            return whole

        with (
            patch.object(models, "models_root", return_value=self.root),
            patch.object(models, "find_package", return_value=({}, package)),
            patch.object(models, "_downloadable", return_value=True),
            patch.object(models, "_download_source", return_value={"repo": "a/b"}),
            patch.object(models, "package_directory", return_value=self.root / "fox"),
            patch.object(models, "_local_name", side_effect=lambda _package, name: name),
            patch.object(models, "missing_files", return_value=[]),
            patch("ruinedfooocus.core.hub_download._transfer_hub_file", side_effect=transfer),
        ):
            with self.assertRaises(ConnectionError):
                models.install("fox")
            self.assertIn("connection was lost", models._DOWNLOADS["fox"]["error"])
            self.assertTrue((self.root / ".staging-fox/1/hub-http.part").is_file())
            models.install("fox")
        self.assertEqual((self.root / "fox/b.gguf").read_bytes(), b"whole")
        self.assertFalse((self.root / ".staging-fox").exists())


if __name__ == "__main__":
    unittest.main()
