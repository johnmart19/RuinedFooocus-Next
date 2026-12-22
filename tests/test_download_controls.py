"""Download HTTP Range resumption and pause/resume/cancel API contract tests."""

import hashlib
import http.server
import socketserver
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ruinedfooocus.core import preparation
from ruinedfooocus.core.preparation import PreparationRequest, PreparationService
from ruinedfooocus.server.auth import require_owner_mode
from ruinedfooocus.server.routes import models as models_route


class _ThreadingRangeServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # noqa: ARG002
        return


def _make_range_handler(payload: bytes, range_requests: list[str], *, chunk_delay: float = 0.0):
    etag = f'"{hashlib.sha256(payload).hexdigest()}"'
    total = len(payload)

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            return

        def do_GET(self):  # noqa: N802
            range_header = self.headers.get("Range")
            if range_header and range_header.startswith("bytes="):
                range_requests.append(range_header)
                start_str = range_header.removeprefix("bytes=").split("-", 1)[0]
                start = int(start_str) if start_str else 0
                if start >= total:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{total}")
                    self.end_headers()
                    return
                slice_bytes = payload[start:]
                self.send_response(206)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("ETag", etag)
                self.send_header("Content-Range", f"bytes {start}-{total - 1}/{total}")
                self.send_header("Content-Length", str(len(slice_bytes)))
                self.end_headers()
                data = slice_bytes
            else:
                self.send_response(200)
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("ETag", etag)
                self.send_header("Content-Length", str(total))
                self.end_headers()
                data = payload

            step = 64 * 1024
            for idx in range(0, len(data), step):
                try:
                    self.wfile.write(data[idx : idx + step])
                    self.wfile.flush()
                except OSError:
                    break
                if chunk_delay > 0:
                    time.sleep(chunk_delay)

    return Handler


class DownloadRangeResumeTests(unittest.TestCase):
    def setUp(self) -> None:
        # The checks run with --offline, which refuses every download.
        online = mock.patch(
            "ruinedfooocus.features.models.component_status.started_offline", return_value=False
        )
        online.start()
        self.addCleanup(online.stop)

    def test_stop_takes_effect_quickly_on_a_slow_link(self) -> None:
        # 64 KiB every half second: a 1 MiB read would wait 8 s for its block.
        payload = (b"SLOW-LINK-" * 220000)[: 2 * 1024 * 1024]
        server = _ThreadingRangeServer(
            ("127.0.0.1", 0), _make_range_handler(payload, [], chunk_delay=0.5)
        )
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                staging = Path(tmp) / "staging"
                staging.mkdir()
                request = PreparationRequest(
                    url=f"http://127.0.0.1:{server.server_port}/slow.safetensors",
                    destination=Path(tmp) / "slow.safetensors",
                    expected_size=len(payload),
                )
                cancelled = threading.Event()
                threading.Timer(0.3, cancelled.set).start()
                started = time.monotonic()
                with self.assertRaises(preparation.CancelledError):
                    preparation.transfer_file(request, staging, lambda *values: None, cancelled)
                self.assertLess(time.monotonic() - started, 2.0)
        finally:
            server.shutdown()
            server.server_close()

    def test_transfer_file_resumes_from_partial_with_range_header(self) -> None:
        payload = (b"RUINEDFOOOCUS-RANGE-CHECK-" * 90000)[: 2 * 1024 * 1024]
        expected_sha = hashlib.sha256(payload).hexdigest()
        range_requests: list[str] = []
        server = _ThreadingRangeServer(
            ("127.0.0.1", 0),
            _make_range_handler(payload, range_requests, chunk_delay=0.04),
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                staging = tmp_path / "staging"
                staging.mkdir(parents=True, exist_ok=True)
                dest = tmp_path / "models" / "test.safetensors"
                dest.parent.mkdir(parents=True, exist_ok=True)
                url = f"http://127.0.0.1:{server.server_port}/test.safetensors"
                req = PreparationRequest(
                    url=url,
                    destination=dest,
                    expected_size=len(payload),
                    sha256=expected_sha,
                    model_root=dest.parent,
                )

                cancelled = threading.Event()
                seen_bytes: list[int] = []

                def on_progress(received, total, bps):
                    seen_bytes.append(received)
                    if received >= 128 * 1024:
                        cancelled.set()

                with self.assertRaises(preparation.CancelledError):
                    preparation.transfer_file(req, staging, on_progress, cancelled)

                part = staging / "artifact.part"
                receipt = staging / "artifact.part.json"
                self.assertTrue(part.is_file())
                self.assertTrue(receipt.is_file())
                partial_size = part.stat().st_size
                self.assertGreater(partial_size, 0)
                self.assertLess(partial_size, len(payload))

                resumed_offsets: list[int] = []
                resumed_file = preparation.transfer_file(
                    req,
                    staging,
                    lambda r, _t, _b: resumed_offsets.append(r),
                    threading.Event(),
                )
                self.assertEqual(range_requests, [f"bytes={partial_size}-"])
                self.assertEqual(resumed_offsets[0], partial_size)
                self.assertFalse(receipt.exists())
                self.assertEqual(
                    hashlib.sha256(resumed_file.read_bytes()).hexdigest(), expected_sha
                )
        finally:
            server.shutdown()
            server.server_close()


class DownloadControlRouteTests(unittest.TestCase):
    def setUp(self) -> None:
        online = mock.patch(
            "ruinedfooocus.features.models.component_status.started_offline", return_value=False
        )
        online.start()
        self.addCleanup(online.stop)
        self._orig_downloads = dict(models_route._DOWNLOADS)
        self._orig_handles = dict(models_route._DOWNLOAD_HANDLES)
        self._orig_specs = dict(models_route._DOWNLOAD_SPECS)
        self._orig_pausing = set(models_route._PAUSING_IDS)
        with models_route._DOWNLOADS_LOCK:
            models_route._DOWNLOADS.clear()
            models_route._DOWNLOAD_HANDLES.clear()
            models_route._DOWNLOAD_SPECS.clear()
            models_route._PAUSING_IDS.clear()

        self.app = FastAPI()
        self.app.include_router(models_route.router)
        self.app.dependency_overrides[require_owner_mode] = lambda: "owner"
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        with models_route._DOWNLOADS_LOCK:
            models_route._DOWNLOADS.clear()
            models_route._DOWNLOADS.update(self._orig_downloads)
            models_route._DOWNLOAD_HANDLES.clear()
            models_route._DOWNLOAD_HANDLES.update(self._orig_handles)
            models_route._DOWNLOAD_SPECS.clear()
            models_route._DOWNLOAD_SPECS.update(self._orig_specs)
            models_route._PAUSING_IDS.clear()
            models_route._PAUSING_IDS.update(self._orig_pausing)

    def test_queue_marks_waiting_files_until_a_transfer_slot_opens(self):
        release = [threading.Event() for _ in range(3)]
        started = [threading.Event() for _ in range(3)]

        def transport(request, *args):
            index = int(request.destination.stem)
            started[index].set()
            release[index].wait(5)
            raise preparation.CancelledError()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            service = PreparationService(
                max_workers=2, transport=transport, staging_root=root / "staging"
            )

            def current_downloads():
                data = self.client.get("/api/v1/models/downloads").json()
                return {item["id"]: item for item in data["downloads"]}

            with (
                mock.patch.object(preparation, "preparation_service", service),
                mock.patch.object(models_route.ws_manager, "broadcast_sync"),
            ):
                try:
                    ids = [
                        models_route._enqueue_download(
                            url=f"https://example.test/{i}.bin",
                            destination=root / f"{i}.bin",
                            filename=f"{i}.bin",
                        )
                        for i in range(3)
                    ]
                    self.assertTrue(started[0].wait(3))
                    self.assertTrue(started[1].wait(3))
                    records = current_downloads()
                    self.assertEqual([records[id_]["queued"] for id_ in ids], [False, False, True])
                    release[0].set()
                    self.assertTrue(started[2].wait(3))
                    records = current_downloads()
                    self.assertFalse(records[ids[2]]["queued"])
                finally:
                    for event in release:
                        event.set()
                    service.close()

    def test_verified_download_completes_when_catalogue_refresh_fails(self):
        payload = b"verified model"
        finished = threading.Event()

        def transport(request, staging, progress, cancelled):
            staged = staging / "completed"
            staged.write_bytes(payload)
            return staged

        def broadcast(event, data):
            if event == "download.completed":
                finished.set()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            destination = root / "test.safetensors"
            service = PreparationService(transport=transport, staging_root=root / "staging")
            try:
                with (
                    mock.patch.object(preparation, "preparation_service", service),
                    mock.patch("ruinedfooocus.app.state.path_manager", object(), create=True),
                    mock.patch("ruinedfooocus.app.state.models", object(), create=True),
                    mock.patch.object(
                        models_route.ws_manager, "broadcast_sync", side_effect=broadcast
                    ),
                    self.assertLogs("ruinedfooocus.server.routes.models", level="WARNING"),
                ):
                    dl_id = models_route._enqueue_download(
                        url="https://example.test/test.safetensors",
                        destination=destination,
                        filename=destination.name,
                        sha256=hashlib.sha256(payload).hexdigest(),
                    )
                    self.assertTrue(finished.wait(5))
                    [record] = self.client.get("/api/v1/models/downloads").json()["downloads"]
                    self.assertEqual(
                        (record["id"], record["status"], record["error"]),
                        (dl_id, "completed", None),
                    )
                    self.assertEqual(destination.read_bytes(), payload)
            finally:
                service.close()

    def test_pause_resume_and_cancel_while_paused(self) -> None:
        payload = (b"DOWNLOAD-PAUSE-RESUME-" * 80000)[: 1536 * 1024]
        expected_sha = hashlib.sha256(payload).hexdigest()
        range_requests: list[str] = []
        server = _ThreadingRangeServer(
            ("127.0.0.1", 0),
            _make_range_handler(payload, range_requests, chunk_delay=0.04),
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        import ruinedfooocus.app.state as real_shared

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            service = PreparationService(
                max_workers=2, max_jobs=4, staging_root=tmp_path / "staging"
            )
            dest = tmp_path / "models" / "checkpoints" / "demo.safetensors"
            dest.parent.mkdir(parents=True, exist_ok=True)
            url = f"http://127.0.0.1:{server.server_port}/demo.safetensors"

            fake_pm = mock.MagicMock()
            fake_pm.model_paths = {"upscaler_path": str(tmp_path / "upscale")}
            fake_pm.get_model_filenames.return_value = []
            fake_models = mock.MagicMock()
            fake_models.offline = False

            try:
                with (
                    mock.patch.object(preparation, "preparation_service", service),
                    mock.patch.object(real_shared, "path_manager", fake_pm),
                    mock.patch.object(real_shared, "models", fake_models),
                    mock.patch.object(models_route.ws_manager, "broadcast_sync"),
                ):
                    dl_id = models_route._enqueue_download(
                        url=url,
                        destination=dest,
                        filename="demo.safetensors",
                        expected_size=len(payload),
                        sha256=expected_sha,
                        model_root=dest.parent,
                    )

                    # Wait until at least one chunk is written so partial offset > 0.
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        rec = self.client.get("/api/v1/models/downloads").json()["downloads"][0]
                        if rec["received_bytes"] > 0:
                            break
                        time.sleep(0.03)

                    paused = self.client.post(f"/api/v1/models/downloads/{dl_id}/pause")
                    self.assertEqual(paused.status_code, 200)
                    paused_dl = paused.json()["download"]
                    self.assertEqual(paused_dl["status"], "paused")
                    self.assertEqual(paused_dl["bytes_per_sec"], 0.0)
                    paused_bytes = paused_dl["received_bytes"]

                    # Repeated pause is idempotent; cancelling a paused download transitions cleanly.
                    paused_again = self.client.post(f"/api/v1/models/downloads/{dl_id}/pause")
                    self.assertEqual(paused_again.status_code, 200)

                    # Wait for background watch thread to notice pause without overwriting status.
                    time.sleep(0.15)
                    listed = self.client.get("/api/v1/models/downloads").json()["downloads"][0]
                    self.assertEqual(listed["status"], "paused")

                    resumed = self.client.post(f"/api/v1/models/downloads/{dl_id}/resume")
                    self.assertEqual(resumed.status_code, 200)
                    self.assertEqual(resumed.json()["download"]["status"], "downloading")

                    # Wait for completion and verify final assembled SHA-256 + Range usage.
                    deadline = time.monotonic() + 10.0
                    final_rec = None
                    while time.monotonic() < deadline:
                        final_rec = self.client.get("/api/v1/models/downloads").json()["downloads"][
                            0
                        ]
                        if final_rec["status"] == "completed":
                            break
                        time.sleep(0.04)

                    self.assertIsNotNone(final_rec)
                    self.assertEqual(
                        final_rec["status"], "completed", f"Unexpected download state: {final_rec}"
                    )
                    self.assertEqual(hashlib.sha256(dest.read_bytes()).hexdigest(), expected_sha)
                    if paused_bytes > 0:
                        self.assertGreaterEqual(len(range_requests), 1)

                    # Pause -> Cancel while paused flow on a second file.
                    dest2 = tmp_path / "models" / "checkpoints" / "demo2.safetensors"
                    dl_id2 = models_route._enqueue_download(
                        url=url,
                        destination=dest2,
                        filename="demo2.safetensors",
                        expected_size=len(payload),
                        sha256=expected_sha,
                        model_root=dest2.parent,
                    )
                    self.assertEqual(
                        self.client.post(f"/api/v1/models/downloads/{dl_id2}/pause").status_code,
                        200,
                    )
                    time.sleep(0.1)
                    deleted = self.client.delete(f"/api/v1/models/downloads/{dl_id2}")
                    self.assertEqual(deleted.status_code, 200)
                    rec2 = next(
                        d
                        for d in self.client.get("/api/v1/models/downloads").json()["downloads"]
                        if d["id"] == dl_id2
                    )
                    self.assertEqual(rec2["status"], "cancelled")
                    self.assertEqual(
                        self.client.post(f"/api/v1/models/downloads/{dl_id2}/resume").status_code,
                        409,
                    )
            finally:
                service.close(wait=True)
                server.shutdown()
                server.server_close()

    def test_missing_download_returns_404(self) -> None:
        self.assertEqual(
            self.client.post("/api/v1/models/downloads/nonexistent/pause").status_code, 404
        )
        self.assertEqual(
            self.client.post("/api/v1/models/downloads/nonexistent/resume").status_code, 404
        )
        self.assertEqual(
            self.client.delete("/api/v1/models/downloads/nonexistent").status_code, 404
        )


if __name__ == "__main__":
    unittest.main()


class DiscardPartialTests(unittest.TestCase):
    def test_stop_discards_the_partial_that_pause_keeps(self) -> None:
        import tempfile

        from ruinedfooocus.core.preparation import PreparationService

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        service = PreparationService(staging_root=root)
        self.addCleanup(service.close)
        destination = root / "models" / "model.safetensors"
        url = "https://example.com/model.safetensors"
        from types import SimpleNamespace

        staging = service._staging_directory(SimpleNamespace(destination=destination, url=url))
        staging.mkdir(parents=True)
        part = staging / "artifact.part"
        part.write_bytes(b"partial")
        (staging / "artifact.part.json").write_text("{}")
        service.discard_partial(url, destination, timeout=0.1)
        self.assertFalse(part.exists())
        self.assertFalse((staging / "artifact.part.json").exists())


class InterruptedDownloadTests(unittest.TestCase):
    def test_a_download_open_when_the_app_closed_comes_back_paused(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from ruinedfooocus.server.routes import models as routes

        with tempfile.TemporaryDirectory() as tmp:
            pending = Path(tmp) / "downloads-pending.json"
            row = dict(
                id="abc123",
                url="https://huggingface.co/o/r/resolve/main/m.safetensors",
                destination=str(Path(tmp) / "m.safetensors"),
                filename="m.safetensors",
                expected_size=1000,
                sha256=None,
                model_root=None,
                total_bytes=1000,
            )
            pending.write_text(json.dumps([row]), encoding="utf-8")
            state = {"restored": False, "saver": object(), "last": None}
            with (
                patch.object(routes, "_pending_path", return_value=pending),
                patch.object(routes, "_partial_bytes", return_value=400),
                patch.dict(routes._PENDING_STATE, state),
                patch.dict(routes._DOWNLOADS, {}, clear=True),
                patch.dict(routes._DOWNLOAD_SPECS, {}, clear=True),
            ):
                routes.restore_interrupted_downloads()
                record = routes._DOWNLOADS["abc123"]
                self.assertEqual((record["status"], record["interrupted"]), ("paused", True))
                self.assertEqual((record["received_bytes"], record["progress"]), (400, 0.4))
                self.assertIn("abc123", routes._DOWNLOAD_SPECS)


class DownloadPartTests(unittest.TestCase):
    """Stopping a model stops the parts queued with it, unless something else needs them."""

    def setUp(self):
        self.patches = [
            mock.patch.dict(models_route._DOWNLOADS, clear=True),
            mock.patch.dict(models_route._DOWNLOAD_SPECS, clear=True),
            mock.patch.dict(models_route._RETRY_SPECS, clear=True),
            # These tests start transfers: online, whatever the runner says.
            mock.patch.object(models_route, "_require_online"),
            mock.patch.object(models_route, "_start_download_subscription"),
            mock.patch.object(models_route, "_ensure_pending_saver"),
            mock.patch.object(models_route.ws_manager, "broadcast_sync"),
        ]
        for item in self.patches:
            item.start()
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()

    def queue(self, name, parent=None):
        return models_route._enqueue_download(
            url=f"http://127.0.0.1:9/{name}",
            destination=self.root / name,
            filename=name,
            parent=parent,
        )

    def status(self, download_id):
        return models_route._DOWNLOADS[download_id]["status"]

    def test_a_part_stops_with_its_model(self):
        model = self.queue("model-00001-of-00002.gguf")
        part = self.queue("model-00002-of-00002.gguf", parent=model)
        models_route.cancel_download(model)
        self.assertEqual((self.status(model), self.status(part)), ("cancelled", "cancelled"))

    def test_a_shared_part_waits_for_its_last_model(self):
        first, second = self.queue("a.gguf"), self.queue("b.gguf")
        part = self.queue("mmproj.gguf", parent=first)
        self.assertEqual(self.queue("mmproj.gguf", parent=second), part)
        models_route.cancel_download(first)
        self.assertEqual(self.status(part), "downloading")
        models_route.cancel_download(second)
        self.assertEqual(self.status(part), "cancelled")

    def test_a_part_also_asked_for_on_its_own_keeps_going(self):
        model = self.queue("c.gguf")
        part = self.queue("mmproj-c.gguf", parent=model)
        self.queue("mmproj-c.gguf")
        models_route.cancel_download(model)
        self.assertEqual(self.status(part), "downloading")

    def test_a_finished_owner_still_needs_its_part(self):
        first, second = self.queue("d.gguf"), self.queue("e.gguf")
        part = self.queue("mmproj-de.gguf", parent=first)
        self.queue("mmproj-de.gguf", parent=second)
        models_route._DOWNLOADS[first]["status"] = "completed"
        models_route.cancel_download(second)
        self.assertEqual(self.status(part), "downloading")

    def test_an_owner_joining_during_the_stop_keeps_the_part(self):
        model, other = self.queue("f.gguf"), self.queue("g.gguf")
        part = self.queue("mmproj-f.gguf", parent=model)
        real_stop = models_route._stop_download

        def join_first(download_id, **options):
            # Another model asks for the part after it was found unneeded.
            self.queue("mmproj-f.gguf", parent=other)
            return real_stop(download_id, **options)

        with mock.patch.object(models_route, "_stop_download", side_effect=join_first):
            models_route._cancel_parts(model)
        self.assertEqual(self.status(part), "downloading")
        self.assertEqual(models_route._DOWNLOADS[part]["parents"], [other])

    def test_owners_survive_a_restart_and_older_snapshots_own_nothing(self):
        import json

        model = self.queue("h-00001-of-00002.gguf")
        part = self.queue("h-00002-of-00002.gguf", parent=model)
        alone = self.queue("loose.gguf")
        rows = models_route._pending_snapshot()
        self.assertEqual({row["id"]: row.get("parents") for row in rows}[part], [model])
        self.assertNotIn("parents", {row["id"]: row for row in rows}[alone])
        old = dict(next(row for row in rows if row["id"] == part), id="old1")
        old.pop("parents")
        pending = self.root / "pending.json"
        pending.write_text(json.dumps(rows + [old]), encoding="utf-8")
        # The app closes; the next start restores the pending files paused.
        models_route._DOWNLOADS.clear()
        models_route._DOWNLOAD_SPECS.clear()
        with (
            mock.patch.dict(models_route._PENDING_STATE, restored=False),
            mock.patch.object(models_route, "_pending_path", return_value=pending),
            mock.patch.object(models_route, "_partial_bytes", return_value=0),
        ):
            models_route.restore_interrupted_downloads()
        self.assertEqual(self.status(part), "paused")
        self.assertNotIn("parents", models_route._DOWNLOADS["old1"])
        models_route.cancel_download(model)
        self.assertEqual(self.status(part), "cancelled")
        self.assertEqual(self.status(alone), "paused")
        self.assertEqual(self.status("old1"), "paused")

    def test_a_part_that_cannot_be_queued_stops_the_model_it_belongs_to(self):
        entries = {
            "llm/m-00001-of-00002.gguf": dict(
                url="http://127.0.0.1:9/m1",
                path="path_llm",
                filename="m-00001-of-00002.gguf",
                parts=["llm/m-00002-of-00002.gguf"],
            ),
            "llm/m-00002-of-00002.gguf": dict(
                url="http://127.0.0.1:9/m2", path="path_llm", filename="m-00002-of-00002.gguf"
            ),
        }
        # A different file already goes to the second part's destination.
        blocker = models_route._enqueue_download(
            url="http://127.0.0.1:9/other",
            destination=self.root / "m-00002-of-00002.gguf",
            filename="m-00002-of-00002.gguf",
        )
        manager = mock.MagicMock()
        manager.model_paths = {"path_llm": str(self.root)}
        with (
            mock.patch(
                "ruinedfooocus.core.model_catalogue.load_catalogue", return_value=(entries, {})
            ),
            mock.patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            self.assertRaises(models_route.HTTPException) as raised,
        ):
            models_route.start_download(
                models_route.DownloadStartRequest(key="llm/m-00001-of-00002.gguf")
            )
        self.assertEqual(raised.exception.status_code, 409)
        model = next(
            key
            for key, rec in models_route._DOWNLOADS.items()
            if rec["filename"] == "m-00001-of-00002.gguf"
        )
        self.assertEqual(self.status(model), "cancelled")
        self.assertEqual(self.status(blocker), "downloading")

    def test_retry_fetches_a_failed_part_again_for_its_owner(self):
        model = self.queue("r-00001-of-00002.gguf")
        part = self.queue("r-00002-of-00002.gguf", parent=model)
        # The transfer failed (the watcher keeps what Retry fetches again).
        with models_route._DOWNLOADS_LOCK:
            spec = models_route._DOWNLOAD_SPECS.pop(part)
            models_route._RETRY_SPECS[part] = spec
            models_route._DOWNLOADS[part].update(status="failed", error="Connection reset")
        reply = models_route.retry_download(part)
        self.assertEqual(reply["download"]["status"], "downloading")
        self.assertEqual(reply["download"]["parents"], [model])
        self.assertIsNone(reply["download"]["error"])
        models_route._start_download_subscription.assert_called_with(part, spec)
        models_route.cancel_download(model)
        self.assertEqual(self.status(part), "cancelled")

    def test_only_a_failed_download_with_something_to_fetch_retries(self):
        done = self.queue("s.gguf")
        models_route._DOWNLOADS[done]["status"] = "completed"
        with self.assertRaises(models_route.HTTPException) as raised:
            models_route.retry_download(done)
        self.assertEqual(raised.exception.status_code, 409)

    def test_a_part_that_cannot_be_queued_shows_up_with_retry(self):
        model = self.root / "checkpoints" / "m.safetensors"
        item = {"name": "vae.safetensors", "folder": "vae"}
        shared = mock.MagicMock(models=mock.MagicMock(offline=False))
        with (
            mock.patch("ruinedfooocus.app.state.models", shared.models, create=True),
            mock.patch(
                "ruinedfooocus.features.generation.comfy_templates.companion_files",
                return_value=[item],
            ),
            mock.patch.object(
                models_route, "_queue_template_file", side_effect=OSError("host unreachable")
            ),
        ):
            self.assertEqual(models_route._queue_companions(model), [])
            entry = next(
                rec for rec in models_route._DOWNLOADS.values() if rec.get("companions_for")
            )
            self.assertEqual(entry["status"], "failed")
            self.assertIn("vae.safetensors: host unreachable", entry["error"])
            with mock.patch.object(models_route, "_queue_companions", return_value=["x"]) as again:
                reply = models_route.retry_download(entry["id"])
        again.assert_called_once_with(model)
        self.assertEqual(reply["started"], ["x"])
        self.assertNotIn(entry["id"], models_route._DOWNLOADS)


class OfflineDownloadTests(unittest.TestCase):
    """Offline mode makes no connection: every way to start a transfer refuses."""

    def test_start_resume_and_retry_refuse_offline(self):
        paused = dict(id="p1", status="paused", filename="a.gguf", destination="", url="")
        failed = dict(id="f1", status="failed", filename="b.gguf", destination="", url="")
        with (
            mock.patch.dict(models_route._DOWNLOADS, {"p1": paused, "f1": failed}, clear=True),
            mock.patch.object(models_route, "_start_download_subscription") as start,
            mock.patch("ruinedfooocus.app.state.models", mock.MagicMock(offline=True), create=True),
        ):
            for call in (
                lambda: models_route.start_download(
                    models_route.DownloadStartRequest(url="https://example.com/x", filename="x")
                ),
                lambda: models_route.resume_download("p1"),
                lambda: models_route.retry_download("f1"),
            ):
                with self.assertRaises(models_route.HTTPException) as raised:
                    call()
                self.assertEqual(raised.exception.status_code, 409)
                self.assertIn("Offline", raised.exception.detail)
            # An unknown download is still "not found", offline or not.
            with self.assertRaises(models_route.HTTPException) as raised:
                models_route.resume_download("missing")
            self.assertEqual(raised.exception.status_code, 404)
        start.assert_not_called()
