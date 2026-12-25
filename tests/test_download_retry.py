"""Transient network faults retry, resuming; other failures stop at once."""

from functools import partial
import ssl
import threading
import unittest
from unittest.mock import patch

from ruinedfooocus.core import preparation


class RetryTests(unittest.TestCase):
    def run_with(self, errors, *, cancelled=None):
        calls, waits = [], []

        def once():
            calls.append(1)
            if errors:
                raise errors.pop(0)
            return "done"

        result = preparation.retry_transient(
            once, cancelled or threading.Event(), sleep=waits.append
        )
        return result, len(calls), waits

    def test_a_tls_record_error_retries_and_then_finishes(self):
        error = ssl.SSLError("[SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC] decryption failed")
        result, calls, waits = self.run_with([error, ConnectionResetError()])
        self.assertEqual((result, calls, waits), ("done", 3, [2, 4]))

    def test_it_gives_up_after_the_last_attempt(self):
        errors = [ConnectionResetError() for _ in range(preparation.TRANSIENT_ATTEMPTS)]
        with self.assertRaises(ConnectionResetError):
            self.run_with(errors)

    def test_progress_between_failures_keeps_a_long_download_going(self):
        # Each attempt adds bytes before the link drops: never "out of attempts".
        size = [0]
        failures = preparation.TRANSIENT_ATTEMPTS * 3
        waits = []

        def once():
            size[0] += 100
            if len(waits) < failures:
                raise ssl.SSLError("bad record mac")
            return "done"

        result = preparation.retry_transient(
            once, threading.Event(), sleep=waits.append, received=lambda: size[0]
        )
        self.assertEqual(result, "done")
        self.assertEqual(set(waits), {2})  # Every wait is the first, short one.

    def test_no_progress_still_gives_up(self):
        waits = []

        def once():
            raise ConnectionResetError()

        with self.assertRaises(ConnectionResetError):
            preparation.retry_transient(
                once, threading.Event(), sleep=waits.append, received=lambda: 7
            )
        self.assertEqual(waits, [2, 4, 8, 16, 32])

    def test_hub_client_faults_count_as_transient(self):
        # huggingface_hub's client is httpx2: its TLS drops and timeouts must retry.
        import httpx2

        for error in (
            httpx2.ReadError("[SSL: DECRYPTION_FAILED_OR_BAD_RECORD_MAC] decryption failed"),
            httpx2.ReadTimeout("The read operation timed out"),
            httpx2.RemoteProtocolError("peer closed connection"),
            ConnectionError("Incomplete Hub response; retry to resume"),
        ):
            with self.subTest(error=type(error).__name__):
                self.assertTrue(preparation.transient_network_error(error))

    def test_other_errors_are_not_retried(self):
        for error in (OSError("Artifact download exceeds its size limit"), ValueError("bad")):
            with self.subTest(error=error), self.assertRaises(type(error)):
                self.run_with([error])

    def test_a_cancel_stops_the_retries(self):
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(preparation.CancelledError):
            self.run_with([ConnectionResetError()], cancelled=cancelled)

    def test_requests_faults_count_as_transient(self):
        import requests

        self.assertTrue(preparation.transient_network_error(requests.ConnectionError()))
        self.assertTrue(
            preparation.transient_network_error(requests.exceptions.ChunkedEncodingError())
        )
        self.assertFalse(preparation.transient_network_error(requests.HTTPError("404")))


class DroppedStreamTests(unittest.TestCase):
    def test_a_file_from_any_site_goes_on_after_the_connection_dropped(self):
        # requests hands out urllib3's own errors here: the bytes were deleted and the
        # download failed (Civitai, GitHub).
        import hashlib
        import http.server
        import tempfile
        from pathlib import Path

        body, asked = bytes(range(256)) * 8192, []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                start = int(self.headers.get("Range", "bytes=0-")[6:-1])
                asked.append(start)
                self.send_response(206 if start else 200)
                self.send_header("etag", '"x"')
                self.send_header("content-length", str(len(body) - start))
                if start:
                    self.send_header("content-range", f"bytes {start}-{len(body) - 1}/{len(body)}")
                self.end_headers()
                self.wfile.write(body[start : None if start else 700_000])
                self.close_connection = True

        server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        at_once = partial(preparation.retry_transient, sleep=lambda seconds: None)
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(preparation, "retry_transient", at_once),
            patch(
                "ruinedfooocus.features.models.component_status.started_offline",
                return_value=False,
            ),
        ):
            request = preparation.PreparationRequest(
                f"http://127.0.0.1:{server.server_port}/model.safetensors",
                Path(folder) / "model.safetensors",
                expected_size=len(body),
                sha256=hashlib.sha256(body).hexdigest(),
            )
            part = preparation.transfer_file(request, Path(folder), lambda *_: None, None)
            self.assertEqual(part.read_bytes(), body)
        self.assertEqual(asked, [0, 700_000])


class HttpRefusalTests(unittest.TestCase):
    def test_a_refusal_names_the_host_and_never_the_signed_address(self):
        url = "https://huggingface.co/org/repo/resolve/main/model.safetensors?token=secret"
        for status, words in ((404, "no longer has"), (429, "Wait"), (503, "Retry later")):
            text = preparation._http_refusal(status, url)
            self.assertIn("huggingface.co", text)
            self.assertIn(words, text)
            self.assertNotIn("secret", text)
            self.assertNotIn("/resolve/", text)


if __name__ == "__main__":
    unittest.main()
