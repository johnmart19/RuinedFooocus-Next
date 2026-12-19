"""Transient network faults retry, resuming; other failures stop at once."""

import ssl
import threading
import unittest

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

    def test_other_errors_are_not_retried(self):
        for error in (IOError("Artifact download exceeds its size limit"), ValueError("bad")):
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


if __name__ == "__main__":
    unittest.main()
