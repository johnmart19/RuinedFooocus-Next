"""Downloads at once and a shared speed cap (Settings → Downloads), applied live."""

import threading
import time
import unittest

from ruinedfooocus.core.preparation import DownloadLimits, StallWatch


class DownloadLimitTests(unittest.TestCase):
    def test_only_the_set_number_run_and_a_raised_limit_frees_waiters(self):
        values = {"download_parallel": 1}
        limits = DownloadLimits(values)
        started = []
        release = threading.Event()

        def transfer(name):
            with limits.slot():
                started.append(name)
                release.wait(2)

        threads = [threading.Thread(target=transfer, args=(n,)) for n in "ab"]
        for thread in threads:
            thread.start()
        time.sleep(0.3)
        self.assertEqual(len(started), 1)
        values["download_parallel"] = 2  # Raised while one waits.
        time.sleep(0.5)
        self.assertEqual(len(started), 2)
        release.set()
        for thread in threads:
            thread.join(3)
        self.assertEqual(limits.active, 0)

    def test_the_limit_stays_between_one_and_eight(self):
        self.assertEqual(DownloadLimits({}).parallel(), 3)
        self.assertEqual(DownloadLimits({"download_parallel": 99}).parallel(), 8)
        self.assertEqual(DownloadLimits({"download_parallel": "x"}).parallel(), 3)

    def test_the_cap_paces_all_transfers_and_zero_is_uncapped(self):
        uncapped = DownloadLimits({"download_speed_limit_mbps": 0})
        start = time.monotonic()
        uncapped.throttle(50 * 1024**2)
        self.assertLess(time.monotonic() - start, 0.05)
        capped = DownloadLimits({"download_speed_limit_mbps": 10})
        start = time.monotonic()
        for _ in range(5):  # 5 MB at 10 MB/s, the first second of burst spent first.
            capped.throttle(10 * 1024**2 // 2)
        self.assertGreater(time.monotonic() - start, 1.3)

    def test_a_capped_download_is_not_reconnected_as_stuck(self):
        from unittest import mock

        from ruinedfooocus.core import preparation

        clock = iter(range(0, 1000, 5))
        watch = StallWatch("capped.bin", clock=lambda: next(clock))
        capped = DownloadLimits({"download_speed_limit_mbps": 1})
        with mock.patch.object(preparation, "download_limits", capped):
            for step in range(20):  # 1 MB/s for 100 s: below the 3 MB/s "stuck" line.
                watch.update(step * 5 * 1024**2)


if __name__ == "__main__":
    unittest.main()
