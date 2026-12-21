"""A download stuck on a slow connection reconnects; a slow link does not churn."""

import unittest

from ruinedfooocus.core.preparation import SlowStream, StallWatch, transient_network_error

MB = 1024**2


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def feed(watch, clock, rate, seconds, start=0):
    received = start
    for _ in range(int(seconds)):
        clock.now += 1
        received += int(rate)
        watch.update(received)
    return received


class StallWatchTests(unittest.TestCase):
    def setUp(self):
        StallWatch._files.clear()

    def test_a_stream_slow_from_the_start_gets_one_probe_reconnect(self):
        clock = Clock()
        watch = StallWatch("a.part", clock)
        with self.assertRaises(SlowStream) as raised:
            feed(watch, clock, 1.3 * MB, 60)
        self.assertTrue(transient_network_error(raised.exception))  # Resumed by retry.
        self.assertGreaterEqual(clock.now, 30)
        # The new connection is just as slow: the link is slow, keep it.
        again = StallWatch("a.part", clock)
        feed(again, clock, 1.3 * MB, 120)

    def test_a_fast_stream_that_collapses_reconnects(self):
        clock = Clock()
        watch = StallWatch("b.part", clock)
        received = feed(watch, clock, 40 * MB, 60)
        with self.assertRaises(SlowStream):
            feed(watch, clock, 1.3 * MB, 60, received)

    def test_reconnects_are_capped_per_file(self):
        clock = Clock()
        StallWatch._files["c.part"] = {"best": 40 * MB, "reconnects": StallWatch.MAX_RECONNECTS}
        feed(StallWatch("c.part", clock), clock, 0.5 * MB, 120)

    def test_a_healthy_stream_is_left_alone(self):
        clock = Clock()
        feed(StallWatch("d.part", clock), clock, 25 * MB, 120)


if __name__ == "__main__":
    unittest.main()
