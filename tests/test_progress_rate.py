import unittest

from ruinedfooocus.app.progress_rate import Rate, clock, describe


class ProgressRateTests(unittest.TestCase):
    def test_rate_and_time_left(self):
        rate = Rate()
        self.assertEqual(rate.update(1, 30, now=10.0), (None, None))
        speed, left = rate.update(11, 30, now=15.0)  # 10 steps in 5 s
        self.assertAlmostEqual(speed, 2.0)
        self.assertAlmostEqual(left, 9.5)

    def test_restarts_when_count_goes_back(self):
        rate = Rate()
        rate.update(1, 30, now=0.0)
        rate.update(30, 30, now=10.0)
        self.assertEqual(rate.update(1, 10, now=20.0), (None, None))
        speed, _ = rate.update(3, 10, now=21.0)
        self.assertAlmostEqual(speed, 2.0)

    def test_wording(self):
        self.assertEqual(describe(2.4137, 5.2), "2.41 it/s · ETA 0:05")
        self.assertEqual(describe(0.25, 61), "4.00 s/it · ETA 1:01")
        self.assertEqual(describe(12.0, None, "tok"), "12.00 tok/s")
        self.assertEqual(describe(None, None), "")
        self.assertEqual(clock(3725), "1:02:05")


if __name__ == "__main__":
    unittest.main()
