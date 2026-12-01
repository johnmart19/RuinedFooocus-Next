"""The generation progress bar only moves forward, Hires fix passes included."""

import unittest

from ui_test_helpers import function_from


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.progress = function_from("ruinedfooocus/app/async_worker.py", "_image_progress", {})

    def walk(self, data, images, steps, hires_steps):
        values = []
        for index in range(images):
            data.pop("_progress_hires", None)
            for step in range(steps + 1):
                values.append(self.progress(data, index, step, steps, steps, images))
            if data.get("hires_enabled"):
                data["_progress_hires"] = True
                for step in range(hires_steps + 1):
                    values.append(self.progress(data, index, step, steps, hires_steps, images))
        return values

    def test_a_hires_batch_never_moves_back_and_ends_full(self):
        values = self.walk({"hires_enabled": True}, images=2, steps=30, hires_steps=20)
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(values[-1], 1.0)

    def test_without_hires_each_image_fills_its_share(self):
        values = self.walk({}, images=2, steps=20, hires_steps=0)
        self.assertEqual(values, sorted(values))
        self.assertAlmostEqual(values[20], 0.5)
        self.assertAlmostEqual(values[-1], 1.0)


if __name__ == "__main__":
    unittest.main()
