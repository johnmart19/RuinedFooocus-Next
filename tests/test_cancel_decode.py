"""Cancel ends a video that is being decoded, and leaves the model as it was."""

import unittest

import torch

from ruinedfooocus.backends.comfy.rf_nodes import Cancellable


class Stopped(Exception):
    pass


class CancelDecodeTests(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Sequential(*(torch.nn.Conv3d(1, 1, 1) for _ in range(60)))
        self.picture = torch.zeros(1, 1, 1, 2, 2)
        self.waits = 0

    def wait(self):
        self.waits += 1

    def hooks(self):
        return sum(len(layer._forward_pre_hooks) for layer in self.model)

    def test_a_cancelled_job_stops_within_a_few_layers(self):
        def check():
            if self.waits == 2:
                raise Stopped

        with self.assertRaises(Stopped), torch.no_grad():
            with Cancellable(self.model, check, self.wait):
                self.model(self.picture)
        self.assertEqual(self.waits, 2)
        self.assertEqual(self.hooks(), 0)

    def test_without_cancel_the_result_is_the_same(self):
        with torch.no_grad():
            plain = self.model(self.picture)
            with Cancellable(self.model, lambda: None, self.wait):
                watched = self.model(self.picture)
        self.assertTrue(torch.equal(plain, watched))
        # The card is waited for now and then only, not at every layer.
        self.assertEqual((self.waits, self.hooks()), (2, 0))


if __name__ == "__main__":
    unittest.main()
