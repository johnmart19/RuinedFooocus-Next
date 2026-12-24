"""Weights ComfyUI reads from the model file: from memory when a mapped copy exists,
from the file itself when there is none."""

import unittest

import torch

from ruinedfooocus.backends.comfy.comfy_compat import through_file_cache


class FileWeightTests(unittest.TestCase):
    def setUp(self):
        self.read = []

        def read(tensor, destination, stream=None, destination2=None):
            self.read.append(tensor)
            return True

        self.cached = through_file_cache(read)

    def test_a_mapped_weight_is_copied_from_memory(self):
        card = torch.empty(4, device="meta")
        self.assertFalse(self.cached(torch.zeros(4), None, destination2=card))
        self.assertEqual(self.read, [])

    def test_a_weight_that_is_only_in_the_file_is_read_from_it(self):
        """MOSS-Image's prompt writer: "Cannot copy out of meta tensor; no data!"."""
        weight = torch.empty(4, device="meta")
        self.assertTrue(self.cached(weight, None, destination2=torch.zeros(4)))
        self.assertIs(self.read[0], weight)

    def test_pinned_memory_is_filled_from_the_file(self):
        self.assertTrue(self.cached(torch.zeros(4), torch.zeros(4)))


if __name__ == "__main__":
    unittest.main()
