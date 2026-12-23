"""The start model is read into free RAM, and only while nothing else needs it."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ruinedfooocus.app import warm_start

MB = 1024**2


class WarmStartTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.files = [Path(folder.name, name) for name in ("model.gguf", "vae.safetensors")]
        self.files[0].write_bytes(bytes(33 * MB))
        self.files[1].write_bytes(bytes(5 * MB))

    def read(self, free, **options):
        memory = SimpleNamespace(total=100 * MB, available=free * MB)
        return warm_start.read_ahead(self.files, memory=lambda: memory, **options) // MB

    def test_all_files_are_read_while_there_is_room(self):
        self.assertEqual(self.read(90), 38)

    def test_a_quarter_of_the_ram_stays_free(self):
        # Too little for the model, enough for the small file.
        self.assertEqual(self.read(40), 5)
        self.assertEqual(self.read(20), 0)

    def test_it_stops_at_once_when_a_job_or_a_game_starts(self):
        self.assertEqual(self.read(90, wanted=lambda: False), 16)

    def test_an_unknown_model_never_stops_the_start(self):
        self.assertEqual(warm_start.preload("no-such-model.safetensors"), 0)


if __name__ == "__main__":
    unittest.main()
