"""The queue shows a picture size only for jobs that make pictures or videos."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.features.generation import comfy_templates
from ruinedfooocus.server.routes import generation

MODELS = SimpleNamespace(get_file=lambda _kind, name: Path(name) if name != "gone" else None)


class QueueSizeTests(unittest.TestCase):
    def shown(self, checkpoint, kind):
        with patch.object(comfy_templates, "model_kind", return_value=kind):
            return generation._shown_size(MODELS, checkpoint, 1024, 768)

    def test_sound_and_3d_have_no_size(self):
        self.assertEqual(self.shown("song.safetensors", "audio"), (0, 0))
        self.assertEqual(self.shown("figure.safetensors", "3d"), (0, 0))
        self.assertEqual(self.shown("audiocpp:voice", "image"), (0, 0))

    def test_pictures_and_videos_keep_theirs(self):
        for kind in ("image", "video"):
            self.assertEqual(self.shown("model.safetensors", kind), (1024, 768))
        self.assertEqual(self.shown("gone", "audio"), (1024, 768))  # Not installed: not known.


if __name__ == "__main__":
    unittest.main()
