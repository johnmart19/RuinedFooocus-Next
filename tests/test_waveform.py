"""The player's outline and facts of a sound come from RF, not from loading the file twice."""

from pathlib import Path
import tempfile
import unittest

from ruinedfooocus.features.gallery import waveform


class WaveformTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def song(self, name="song.flac"):
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import write_flac

        time = torch.arange(48000 * 3) / 48000
        tone = torch.sin(time * 440 * 6.283) * (time > 1.5) * 0.5
        write_flac(self.folder / name, torch.stack([tone, tone * 0.5]), 48000)
        return self.folder / name

    def test_length_format_and_outline(self):
        found = waveform.of(self.song())
        self.assertAlmostEqual(found["duration"], 3, places=2)
        self.assertEqual(
            (found["rate"], found["channels"], found["format"], found["bits"]),
            (48000, 2, "flac", 24),
        )
        peaks = found["peaks"]
        self.assertEqual(len(peaks), waveform.BARS)
        self.assertLess(max(peaks[:700]), 0.01)
        self.assertAlmostEqual(max(peaks[900:]), 0.5, places=1)

    def test_a_file_without_sound_is_an_error(self):
        path = self.folder / "text.wav"
        path.write_text("no sound")
        with self.assertRaises((ValueError, IndexError, OSError)):
            waveform.of(path)


if __name__ == "__main__":
    unittest.main()
