"""What RF reads from result files."""

from pathlib import Path
import tempfile
import unittest

from ruinedfooocus.core import media_files


class MidiInfoTests(unittest.TestCase):
    HEAD = b"MThd\0\0\0\6\0\1\0\1\x01\xe0"
    # One note of a quarter (480 ticks at 120 BPM): half a second.
    TRACK = b"\0\x90\x3c\x60\x83\x60\x80\x3c\0\0\xff\x2f\0"

    def info(self, data):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "song.mid"
            path.write_bytes(data)
            return media_files.midi_info(path)

    def test_a_whole_file(self):
        chunk = b"MTrk" + len(self.TRACK).to_bytes(4, "big") + self.TRACK
        self.assertEqual(self.info(self.HEAD + chunk), {"tracks": 1, "notes": 1, "duration": 0.5})

    def test_a_file_cut_off_anywhere_raises_nothing(self):
        # An error here would end the Gallery's whole scan.
        whole = self.HEAD + b"MTrk" + len(self.TRACK).to_bytes(4, "big") + self.TRACK
        for length in range(len(whole)):
            self.assertIsInstance(self.info(whole[:length]), dict)
        self.assertEqual(self.info(whole[:23]), {"tracks": 1})


if __name__ == "__main__":
    unittest.main()
