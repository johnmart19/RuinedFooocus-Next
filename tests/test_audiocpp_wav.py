"""Sound converted for audio.cpp keeps its length and has no gaps."""

from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np

from ruinedfooocus.backends.audiocpp import server
from ruinedfooocus.core import media_convert

SECONDS = 2


class ToWavTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.tone = self.root / "tone.wav"
        times = np.arange(48000 * SECONDS) / 48000
        samples = (np.sin(2 * np.pi * 440 * times) * 16000).astype("<i2")
        with wave.open(str(self.tone), "wb") as clip:
            clip.setnchannels(1)
            clip.setsampwidth(2)
            clip.setframerate(48000)
            clip.writeframes(samples.tobytes())

    def convert(self, source, **wanted):
        path, created = server.to_wav(source, self.root / "cache", **wanted)
        self.assertTrue(created)
        with wave.open(str(path)) as clip:
            samples = np.frombuffer(clip.readframes(clip.getnframes()), "<i2")
            return samples.reshape(-1, clip.getnchannels()), clip.getframerate()

    def assert_whole(self, samples, rate):
        self.assertAlmostEqual(len(samples) / rate, SECONDS, delta=0.05)
        # A steady tone is never silent for 8 samples; its ends may fade.
        inside = samples[rate // 10 : -(rate // 10), 0] == 0
        silent = np.convolve(inside, np.ones(8), "valid") >= 8
        self.assertFalse(silent.any())

    def test_a_microphone_recording_keeps_its_length_without_gaps(self):
        self.assert_whole(*self.convert(self.tone, rate=16000, mono=True))

    def test_compressed_sound_keeps_its_length_without_gaps(self):
        for fmt in ("mp3", "flac", "opus", "m4a"):
            with self.subTest(fmt=fmt):
                source = media_convert.convert(self.tone, fmt, self.root)
                self.assert_whole(*self.convert(source, rate=16000, mono=True))
                self.assert_whole(*self.convert(source))

    def test_stereo_channels_stay_apart(self):
        source = self.root / "sides.wav"
        with wave.open(str(self.tone)) as clip:
            left = np.frombuffer(clip.readframes(clip.getnframes()), "<i2")
        with wave.open(str(source), "wb") as clip:
            clip.setnchannels(2)
            clip.setsampwidth(2)
            clip.setframerate(48000)
            clip.writeframes(np.stack([left, np.zeros_like(left)], 1).tobytes())
        samples, rate = self.convert(source, rate=24000)
        self.assert_whole(samples, rate)
        self.assertLess(int(np.abs(samples[:, 1]).max()), 50)


if __name__ == "__main__":
    unittest.main()
