"""Music is saved without loss: FLAC with 24 bits, whatever the workflow would write."""

from pathlib import Path
import tempfile
import unittest

import av
import numpy as np
import torch

from ruinedfooocus.backends.comfy.rf_nodes import PEAK, write_flac
from ruinedfooocus.features.generation import comfy_templates


class LosslessSoundTests(unittest.TestCase):
    def written(self, sound, rate=48000):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "song.flac"
            write_flac(path, sound, rate)
            with av.open(str(path)) as container:
                stream = container.streams.audio[0]
                parts = [frame.to_ndarray() for frame in container.decode(stream)]
                self.assertEqual(stream.codec_context.sample_rate, rate)
                samples = np.concatenate(parts, 1)
        return samples.reshape(-1, len(sound)).T / 2**31

    def test_every_sample_comes_back_with_24_bits(self):
        sound = torch.rand(2, 20000) * 1.6 - 0.8
        back = self.written(sound)
        self.assertLess(np.abs(back - sound.numpy()).max(), 2**-22)  # 16 bits: 2**-16.

    def test_one_channel_and_another_rate(self):
        sound = torch.sin(torch.arange(9000) / 9)[None] * 0.5
        self.assertEqual(self.written(sound, 44100).shape, (1, 9000))

    def test_a_song_past_full_scale_gets_quieter_and_is_not_cut_off(self):
        sound = torch.sin(torch.arange(9000) / 9)[None].repeat(2, 1) * 1.25
        back = self.written(sound)
        self.assertAlmostEqual(float(np.abs(back).max()), PEAK, places=3)
        np.testing.assert_allclose(back, sound.numpy() * PEAK / 1.25, atol=1e-3)

    def test_every_sound_output_of_a_workflow_changes(self):
        prompt = {
            "1": {"class_type": "SaveAudioMP3", "inputs": {"audio": ["9", 0], "quality": "V0"}},
            "2": {"class_type": "SaveAudio", "inputs": {"audio": ["8", 0]}},
            "3": {"class_type": "SaveAudioMP3", "inputs": {"audio": ["7", 0]}},
            "4": {"class_type": "SaveVideo", "inputs": {"video": ["6", 0]}},
        }
        graph = comfy_templates._finished_pixels(prompt, ["1", "2", "4"], {})
        for key, source in (("1", "9"), ("2", "8")):
            self.assertEqual(graph[key]["class_type"], "RFSaveAudio")
            self.assertEqual(graph[key]["inputs"]["audio"], [source, 0])
        self.assertEqual((graph["3"], graph["4"]), (prompt["3"], prompt["4"]))


if __name__ == "__main__":
    unittest.main()
