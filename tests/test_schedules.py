"""Schedulers RF adds to ComfyUI's own."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

COMFY = str(Path(__file__).resolve().parents[1] / "repositories" / "ComfyUI")


class SchedulesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if COMFY not in sys.path:
            sys.path.insert(0, COMFY)
        from comfy.cli_args import args

        args.cpu = True

    def test_beta57_is_the_beta_curve_with_more_steps_at_low_noise(self):
        import torch
        from comfy import samplers

        from ruinedfooocus.backends.comfy.schedules import ksampler

        names = ksampler().SCHEDULERS
        ksampler()  # Asked for again and again: named once.
        self.assertEqual(names.count("beta57"), 1)
        self.assertIs(names, samplers.SCHEDULER_NAMES)
        sampling = SimpleNamespace(sigmas=torch.linspace(0.001, 1, 1000))
        curve = samplers.calculate_sigmas(sampling, "beta57", 30)
        same = samplers.beta_scheduler(sampling, 30, alpha=0.5, beta=0.7)
        self.assertTrue(torch.equal(curve, same))
        self.assertEqual((len(curve), float(curve[-1])), (31, 0.0))
        self.assertTrue(bool((curve[:-1] > curve[1:]).all()))
        plain = samplers.calculate_sigmas(sampling, "beta", 30)
        self.assertGreater(int((curve < 0.3).sum()), int((plain < 0.3).sum()))

    def test_every_list_of_rf_offers_it(self):
        from ruinedfooocus.features.models.performance import PerformanceSettings

        self.assertIn("beta57", PerformanceSettings.sampling_choices()[1])


if __name__ == "__main__":
    unittest.main()
