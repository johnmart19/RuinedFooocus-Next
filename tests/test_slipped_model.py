"""A chat model that Windows moved off the card is loaded again when there is room."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.llama import slipped

GB = slipped.GB


class SlippedModelTests(unittest.TestCase):
    def setUp(self):
        slipped._tried.clear()

    def test_what_is_missing_is_counted_once(self):
        # Layers kept on the processor are shared memory as well.
        self.assertEqual(slipped.missing_bytes(5.3 * GB, 4.9 * GB), 4.9 * GB)
        self.assertAlmostEqual(slipped.missing_bytes(1.9 * GB) / GB, 1.5)
        self.assertEqual((slipped.missing_bytes(0.3 * GB), slipped.missing_bytes(None)), (0, 0))
        # On Linux only what RF kept there is known.
        self.assertEqual(slipped.missing_bytes(None, 4.9 * GB), 4.9 * GB)

    def test_it_is_loaded_again_only_when_it_helps(self):
        # Measured: 11 layers of Gemma 4 26B are 4.9 GB, and 8.8 GB were free again.
        self.assertTrue(slipped.should_reload("a", 4.9 * GB, 8.8 * GB, now=0))
        self.assertFalse(slipped.should_reload("b", 0.5 * GB, 8 * GB, now=0))
        self.assertFalse(slipped.should_reload("c", 4.9 * GB, 5 * GB, now=0))
        self.assertFalse(slipped.should_reload("d", 4.9 * GB, None, now=0))

    def test_not_twice_in_a_row(self):
        self.assertTrue(slipped.should_reload("a", 4 * GB, 9 * GB, now=0))
        self.assertFalse(slipped.should_reload("a", 4 * GB, 9 * GB, now=60))
        self.assertTrue(slipped.should_reload("a", 4 * GB, 9 * GB, now=700))

    def test_only_this_process_counts(self):
        from ruinedfooocus.backends.comfy import vram_budget

        name = "pid_{}_luid_0x00000000_0x0000d3f1_phys_0"
        items = [(name.format(7), 3 * GB), (name.format(77), 5 * GB)]
        self.assertTrue(vram_budget._INSTANCE.search(items[0][0]))
        with patch.object(slipped.sys, "platform", "win32"):
            self.assertEqual(slipped.shared_bytes(7, items), 3 * GB)
        with patch.object(slipped.sys, "platform", "linux"):
            self.assertIsNone(slipped.shared_bytes(7, items))

    def test_an_integrated_card_and_an_unknown_reading_are_left_alone(self):
        from ruinedfooocus.app import resource_monitor

        client = SimpleNamespace(process=SimpleNamespace(pid=7), cpu_expert_bytes=0)
        for vram, expected in (
            ({"free": 9 * GB, "shared": False}, True),
            ({"free": 9 * GB, "shared": True}, False),
            ({}, False),
        ):
            slipped._tried.clear()
            with (
                patch.object(slipped, "shared_bytes", return_value=4 * GB),
                patch.object(resource_monitor, "sample", return_value={"vram": vram}),
            ):
                self.assertEqual(slipped.check(client, "m"), expected)
        self.assertFalse(slipped.check(SimpleNamespace(), "m"))


if __name__ == "__main__":
    unittest.main()
