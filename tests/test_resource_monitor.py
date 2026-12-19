"""When RF frees its models on its own: other programs need memory, or it is idle."""

import unittest

from ruinedfooocus.app.resource_monitor import GIB, release_reason


def snap(
    *, busy=False, rf=8 * GIB, others=4 * GIB, total=24 * GIB, ram_avail=64 * GIB, ram_rf=4 * GIB
):
    free = max(0, total - rf - others)
    return {
        "busy": busy,
        "vram": {"total": total, "rf": rf, "others": others, "free": free},
        "ram": {"available": ram_avail, "rf": ram_rf},
    }


class ReleaseReasonTests(unittest.TestCase):
    def test_a_running_job_is_never_interrupted(self):
        self.assertIsNone(release_reason(snap(busy=True, others=15.5 * GIB), 9999, 15))

    def test_a_game_taking_the_gpu_frees_rf_models(self):
        self.assertIn("GPU", release_reason(snap(others=15.5 * GIB), 10, 15))
        self.assertIsNone(release_reason(snap(others=8 * GIB), 10, 15))

    def test_a_model_that_fills_the_gpu_itself_stays_loaded(self):
        # llama.cpp fit a 21.7 GiB model leaving ~1 GiB free; others never grew.
        full = snap(rf=22 * GIB, others=1.2 * GIB)
        self.assertIsNone(release_reason(full, 10, 15, others_floor=1.2 * GIB))
        # A game then starts and takes more: now RF makes room.
        game = snap(rf=22 * GIB, others=2.4 * GIB)
        self.assertIn("GPU", release_reason(game, 10, 15, others_floor=1.2 * GIB))

    def test_nothing_to_free_when_rf_holds_little(self):
        self.assertIsNone(release_reason(snap(rf=0.5 * GIB, others=23 * GIB), 10, 15))

    def test_low_ram_frees_models_kept_in_system_memory(self):
        self.assertIn("RAM", release_reason(snap(ram_avail=1 * GIB, ram_rf=10 * GIB), 10, 15))

    def test_idle_timeout_and_its_off_switch(self):
        self.assertIn("Idle", release_reason(snap(), 15 * 60, 15))
        self.assertIsNone(release_reason(snap(), 14 * 60, 15))
        self.assertIsNone(release_reason(snap(), 10 * 3600, 0))

    def test_unknown_vram_does_not_trigger_on_the_gpu_rule(self):
        unknown = snap()
        unknown["vram"] = {"total": None, "rf": None, "others": None, "free": None}
        self.assertIsNone(release_reason(unknown, 10, 15))


if __name__ == "__main__":
    unittest.main()
