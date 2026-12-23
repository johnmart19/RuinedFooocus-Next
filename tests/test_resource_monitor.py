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


class LinuxGpuTests(unittest.TestCase):
    def test_the_driver_gives_free_memory_without_windows_counters(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from ruinedfooocus.app import resource_monitor as monitor

        cuda = SimpleNamespace(is_available=lambda: True, mem_get_info=lambda: (3 * GIB, 12 * GIB))
        with (
            patch.object(sys, "platform", "linux"),
            patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}),
            patch.object(monitor, "_process_vram", return_value={7: 6 * GIB}),
        ):
            vram = monitor._vram({1: "app", 7: "chat"})
        self.assertEqual((vram["free"], vram["total"]), (3 * GIB, 12 * GIB))
        self.assertEqual(vram["rf_by_role"], {"chat": 6 * GIB})
        self.assertEqual(vram["others"], 3 * GIB)

    def test_under_wsl_rf_counts_its_own_models(self):
        import os
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from ruinedfooocus.app import resource_monitor as monitor

        cuda = SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda: (14 * GIB, 24 * GIB),
            memory_reserved=lambda: 2 * GIB,
        )
        weights = SimpleNamespace(get_total_vram_usage=lambda: 5 * GIB)
        modules = {"torch": SimpleNamespace(cuda=cuda), "comfy_aimdo.control": weights}
        with (
            patch.object(sys, "platform", "linux"),
            patch.dict(sys.modules, modules),
            patch.object(monitor, "_process_vram", return_value={}),
        ):
            vram = monitor._vram({os.getpid(): "app"})
        self.assertEqual((vram["rf"], vram["others"]), (7 * GIB, 3 * GIB))

    def test_nvidia_smi_rows_are_summed_per_process(self):
        import shutil
        import subprocess
        from types import SimpleNamespace
        from unittest.mock import patch

        from ruinedfooocus.app import resource_monitor as monitor

        rows = SimpleNamespace(stdout="7, 1024\n7, 512\n9, [N/A]\n")
        with (
            patch.object(shutil, "which", return_value="nvidia-smi"),
            patch.object(subprocess, "run", return_value=rows),
        ):
            self.assertEqual(monitor._process_vram([7]), {7: 1536 * 1024**2})


class IntegratedGpuTests(unittest.TestCase):
    """An Iris Xe keeps its work in shared memory: dedicated counters read ~0."""

    LUID = "0x00000000_0x0000ca68"

    def _vram(self, adapters):
        from unittest.mock import patch

        from ruinedfooocus.app import resource_monitor
        from ruinedfooocus.backends.comfy import vram_budget

        dedicated = [
            ("pid_10_luid_0x00000000_0x0000CA68_phys_0", 1 * 1024**2),
            ("pid_20_luid_0x00000000_0x0000CA68_phys_0", 2 * 1024**2),
        ]
        shared = [
            ("pid_10_luid_0x00000000_0x0000CA68_phys_0", 3 * GIB),
            ("pid_20_luid_0x00000000_0x0000CA68_phys_0", 1 * GIB),
        ]

        def counter(path=vram_budget.COUNTER):
            return shared if path == vram_budget.SHARED_COUNTER else dedicated

        with (
            patch.object(vram_budget, "_counter_items", side_effect=counter),
            patch.object(vram_budget, "adapter_memory", return_value=adapters),
            patch.dict("sys.modules", {"torch": None}),
        ):
            return resource_monitor._vram({10: "app"})

    def test_shared_memory_counts_against_the_shared_budget(self):
        total = 10 * GIB
        vram = self._vram({self.LUID: {"integrated": True, "total": total}})
        self.assertTrue(vram["shared"])
        self.assertEqual(vram["total"], total)
        self.assertEqual(vram["rf"], 3 * GIB + 1024**2)
        self.assertEqual(vram["others"], 1 * GIB + 2 * 1024**2)
        self.assertEqual(vram["free"], total - vram["rf"] - vram["others"])

    def test_without_adapter_facts_shared_usage_is_not_guessed(self):
        vram = self._vram({})
        self.assertFalse(vram["shared"])
        self.assertIsNone(vram["total"])
        self.assertEqual(vram["rf"], 1024**2)


if __name__ == "__main__":
    unittest.main()
