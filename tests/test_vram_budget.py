"""ComfyUI's reserve follows the VRAM other processes hold (Windows GPU counters)."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from ruinedfooocus.backends.comfy import vram_budget

GIB = 1024**3
ITEMS = [
    ("pid_10_luid_0x00000000_0x0001037B_phys_0", 20 * GIB),  # this process
    ("pid_11_luid_0x00000000_0x0001037B_phys_0", 2 * GIB),
    ("pid_12_luid_0x00000000_0x0001037B_phys_0", GIB // 2),
    ("pid_11_luid_0x00000000_0x00009999_phys_0", 3 * GIB),  # another, idler adapter
    ("unrelated", 5 * GIB),
]


class VramBudgetTests(unittest.TestCase):
    def test_other_processes_on_the_busiest_adapter(self):
        self.assertEqual(
            vram_budget.external_dedicated_bytes(ITEMS, own_pid=10), 2 * GIB + GIB // 2
        )

    def test_unknown_without_counters(self):
        self.assertIsNone(vram_budget.external_dedicated_bytes([]))
        self.assertIsNone(vram_budget.external_dedicated_bytes([("x", 1)]))

    def stand_ins(self, reserve_vram=None):
        management = SimpleNamespace(EXTRA_RESERVED_VRAM=700 * 1024**2)
        control = SimpleNamespace(set_simple_vram_headroom=Mock())
        cli_args = SimpleNamespace(args=SimpleNamespace(reserve_vram=reserve_vram, cpu=False))
        memory = SimpleNamespace(aimdo_enabled=True)
        modules = {
            "comfy": SimpleNamespace(
                cli_args=cli_args, model_management=management, memory_management=memory
            ),
            "comfy.cli_args": cli_args,
            "comfy.model_management": management,
            "comfy.memory_management": memory,
            "comfy_aimdo": SimpleNamespace(control=control),
            "comfy_aimdo.control": control,
        }
        previous = {name: sys.modules.get(name) for name in modules}
        sys.modules.update(modules)

        def restore():
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

        self.addCleanup(restore)
        vram_budget._default.clear()
        self.addCleanup(vram_budget._default.clear)
        return management, control

    def test_reserve_covers_other_processes_for_both_loaders(self):
        management, control = self.stand_ins()
        reserve = vram_budget.apply(external=2 * GIB)
        self.assertEqual(reserve, 2 * GIB + vram_budget.MARGIN)
        self.assertEqual(management.EXTRA_RESERVED_VRAM, reserve)
        control.set_simple_vram_headroom.assert_called_once_with(reserve)

    def test_comfys_default_is_the_floor(self):
        management, _ = self.stand_ins()
        self.assertEqual(vram_budget.apply(external=0), 700 * 1024**2)

    def test_explicit_reserve_vram_wins(self):
        management, control = self.stand_ins(reserve_vram=4)
        self.assertIsNone(vram_budget.apply(external=2 * GIB))
        self.assertEqual(management.EXTRA_RESERVED_VRAM, 700 * 1024**2)
        control.set_simple_vram_headroom.assert_not_called()


if __name__ == "__main__":
    unittest.main()
