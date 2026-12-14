"""ComfyUI's reserve follows the VRAM other processes hold (Windows GPU counters)."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ruinedfooocus.backends.comfy import comfy_compat, vram_budget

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

    def stand_ins(self, reserve_vram=None, *, aimdo_enabled=True, is_amd=False, total_memory=None):
        management = SimpleNamespace(EXTRA_RESERVED_VRAM=700 * 1024**2)
        if is_amd:
            management.is_amd = lambda: True
        if total_memory is not None:
            management.get_total_memory = lambda: total_memory
        control = SimpleNamespace(set_simple_vram_headroom=Mock())
        cli_args = SimpleNamespace(args=SimpleNamespace(reserve_vram=reserve_vram, cpu=False))
        memory = SimpleNamespace(aimdo_enabled=aimdo_enabled)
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

    def test_windows_rocm_aimdo_scales_margin_for_retained_pool(self):
        management, control = self.stand_ins(is_amd=True, total_memory=24 * GIB)
        with patch.object(vram_budget.platform, "system", return_value="Windows"):
            reserve = vram_budget.apply(external=2 * GIB)
        self.assertEqual(reserve, 6 * GIB)
        self.assertEqual(management.EXTRA_RESERVED_VRAM, 6 * GIB)
        control.set_simple_vram_headroom.assert_called_once_with(6 * GIB)

    def test_windows_rocm_aimdo_scales_8gb_card_margin(self):
        management, _ = self.stand_ins(is_amd=True, total_memory=8 * GIB)
        with patch.object(vram_budget.platform, "system", return_value="Windows"):
            reserve = vram_budget.apply(external=2 * GIB)
        self.assertEqual(reserve, 2 * GIB + (8 * GIB) // 6)

    def test_windows_rocm_legacy_loader_keeps_base_margin(self):
        management, control = self.stand_ins(
            aimdo_enabled=False, is_amd=True, total_memory=24 * GIB
        )
        with patch.object(vram_budget.platform, "system", return_value="Windows"):
            reserve = vram_budget.apply(external=2 * GIB)
        self.assertEqual(reserve, 2 * GIB + vram_budget.MARGIN)
        control.set_simple_vram_headroom.assert_not_called()

    def test_comfys_default_is_the_floor(self):
        management, _ = self.stand_ins()
        self.assertEqual(vram_budget.apply(external=0), 700 * 1024**2)

    def test_explicit_reserve_vram_wins(self):
        management, control = self.stand_ins(reserve_vram=4)
        self.assertIsNone(vram_budget.apply(external=2 * GIB))
        self.assertEqual(management.EXTRA_RESERVED_VRAM, 700 * 1024**2)
        control.set_simple_vram_headroom.assert_not_called()

    def test_windows_rocm_allocator_cap_uses_full_reserve_and_clamps(self):
        management, _ = self.stand_ins(is_amd=True, total_memory=24 * GIB)
        management.get_torch_device = lambda: "cuda:0"
        set_fraction = Mock()
        fake_torch = SimpleNamespace(
            cuda=SimpleNamespace(
                get_device_properties=lambda _dev: SimpleNamespace(total_memory=24 * GIB),
                set_per_process_memory_fraction=set_fraction,
            )
        )
        with (
            patch.object(vram_budget.platform, "system", return_value="Windows"),
            patch.dict(sys.modules, {"torch": fake_torch}),
        ):
            reserve = vram_budget.apply(external=2 * GIB)
            self.assertEqual(reserve, 6 * GIB)
            set_fraction.assert_called_once_with(0.75, "cuda:0")

            set_fraction.reset_mock()
            vram_budget.apply(external=18 * GIB)
            set_fraction.assert_called_once_with(0.5, "cuda:0")


class AllocatorTests(unittest.TestCase):
    def _clean_env(self, extra=None):
        keep = {
            key: value
            for key, value in os.environ.items()
            if key not in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")
        }
        if extra:
            keep.update(extra)
        return patch.dict(os.environ, keep, clear=True)

    def test_rocm_defaults_expandable_segments_false(self):
        for os_platform in ("Windows", "Linux"):
            with self._clean_env():
                comfy_compat.configure_torch_allocator("rocm10.2", os_platform)
                self.assertEqual(os.environ.get("PYTORCH_ALLOC_CONF"), "expandable_segments:False")

    def test_user_alloc_conf_is_preserved(self):
        with self._clean_env({"PYTORCH_ALLOC_CONF": "max_split_size_mb:512"}):
            comfy_compat.configure_torch_allocator("rocm10.2", "Windows")
            self.assertEqual(os.environ.get("PYTORCH_ALLOC_CONF"), "max_split_size_mb:512")
        with self._clean_env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}):
            comfy_compat.configure_torch_allocator("rocm10.2", "Windows")
            self.assertNotIn("PYTORCH_ALLOC_CONF", os.environ)
            self.assertEqual(os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "expandable_segments:True")


if __name__ == "__main__":
    unittest.main()
