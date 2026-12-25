"""A chat model that goes to the card whole is read into it; one that keeps a part in RAM
stays mapped, so that the system can drop that part."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.llama import context_fit, llama_server

GB = 1024**3


def draft_models_table():
    """What RF adds for Qwen4 (the same words in both places)."""
    from ruinedfooocus.features.chat import draft_models

    with patch.object(draft_models, "_model_numbers", return_value=[1]):
        return draft_models.lookup_table_arguments("m.gguf")


class LoadModeTests(unittest.TestCase):
    def whole(self, *extra, size=11 * GB, free=20 * GB, experts=0, layers=-1, lazy=True):
        server = SimpleNamespace(cpu_expert_bytes=experts)
        kind = next(item for item in vars(llama_server).values() if hasattr(item, "_whole_on_card"))
        with patch.object(context_fit, "gpu_weight_bytes", return_value=size):
            return kind._whole_on_card(
                server, "m.gguf", {"llm_n_gpu_layers": layers}, list(extra), free, lazy
            )

    def test_a_model_that_fits_is_whole_on_the_card(self):
        self.assertTrue(self.whole())
        self.assertTrue(self.whole("--mmproj", "eye.gguf"))

    def test_a_part_in_ram_keeps_the_mapped_file(self):
        self.assertFalse(self.whole(size=21 * GB))
        self.assertFalse(self.whole(free=None))
        self.assertFalse(self.whole(experts=2 * GB))
        self.assertFalse(self.whole(layers=20))
        self.assertFalse(self.whole("-ot", "exps=CPU"))
        self.assertFalse(self.whole("--n-cpu-moe", "4"))

    def test_a_lookup_table_read_row_by_row_does_not_count(self):
        table = draft_models_table()
        self.assertTrue(self.whole(*table))
        self.assertFalse(self.whole(*table, lazy=False))
        self.assertFalse(self.whole(*table, "-ot", "exps=CPU"))

    def test_the_users_own_loading_option_stays(self):
        self.assertFalse(self.whole("--load-mode", "mlock"))
        self.assertFalse(self.whole("--mlock"))


class ShaderGeneratorTests(unittest.TestCase):
    def test_only_amds_windows_driver_goes_without_it(self):
        from unittest.mock import patch

        from ruinedfooocus.backends.llama import llama_server
        from ruinedfooocus.packaging import hardware_inventory

        name = "GGML_VK_DISABLE_CODEGEN"
        cases = (
            ("win32", "Vulkan", "amd", {}, "1"),
            ("win32", "Vulkan", "amd", {name: "0"}, "0"),
            ("win32", "ROCm", "amd", {}, None),
            ("win32", "Vulkan", "nvidia", {}, None),
            ("linux", "Vulkan", "amd", {}, None),
        )
        for platform, backend, vendor, given, wanted in cases:
            with (
                self.subTest(platform=platform, backend=backend, vendor=vendor, given=given),
                patch.object(llama_server.sys, "platform", platform),
                patch.object(hardware_inventory, "detect_gpus", return_value=[{"vendor": vendor}]),
            ):
                environment = llama_server.without_shader_generator(dict(given), backend)
                self.assertEqual(environment.get(name), wanted)


if __name__ == "__main__":
    unittest.main()
