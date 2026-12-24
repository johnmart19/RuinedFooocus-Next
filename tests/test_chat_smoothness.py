"""A chat model leaves the desktop its share of the card; the user's own number wins."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.llama import context_fit, llama_server
from ruinedfooocus.core.settings_validation import validate_settings

GB = 1024**3


class ChatReserveTests(unittest.TestCase):
    def test_the_reserve_grows_with_the_card(self):
        with patch.object(llama_server.sys, "platform", "win32"):
            found = [llama_server.vram_margin_mb({}, size * GB) for size in (4, 8, 12, 24)]
        self.assertEqual(found, [768, 768, 1024, 1536])
        self.assertEqual(llama_server.vram_margin_mb({"llm_vram_margin_mb": 512}, 24 * GB), 512)
        self.assertEqual(llama_server.vram_margin_mb({}, None), 768)

    def test_an_emptied_field_means_automatic(self):
        self.assertIsNone(validate_settings({"llm_vram_margin_mb": None})["llm_vram_margin_mb"])

    def test_an_emptied_field_still_moves_experts_to_ram(self):
        # A model that does not fit keeps some experts in RAM, whatever the field says.
        for settings in ({}, {"llm_vram_margin_mb": None}):
            with (
                self.subTest(settings=settings),
                patch.object(context_fit, "gpu_weight_bytes", return_value=20 * GB),
                patch.object(context_fit, "needed_bytes", return_value=21 * GB) as needed,
                patch.object(context_fit, "cpu_expert_layers", return_value=(3, 2 * GB)),
                patch("ruinedfooocus.app.game_watch.running", return_value=None),
            ):
                server = SimpleNamespace(cpu_expert_bytes=0)
                extra = llama_server.Server._experts_to_cpu(
                    server, "m.gguf", settings, [], 4096, 19 * GB
                )
            self.assertEqual(extra, ["--n-cpu-moe", "3"])
            self.assertEqual(needed.call_args.args[-1], 384)


if __name__ == "__main__":
    unittest.main()
