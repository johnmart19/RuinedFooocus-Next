"""A chat model leaves the desktop its share of the card; the user's own number wins."""

import unittest
from unittest.mock import patch

from ruinedfooocus.backends.llama import llama_server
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


if __name__ == "__main__":
    unittest.main()
