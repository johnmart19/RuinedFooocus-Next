"""audio.cpp keeps Chat's voice models loaded together; other jobs reuse that server."""

import json
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.audiocpp import server
from ruinedfooocus.features.chat import voice


class KeepLoadedTests(unittest.TestCase):
    def test_the_config_keeps_the_asked_number_of_models(self):
        self.assertEqual(server._config(1, [], "vulkan")["max_loaded_models"], 1)
        self.assertEqual(server._config(1, [], "vulkan", 3)["max_loaded_models"], 3)
        self.assertGreaterEqual(voice.VOICE_MODELS, 2)

    def test_a_server_keeping_more_models_is_reused_not_restarted(self):
        entries = [{"id": "kokoro", "family": "kokoro", "path": "k", "task": "tts"}]
        with (
            patch.object(server.runtime, "server_path", return_value="audiocpp_server.exe"),
            patch.object(server.models, "installed_models", return_value=entries),
            patch.object(server, "backend_for", return_value="vulkan"),
            patch.object(server, "running", return_value=True),
            patch.object(server, "stop") as stop,
            patch.dict(server._SERVER, {"port": 4242, "keep_loaded": 3}),
        ):
            server._SERVER["signature"] = json.dumps(
                ["audiocpp_server.exe", "vulkan", entries, {"kokoro": None}], sort_keys=True
            )
            self.assertEqual(server.ensure_running("kokoro"), 4242)
            self.assertEqual(server.ensure_running("kokoro", keep_loaded=3), 4242)
            stop.assert_not_called()


if __name__ == "__main__":
    unittest.main()
