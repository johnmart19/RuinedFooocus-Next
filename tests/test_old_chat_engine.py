"""Profiles saved with the removed second chat engine keep working with llama.cpp."""

import unittest

from ruinedfooocus.core.settings_validation import validate_settings
from ruinedfooocus.features.models.model_capabilities import configured_runtime
from ruinedfooocus.packaging.backend_preferences import effective_backends

OLD = {"llm_runtime": "xllamacpp", "xllamacpp_backend": "CUDA 12.8", "llama_backend": "Vulkan"}


class OldEngineTests(unittest.TestCase):
    def test_an_old_profile_loads_and_uses_llama_cpp(self):
        validate_settings(dict(OLD))
        self.assertEqual(effective_backends(OLD)["llama"], "Vulkan")
        self.assertEqual(configured_runtime().name, "llama.cpp")


if __name__ == "__main__":
    unittest.main()
