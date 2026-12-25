"""Profiles saved with the removed second chat engine keep working with llama.cpp."""

import unittest

from ruinedfooocus.core.settings_validation import validate_settings
from ruinedfooocus.features.chat import model_profiles
from ruinedfooocus.features.models.model_capabilities import configured_runtime
from ruinedfooocus.features.models.model_registry import load_registry
from ruinedfooocus.packaging.backend_preferences import effective_backends

OLD = {"llm_runtime": "xllamacpp", "xllamacpp_backend": "CUDA 12.8", "llama_backend": "Vulkan"}
TEMPLATE = (
    "{% if tools %}{{ tools }}{% endif %}{% for m in messages %}{{ m.role }}{{ m.content }}"
    "{% if m.tool_calls %}{{ m.tool_calls }}{% endif %}{% endfor %}"
)


class OldEngineTests(unittest.TestCase):
    def test_an_old_profile_loads_and_uses_llama_cpp(self):
        validate_settings(dict(OLD))
        self.assertEqual(effective_backends(OLD)["llama"], "Vulkan")
        self.assertEqual(configured_runtime().name, "llama.cpp")

    def test_every_catalogue_chat_model_gets_its_capabilities_at_load(self):
        """What a load works out for a known model: its image tools and its reasoning."""
        models = [
            entry
            for entry in load_registry().entries(include_proposed=True)
            if entry["chat_weight"] and entry["artifact"].get("sha256")
        ]
        self.assertGreater(len(models), 10)
        available = thinking = 0
        for entry in models:
            with self.subTest(model=entry["id"]):
                tools = model_profiles.initialized_image_tools(
                    entry,
                    OLD,
                    TEMPLATE,
                    initialized=True,
                    resources=(("model.gguf", 1),),
                    parameters=20_000_000_000,
                )
                available += bool(tools["available"])
                template = TEMPLATE + "{% if enable_thinking %}<think>{% endif %}"
                reasoning = model_profiles.initialized_reasoning(
                    entry, OLD, template, initialized=True
                )
                thinking += bool(reasoning.get("modes") or reasoning.get("choices"))
        self.assertGreater(available, 5)
        self.assertGreater(thinking, 5)


if __name__ == "__main__":
    unittest.main()
