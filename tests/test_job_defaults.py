"""Job defaults: unknown fields are refused, Own settings stay with their model, and
retired default models give way to Anima."""

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from ruinedfooocus.server.schemas import GenerationJobRequest


class UnknownFieldTests(unittest.TestCase):
    def test_a_misspelt_field_is_refused_naming_the_right_one(self):
        with self.assertRaises(ValidationError) as caught:
            GenerationJobRequest(prompt="x", base_model_name="anima.safetensors")
        self.assertIn("use 'checkpoint'", str(caught.exception))
        with self.assertRaises(ValidationError) as caught:
            GenerationJobRequest(prompt="x", stepz=4)
        self.assertIn("use 'steps'", str(caught.exception))

    def test_known_fields_pass(self):
        job = GenerationJobRequest(prompt="x", checkpoint="a.safetensors", steps=8)
        self.assertEqual((job.checkpoint, job.steps), ("a.safetensors", 8))


class SavedPerformanceTests(unittest.TestCase):
    def _shared(self, **defaults):
        performance = types.SimpleNamespace(
            CUSTOM_PERFORMANCE="Own settings", MODEL_PERFORMANCE="Model Defaults"
        )
        return types.SimpleNamespace(
            settings=types.SimpleNamespace(default_settings=defaults),
            performance_settings=performance,
        )

    def test_own_settings_apply_only_to_their_model(self):
        from ruinedfooocus.server.routes.generation import saved_performance

        shared = self._shared(performance="Own settings", performance_model="sdxl.safetensors")
        self.assertEqual(saved_performance(shared, "sdxl.safetensors"), "Own settings")
        self.assertEqual(saved_performance(shared, "krea2_turbo.safetensors"), "Model Defaults")

    def test_other_presets_apply_to_every_model(self):
        from ruinedfooocus.server.routes.generation import saved_performance

        shared = self._shared(performance="Quality")
        self.assertEqual(saved_performance(shared, "any.safetensors"), "Quality")


class RetiredDefaultTests(unittest.TestCase):
    def test_a_retired_default_model_becomes_anima_once(self):
        from ruinedfooocus.core import settings as settings_module

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "settings.json"
            path.write_text(json.dumps({"base_model": "sd_xl_base_1.0_0.9vae.safetensors"}))
            store = settings_module.SettingsManager.__new__(settings_module.SettingsManager)
            store._defaults = {"base_model": "anima-base-v1.0.safetensors"}
            store._lock = __import__("threading").RLock()
            store.settings_path = path
            store.subfolder = None
            with patch.object(settings_module, "ensure_profile_folder"):
                store.load_settings()
                self.assertEqual(
                    store._default_settings["base_model"], "anima-base-v1.0.safetensors"
                )
                # Chosen again afterwards: kept.
                saved = json.loads(path.read_text())
                saved["base_model"] = "sd_xl_base_1.0_0.9vae.safetensors"
                path.write_text(json.dumps(saved))
                store.load_settings()
                self.assertEqual(
                    store._default_settings["base_model"], "sd_xl_base_1.0_0.9vae.safetensors"
                )


if __name__ == "__main__":
    unittest.main()
