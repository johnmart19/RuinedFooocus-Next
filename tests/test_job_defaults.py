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
        from ruinedfooocus.features.models.performance import PerformanceSettings

        performance = PerformanceSettings.__new__(PerformanceSettings)
        performance.performance_options, performance.legacy_options = {"My own": {}}, {}
        return types.SimpleNamespace(
            settings=types.SimpleNamespace(default_settings=defaults),
            performance_settings=performance,
        )

    def test_own_settings_apply_only_to_their_model(self):
        from ruinedfooocus.server.routes.generation import saved_performance

        shared = self._shared(performance="Own settings", performance_model="sdxl.safetensors")
        self.assertEqual(saved_performance(shared, "sdxl.safetensors"), "Own settings")
        self.assertEqual(saved_performance(shared, "krea2_turbo.safetensors"), "Model Defaults")

    def test_the_editor_and_the_api_follow_the_same_rule(self):
        # A reused Anima setup made every FLUX.2 Klein edit run 30 steps instead of 4.
        import inspect

        from ruinedfooocus.app import api_runtime

        source = inspect.getsource(api_runtime)
        self.assertIn('performance_settings.saved_for(settings, selected["name"])', source)
        self.assertNotIn('or settings["performance"]', source)

    def test_other_presets_apply_to_every_model(self):
        from ruinedfooocus.server.routes.generation import saved_performance

        shared = self._shared(performance="Quality")
        self.assertEqual(saved_performance(shared, "any.safetensors"), "Quality")


class JobSamplingTests(unittest.TestCase):
    """An API job that names only some sampling values keeps the workflow's others."""

    WORKFLOW = {
        "sampling": {
            "rows": [
                {"key": "custom_steps", "value": 30},
                {"key": "cfg", "value": 4},
                {"key": "sampler_name", "value": "euler"},
                {"key": "scheduler", "value": "simple"},
            ]
        }
    }

    def _run(self, **fields):
        from ruinedfooocus.server.routes import generation

        shared = SavedPerformanceTests._shared(self, cfg=7.0)
        job = GenerationJobRequest(prompt="x", **fields)
        with patch.object(generation, "_sampling_for_workflow", return_value=(None, self.WORKFLOW)):
            return generation._job_sampling(shared, job, "anima.safetensors", {"cfg": 7.0})

    def test_steps_alone_run_as_own_settings_with_the_workflow_rest(self):
        performance, values = self._run(steps=12)
        self.assertEqual(performance, "Own settings")
        self.assertEqual(
            values,
            {"custom_steps": 12, "cfg": 4, "sampler_name": "euler", "scheduler": "simple"},
        )

    def test_no_sampling_values_keep_the_model_defaults(self):
        performance, _ = self._run()
        self.assertEqual(performance, "Model Defaults")

    def test_a_named_performance_is_kept(self):
        performance, values = self._run(performance="My own", cfg=5.5)
        self.assertEqual(performance, "My own")
        self.assertEqual(values["cfg"], 5.5)

    def test_a_retired_preset_uses_the_models_defaults(self):
        self.assertEqual(self._run(performance="Quality")[0], "Model Defaults")

    def test_an_unknown_performance_is_refused_with_the_right_names(self):
        from fastapi import HTTPException

        with self.assertRaises(HTTPException) as caught:
            self._run(performance="Quick")
        self.assertEqual(caught.exception.status_code, 400)
        self.assertIn("Model Defaults, Own settings, My own", caught.exception.detail)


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
