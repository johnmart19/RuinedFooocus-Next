"""Chat takes the suggested 3D model first, where the graphics card holds it."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ruinedfooocus.app.state as shared
from ruinedfooocus.features.chat import media_tools
from ruinedfooocus.features.generation import comfy_templates
from ruinedfooocus.features.models import model_tasks, utility_models

MODELS = {
    "plain.safetensors": {"template": "plain", "detailed": False},
    "painted.safetensors": {"template": "painted", "detailed": True},
    "best.safetensors": {"template": "best", "detailed": True},
}


class SuggestedModelTests(unittest.TestCase):
    def order(self, suggested):
        models = SimpleNamespace(
            get_names=lambda kind: list(MODELS),
            get_file=lambda kind, name: Path(name),
            get_models_by_path=lambda *args, **kwargs: {},
        )
        with (
            patch.object(shared, "models", models),
            patch.object(comfy_templates, "model_kind", return_value="3d"),
            patch.object(comfy_templates, "media_settings", side_effect=lambda p: MODELS[p.name]),
            patch.object(comfy_templates, "template_for", side_effect=lambda p: p.stem),
            patch.object(media_tools, "_template_about", return_value=""),
            patch.object(utility_models, "is_image_utility", return_value=False),
            patch.object(model_tasks, "suggested_templates", return_value=suggested),
        ):
            return [Path(row["value"]).stem for row in media_tools.installed("3d")]

    def test_the_suggested_model_comes_first(self):
        self.assertEqual(self.order({"best"}), ["best", "painted", "plain"])

    def test_without_a_suggestion_painted_models_come_first(self):
        self.assertEqual(self.order(set()), ["painted", "best", "plain"])


if __name__ == "__main__":
    unittest.main()
