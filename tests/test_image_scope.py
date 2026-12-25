"""Create admits image models and video models whose ComfyUI templates RF runs."""

import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import template_classes
from ruinedfooocus.features.generation import comfy_templates
from ruinedfooocus.features.models import image_scope

ROWS = {
    "video_t2v": {"class": "NewVideo"},
    "video_i2v": {"class": "NewVideo"},
    "image_t2i": {"class": "MixedModel"},
    "video_mixed": {"class": "MixedModel"},
}
INDEX = {
    "video_t2v": {"tags": ["Text to Video"]},
    "video_i2v": {"tags": ["Image to Video"]},
    "image_t2i": {"tags": ["Text to Image"]},
    "video_mixed": {"tags": ["Video"]},
}


class NonImageFamilyTests(unittest.TestCase):
    def setUp(self):
        image_scope._MEDIA.update(at=-1e9, value=frozenset())
        image_scope._RUNS_MEDIA.update(at=-1e9, value={})

    def tearDown(self):
        image_scope._RUNS_MEDIA.update(at=-1e9, value={})

    def test_only_requested_family_workflows_are_checked(self):
        with (
            patch.object(template_classes, "load", return_value=ROWS),
            patch.object(comfy_templates, "media_inputs", return_value=None) as check,
        ):
            for _ in range(2):
                self.assertFalse(image_scope.runs_media("NewVideo"))
            self.assertEqual(
                [call.args[0] for call in check.call_args_list], ["video_t2v", "video_i2v"]
            )

    def test_a_video_class_rf_cannot_run_is_turned_away(self):
        with (
            patch.object(template_classes, "load", return_value=ROWS),
            patch.object(comfy_templates, "template_index", return_value=INDEX),
            patch.object(comfy_templates, "media_inputs", return_value=None),
        ):
            self.assertTrue(image_scope.non_image_family("NewVideo"))
            self.assertFalse(image_scope.non_image_family("MixedModel"))
            with self.assertRaisesRegex(ValueError, "images and videos"):
                image_scope.require_image_family("NewVideo")

    def test_a_video_class_with_a_runnable_template_is_admitted(self):
        def media_inputs(template):
            return ("video", 0, False) if template == "video_t2v" else None

        with (
            patch.object(template_classes, "load", return_value=ROWS),
            patch.object(comfy_templates, "template_index", return_value=INDEX),
            patch.object(comfy_templates, "media_inputs", side_effect=media_inputs),
        ):
            self.assertTrue(image_scope.runs_media("NewVideo"))
            self.assertFalse(image_scope.retired_family("NewVideo"))
            image_scope.require_image_family("NewVideo")  # No error.
