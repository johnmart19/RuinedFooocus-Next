"""Create admits only still-image models, judged from ComfyUI's workflow tags."""

import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import template_classes
from ruinedfooocus.features.generation import comfy_templates
from ruinedfooocus.features.models import image_scope


class NonImageFamilyTests(unittest.TestCase):
    def setUp(self):
        image_scope._MEDIA.update(at=-1e9, value=frozenset())

    def test_a_class_with_only_video_workflows_is_not_an_image_model(self):
        rows = {
            "video_t2v": {"class": "NewVideo"},
            "video_i2v": {"class": "NewVideo"},
            "image_t2i": {"class": "MixedModel"},
            "video_mixed": {"class": "MixedModel"},
        }
        index = {
            "video_t2v": {"tags": ["Text to Video"]},
            "video_i2v": {"tags": ["Image to Video"]},
            "image_t2i": {"tags": ["Text to Image"]},
            "video_mixed": {"tags": ["Video"]},
        }
        with (
            patch.object(template_classes, "load", return_value=rows),
            patch.object(comfy_templates, "template_index", return_value=index),
        ):
            self.assertTrue(image_scope.non_image_family("NewVideo"))
            self.assertFalse(image_scope.non_image_family("MixedModel"))
            with self.assertRaisesRegex(ValueError, "still images"):
                image_scope.require_image_family("NewVideo")
