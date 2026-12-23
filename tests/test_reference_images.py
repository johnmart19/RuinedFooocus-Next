"""Create's reference images reach the model's own edit workflow."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException

from ruinedfooocus.features.generation import comfy_templates
from ruinedfooocus.server.routes import generation


class ReferenceImageTests(unittest.TestCase):
    def draw(self, template="edit", source=None, **payload):
        data = {"base_model_name": "m", "reference_images": ["a", "b"], "cn_selection": "Img2Img"}
        if source:
            data["input_image"] = source
        body = SimpleNamespace(**{"comfy_template": "", "cn_selection": None, **payload})
        with patch.object(comfy_templates, "edit_template_for", return_value=template) as asked:
            generation._draw_from_references(data, body)
        return data, asked

    def test_references_alone_become_the_edited_pictures(self):
        data, asked = self.draw()
        self.assertEqual((data["input_image"], data["reference_images"]), ("a", ["b"]))
        self.assertEqual(data["controlnet"], {"type": "edit"})
        self.assertNotIn("cn_selection", data)
        asked.assert_called_once_with("m", 2)

    def test_an_input_image_comes_first(self):
        data, asked = self.draw(source="own")
        self.assertEqual((data["input_image"], data["reference_images"]), ("own", ["a", "b"]))
        asked.assert_called_once_with("m", 3)

    def test_a_model_that_cannot_read_them_says_so(self):
        with self.assertRaises(HTTPException) as refused:
            self.draw(template=None)
        self.assertIn("can't read reference images", refused.exception.detail)

    def test_a_picked_workflow_keeps_its_own_way(self):
        data, asked = self.draw(comfy_template="image_x")
        self.assertEqual((data["input_image"], data["reference_images"]), ("a", ["b"]))
        self.assertNotIn("controlnet", data)
        asked.assert_not_called()


if __name__ == "__main__":
    unittest.main()
