"""The API says what is wrong with a job or an Editor run, instead of a bare 500."""

import base64
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
from types import SimpleNamespace

from fastapi import HTTPException
from pydantic import ValidationError

from ruinedfooocus.server.routes import editor, generation
from ruinedfooocus.server.schemas import EditorRunRequest, GenerationJobRequest


class RefusalTests(unittest.TestCase):
    def refused(self, call, *args):
        with self.assertRaises(HTTPException) as caught:
            call(*args)
        return caught.exception

    def test_an_unknown_session_is_not_found(self):
        self.assertEqual(self.refused(editor._session, "none", ("local", "x")).status_code, 404)

    def test_impossible_sizes_steps_and_strengths(self):
        for values in ({"width": -5}, {"width": 100000}, {"height": 20}, {"steps": 0}):
            with self.assertRaises(ValidationError, msg=str(values)):
                GenerationJobRequest(prompt="x", **values)
        self.assertEqual(GenerationJobRequest(prompt="x", width=0).width, 0)  # the saved size
        with self.assertRaises(ValidationError):
            EditorRunRequest(action="inpaint", strength=7)

    def test_unknown_loras_and_samplers_are_named(self):
        shared = SimpleNamespace(
            models=SimpleNamespace(
                get_file=lambda _kind, _name: None, get_names=lambda _kind: ["armor_v2.safetensors"]
            ),
            performance_settings=SimpleNamespace(
                sampling_choices=lambda: (("euler", "dpmpp_2m"), ("simple", "karras"))
            ),
        )
        lora = GenerationJobRequest(prompt="x", loras=[{"name": "armor_v3.safetensors"}])
        error = self.refused(generation._check_names, lora, shared)
        self.assertEqual(error.status_code, 400)
        self.assertIn("Did you mean armor_v2.safetensors?", error.detail)
        sampler = GenerationJobRequest(prompt="x", sampler_name="nonsense")
        self.assertIn(
            "euler, dpmpp_2m", self.refused(generation._check_names, sampler, shared).detail
        )

    def test_a_smaller_result_is_mentioned(self):
        self.assertIn("smaller", editor._smaller_notice("edit", (1672, 941), (1360, 768)))
        self.assertIsNone(editor._smaller_notice("edit", (1024, 1024), (1024, 1024)))
        self.assertIsNone(editor._smaller_notice("image-transform", (1024, 1024), (512, 512)))


class SecondPictureTests(unittest.TestCase):
    """The page names the second picture of the color tools by its path."""

    def options(self, **options):
        from ruinedfooocus.server.routes import editor, media

        with tempfile.TemporaryDirectory() as folder:
            picture = Path(folder, "second.png")
            picture.write_bytes(b"picture")
            options.setdefault("color_reference", str(picture))
            with patch.object(media, "_resolve_allowed_file", return_value=picture):
                editor._use_second_picture(options)
        return options.get("color_reference")

    def test_blending_and_color_transfer_get_the_picture_itself(self):
        for operation in ("blend", "transfer"):
            self.assertEqual(base64.b64decode(self.options(color_operation=operation)), b"picture")
        sent = "data:image/png;base64,AAAA"
        self.assertEqual(self.options(color_operation="blend", color_reference=sent), sent)

    def test_other_color_tools_work_after_a_second_picture_was_chosen(self):
        self.assertIsNone(self.options(color_operation="text-overlay"))

    def test_a_picture_is_not_offered_as_a_video(self):
        from ruinedfooocus.core import media_convert

        self.assertEqual(media_convert.formats_for("photo.PNG"), [])


if __name__ == "__main__":
    unittest.main()
