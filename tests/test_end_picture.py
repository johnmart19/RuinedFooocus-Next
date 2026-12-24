"""A video from its first and its last picture: which loader takes which, which model
offers it, and what a job without one of the two is told."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from ruinedfooocus.backends.comfy import template_classes, workflow_templates as wt
from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.server.routes import generation
from ruinedfooocus.server.schemas import GenerationJobRequest

# ComfyUI's workflows between two pictures, with their first and last sample picture.
PAIRS = {
    "template_ltx2_3_style_transition": ("ltx23_flf2v_first_frame", "ltx23_flf2v_last_frame"),
    "video_ltx2_3_flf2v": ("high_view_classic_car", "low_view_classic_car"),
    "video_ltx2_5_flf2v": ("robot_hand", "robot_hand_energy"),
    "video_pika_h3_flex_fl2va": ("ref_popart_woman", "lastP_spin_jump_hole"),
    "video_wan2_2_14B_flf2v": ("start_image", "end_image"),
    "video_wan2_2_14B_fun_inpaint": ("start_image", "end_image"),
    "video_wan2_2_5B_fun_inpaint": ("start_image", "end_image"),
    "video_wan_vace_flf2v": ("start_image", "end_image"),
    "wan2.1_flf2v_720_f16": ("start_image", "end_image"),
    "wan2.1_fun_inp": ("start_image", "end_image"),
}
OTHERS = (
    "templates-6-key-frames",
    "video_minimax_h3_multiframe_reference",
    "video_minimax_h3_r2v",
    "video_pika_h3_flex_ref2va",
)


class _Node:
    """Any ComfyUI node: enough of it to follow a shipped workflow's links."""

    schema = {}
    OUTPUT_NODE = False

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": cls.schema}


class _Classes(dict):
    def get(self, name, default=None):
        if name == "LTXVAddGuide":
            return type(name, (_Node,), {"schema": {"frame_idx": ("INT", {})}})
        if name == "LoadImage":
            return type(name, (_Node,), {"schema": {"image": ("STRING", {})}})
        if name in ("SaveVideo", "SaveWEBM"):
            return type(name, (_Node,), {"schema": {"v": ("VIDEO",)}, "OUTPUT_NODE": True})
        return _Node


def shipped(template_id):
    document = json.loads((wt.templates_root() / f"{template_id}.json").read_text("utf-8"))
    flow = wt.convert(document, _Classes())
    return wt.prune(flow.prompt, flow.outputs)


@unittest.skipUnless(wt.templates_root(), "ComfyUI's workflow templates are not installed")
class ShippedWorkflowTests(unittest.TestCase):
    def test_the_first_and_last_picture_of_every_such_workflow(self):
        for template_id, names in PAIRS.items():
            if not (wt.templates_root() / f"{template_id}.json").is_file():
                continue  # Retired by a later template package.
            with self.subTest(template_id):
                prompt = shipped(template_id)
                pair = ct._frame_pair(prompt)
                self.assertIsNotNone(pair)
                pictures = [prompt[key]["inputs"]["image"].rsplit(".", 1)[0] for key in pair]
                for picture, name in zip(pictures, names, strict=True):
                    self.assertTrue(picture.endswith(name), (picture, name))

    def test_references_and_key_frames_are_not_a_pair(self):
        for template_id in OTHERS:
            if (wt.templates_root() / f"{template_id}.json").is_file():
                with self.subTest(template_id):
                    self.assertIsNone(ct._frame_pair(shipped(template_id)))


class ModelTests(unittest.TestCase):
    FILES = {
        "i2v": "wan2.2_i2v_high.safetensors",
        "flf2v": "wan2.2_i2v_high.safetensors",
        "flf2v_other": "wan2.1_flf2v.safetensors",
    }

    def pick(self, model, templates, **ways):
        specs = {
            name: {
                "kind": "video",
                "images": 1,
                "videos": 0,
                "audios": 0,
                "optional_image": False,
                "end_image": "flf2v" in name,
            }
            for name in templates
        }
        rows = {name: {"file": self.FILES[name]} for name in templates}
        with (
            patch.object(ct, "media_loader_specs", side_effect=specs.get),
            patch.object(ct, "media_inputs", side_effect=lambda name: ("video", 1, False)),
            patch.object(ct, "template_for", return_value=templates[0]),
            patch.object(ct, "native_class", return_value="WAN21_T2V"),
            patch.object(ct, "own_model", return_value=None),
            patch.object(ct, "_resolve", return_value=None),
            patch.object(ct, "template_index", return_value={}),
            patch.object(template_classes, "templates_for", return_value=list(templates)),
            patch.object(template_classes, "load", return_value=rows),
        ):
            return ct.media_template_for(model, True, **ways)

    def test_two_pictures_take_the_workflow_for_two(self):
        model, templates = "wan2.2_i2v_high.safetensors", ["i2v", "flf2v"]
        self.assertEqual(self.pick(model, templates), "i2v")
        self.assertEqual(self.pick(model, templates, with_end=True), "flf2v")

    def test_another_version_of_the_model_does_not_count(self):
        model = "wan2.2_i2v_high.safetensors"
        self.assertIsNone(self.pick(model, ["i2v", "flf2v_other"], with_end=True))
        self.assertTrue(ct._other_version("ltx-2.3-22b-dev.safetensors", "ltx-2.5-22b.safetensors"))
        self.assertFalse(ct._other_version("ltx2.3_tune_v1.0.safetensors", "ltx-2.3-22b.gguf"))


class VideoFileTests(unittest.TestCase):
    """Hunyuan Video 1.5 has a class that also draws pictures (Capybara)."""

    def template(self, name, media_defaults):
        from pathlib import Path

        with (
            patch.object(ct, "_resolve", return_value=Path(name)),
            patch.object(ct, "_defaults", return_value={}),
            patch.object(ct, "_media_defaults", return_value=media_defaults),
            patch.object(ct, "native_class", return_value="HunyuanVideo15"),
            patch.object(ct, "text_to_image", side_effect=lambda name: name == "capybara_t2i"),
            patch.object(ct, "from_prompt", side_effect=lambda name: name != "hunyuan_i2v"),
            patch.object(ct, "closest_variant", side_effect=lambda found, _name: found),
            patch.object(ct, "_by_usage", side_effect=lambda found: found[0]),
            patch.object(
                template_classes,
                "templates_for",
                return_value=["capybara_t2i", "hunyuan_i2v", "hunyuan_t2v"],
            ),
        ):
            return ct.template_for(name)

    def test_the_workflow_that_ships_the_file_comes_first(self):
        name = "hunyuanvideo1.5_720p_i2v_fp16.safetensors"
        self.assertEqual(self.template(name, {name: "hunyuan_i2v"}), "hunyuan_i2v")

    def test_a_file_named_for_video_never_draws_pictures(self):
        self.assertNotEqual(self.template("hunyuan1.5_i2v_Q8.gguf", {}), "capybara_t2i")
        self.assertEqual(self.template("capybara_tune.safetensors", {}), "capybara_t2i")


class JobTests(unittest.TestCase):
    def check(self, settings, **pictures):
        models = SimpleNamespace(get_file=lambda _kind, name: name)
        payload = GenerationJobRequest(checkpoint="m", prompt="x", **pictures)
        with patch.object(ct, "media_settings", return_value=settings):
            generation._check_end_picture(SimpleNamespace(models=models), payload, "m")

    def test_a_job_that_cannot_run_is_refused_with_the_reason(self):
        both, only = {"end_image": True}, {"end_image": True, "needs_end_image": True}
        for settings, pictures, words in (
            ({"end_image": False}, {"media_image": "a", "media_end_image": "b"}, "cannot end"),
            (None, {"media_image": "a", "media_end_image": "b"}, "cannot end"),
            (both, {"media_end_image": "b"}, "start image"),
            (only, {"media_image": "a"}, "end image too"),
        ):
            with self.subTest(words), self.assertRaises(HTTPException) as refused:
                self.check(settings, **pictures)
            self.assertEqual(refused.exception.status_code, 400)
            self.assertIn(words, refused.exception.detail)

    def test_one_or_two_pictures_run(self):
        self.check({"end_image": True}, media_image="a", media_end_image="b")
        self.check({"end_image": True}, media_image="a")
        self.check(None, media_image="a")
        self.check(None)


if __name__ == "__main__":
    unittest.main()
