"""Create/Editor controls the desktop UI renders from model-config, and what reaches the job."""

import unittest

from fastapi import HTTPException

from ruinedfooocus.features.image_editing import image_guidance
from ruinedfooocus.features.image_editing.guidance_fields import fields_for

CFG_CAPS = {"cfg_patches": True, "cfg_norm": True, "vae_decoding": True}


def keys(family, caps):
    return [field["key"] for field in fields_for(family, "en", caps=caps)]


class GuidanceFieldListTests(unittest.TestCase):
    def test_model_specific_fields_appear_only_for_their_model(self):
        sdxl = keys("SDXL", CFG_CAPS)
        self.assertIn("cfg_norm_strength", sdxl)
        for prefix in ("moss_image_", "hidream_o1_", "qwen_image21_"):
            self.assertFalse([key for key in sdxl if key.startswith(prefix)], prefix)
        # No ComfyUI graph reads these, so the page does not offer them.
        self.assertNotIn("cfg_norm_auto", keys("Lens", CFG_CAPS))
        self.assertNotIn("qwen_image21_schedule", keys("QwenImage21", {}))
        moss = keys("MOSSImage", CFG_CAPS)
        self.assertNotIn("moss_image_edit_format", moss)
        self.assertNotIn("moss_image_edit_strength", moss)
        self.assertIn("moss_image_slg", moss)
        hidream = keys("HiDreamO1", {"vae_decoding": False})
        self.assertIn("hidream_o1_seam_smoothing", hidream)
        # A pixel-space model decodes without a VAE, so it has no tile controls.
        self.assertNotIn("vae_tile_size", hidream)

    def test_models_without_cfg_get_no_cfg_normalisation(self):
        self.assertNotIn(
            "cfg_norm_strength", keys("Flux2", {"cfg_patches": False, "cfg_norm": True})
        )

    def test_pag_and_freeu_are_for_unet_models(self):
        asked = {"pag_scale": 3.0, "freeu_v2": True}
        for family, kept in (("SDXL", (3.0, True)), ("Anima", (None, False))):
            values = image_guidance.resolve_guidance(asked, {}, family)
            self.assertEqual((values["pag_scale"], values["freeu_v2"]), kept, family)

    def test_hires_steps_show_only_where_they_count(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from ruinedfooocus.features.generation import comfy_templates, hires_fix

        for sampler, counts in (("KSampler", True), ("SamplerCustomAdvanced", False)):
            flow = SimpleNamespace(prompt={"1": {"class_type": sampler, "inputs": {}}})
            with (
                patch.object(comfy_templates, "template_for", return_value="t"),
                patch.object(comfy_templates, "workflow", return_value=flow),
            ):
                self.assertEqual(hires_fix.takes_steps("model"), counts)

    def test_normalising_before_cfg_needs_a_strength(self):
        fields = {field["key"]: field for field in fields_for("SDXL", "en", caps=CFG_CAPS)}
        self.assertEqual(
            fields["cfg_norm_pre_cfg"]["shown_when"],
            {"key": "cfg_norm_strength", "not": [None, ""]},
        )

    def test_control_guides_name_what_a_model_can_run(self):
        from unittest.mock import patch

        from ruinedfooocus.features.generation import comfy_templates
        from ruinedfooocus.server.routes.generation import _control_guides

        with patch.object(comfy_templates, "control_template_for", return_value=None):
            sdxl = _control_guides("a.safetensors", "Pony")
            self.assertEqual(sorted(sdxl), ["canny", "control", "depth", "recolour", "sketch"])
            self.assertEqual(set(sdxl.values()), {"file"})
            self.assertEqual(_control_guides("b.safetensors", "Krea2"), {})
        with patch.object(comfy_templates, "control_template_for", return_value="own"):
            self.assertEqual(
                _control_guides("c.safetensors", "Anima"),
                {"canny": "own", "depth": "own", "sketch": "own"},
            )
            self.assertIn("alimama", _control_guides("d.safetensors", "QwenImage"))

    def test_a_models_own_control_workflow_is_found_every_time(self):
        """The order of a set decided it: a node before the canvas ended the search."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from ruinedfooocus.backends.comfy import template_classes
        from ruinedfooocus.features.generation import comfy_templates as ct

        nodes = [
            {"class_type": "Canny", "inputs": {}},
            {"class_type": "KSampler", "inputs": {"steps": 20}},
            {"class_type": "EmptySD3LatentImage", "inputs": {"width": 1024, "height": 1024}},
        ]
        for order in (nodes, nodes[::-1]):
            flow = SimpleNamespace(prompt=dict(enumerate(order)))
            with (
                patch.object(ct, "_resolve", return_value="a"),
                patch.object(ct, "native_class", return_value="Anima"),
                patch.object(template_classes, "templates_for", return_value=["own"]),
                patch.object(ct, "template_index", return_value={"own": {"tags": ["ControlNet"]}}),
                patch.object(ct, "image_loaders", return_value=("1",)),
                patch.object(ct, "workflow", return_value=flow),
            ):
                self.assertEqual(ct.control_template_for("a.safetensors", "canny"), "own")

    def test_fields_carry_schema_ranges_and_validate(self):
        fields = fields_for("MOSSImage", "en", caps=CFG_CAPS)
        for field in fields:
            self.assertIn(field["group"], ("model", "lcm", "vae", "hires"))
            spec = image_guidance.FIELD_SCHEMA[field["key"]]
            if field["kind"] == "number":
                self.assertEqual(
                    (field["minimum"], field["maximum"]), (spec["minimum"], spec["maximum"])
                )
            # Every value the UI offers passes the backend's own validation.
            for choice in field.get("choices", []):
                image_guidance.validate_guidance({field["key"]: choice["value"]})
        by_key = {field["key"]: field for field in fields}
        self.assertEqual(
            by_key["moss_image_slg_end"]["shown_when"], {"key": "moss_image_slg", "is": [True]}
        )
        image_guidance.validate_guidance({"hidream_o1_seam_smoothing": "auto"})

    def test_labels_are_translated(self):
        german = {field["key"]: field["label"] for field in fields_for("SDXL", "de", caps=CFG_CAPS)}
        self.assertNotEqual(german["cfg_norm_strength"], "CFG normalisation strength")


class ModelConfigAndJobTests(unittest.TestCase):
    def test_model_config_lists_the_new_controls(self):
        from ruinedfooocus.server.routes.generation import _model_config_payload

        payload = _model_config_payload("")
        for key in ("guidance_fields", "controlnet_preset_types", "union_types", "depth_options"):
            self.assertIn(key, payload)
        self.assertEqual(payload["controlnet_preset_types"].get("Canny (low)"), "canny")
        self.assertEqual(sorted(payload["output_formats"]), ["avif", "exr", "png"])
        self.assertIn("HDR", payload["output_formats"]["exr"]["color_spaces"])

    def test_job_settings_pass_control_and_output_options(self):
        from ruinedfooocus.server.routes.generation import job_settings
        from ruinedfooocus.server.schemas import GenerationJobRequest

        try:
            gen = job_settings(
                GenerationJobRequest(
                    checkpoint="any.safetensors",
                    cn_selection="Depth (high)",
                    control_recipe="union",
                    controlnet={
                        "cn_depth_model": "small",
                        "cn_depth_resolution": 728,
                        "control_union_type": "depth",
                    },
                    guidance={"hidream_o1_seam_smoothing": "on", "hires_seed": 7},
                    output_format="exr",
                    output_bit_depth="32-bit float",
                    output_color_space="HDR",
                )
            )
        except HTTPException as error:  # No checkpoint in this data folder.
            self.skipTest(error.detail)
        self.assertEqual(gen["cn_depth_resolution"], 728)
        self.assertEqual(gen["control_union_type"], "depth")
        self.assertEqual(gen["hires_seed"], 7)
        self.assertEqual(
            (gen["output_bit_depth"], gen["output_color_space"]), ("32-bit float", "HDR")
        )
        from ruinedfooocus.features.image_editing.controlnet import get_settings

        self.assertEqual(get_settings(gen)["depth_resolution"], 728)

    def test_upscale_factor_must_match_the_upscaler(self):
        from ruinedfooocus.server.routes.generation import job_settings
        from ruinedfooocus.server.schemas import GenerationJobRequest

        with self.assertRaises(HTTPException) as caught:
            job_settings(
                GenerationJobRequest(
                    checkpoint="any.safetensors",
                    automatic_upscale="Off",
                    automatic_upscale_factor=2,
                )
            )
        self.assertEqual(caught.exception.status_code, 400)
        # A preset's factor is known before its file is downloaded or inspected.
        with self.assertRaises(HTTPException):
            job_settings(
                GenerationJobRequest(
                    checkpoint="any.safetensors",
                    automatic_upscale="4× UltraSharp",
                    automatic_upscale_factor=2,
                )
            )
        try:
            job_settings(
                GenerationJobRequest(
                    checkpoint="any.safetensors",
                    automatic_upscale="4× UltraSharp",
                    automatic_upscale_factor=4,
                )
            )
        except HTTPException as error:
            self.assertNotIn("factor", str(error.detail))


if __name__ == "__main__":
    unittest.main()
