"""Power-ups -> Image guidance become ComfyUI nodes inside the model's template."""

import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.features.generation import comfy_templates as ct

GRAPH = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.safetensors"}},
    "2": {"class_type": "BasicScheduler", "inputs": {"model": ["1", 0], "steps": 8}},
    "3": {
        "class_type": "KSampler",
        "inputs": {
            "model": ["1", 0],
            "seed": 5,
            "steps": 8,
            "cfg": 4.0,
            "sampler_name": "lcm",
            "scheduler": "simple",
            "positive": ["7", 0],
            "negative": ["8", 0],
            "latent_image": ["9", 0],
            "denoise": 1.0,
        },
    },
    "4": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["6", 0]}},
}
OFF = dict(
    sampling_shift=None,
    cfg_norm_strength=None,
    cfg_guidance_mode="Off",
    pag_scale=None,
    differential_diffusion=False,
    freeu_v2=False,
    moss_image_slg=False,
)


def classes(prompt):
    return [node["class_type"] for key, node in sorted(prompt.items()) if key.startswith("rf:")]


class GuidanceGraphTests(unittest.TestCase):
    def test_patches_chain_in_rf_order_for_every_model_user(self):
        prompt = copy.deepcopy(GRAPH)
        values = {
            **OFF,
            "sampling_shift": 3.0,
            "cfg_norm_strength": 1.0,
            "cfg_guidance_mode": "APG",
            "pag_scale": 2.0,
            "freeu_v2": True,
        }
        ct._use_guidance(prompt, values, "Anima")
        self.assertEqual(
            classes(prompt),
            ["ModelSamplingAuraFlow", "CFGNorm", "APG", "PerturbedAttentionGuidance"],
        )
        last = ["rf:guidance:0:3", 0]
        # The scheduler reads the same model, so the shift reaches its sigmas.
        self.assertEqual(prompt["2"]["inputs"]["model"], last)
        self.assertEqual(prompt["3"]["inputs"]["model"], last)
        self.assertEqual(prompt["rf:guidance:0:0"]["inputs"]["model"], ["1", 0])

    def test_template_shift_node_is_adjusted_not_duplicated(self):
        prompt = copy.deepcopy(GRAPH)
        prompt["5"] = {
            "class_type": "ModelSamplingAuraFlow",
            "inputs": {"model": ["1", 0], "shift": 1.0},
        }
        prompt["3"]["inputs"]["model"] = ["5", 0]
        ct._use_guidance(prompt, {**OFF, "sampling_shift": 6.0}, "QwenImage")
        self.assertEqual(prompt["5"]["inputs"]["shift"], 6.0)
        self.assertEqual(classes(prompt), [])

    def test_nothing_changes_with_guidance_off(self):
        prompt = copy.deepcopy(GRAPH)
        ct._use_guidance(prompt, OFF, "SDXL")
        self.assertEqual(prompt, GRAPH)

    def test_freeu_only_for_unet_families(self):
        prompt = copy.deepcopy(GRAPH)
        ct._use_guidance(prompt, {**OFF, "freeu_v2": True}, "Anima")
        self.assertEqual(classes(prompt), [])

    def test_lcm_noise_turns_ksampler_into_sampler_custom(self):
        prompt = copy.deepcopy(GRAPH)
        with patch.object(ct, "_family", return_value="SDXL"):
            ct._use_lcm_noise(prompt, {}, {"lcm_noise": 0.5})
        self.assertEqual(prompt["3"]["class_type"], "SamplerCustom")
        self.assertEqual(prompt["3:sampler"]["class_type"], "SamplerLCM")
        self.assertEqual(prompt["3:sampler"]["inputs"]["s_noise"], 0.5)
        self.assertEqual(prompt["3:sigmas"]["inputs"]["steps"], 8)
        self.assertEqual(prompt["3"]["inputs"]["noise_seed"], 5)

    def test_default_lcm_noise_keeps_the_template(self):
        prompt = copy.deepcopy(GRAPH)
        with patch.object(ct, "_family", return_value="SDXL"):
            ct._use_lcm_noise(prompt, {}, {})
        self.assertEqual(prompt, GRAPH)

    def test_tiled_decode(self):
        prompt = copy.deepcopy(GRAPH)
        ct._use_tiled_decode(prompt, {"vae_tile_size": 768, "vae_overlap": None})
        self.assertEqual(prompt["4"]["class_type"], "VAEDecodeTiled")
        self.assertEqual(prompt["4"]["inputs"]["tile_size"], 768)
        self.assertEqual(prompt["4"]["inputs"]["overlap"], 64)

    def test_krea_style_sets_the_template_lora(self):
        prompt = {
            "1": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"lora_name": "krea2_style_reference.safetensors", "strength_model": 1},
            }
        }
        ct._use_krea_style(prompt, SimpleNamespace(name="mine.safetensors", strength=0.6))
        self.assertEqual(
            prompt["1"]["inputs"], {"lora_name": "mine.safetensors", "strength_model": 0.6}
        )


class RouteTests(unittest.TestCase):
    def test_plain_request_is_eligible(self):
        with patch.object(ct, "_guidance", return_value={}):
            self.assertIsNone(ct.eligible({}))


if __name__ == "__main__":
    unittest.main()


class AutomaticUpscaleTests(unittest.TestCase):
    def graph(self):
        g = copy.deepcopy(GRAPH)
        g["5"] = {"class_type": "SaveImage", "inputs": {"images": ["4", 0]}}
        return g

    def test_fsr_upscale_reaches_the_scaled_size_before_saving(self):
        g = self.graph()
        ct._use_automatic_upscale(g, "2× AMD FSR 4")
        upscale = g[g["5"]["inputs"]["images"][0]]
        self.assertEqual(upscale["class_type"], "RFAMDFSRUpscale")
        self.assertEqual(upscale["inputs"]["image"], ["4", 0])
        self.assertEqual(g["rf:upscale-fit:5"]["inputs"]["scale_by"], 2)

    def test_a_model_upscale_uses_comfyuis_upscale_nodes(self):
        g = self.graph()
        manager = SimpleNamespace(get_file_path=lambda key: "x.pth")
        with patch("ruinedfooocus.app.state.path_manager", manager, create=True):
            ct._use_automatic_upscale(g, "2× General (RealESRGAN)")
        upscale = g[g["5"]["inputs"]["images"][0]]
        self.assertEqual(upscale["class_type"], "ImageUpscaleWithModel")
        self.assertEqual(g["rf:upscale-loader"]["inputs"]["model_name"], "RealESRGAN_x2plus.pth")

    def test_off_changes_nothing(self):
        g = self.graph()
        ct._use_automatic_upscale(g, "Off")
        self.assertEqual(g, self.graph())


class TemplateCapabilitiesTests(unittest.TestCase):
    def test_bundled_templates_drive_guidance_hooks_and_edit_capabilities(self):
        from ruinedfooocus.features.image_editing import image_guidance, lora_hooks
        from ruinedfooocus.features.models.image_components import native_edit_supported

        anima = image_guidance.capabilities("Anima")
        self.assertTrue(anima["vae_decoding"])
        self.assertTrue(anima["sampling_shift"])
        self.assertTrue(anima["cfg_norm"])
        self.assertFalse(anima["multiple_refs"])
        self.assertEqual(
            (lora_hooks.capabilities("Anima")["model"], lora_hooks.capabilities("Anima")["clip"]),
            (True, True),
        )

        for cls in ("ChromaRadiance", "PixelDiTT2I", "HiDreamO1"):
            self.assertFalse(image_guidance.capabilities(cls)["vae_decoding"], cls)

        hidream_o1 = image_guidance.capabilities("HiDreamO1")
        self.assertTrue(hidream_o1["hidream_o1"])
        self.assertTrue(hidream_o1["multiple_refs"])

        moss = image_guidance.capabilities("MOSSImage")
        self.assertTrue(moss["moss_edit"])
        self.assertTrue(moss["moss_slg"])
        self.assertTrue(moss["sampling_shift"])
        self.assertFalse(native_edit_supported("MOSSImage", moss_format="Disabled"))
        self.assertTrue(native_edit_supported("MOSSImage", moss_format="Moss-Image-Edit"))

        for cls in ("QwenImage", "QwenImage21", "Flux2", "Ideogram46", "Krea2"):
            self.assertTrue(image_guidance.capabilities(cls)["multiple_refs"], cls)
            self.assertTrue(native_edit_supported(cls), cls)
        self.assertTrue(image_guidance.capabilities("QwenImage21")["qwen_image21"])

        self.assertFalse(lora_hooks.capabilities("SeedVR2")["clip"])

        sdxl = image_guidance.capabilities("SDXL")
        self.assertTrue(sdxl["vae_decoding"])
        self.assertFalse(sdxl["sampling_shift"])
        self.assertFalse(sdxl["multiple_refs"])
        self.assertFalse(native_edit_supported("SDXL"))
        self.assertEqual(
            (lora_hooks.capabilities("SDXL")["model"], lora_hooks.capabilities("SDXL")["clip"]),
            (True, True),
        )

    def test_synthetic_comfyui_class_needs_no_rf_family_table(self):
        import json
        import tempfile
        from pathlib import Path
        from ruinedfooocus.backends.comfy import template_classes, workflow_templates as wt
        from ruinedfooocus.features.image_editing import image_guidance, lora_hooks
        from ruinedfooocus.features.models.image_components import native_edit_supported

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            tpl_id = "image_future_model_edit"
            (root / "index.json").write_text(
                json.dumps(
                    [
                        {
                            "title": "Image templates",
                            "templates": [
                                {
                                    "name": tpl_id,
                                    "mediaType": "image",
                                    "tags": ["Image Edit"],
                                }
                            ],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            (root / f"{tpl_id}.json").write_text(
                json.dumps(
                    {
                        "nodes": [
                            {"id": 1, "type": "CLIPLoader", "widgets_values": ["enc.safetensors"]},
                            {"id": 2, "type": "VAELoader", "widgets_values": ["pixel_space"]},
                            {"id": 3, "type": "ModelSamplingAuraFlow", "widgets_values": [2.0]},
                            {"id": 4, "type": "LoadImage", "widgets_values": ["in.png"]},
                            {"id": 5, "type": "ReferenceLatent", "widgets_values": []},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            ct.template_index.cache_clear()
            ct._class_template_docs.cache_clear()
            ct.class_node_types.cache_clear()
            try:
                with (
                    patch.object(wt, "templates_root", return_value=root),
                    patch.object(template_classes, "templates_for", return_value=[tpl_id]),
                ):
                    hooks = lora_hooks.capabilities("FutureModel")
                    self.assertTrue(hooks["model"])
                    self.assertTrue(hooks["clip"])

                    caps = image_guidance.capabilities("FutureModel")
                    self.assertFalse(caps["vae_decoding"])
                    self.assertTrue(caps["sampling_shift"])
                    self.assertTrue(caps["cfg_norm"])
                    self.assertTrue(caps["multiple_refs"])
                    self.assertTrue(native_edit_supported("FutureModel"))
            finally:
                ct.template_index.cache_clear()
                ct._class_template_docs.cache_clear()
                ct.class_node_types.cache_clear()
