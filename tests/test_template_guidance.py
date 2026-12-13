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
