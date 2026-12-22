import sys
from contextlib import contextmanager

"""Inpaint, outpaint and image-to-image run on the model's own ComfyUI template."""

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from ruinedfooocus.features.generation import comfy_templates as ct


@contextmanager
def stand_in_module(name, module):
    """Replace one sys.modules entry; patch.dict would also drop every module
    imported meanwhile, breaking later imports in the same process."""
    missing = object()
    previous = sys.modules.get(name, missing)
    sys.modules[name] = module
    try:
        yield module
    finally:
        if previous is missing:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous


GRAPH = {
    "1": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024}},
    "2": {
        "class_type": "KSampler",
        "inputs": {"latent_image": ["1", 0], "denoise": 1.0, "model": ["9", 0]},
    },
    "3": {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["9", 2]}},
    "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
}
INPAINT = {
    "5": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
    "6": {"class_type": "Painter", "inputs": {"image": ["5", 0], "mask": ""}},
    "7": {"class_type": "AnimaLLLiteApply", "inputs": {"image": ["6", 0], "mask": ["6", 1]}},
    "3": {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["9", 2]}},
    "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
}
SOURCE = {"image": "s.png", "mask": None, "denoise": 1.0, "grow": 0}


def source(**changes):
    return {**SOURCE, "margins": (0, 0, 0, 0), "feather": 0, **changes}


class SourceGraphTests(unittest.TestCase):
    def test_image_to_image_fits_the_requested_size_with_comfy_nodes(self):
        for mode, node in (("crop", "ImageScale"), ("pad", "ResizeAndPadImage")):
            prompt = copy.deepcopy(GRAPH)
            ct._use_source(prompt, source(denoise=0.6, resize=(mode, 832, 1216)))
            self.assertEqual(prompt["rf:resize"]["class_type"], node)
            self.assertEqual(prompt["rf:encode"]["inputs"]["pixels"], ["rf:resize", 0])

    def test_image_to_image_encodes_the_source_with_the_template_vae(self):
        prompt = copy.deepcopy(GRAPH)
        ct._use_source(prompt, source(denoise=0.6))
        self.assertEqual(prompt["2"]["inputs"]["latent_image"], ["rf:encode", 0])
        self.assertEqual(prompt["rf:encode"]["inputs"]["vae"], ["9", 2])
        self.assertEqual(prompt["2"]["inputs"]["denoise"], 0.6)
        self.assertNotIn("rf:composite:4", prompt)

    def test_masked_edits_need_an_inpaint_template(self):
        with self.assertRaisesRegex(ValueError, "official inpaint template"):
            ct._use_source(copy.deepcopy(GRAPH), source(mask="m.png"))

    def test_inpaint_template_takes_the_source_and_painted_mask(self):
        prompt = copy.deepcopy(INPAINT)
        ct._use_inpaint(prompt, source(mask="m.png", grow=20))
        self.assertEqual(prompt["5"]["inputs"]["image"], "s.png")
        self.assertNotIn("6", prompt)
        apply = prompt["7"]["inputs"]
        self.assertEqual((apply["image"], apply["mask"]), (["5", 0], ["rf:grow", 0]))
        composite = prompt["rf:composite:4"]["inputs"]
        self.assertEqual((composite["destination"], composite["source"]), (["5", 0], ["3", 0]))
        self.assertEqual(prompt["rf:soft-mask"]["inputs"]["image"], ["rf:grow", 0])

    def test_the_prompt_writer_gets_a_small_picture_and_the_model_the_full_one(self):
        prompt = {
            "1": {"class_type": "ResizeImageMaskNode", "inputs": {}},
            "2": {"class_type": "TextGenerateV2", "inputs": {"images.image1": ["1", 0], "prompt": "x"}},
            "3": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0]}},
        }  # fmt: skip
        ct._use_small_writer_pictures(prompt)
        scaled = prompt["2"]["inputs"]["images.image1"][0]
        self.assertEqual(prompt[scaled]["class_type"], "ImageScaleToTotalPixels")
        self.assertEqual(prompt[scaled]["inputs"]["image"], ["1", 0])
        self.assertEqual(prompt["3"]["inputs"]["pixels"], ["1", 0])

    def test_written_tokens_are_no_sampling_steps(self):
        from ruinedfooocus.backends.comfy import workflow_runner

        self.assertTrue(
            workflow_runner.writes_text({"2": {"class_type": "TextGenerateV2", "inputs": {}}}, "2")
        )

    def test_a_partial_repaint_starts_from_the_picture(self):
        # The strength of a masked edit was ignored by Anima models: they kept their empty canvas.
        prompt = {**copy.deepcopy(INPAINT), **copy.deepcopy({k: GRAPH[k] for k in "12"})}
        ct._use_inpaint(prompt, source(mask="m.png", denoise=0.3))
        self.assertEqual(prompt["2"]["inputs"]["denoise"], 0.3)
        self.assertEqual(prompt["2"]["inputs"]["latent_image"], ["rf:noise-mask", 0])
        self.assertEqual(prompt["rf:noise-mask"]["inputs"]["samples"], ["rf:encode", 0])
        self.assertEqual(prompt["rf:encode"]["inputs"]["pixels"], ["5", 0])

    def test_a_full_repaint_keeps_the_template_s_empty_canvas(self):
        prompt = {**copy.deepcopy(INPAINT), **copy.deepcopy({k: GRAPH[k] for k in "12"})}
        ct._use_inpaint(prompt, source(mask="m.png"))
        self.assertEqual(prompt["2"]["inputs"]["latent_image"], ["1", 0])

    def test_outpaint_sides_continue_the_picture_and_overlap_it(self):
        saved = []
        picture = Image.new("RGB", (128, 96), (200, 210, 220))
        staged = ct._extended(
            source(feather=32),
            picture,
            (64, 0, 32, 0),
            lambda image: saved.append(image) or f"{len(saved)}.png",
        )
        canvas, mask, _, seam = saved
        self.assertEqual(staged["size"], (224, 96))
        self.assertEqual(canvas.getpixel((5, 50)), (200, 210, 220))  # not gray
        self.assertEqual([mask.getpixel((x, 50)) for x in (0, 70, 120, 220)], [255, 255, 0, 255])
        self.assertEqual(seam.getpixel((10, 50)), 255)
        self.assertEqual(seam.getpixel((120, 50)), 0)
        self.assertTrue(0 < seam.getpixel((80, 50)) < 255)

    def test_load_image_alpha_masks_are_replaced(self):
        prompt = {
            "5": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
            "8": {
                "class_type": "InpaintModelConditioning",
                "inputs": {"pixels": ["5", 0], "mask": ["5", 1]},
            },
            "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
        }
        ct._use_inpaint(prompt, source(mask="m.png"))
        self.assertEqual(prompt["8"]["inputs"]["mask"], ["rf:mask", 0])

    def test_custom_samplers_denoise_by_splitting_sigmas(self):
        prompt = {
            "1": {"class_type": "EmptySD3LatentImage", "inputs": {}},
            "2": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {"latent_image": ["1", 0], "sigmas": ["5", 0]},
            },
            "3": {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["8", 0]}},
        }
        ct._use_source(prompt, source(denoise=0.5))
        self.assertEqual(prompt["2"]["inputs"]["sigmas"], ["rf:denoise:0", 1])
        self.assertEqual(prompt["rf:denoise:0"]["inputs"], {"sigmas": ["5", 0], "denoise": 0.5})

    def test_templates_without_one_canvas_or_denoise_are_refused(self):
        with self.assertRaisesRegex(ValueError, "single empty canvas"):
            ct._use_source({"3": GRAPH["3"]}, source())
        prompt = copy.deepcopy(GRAPH)
        prompt["2"]["inputs"].pop("denoise")
        with self.assertRaisesRegex(ValueError, "no denoise input"):
            ct._use_source(prompt, source(denoise=0.5))

    def test_canvas_is_aligned_to_whole_latents(self):
        self.assertEqual(ct._aligned((1000, 770), (0, 0, 100, 0)), ((992, 768), (0, 0, 112, 0)))


HIRES = {
    "hires_upscaler": "Latent",
    "hires_scale": 1.5,
    "hires_steps": 10,
    "hires_denoise": 0.5,
    "hires_upscale_method": "bislerp",
    "hires_seed": None,
}


class HiresGraphTests(unittest.TestCase):
    def test_latent_hires_refines_an_upscaled_copy_of_the_final_sampler(self):
        prompt = copy.deepcopy(GRAPH)
        ct._use_hires(prompt, HIRES, seed=5)
        self.assertEqual(prompt["3"]["inputs"]["samples"], ["rf:hires-sample", 0])
        second = prompt["rf:hires-sample"]
        self.assertEqual(second["inputs"]["latent_image"], ["rf:hires-scale", 0])
        self.assertEqual(
            (second["inputs"]["seed"], second["inputs"]["steps"], second["inputs"]["denoise"]),
            (6, 10, 0.5),
        )
        self.assertEqual(prompt["rf:hires-scale"]["inputs"]["samples"], ["2", 0])

    def test_model_upscaler_decodes_upscales_and_reencodes(self):
        prompt = copy.deepcopy(GRAPH)
        with patch(
            "ruinedfooocus.features.generation.hires_fix.resolve_hires_upscaler",
            return_value=("RealESRGAN_x2plus.pth", 2),
        ):
            ct._use_hires(prompt, {**HIRES, "hires_upscaler": "2x"}, seed=5)
        self.assertEqual(prompt["rf:hires-loader"]["inputs"]["model_name"], "RealESRGAN_x2plus.pth")
        self.assertEqual(prompt["rf:hires-scale"]["class_type"], "VAEEncode")
        self.assertEqual(prompt["rf:hires-decode"]["inputs"]["samples"], ["2", 0])

    def test_amd_fsr_uses_rfs_comfy_node_at_the_fitted_size(self):
        prompt = copy.deepcopy(GRAPH)
        with patch(
            "ruinedfooocus.features.generation.hires_fix.resolve_hires_upscaler",
            return_value=("amd-fsr:fsr1", 1),
        ):
            ct._use_hires(prompt, {**HIRES, "hires_upscaler": "amd-fsr:fsr1"}, seed=5)
        node = prompt["rf:hires-size"]
        self.assertEqual(node["class_type"], "RFAMDFSRUpscale")
        self.assertEqual(node["inputs"]["version"], "fsr1")
        self.assertEqual(node["inputs"]["width"], ["rf:hires-fit-size", 0])
        self.assertNotIn("rf:hires-loader", prompt)

    def test_rf_nodes_register_without_replacing_comfy_nodes(self):
        from types import SimpleNamespace
        from ruinedfooocus.backends.comfy import rf_nodes

        registry = SimpleNamespace(
            NODE_CLASS_MAPPINGS={"RFAMDFSRUpscale": "comfy's own"},
            NODE_DISPLAY_NAME_MAPPINGS={},
        )
        rf_nodes.register(registry)
        self.assertEqual(registry.NODE_CLASS_MAPPINGS["RFAMDFSRUpscale"], "comfy's own")
        spec = rf_nodes.RFAMDFSRUpscale.INPUT_TYPES()["required"]
        self.assertEqual(spec["version"][0], list(rf_nodes.FSR_VERSIONS))

    def test_custom_samplers_get_split_sigmas_and_new_noise(self):
        prompt = {
            "2": {
                "class_type": "SamplerCustomAdvanced",
                "inputs": {"latent_image": ["1", 0], "sigmas": ["5", 0], "noise": ["6", 0]},
            },
            "3": {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["8", 0]}},
        }
        ct._use_hires(prompt, HIRES, seed=5)
        second = prompt["rf:hires-sample"]["inputs"]
        self.assertEqual(second["sigmas"], ["rf:hires-sigmas", 1])
        self.assertEqual(prompt["rf:hires-noise"]["inputs"]["noise_seed"], 6)


CONTROL = {
    "kind": "canny",
    "image": "c.png",
    "model": "cn.safetensors",
    "strength": 0.8,
    "start": 0.0,
    "stop": 0.8,
    "low": 0.2,
    "high": 0.6,
}


class ControlGraphTests(unittest.TestCase):
    def test_controlnet_wraps_the_sampler_conditioning(self):
        prompt = copy.deepcopy(GRAPH)
        prompt["2"]["inputs"].update(positive=["7", 0], negative=["8", 0])
        ct._use_control(prompt, CONTROL)
        self.assertEqual(prompt["2"]["inputs"]["positive"], ["rf:control:0", 0])
        self.assertEqual(prompt["2"]["inputs"]["negative"], ["rf:control:0", 1])
        apply = prompt["rf:control:0"]["inputs"]
        self.assertEqual((apply["positive"], apply["image"]), (["7", 0], ["rf:canny", 0]))
        self.assertEqual(apply["vae"], ["9", 2])
        self.assertEqual(prompt["rf:control-net"]["inputs"]["control_net_name"], "cn.safetensors")

    def test_sketches_are_used_as_drawn_and_guiders_without_negative_are_refused(self):
        prompt = copy.deepcopy(GRAPH)
        prompt["2"]["inputs"].update(positive=["7", 0], negative=["8", 0])
        ct._use_control(prompt, {**CONTROL, "kind": "sketch"})
        self.assertEqual(prompt["rf:control:0"]["inputs"]["image"], ["rf:control-image", 0])
        with self.assertRaisesRegex(ValueError, "positive and negative"):
            ct._use_control(copy.deepcopy(GRAPH), CONTROL)


CONTROL_TEMPLATE = {
    "91": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
    "90": {"class_type": "Canny", "inputs": {"image": ["91", 0], "low_threshold": 0.1}},
    "93": {"class_type": "ImageInvert", "inputs": {"image": ["90", 0]}},
    "87": {"class_type": "AnimaLLLiteApply", "inputs": {"image": ["93", 0]}},
}


class ControlTemplateTests(unittest.TestCase):
    def test_canny_binds_the_guide_and_thresholds(self):
        prompt = copy.deepcopy(CONTROL_TEMPLATE)
        ct._use_control_template(prompt, CONTROL)
        self.assertEqual(prompt["91"]["inputs"]["image"], "c.png")
        self.assertEqual(
            (prompt["90"]["inputs"]["low_threshold"], prompt["90"]["inputs"]["high_threshold"]),
            (0.2, 0.6),
        )
        self.assertEqual(prompt["87"]["inputs"]["image"], ["93", 0])

    def test_sketches_skip_edge_detection_and_its_inversion(self):
        prompt = copy.deepcopy(CONTROL_TEMPLATE)
        ct._use_control_template(prompt, {**CONTROL, "kind": "sketch"})
        self.assertEqual(prompt["87"]["inputs"]["image"], ["91", 0])

    def test_depth_guides_are_estimated_with_depth_anything_3(self):
        prompt = copy.deepcopy(GRAPH)
        prompt["2"]["inputs"].update(positive=["7", 0], negative=["8", 0])
        depth = {
            "model": "da3.safetensors",
            "dtype": "default",
            "resolution": 504,
            "resize_method": "upper_bound_resize",
            "normalization": "v2_style",
        }
        ct._use_control(prompt, {**CONTROL, "kind": "depth", "depth": depth})
        self.assertEqual(prompt["rf:control:0"]["inputs"]["image"], ["rf:depth-map", 0])
        self.assertEqual(prompt["rf:depth"]["inputs"]["image"], ["rf:control-image", 0])
        self.assertEqual(prompt["rf:depth-model"]["inputs"]["model_name"], "da3.safetensors")

    def test_lotus_depth_runs_the_official_one_step_graph(self):
        prompt = copy.deepcopy(GRAPH)
        prompt["2"]["inputs"].update(positive=["7", 0], negative=["8", 0])
        depth = {"kind": "lotus", "model": "lotus.safetensors", "vae": "sd-vae.safetensors"}
        ct._use_control(prompt, {**CONTROL, "kind": "depth", "depth": depth})
        self.assertEqual(prompt["rf:control:0"]["inputs"]["image"], ["rf:depth-map", 0])
        self.assertEqual(prompt["rf:depth-map"]["class_type"], "ImageInvert")
        self.assertEqual(prompt["rf:lotus-sigmas"]["inputs"]["sigma"], 999.0)
        self.assertEqual(prompt["rf:lotus-encode"]["inputs"]["pixels"], ["rf:control-image", 0])
        self.assertEqual(prompt["rf:lotus-model"]["inputs"]["unet_name"], "lotus.safetensors")

    def test_depth_maps_given_as_guides_are_used_directly(self):
        prompt = copy.deepcopy(GRAPH)
        prompt["2"]["inputs"].update(positive=["7", 0], negative=["8", 0])
        ct._use_control(prompt, {**CONTROL, "kind": "depth", "depth": None})
        self.assertEqual(prompt["rf:control:0"]["inputs"]["image"], ["rf:control-image", 0])
        with self.assertRaisesRegex(ValueError, "Lotus"):
            ct._use_control(
                copy.deepcopy(prompt), {**CONTROL, "kind": "depth", "depth_error": "Lotus depth"}
            )

    def test_generic_controlnet_needs_weights(self):
        with self.assertRaisesRegex(ValueError, "unavailable"):
            ct._use_control(copy.deepcopy(GRAPH), {**CONTROL, "model": None})


def hook_source(kind="lora", clip=0.0, mode="interpolated", keyframes=((0.0, 1.0), (0.5, 0.0))):
    from types import SimpleNamespace

    from ruinedfooocus.features.image_editing import lora_hooks
    from ruinedfooocus.features.image_editing.lora_hook_sources import CapturedSource, SourceSpec

    values = dict(
        lora_hooks.DEFAULTS,
        lora_hook_mode=mode,
        lora_hook_clip_strength=clip,
        lora_hook_strengths="[1, 0.5, 0]",
    )
    spec = SourceSpec(kind, f"{kind}.safetensors", tuple(values.items()), keyframes)
    return CapturedSource(spec, SimpleNamespace(name=f"{kind}.safetensors"))


class LoraHookGraphTests(unittest.TestCase):
    def plan(self, *sources):
        from types import SimpleNamespace

        return SimpleNamespace(sources=sources)

    def test_model_only_schedules_attach_hooks_to_the_conditioning(self):
        prompt = copy.deepcopy(GRAPH)
        prompt["2"]["inputs"].update(positive=["7", 0], negative=["8", 0])
        ct._use_lora_hooks(prompt, self.plan(hook_source()))
        self.assertEqual(prompt["2"]["inputs"]["positive"], ["rf:cond-hooks:0", 0])
        self.assertEqual(prompt["rf:cond-hooks:0"]["inputs"]["hooks"], ["rf:hook:0:scheduled", 0])
        self.assertEqual(prompt["rf:hook:0"]["class_type"], "CreateHookLoraModelOnly")
        self.assertEqual(
            prompt["rf:hook:0:frames"]["class_type"], "CreateHookKeyframesInterpolated"
        )

    def test_clip_schedules_set_hooks_on_the_text_encoders_clip(self):
        prompt = copy.deepcopy(GRAPH)
        prompt["7"] = {"class_type": "CLIPTextEncode", "inputs": {"clip": ["9", 1]}}
        ct._use_lora_hooks(prompt, self.plan(hook_source(kind="checkpoint", clip=0.5)))
        self.assertEqual(prompt["7"]["inputs"]["clip"], ["rf:clip-hooks:0", 0])
        self.assertEqual(prompt["rf:hook:0"]["class_type"], "CreateHookModelAsLora")

    def test_manual_keyframes_chain_and_sources_combine(self):
        nodes, hooks, _ = ct._hook_nodes(
            self.plan(hook_source(mode="keyframes"), hook_source(), hook_source(mode="floats"))
        )
        self.assertEqual(
            nodes["rf:hook:0:frame:1"]["inputs"]["prev_hook_kf"], ["rf:hook:0:frame:0", 0]
        )
        self.assertEqual(nodes["rf:hooks"]["class_type"], "CombineHooks4")
        self.assertEqual(hooks, ["rf:hooks", 0])
        self.assertEqual(nodes["rf:hook:2:frames"]["inputs"]["floats_strength"], [1, 0.5, 0])


class RefinerGraphTests(unittest.TestCase):
    def plan(self, clip=None):
        from ruinedfooocus.features.generation.sdxl_refiner import RefinerPlan

        return RefinerPlan("base.safetensors", "refiner.safetensors", 20, 25, None, clip)

    def graph(self):
        return {
            "4": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "base.safetensors"},
            },
            "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "a fox", "clip": ["4", 1]}},
            "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry", "clip": ["4", 1]}},
            "3": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": 5,
                    "steps": 25,
                    "cfg": 7.0,
                    "sampler_name": "euler",
                    "scheduler": "normal",
                    "denoise": 1.0,
                    "model": ["4", 0],
                    "positive": ["6", 0],
                    "negative": ["7", 0],
                    "latent_image": ["5", 0],
                },
            },
            "8": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["4", 2]}},
        }

    def test_base_hands_its_noisy_latent_to_the_refiner_at_the_switch_step(self):
        prompt = self.graph()
        ct._use_refiner(prompt, self.plan(), cfg=4.0)
        base, refiner = prompt["3"]["inputs"], prompt["rf:refiner-sample"]["inputs"]
        self.assertEqual(prompt["3"]["class_type"], "KSamplerAdvanced")
        self.assertEqual((base["end_at_step"], base["return_with_leftover_noise"]), (20, "enable"))
        self.assertEqual((refiner["start_at_step"], refiner["add_noise"]), (20, "disable"))
        self.assertEqual((refiner["latent_image"], refiner["cfg"]), (["3", 0], 4.0))
        self.assertEqual(prompt["rf:refiner-positive"]["inputs"]["text"], "a fox")
        self.assertEqual(prompt["8"]["inputs"]["samples"], ["rf:refiner-sample", 0])

    def test_an_external_clip_g_encodes_the_refiner_prompts(self):
        prompt = self.graph()
        ct._use_refiner(prompt, self.plan(clip="clip_g.safetensors"), cfg=None)
        self.assertEqual(prompt["rf:refiner-negative"]["inputs"]["clip"], ["rf:refiner-clip", 0])
        self.assertEqual(prompt["rf:refiner-sample"]["inputs"]["cfg"], 7.0)


ADAPTER = {"model": "m.safetensors", "vision": "v.safetensors", "strength": 0.8, "image": "a.png"}


class ReferenceAdapterGraphTests(unittest.TestCase):
    def graph(self, text="a person photomaker"):
        prompt = copy.deepcopy(GRAPH)
        prompt["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["9", 1]}}
        prompt["2"]["inputs"].update(positive=["6", 0], negative=["7", 0])
        return prompt

    def test_style_and_redux_apply_vision_features_to_the_positive_conditioning(self):
        prompt = self.graph("a fox")
        ct._use_reference_adapter(prompt, {**ADAPTER, "mode": "redux"})
        self.assertEqual(prompt["2"]["inputs"]["positive"], ["rf:adapter-apply:0", 0])
        apply = prompt["rf:adapter-apply:0"]["inputs"]
        self.assertEqual((apply["conditioning"], apply["strength"]), (["6", 0], 0.8))
        self.assertEqual(prompt["rf:adapter-vision"]["inputs"]["clip_name"], "v.safetensors")
        self.assertEqual(prompt["2"]["inputs"]["negative"], ["7", 0])

    def test_photomaker_replaces_the_positive_text_encoding(self):
        prompt = self.graph()
        ct._use_reference_adapter(prompt, {**ADAPTER, "mode": "photomaker"})
        self.assertEqual(prompt["6"]["class_type"], "PhotoMakerEncode")
        self.assertEqual(prompt["6"]["inputs"]["image"], ["rf:adapter-image", 0])
        self.assertEqual(prompt["6"]["inputs"]["text"], "a person photomaker")

    def test_photomaker_needs_its_token_after_the_subject(self):
        for text in ("photomaker person", "a person"):
            with self.assertRaisesRegex(ValueError, "photomaker token"):
                ct._use_reference_adapter(self.graph(text), {**ADAPTER, "mode": "photomaker"})


class HypernetworkGraphTests(unittest.TestCase):
    def test_the_sampled_model_is_patched_once(self):
        from types import SimpleNamespace

        prompt = copy.deepcopy(GRAPH)
        plan = SimpleNamespace(asset=SimpleNamespace(name="h.pt"), strength=0.7)
        ct._use_hypernetwork(prompt, plan)
        self.assertEqual(prompt["2"]["inputs"]["model"], ["rf:hypernetwork:0", 0])
        self.assertEqual(
            prompt["rf:hypernetwork:0"]["inputs"],
            {"model": ["9", 0], "hypernetwork_name": "h.pt", "strength": 0.7},
        )


class GligenGraphTests(unittest.TestCase):
    def test_boxes_chain_on_the_positive_conditioning_with_its_clip(self):
        from types import SimpleNamespace

        from ruinedfooocus.features.image_editing.gligen_layout import TextBox

        prompt = copy.deepcopy(GRAPH)
        prompt["6"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "a room", "clip": ["9", 1]},
        }
        prompt["2"]["inputs"].update(positive=["6", 0], negative=["7", 0])
        plan = SimpleNamespace(
            asset=SimpleNamespace(name="gligen.safetensors"),
            boxes=(TextBox("a cat", 0, 0, 64, 64), TextBox("a lamp", 64, 0, 64, 128)),
        )
        ct._use_gligen(prompt, plan)
        first, second = prompt["rf:gligen:0:0"]["inputs"], prompt["rf:gligen:0:1"]["inputs"]
        self.assertEqual((first["conditioning_to"], first["clip"]), (["6", 0], ["9", 1]))
        self.assertEqual(second["conditioning_to"], ["rf:gligen:0:0", 0])
        self.assertEqual((second["text"], second["height"]), ("a lamp", 128))
        self.assertEqual(prompt["2"]["inputs"]["positive"], ["rf:gligen:0:1", 0])
        self.assertEqual(prompt["2"]["inputs"]["negative"], ["7", 0])


class YamlRecipeGraphTests(unittest.TestCase):
    def recipe(self, prediction=None, layer=None):
        from types import SimpleNamespace

        return SimpleNamespace(
            overrides=SimpleNamespace(prediction=prediction), recipe_clip_layer=layer
        )

    def test_v_prediction_and_clip_layer_become_native_nodes(self):
        prompt = copy.deepcopy(GRAPH)
        prompt["6"] = {"class_type": "CLIPTextEncode", "inputs": {"text": "x", "clip": ["9", 1]}}
        ct._use_yaml_recipe(prompt, self.recipe("v_prediction", -2))
        self.assertEqual(prompt["2"]["inputs"]["model"], ["rf:v-prediction:0", 0])
        self.assertEqual(prompt["rf:v-prediction:0"]["inputs"]["sampling"], "v_prediction")
        self.assertEqual(prompt["6"]["inputs"]["clip"], ["rf:clip-layer:0", 0])
        self.assertEqual(prompt["rf:clip-layer:0"]["inputs"]["stop_at_clip_layer"], -2)

    def test_positive_clip_layers_are_refused(self):
        with self.assertRaisesRegex(ValueError, "CLIP layers"):
            ct._use_yaml_recipe(copy.deepcopy(GRAPH), self.recipe(layer=10))


class LayeredGraphTests(unittest.TestCase):
    def test_source_and_layer_count_are_bound(self):
        prompt = {
            "12": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
            "118": {
                "class_type": "EmptyQwenImageLayeredLatentImage",
                "inputs": {"layers": 2, "batch_size": 1},
            },
        }
        ct._use_layers(prompt, "s.png", 5)
        self.assertEqual(prompt["12"]["inputs"]["image"], "s.png")
        self.assertEqual(prompt["118"]["inputs"]["layers"], 5)
        with self.assertRaisesRegex(ValueError, "layer count"):
            ct._use_layers({"12": prompt["12"]}, "s.png", 5)

    def test_layers_take_the_templates_size_from_the_source(self):
        prompt = {
            "12": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
            "13": {"class_type": "ImageScaleToMaxDimension", "inputs": {"largest_size": 640}},
            "118": {
                "class_type": "EmptyQwenImageLayeredLatentImage",
                "inputs": {"width": 1024, "height": 1024, "layers": 2, "batch_size": 1},
            },
        }
        # RF's Create size (1024) gives way to the template's 640 cap, keeping the aspect.
        ct._use_layers(prompt, "s.png", 3, (1536, 1024))
        self.assertEqual(
            (prompt["118"]["inputs"]["width"], prompt["118"]["inputs"]["height"]), (640, 432)
        )


class SourceRoutingTests(unittest.TestCase):
    def test_inpaint_and_image_to_image_are_eligible_other_tools_are_not(self):
        with patch("ruinedfooocus.features.image_editing.controlnet.get_settings") as settings:
            settings.return_value = {}
            self.assertIsNone(ct.eligible({"inpaint_toggle": True}))
            settings.return_value = {"type": "img2img"}
            self.assertIsNone(ct.eligible({}))
            settings.return_value = {"type": "canny"}
            self.assertIsNone(ct.eligible({"input_image": object()}))
            settings.return_value = {"type": "depth"}
            self.assertEqual(ct.eligible({}), "an image tool is selected")

    def test_staging_writes_source_and_mask_then_removes_them(self):
        image = Image.new("RGB", (1000, 770))
        mask = Image.new("L", (1000, 770), 255)
        request = {
            "image": image,
            "mask": mask,
            "denoise": 1.0,
            "grow": 8,
            "margins": (0, 0, 0, 0),
            "feather": 0,
        }
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(ct, "image_request", return_value=request),
            patch.object(ct, "edit_request", return_value=False),
            stand_in_module(
                "folder_paths",
                type("F", (), {"get_input_directory": staticmethod(lambda: folder)}),
            ),
        ):
            with ct.staged_sources({"inpaint_toggle": True}) as data:
                staged = data[ct.SOURCE_KEY]
                self.assertEqual((data["width"], data["height"]), (992, 768))
                with Image.open(Path(folder) / staged["image"]) as written:
                    self.assertEqual(written.size, (992, 768))
                self.assertTrue((Path(folder) / staged["mask"]).exists())
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == "__main__":
    unittest.main()


class NamedControlRecipeTests(unittest.TestCase):
    def control(self, **changes):
        return {
            "kind": "canny",
            "image": "g.png",
            "model": "union.safetensors",
            "union_type": None,
            "strength": 0.8,
            "start": 0.0,
            "stop": 0.8,
            "low": 0.2,
            "high": 0.8,
            "depth": None,
            "depth_error": None,
            **changes,
        }

    def conditioned(self):
        prompt = copy.deepcopy(GRAPH)
        prompt["2"]["inputs"].update(positive=["5", 0], negative=["6", 0])
        return prompt

    def test_union_type_sets_comfys_union_control_type(self):
        prompt = self.conditioned()
        ct._use_control(prompt, self.control(union_type="canny/lineart/anime_lineart/mlsd"))
        union = prompt["rf:control-union"]
        self.assertEqual(union["class_type"], "SetUnionControlNetType")
        self.assertEqual(union["inputs"]["type"], "canny/lineart/anime_lineart/mlsd")
        self.assertEqual(prompt["rf:control:0"]["inputs"]["control_net"], ["rf:control-union", 0])

    def test_staged_control_reads_the_captured_union_type(self):
        from types import SimpleNamespace
        from PIL import Image

        from ruinedfooocus.features.image_editing import native_control_recipes

        data = {
            "input_image": Image.new("RGB", (8, 8)),
            native_control_recipes.KEY: SimpleNamespace(recipe="union", union_type="depth"),
        }
        from contextlib import nullcontext

        from ruinedfooocus.features.image_editing import controlnet

        with patch.object(controlnet, "model_asset", return_value=nullcontext(None)):
            staged = ct._staged_control(data, {"type": "sketch"}, lambda image: "g.png")
        self.assertEqual(staged["union_type"], "depth")

    def alimama(self, mode):
        return {
            "mode": mode,
            "image": "s.png",
            "mask": "m.png" if mode == "mask" else None,
            "margins": (0, 0, 128, 0),
            "feather": 32,
            "denoise": 0.9,
            "model": "inpaint.safetensors",
            "strength": 1.0,
            "start": 0.0,
            "stop": 1.0,
        }

    def test_alimama_mask_keeps_unmasked_latent_and_conditions_on_the_mask(self):
        prompt = self.conditioned()
        ct._use_alimama(prompt, self.alimama("mask"))
        self.assertEqual(prompt["2"]["inputs"]["latent_image"], ["rf:alimama-noise", 0])
        apply = prompt["rf:alimama:0"]
        self.assertEqual(apply["class_type"], "ControlNetInpaintingAliMamaApply")
        self.assertEqual(apply["inputs"]["mask"], ["rf:alimama-mask", 0])
        self.assertEqual(prompt["2"]["inputs"]["denoise"], 0.9)

    def test_alimama_outpaint_pads_and_keeps_the_source_pixels(self):
        prompt = self.conditioned()
        ct._use_alimama(prompt, self.alimama("outpaint"))
        self.assertEqual(prompt["rf:alimama-pad"]["inputs"]["right"], 128)
        self.assertEqual(prompt["2"]["inputs"]["latent_image"], ["rf:alimama-encode", 0])
        self.assertEqual(prompt["4"]["inputs"]["images"], ["rf:alimama-finish", 0])
        self.assertEqual(prompt["rf:alimama-finish"]["inputs"]["source"], ["3", 0])


class PaintedMaskResultTests(unittest.TestCase):
    def graph(self, composite):
        prompt = {
            "s": {"class_type": "KSampler", "inputs": {}},
            "d": {"class_type": "VAEDecode", "inputs": {"samples": ["s", 0]}},
            "raw": {"class_type": "SaveImage", "inputs": {"images": ["d", 0]}},
            "m": {"class_type": "MaskPreview", "inputs": {"mask": ["l", 1]}},
            "l": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
        }
        if composite:
            prompt["c"] = {
                "class_type": "ImageCompositeMasked",
                "inputs": {"source": ["d", 0], "destination": ["l", 0], "mask": ["l", 1]},
            }
            prompt["final"] = {"class_type": "SaveImage", "inputs": {"images": ["c", 0]}}
        return prompt

    def painted(self):
        layer = Image.new("RGBA", (64, 64), (255, 255, 255, 0))
        layer.paste((255, 255, 255, 255), (10, 10, 30, 30))
        return {"inpaint_view": {"layers": [layer]}, ct.EDIT_KEY: ["src.png"]}

    def test_result_is_the_saved_image_no_other_one_builds_on(self):
        prompt = self.graph(composite=True)
        self.assertEqual(ct.result_outputs(prompt, ["raw", "m", "final"]), ["final"])

    def test_source_is_kept_outside_the_mask_when_the_workflow_does_not(self):
        prompt = self.graph(composite=False)
        ct._keep_unpainted(prompt, self.painted())
        self.assertEqual(prompt["raw"]["inputs"]["images"], ["rf:keep:raw", 0])
        self.assertEqual(prompt["rf:keep-source"]["inputs"]["image"], "src.png")
        self.assertEqual(prompt["rf:keep-mask-image"]["inputs"]["mask"], ["rf:keep-source", 1])
        # The redraw is colour-matched to the source before it is pasted in.
        color = prompt["rf:keep-color:raw"]
        self.assertEqual(color["class_type"], "ColorTransfer")
        self.assertEqual(color["inputs"]["image_ref"], ["rf:keep-source", 0])
        self.assertEqual(prompt["rf:keep:raw"]["inputs"]["source"], ["rf:keep-color:raw", 0])

    def test_workflow_that_composites_itself_is_only_scaled_to_the_source(self):
        prompt = self.graph(composite=True)
        ct._keep_unpainted(prompt, self.painted())
        self.assertEqual(prompt["final"]["inputs"]["images"], ["rf:keep-scale:final", 0])
        self.assertEqual(prompt["rf:keep-scale:final"]["inputs"]["image"], ["c", 0])
        self.assertNotIn("rf:keep:final", prompt)


class OwnModelTests(unittest.TestCase):
    ROWS = {
        "t2i": {"class": "QwenImage", "file": "qwen_image_fp8_e4m3fn.safetensors"},
        "inpaint": {"class": "QwenImage", "file": "qwen_image_fp8_e4m3fn.safetensors"},
        "edit": {"class": "QwenImage", "file": "qwen_image_edit_2511_fp8mixed.safetensors"},
    }
    INDEX = {"t2i": {"tags": ["Text to Image"]}, "inpaint": {"tags": ["Inpaint"]}}

    def own(self, template, model):
        from ruinedfooocus.backends.comfy import template_classes

        with (
            patch.object(template_classes, "load", return_value=self.ROWS),
            patch.object(ct, "template_index", return_value=self.INDEX),
        ):
            return ct.own_model(template, model)

    def test_base_model_templates_run_the_selected_model(self):
        self.assertIsNone(self.own("inpaint", "my_qwen_finetune.safetensors"))

    def test_variant_templates_keep_their_model(self):
        self.assertEqual(
            self.own("edit", "qwen_image_fp8_e4m3fn.safetensors"),
            "qwen_image_edit_2511_fp8mixed.safetensors",
        )

    def test_the_same_variant_in_another_format_stands_in(self):
        self.assertIsNone(self.own("edit", "Qwen-Image-Edit-2511-Q4_K_M.gguf"))


class EditorResultTests(unittest.TestCase):
    def test_editor_keeps_the_output_built_from_changed_settings(self):
        from ruinedfooocus.features.generation.comfy_templates import editor_result

        prompt = {
            "1": {"class_type": "LoadImage", "inputs": {}},
            "10:4": {"class_type": "Curve", "inputs": {"image": ["1", 0]}},
            "20:1": {"class_type": "Levels", "inputs": {"image": ["1", 0]}},
            "30": {"class_type": "SaveImage", "inputs": {"images": ["10:4", 0]}},
            "40": {"class_type": "SaveImage", "inputs": {"images": ["20:1", 0]}},
        }
        self.assertEqual(editor_result(prompt, ["40", "30"], {"10:4.curve": {}}), ["30"])
        self.assertEqual(editor_result(prompt, ["40", "30"], {}), ["40"])
