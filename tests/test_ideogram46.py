"""Ideogram 4.6: recipe, schedule, guider, model gate, magic prompt and catalogue."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ruinedfooocus.core.paths import resource_path
from ruinedfooocus.features.generation import ideogram_magic_prompt as magic, native_sampling
from ruinedfooocus.features.models.image_components import _COMPONENT_KEYS
from ruinedfooocus.features.models.model_registry import load_registry

from test_native_specialized_sampling import runtime as native_runtime

ARTIFACT = "existing:diffusion_models/ideogram_4.6_int8_convrot.safetensors"


def recipe():
    return json.loads(
        resource_path("defaults", "image", "native-ideogram46.json").read_text(encoding="utf-8")
    )


def loaded(config_name):
    config = type(config_name, (), {"unet_config": {}})()
    model = type("Ideogram4", (), {"model_config": config})()
    return SimpleNamespace(model=model)


class Ideogram46Tests(unittest.TestCase):
    def test_recipe_uses_the_official_4_6_profile_without_cfg(self):
        document = recipe()
        self.assertEqual(document["sampling"]["custom_steps"], 12)
        self.assertEqual(document["sampling"]["cfg"], 1)
        self.assertEqual(document["sampling"]["sampler_name"], "euler")
        plan = native_sampling.plan_from_recipe(document)
        self.assertEqual(plan.family, "Ideogram46")
        self.assertEqual(plan.guider, "BasicGuider")
        self.assertEqual(dict(plan.parameters), {"mu": 1.25, "std": 2.25, "alpha": 0.25})
        sizes = [tuple(size) for size in document["recommended_sizes"]]
        self.assertIn((3840, 2160), sizes)
        self.assertIn((2160, 3840), sizes)
        self.assertTrue(all(w % 16 == 0 and h % 16 == 0 for w, h in sizes))

    def test_schedule_is_the_native_node_with_the_4_6_parameters(self):
        modules = native_runtime()
        node = modules["comfy_extras.nodes_ideogram4"].Ideogram4Scheduler
        plan = native_sampling.plan_from_recipe(recipe())
        model = loaded("Ideogram46")
        with patch.dict(sys.modules, modules):
            for width, height in ((1024, 1024), (3840, 2160)):
                with self.subTest(size=(width, height)):
                    actual = native_sampling.sigmas(
                        plan, model, 12, width, height, 1.0, "Ideogram4Scheduler"
                    )
                    expected = node.execute(12, width, height, 1.25, 2.25, 0.25)[0]
                    self.assertEqual(actual.tolist(), expected.tolist())
            # The resolution term moves the 4K schedule away from the 1024 one.
            small = native_sampling.sigmas(plan, model, 12, 1024, 1024, 1.0, "Ideogram4Scheduler")
            large = native_sampling.sigmas(plan, model, 12, 3840, 2160, 1.0, "Ideogram4Scheduler")
            self.assertNotEqual(small.tolist(), large.tolist())

    def test_4_6_and_4_plans_only_accept_their_own_native_config(self):
        plan = native_sampling.plan_from_recipe(recipe())
        native_sampling.require_model(plan, loaded("Ideogram46"))
        with self.assertRaisesRegex(ValueError, "does not match"):
            native_sampling.require_model(plan, loaded("Ideogram4"))
        older = native_sampling.NativeSampling(
            recipe_id="native-ideogram4-conditional",
            family="Ideogram4",
            scheduler="Ideogram4Scheduler",
            guider="DualModelGuider",
        )
        native_sampling.require_model(older, loaded("Ideogram4"))
        with self.assertRaisesRegex(ValueError, "does not match"):
            native_sampling.require_model(older, loaded("Ideogram46"))

    def test_basic_guider_refuses_cfg_other_than_one(self):
        plan = native_sampling.plan_from_recipe(recipe())
        nodes = SimpleNamespace(
            KSamplerSelect=SimpleNamespace(execute=Mock(return_value=(None,))),
            BasicGuider=SimpleNamespace(execute=Mock(side_effect=AssertionError("guided"))),
            CFGGuider=None,
            DualModelGuider=None,
        )
        with (
            patch.dict(
                sys.modules,
                {
                    "comfy": SimpleNamespace(model_management=SimpleNamespace()),
                    "comfy_extras.nodes_custom_sampler": nodes,
                },
            ),
            self.assertRaisesRegex(ValueError, "CFG to 1"),
        ):
            native_sampling.sample(
                plan,
                model=loaded("Ideogram46"),
                negative_model=None,
                noise=None,
                cfg=4.0,
                sampler_name="euler",
                sigmas=None,
                positive=[],
                negative=[],
                latent_image=None,
            )

    def test_api_accepts_4k_for_4_6_only(self):
        from ruinedfooocus.app.api_runtime import _image_size_request

        for size in ((3840, 2160), (2160, 3840), (2880, 2880)):
            with self.subTest(size=size):
                self.assertEqual(_image_size_request(size, "Ideogram46").canvas, size)
        for size, family in (((4096, 4096), "Ideogram46"), ((3840, 2160), "Ideogram4")):
            with self.subTest(size=size, family=family), self.assertRaises(ValueError):
                _image_size_request(size, family)

    def test_components_and_catalogue_artifact(self):
        self.assertEqual(_COMPONENT_KEYS["Ideogram46"], (("clip_qwen3vl_8b",), "vae_flux2"))
        registry = load_registry()
        row = registry.artifact(ARTIFACT)
        self.assertEqual(row["native_class"], "Ideogram46")
        self.assertEqual(row["artifact"]["bytes"], 9588217306)
        self.assertEqual(row["artifact"]["availability"], "publisher_access_gated")
        self.assertEqual(row["companions"]["image"], ())
        for identity in row["companions"]["text"]:
            self.assertIsNotNone(registry.artifact(identity))
        coverage = {item["id"]: item for item in registry.native_dispositions()}
        self.assertEqual(coverage["Ideogram46"]["app_route"], "image-source-route")
        self.assertEqual(coverage["Ideogram46"]["available_artifact_ids"], (ARTIFACT,))
        download = json.loads(
            resource_path("model_catalogue", "gated_ideogram46.json").read_text(encoding="utf-8")
        )["diffusion_models/ideogram_4.6_int8_convrot.safetensors"]
        self.assertEqual(download["size"], row["artifact"]["bytes"])
        self.assertEqual(download["sha256"], row["artifact"]["sha256"])


class MagicPromptTests(unittest.TestCase):
    def test_setting_is_off_unless_explicitly_on(self):
        self.assertFalse(magic.requested({}))
        self.assertFalse(magic.requested({magic.KEY: None}))
        self.assertTrue(magic.requested({magic.KEY: True}))
        with self.assertRaises(ValueError):
            magic.requested({magic.KEY: "yes"})

    def test_lora_is_captured_only_for_ideogram_4_6(self):
        plan = native_sampling.plan_from_recipe(recipe())
        other = native_sampling.NativeSampling(
            recipe_id="native-ideogram4-conditional",
            family="Ideogram4",
            scheduler="Ideogram4Scheduler",
            guider="DualModelGuider",
        )
        with patch(
            "ruinedfooocus.features.generation.image_preparation._artifact", return_value="lora"
        ) as artifact:
            self.assertIsNone(magic.capture({}, plan, object()))
            self.assertEqual(magic.capture({magic.KEY: True}, plan, "manager"), "lora")
            artifact.assert_called_once_with(
                "manager", magic.ROLE, "loras", magic.FILENAME, magic.CATALOGUE_KEY
            )
            for selected in (other, None):
                with self.subTest(plan=selected), self.assertRaisesRegex(ValueError, "4.6"):
                    magic.capture({magic.KEY: True}, selected, object())
        registry = load_registry()
        row = registry.artifact("existing:" + magic.CATALOGUE_KEY)
        self.assertEqual(row["artifact"]["bytes"], 840052936)
        download = json.loads(
            resource_path("model_catalogue", "gated_ideogram46.json").read_text(encoding="utf-8")
        )[magic.CATALOGUE_KEY]
        self.assertEqual(download["sha256"], row["artifact"]["sha256"])

    def runtime(self):
        self.patched_clip = object()
        self.lora_loader = Mock(return_value=(None, self.patched_clip))
        self.node = Mock(
            side_effect=lambda clip, prompt, seed, **size: (f'{{"p":"{prompt}","s":{seed}}}',)
        )
        sd = SimpleNamespace(load_lora_for_models=self.lora_loader)
        utils = SimpleNamespace(load_torch_file=Mock(return_value={"w": 1}))
        self.memory = SimpleNamespace(unload_all_models=Mock(), soft_empty_cache=Mock())
        return [
            patch.dict(
                sys.modules,
                {
                    "comfy": SimpleNamespace(sd=sd, utils=utils, model_management=self.memory),
                    "comfy.sd": sd,
                    "comfy.utils": utils,
                    "comfy.model_management": self.memory,
                    "comfy_extras.nodes_ideogram4": SimpleNamespace(
                        Ideogram46MagicPrompt=SimpleNamespace(execute=self.node)
                    ),
                },
            ),
            patch(
                "ruinedfooocus.features.generation.image_preparation.prepared_asset",
                side_effect=lambda *args, **kwargs: nullcontext("lora.safetensors"),
            ),
            patch(
                "ruinedfooocus.features.models.model_identity.file_signature",
                return_value=["lora.safetensors", 1, 2, 3],
            ),
        ]

    def test_caption_replaces_the_prompt_with_the_lora_on_the_text_encoder_only(self):
        plan = native_sampling.plan_from_recipe(recipe())
        encoder = type("Encoder", (), {})()
        base_clip = SimpleNamespace(cond_stage_model=encoder)
        owner = SimpleNamespace(xl_base_patched=SimpleNamespace(clip=base_clip))
        data = {magic.KEY: True, native_sampling.KEY: plan, "width": 1024, "height": 1536}
        checks = Mock()
        patches = self.runtime()
        with patches[0], patches[1], patches[2]:
            caption = magic.apply(owner, data, "a poster", 2**64 + 5, "manager", checks)
        self.assertEqual(caption, '{"p":"a poster","s":5}')
        self.assertEqual(data[magic.CAPTION], caption)
        self.assertEqual(data[magic.CAPTION_SEED], 5)
        self.lora_loader.assert_called_once_with(None, base_clip, {"w": 1}, 0, 1)
        self.node.assert_called_once_with(self.patched_clip, "a poster", 5, width=1024, height=1536)
        self.assertGreaterEqual(checks.call_count, 2)
        off = {native_sampling.KEY: plan}
        self.assertEqual(
            magic.apply(owner, off, "exact words", 1, "manager", checks), "exact words"
        )
        self.assertNotIn(magic.CAPTION, off)
        with self.assertRaisesRegex(ValueError, "Write a prompt"):
            magic.apply(owner, {**data, magic.CAPTION: None}, "  ", 1, "manager", checks)

    def test_edit_references_reach_the_node_and_key_the_cached_caption(self):
        import torch

        plan = native_sampling.plan_from_recipe(recipe())
        encoder = type("Encoder", (), {})()
        owner = SimpleNamespace(
            xl_base_patched=SimpleNamespace(clip=SimpleNamespace(cond_stage_model=encoder))
        )
        first, other = torch.zeros(1, 8, 8, 3), torch.ones(1, 8, 8, 3)

        def run(references):
            data = {magic.KEY: True, native_sampling.KEY: plan, "width": 1024, "height": 1024}
            return magic.apply(owner, data, "edit", 1, "manager", Mock(), references=references)

        patches = self.runtime()
        with patches[0], patches[1], patches[2]:
            run((first,))
            self.assertEqual(list(self.node.call_args.kwargs["images"]), ["image1"])
            self.assertIs(self.node.call_args.kwargs["images"]["image1"], first)
            run((first,))
            run((other,))
            run(())
        self.assertEqual(self.node.call_count, 3)
        self.assertNotIn("images", self.node.call_args.kwargs)

    def test_later_images_reuse_the_caption_until_prompt_size_or_encoder_change(self):
        plan = native_sampling.plan_from_recipe(recipe())
        encoder = type("Encoder", (), {})()
        owner = SimpleNamespace(
            xl_base_patched=SimpleNamespace(clip=SimpleNamespace(cond_stage_model=encoder))
        )

        def run(prompt, seed, width=1024, height=1024):
            data = {magic.KEY: True, native_sampling.KEY: plan, "width": width, "height": height}
            return magic.apply(owner, data, prompt, seed, "manager", Mock()), data

        patches = self.runtime()
        with patches[0], patches[1], patches[2]:
            first, data = run("kyoto", 10)
            # A run of images: new sampling seeds, one caption written once.
            for seed in (11, 12, 13):
                again, later = run("kyoto", seed)
                self.assertEqual(again, first)
                self.assertEqual(later[magic.CAPTION_SEED], 10)
            self.assertEqual(self.node.call_count, 1)
            self.assertEqual(self.lora_loader.call_count, 1)
            # Writing a caption first moves the resident models off the GPU (they
            # spilled into system RAM otherwise); reusing it leaves them in place.
            self.assertEqual(self.memory.unload_all_models.call_count, 1)
            run("osaka", 14)
            run("osaka", 15, width=1536)
            owner.xl_base_patched.clip = SimpleNamespace(cond_stage_model=type("Encoder", (), {})())
            run("osaka", 16, width=1536)
        self.assertEqual(self.node.call_count, 4)
        self.assertEqual(self.memory.unload_all_models.call_count, 4)


class EditRecipeTests(unittest.TestCase):
    def test_auto_recipe_ui_choice_and_api_accept_ideogram_4_6_edit(self):
        from ruinedfooocus.features.image_editing import ordered_native_references as refs
        from ruinedfooocus.features.image_editing.ui_ordered_references import recipe_choices
        from ruinedfooocus.integrations.openai_api import ImageRequest

        self.assertEqual(refs.recipe_for("Ideogram46"), "ideogram46-edit")
        self.assertEqual(refs.reference_family(loaded("Ideogram46").model), "Ideogram46")
        self.assertEqual(refs.reference_family(loaded("Ideogram4").model), "Ideogram4")
        self.assertIn("ideogram46-edit", refs.ATTACH_RECIPES)
        self.assertEqual(
            refs.RECIPES["ideogram46-edit"][:3], ("Ideogram46", 16, "ReferenceMultiLatent")
        )
        with self.assertRaisesRegex(ValueError, "does not match"):
            refs.recipe_for("Ideogram4", "ideogram46-edit")
        self.assertIsNone(refs.recipe_for("Ideogram4"))
        from ruinedfooocus.features.models.image_components import edit_control

        self.assertEqual(edit_control("Ideogram46"), {"type": "edit"})
        self.assertEqual(edit_control("Ideogram4")["type"], "img2img")
        self.assertEqual(edit_control("SDXL")["type"], "img2img")
        self.assertIn("ideogram46-edit", {value for _, value in recipe_choices("Ideogram46")})
        self.assertNotIn("ideogram46-edit", {value for _, value in recipe_choices("Ideogram4")})
        self.assertIn(
            "ideogram46-edit", ImageRequest.model_fields["native_edit_recipe"].annotation.__args__
        )

    def test_references_attach_to_ordinary_conditioning_with_the_flux2_vae(self):
        import torch
        from ruinedfooocus.features.image_editing import ordered_native_references as refs

        vae = SimpleNamespace(
            latent_channels=128,
            spacial_compression_encode=lambda: 16,
            encode=lambda pixels: torch.zeros(1, 128, 2, 2),
        )
        images = [torch.rand(1, 32, 32, 3), torch.rand(1, 32, 32, 3)]
        ordered = refs.OrderedNativeReferences("ideogram46-edit", vae, images)
        with self.assertRaisesRegex(ValueError, "attaches VAE references"):
            ordered.conditioning(object(), "a", "b")
        node = Mock(return_value=("positive", "negative", {"samples": torch.zeros(1)}))
        modules = {
            "comfy_extras.nodes_edit_model": SimpleNamespace(
                ReferenceMultiLatent=SimpleNamespace(execute=node)
            )
        }
        with patch.dict(sys.modules, modules):
            ordered.attach("p", "n")
        call = node.call_args.kwargs
        self.assertEqual((call["positive"], call["negative"]), ("p", "n"))
        self.assertEqual(list(call["images"]), ["image1", "image2"])
        with self.assertRaisesRegex(ValueError, "128-channel"):
            refs.OrderedNativeReferences(
                "ideogram46-edit",
                SimpleNamespace(latent_channels=128, spacial_compression_encode=lambda: 8),
                images[:1],
            )

    def test_snapback_uses_the_official_edit_defaults_and_records_the_result(self):
        import torch

        image, reference = torch.rand(1, 64, 64, 3), torch.rand(1, 64, 64, 3)
        restored = torch.rand(1, 64, 64, 3)
        node = Mock(return_value=(restored,))
        modules = {
            "comfy_extras.nodes_ideogram4": SimpleNamespace(
                Ideogram46Snapback=SimpleNamespace(execute=node)
            )
        }
        data = {}
        with patch.dict(sys.modules, modules):
            self.assertIs(magic.snapback(image, reference, data), restored)
        node.assert_called_once_with(
            image, reference, change_threshold=15.0, blur=8.0, feather=60.0, shade_match=True
        )
        self.assertTrue(data[magic.SNAPBACK]["applied"])
        self.assertEqual(data[magic.SNAPBACK]["reference_size"], [64, 64])
        node.return_value = (image,)
        with patch.dict(sys.modules, modules):
            magic.snapback(image, reference, data)
        self.assertFalse(data[magic.SNAPBACK]["applied"])


class SnapbackSettingsTests(unittest.TestCase):
    def test_settings_validate_and_default_to_the_official_values(self):
        self.assertEqual(magic.snapback_settings({}), (True, magic.SNAPBACK_DEFAULTS))
        enabled, settings = magic.snapback_settings(
            {
                "ideogram_snapback_threshold": 30,
                "ideogram_snapback_blur": 0,
                "ideogram_snapback_feather": 120.5,
                "ideogram_snapback_shade_match": False,
            }
        )
        self.assertTrue(enabled)
        self.assertEqual(
            settings,
            {"change_threshold": 30.0, "blur": 0.0, "feather": 120.5, "shade_match": False},
        )
        self.assertFalse(magic.snapback_settings({"ideogram_snapback_enabled": False})[0])
        for bad in (
            {"ideogram_snapback_threshold": 256},
            {"ideogram_snapback_blur": -1},
            {"ideogram_snapback_feather": "60"},
            {"ideogram_snapback_enabled": "yes"},
            {"ideogram_snapback_shade_match": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                magic.snapback_settings(bad)

    def test_custom_values_reach_the_node_and_off_skips_it(self):
        import torch

        image, reference = torch.rand(1, 16, 16, 3), torch.rand(1, 16, 16, 3)
        node = Mock(return_value=(torch.rand(1, 16, 16, 3),))
        modules = {
            "comfy_extras.nodes_ideogram4": SimpleNamespace(
                Ideogram46Snapback=SimpleNamespace(execute=node)
            )
        }
        data = {"ideogram_snapback_threshold": 40, "ideogram_snapback_shade_match": False}
        with patch.dict(sys.modules, modules):
            magic.snapback(image, reference, data)
            node.assert_called_once_with(
                image, reference, change_threshold=40.0, blur=8.0, feather=60.0, shade_match=False
            )
            off = {"ideogram_snapback_enabled": False}
            self.assertIs(magic.snapback(image, reference, off), image)
        self.assertEqual(node.call_count, 1)
        self.assertFalse(off[magic.SNAPBACK]["applied"])
        self.assertFalse(off[magic.SNAPBACK]["enabled"])

    def test_api_accepts_the_settings_within_the_node_limits(self):
        from pydantic import ValidationError
        from ruinedfooocus.integrations.openai_api import ImageRequest

        fields = ImageRequest.model_fields
        for key in (
            "ideogram_snapback_enabled",
            "ideogram_snapback_threshold",
            "ideogram_snapback_blur",
            "ideogram_snapback_feather",
            "ideogram_snapback_shade_match",
        ):
            self.assertIn(key, fields)
        with self.assertRaises(ValidationError):
            ImageRequest(prompt="x", ideogram_snapback_threshold=300)


if __name__ == "__main__":
    unittest.main()


class CfgOnlyControlsTests(unittest.TestCase):
    """Ideogram 4.6 samples at CFG 1 without a negative pass, so CFG patches do nothing."""

    def test_cfg_patches_are_unavailable_and_dropped_for_ideogram_4_6_only(self):
        from ruinedfooocus.features.image_editing.image_guidance import (
            CFG_PATCH_KEYS,
            capabilities,
            resolve_guidance,
        )

        self.assertFalse(capabilities("Ideogram46")["cfg_patches"])
        self.assertTrue(capabilities("Ideogram46")["cfg_norm"])  # LCM, VAE decoding stay
        # Follows the recipe's guider: Flux 2 also samples through BasicGuider at CFG 1,
        # while Flux 2 Klein, Ideogram 4 (two-model CFG) and classic models use CFG.
        self.assertFalse(capabilities("Flux2")["cfg_patches"])
        for family in ("Ideogram4", "SDXL", "Flux2Klein4B", "Anima", "QwenImage"):
            self.assertTrue(capabilities(family)["cfg_patches"], family)
        request = {
            "cfg_norm_strength": 1.0,
            "cfg_norm_pre_cfg": True,
            "cfg_guidance_mode": "APG",
            "pag_scale": 3.0,
            "vae_tiled": True,
        }
        dropped = resolve_guidance(request, {}, "Ideogram46")
        self.assertEqual(
            {key: dropped[key] for key in CFG_PATCH_KEYS},
            {
                "cfg_norm_strength": None,
                "cfg_norm_pre_cfg": False,
                "cfg_guidance_mode": "Off",
                "pag_scale": None,
            },
        )
        self.assertTrue(dropped["vae_tiled"])
        kept = resolve_guidance(request, {}, "SDXL")
        self.assertEqual(kept["cfg_guidance_mode"], "APG")
        self.assertEqual(kept["pag_scale"], 3.0)

    def test_guidance_ui_hides_cfg_controls_for_ideogram_4_6(self):
        from pathlib import Path

        source = (
            Path(__file__)
            .resolve()
            .parents[1]
            .joinpath("ruinedfooocus", "features", "image_editing", "ui_guidance.py")
            .read_text(encoding="utf-8")
        )
        # Initial visibility, the model-change event, its separate CFG-mode/PAG event
        # and the preset branch all follow the cfg_patches capability.
        self.assertIn("visible=initial[3] and cfg_patches", source)
        self.assertIn('use_cfg = use_norm and capabilities(family)["cfg_patches"]', source)
        self.assertIn("outputs=[cfg_guidance_mode, pag_scale]", source)
        self.assertIn('available["cfg_norm"] and available["cfg_patches"]', source)


class ModelScopedControlsTests(unittest.TestCase):
    """Only working controls show for Ideogram 4.6; its own options sit in view."""

    def shared(self, registered):
        details = lambda name: recipe() if "ideogram" in str(name) else {}  # noqa: E731
        state = {"ctrls_name": [], "ctrls_obj": []}

        def add_ctrl(name, control):
            state["ctrls_name"].append(name)
            state["ctrls_obj"].append(control)
            registered[name] = control

        return SimpleNamespace(
            state=state,
            add_ctrl=add_ctrl,
            settings=SimpleNamespace(default_settings={}),
            models=None,
            performance_settings=SimpleNamespace(
                model_recommendations=SimpleNamespace(family_details=details)
            ),
        )

    def build(self, model):
        import gradio as gr

        import ruinedfooocus.app
        from ruinedfooocus.core.translation_manager import translate_ui as t
        from ruinedfooocus.features.generation import ui_native_sampling

        registered = {}
        shared = self.shared(registered)
        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.state": shared}),
            patch.object(ruinedfooocus.app, "state", shared, create=True),
            gr.Blocks() as demo,
        ):
            with gr.Accordion(t("Negative prompt and seed")) as section:
                shared.add_ctrl("auto_negative", gr.Checkbox())
                shared.add_ctrl("negative", gr.Textbox())
            base = gr.Textbox(value=model)
            panel = ui_native_sampling.create_ui(base)
        return demo, panel, section, registered, t

    def test_ideogram_4_6_hides_the_negative_prompt_and_opens_its_own_options(self):
        _, panel, section, controls, t = self.build("ideogram_4.6.safetensors")
        self.assertFalse(controls["negative"].visible)
        self.assertFalse(controls["auto_negative"].visible)
        self.assertEqual(str(section.label), str(t("Seed")))
        self.assertTrue(panel.visible and panel.open)
        self.assertEqual(str(panel.label), str(t("Ideogram 4.6 options")))
        self.assertEqual(panel.elem_id, "generation-native-sampling")

    def test_other_models_keep_the_negative_prompt_and_hide_ideogram_options(self):
        demo, panel, section, controls, t = self.build("anima.safetensors")
        self.assertTrue(controls["negative"].visible)
        self.assertTrue(controls["auto_negative"].visible)
        self.assertEqual(str(section.label), str(t("Negative prompt and seed")))
        self.assertFalse(panel.visible)
        # Switching models updates both, through their own events.
        negative_id = controls["negative"]._id
        event = next(fn for fn in demo.fns.values() if negative_id in [o._id for o in fn.outputs])
        hidden = event.fn("ideogram_4.6.safetensors")
        self.assertEqual([u["visible"] for u in hidden[:2]], [False, False])
        self.assertEqual(str(hidden[2]["label"]), str(t("Seed")))
        shown = event.fn("anima.safetensors")
        self.assertEqual([u["visible"] for u in shown[:2]], [True, True])

    def test_sampling_table_and_request_drop_cfg_for_ideogram_4_6(self):
        from ruinedfooocus.features.generation import ui_request
        from ruinedfooocus.ui import sampling_table

        settings = self.shared({}).performance_settings
        self.assertTrue(sampling_table.without_cfg(settings, "ideogram_4.6.safetensors"))
        self.assertFalse(sampling_table.without_cfg(settings, "anima.safetensors"))
        source = Path(sampling_table.__file__).read_text(encoding="utf-8")
        self.assertIn('spec["key"] not in ("cfg", "clip_skip")', source)
        shared = SimpleNamespace(performance_settings=settings)
        with patch("ruinedfooocus.app.state", shared, create=True):
            fixed = ui_request._fixed_cfg({"base_model_name": "ideogram_4.6.safetensors", "cfg": 7})
            kept = ui_request._fixed_cfg({"base_model_name": "anima.safetensors", "cfg": 7})
        self.assertEqual(fixed["cfg"], 1.0)
        self.assertEqual(kept["cfg"], 7)

    def test_sdxl_refiner_handoff_export_shows_only_for_sdxl(self):
        from ruinedfooocus.features.generation.ui_native_tensor_io import (
            refiner_handoff_available,
        )

        for features, expected in (({"sdxl": True}, True), ({"sdxl": False}, False)):
            with patch(
                "ruinedfooocus.features.image_editing.ui.checkpoint_features",
                return_value=features,
            ):
                self.assertIs(refiner_handoff_available("model.safetensors"), expected)
        self.assertTrue(refiner_handoff_available(None))


class PlainPromptTests(unittest.TestCase):
    """The 4.6 tokenizer reads SD weight syntax as literal characters, so it is unwrapped."""

    def test_weights_and_escapes_are_unwrapped_for_ideogram_4_6_only(self):
        plan = native_sampling.plan_from_recipe(recipe())
        data = {native_sampling.KEY: plan}
        text = (
            "1girl, (open hand closest to viewer:1.5), (face sharp: 1.4 ), "
            "((nested:1.2), outer:1.1), blender \\(medium\\), a sign reads (OPEN), (negative:-0.5)"
        )
        self.assertEqual(
            magic.plain_prompt(data, text),
            "1girl, open hand closest to viewer, face sharp, nested, outer, "
            "blender (medium), a sign reads (OPEN), negative",
        )
        self.assertIs(data[magic.WEIGHTS_REMOVED], True)
        clean = {native_sampling.KEY: plan}
        self.assertEqual(magic.plain_prompt(clean, "a sign reads (OPEN)"), "a sign reads (OPEN)")
        self.assertNotIn(magic.WEIGHTS_REMOVED, clean)
        # Ideogram 4 and other families parse weights in their own tokenizers.
        for other in ({}, {native_sampling.KEY: None}):
            self.assertEqual(magic.plain_prompt(other, text), text)

    def test_pipeline_strips_before_the_magic_prompt_and_encoding(self):
        from pathlib import Path

        source = (
            Path(__file__)
            .resolve()
            .parents[1]
            .joinpath("ruinedfooocus", "features", "generation", "image_pipeline.py")
            .read_text(encoding="utf-8")
        )
        strip = source.index("ideogram_magic_prompt.plain_prompt(gen_data, positive_prompt)")
        self.assertLess(strip, source.index("positive_prompt = ideogram_magic_prompt.apply("))


class MagicPromptLoraListingTests(unittest.TestCase):
    """The magic prompt LoRA is loaded by its option, never offered as a LoRA."""

    def test_magic_prompt_lora_is_not_a_user_lora(self):
        self.assertFalse(magic.user_lora(magic.FILENAME))
        self.assertFalse(magic.user_lora("sub/" + magic.FILENAME))
        self.assertTrue(magic.user_lora("my_style_lora.safetensors"))

    def test_api_refuses_it_by_name_and_does_not_list_it(self):
        from ruinedfooocus.app import api_runtime

        models = SimpleNamespace(get_names=lambda kind: [magic.FILENAME, "style.safetensors"])
        with self.assertRaises(ValueError):
            api_runtime.resolve_image_loras(
                [{"name": magic.FILENAME, "weight": 1.0}], models=models
            )
        source = Path(api_runtime.__file__).read_text(encoding="utf-8")
        self.assertIn('get_names("loras") if user_lora(name)', source)
        adapters = Path("ruinedfooocus/features/models/ui_adapters.py").read_text(encoding="utf-8")
        self.assertIn("if user_lora(name) and", adapters)
