"""Ideogram 4.6: recipe, schedule, guider, model gate, catalogue and template options."""

import json
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ruinedfooocus.core.paths import resource_path
from ruinedfooocus.features.generation import comfy_templates, native_sampling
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


class TemplateOptionMappingTests(unittest.TestCase):
    def test_legacy_fields_become_the_templates_options(self):
        options = comfy_templates.legacy_options(
            {
                "ideogram_magic_prompt": True,
                "ideogram_snapback_blur": 4.0,
                "ideogram_snapback_shade_match": False,
            }
        )
        self.assertEqual(
            options,
            {
                "magic prompt": True,
                "Ideogram 4.6 Snapback: blur": 4.0,
                "Ideogram 4.6 Snapback: shade match": False,
            },
        )

    def test_snapback_off_restores_no_pixels(self):
        options = comfy_templates.legacy_options({"ideogram_snapback_enabled": False})
        self.assertEqual(options, {"Ideogram 4.6 Snapback: change threshold": 0})


class PromptWeightTests(unittest.TestCase):
    def test_weights_and_escapes_are_unwrapped_and_plain_parentheses_stay(self):
        from ruinedfooocus.features.prompting.prompt_weights import strip_weights

        self.assertEqual(
            strip_weights(r"a ((red:1.2) hat:1.5), sign \(OPEN\) (CLOSED)"),
            "a red hat, sign (OPEN) (CLOSED)",
        )

    def test_magic_prompt_lora_is_not_a_user_lora(self):
        from ruinedfooocus.features.prompting.prompt_weights import user_lora

        self.assertFalse(user_lora("x/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"))
        self.assertTrue(user_lora("anima-turbo-lora-v0.2.safetensors"))


if __name__ == "__main__":
    unittest.main()
