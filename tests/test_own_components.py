"""A text encoder or VAE of the user's own: which files fit, what the graph loads, what is refused."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.comfy.component_selection import validate_component_slots
from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.features.models import component_candidates as candidates
from ruinedfooocus.features.models import component_profiles, component_slots, image_components
from ruinedfooocus.features.models.effective_image_plan import capture_component_inventory

SDXL_VAE = {
    "encoder.conv_in.weight": (128, 3, 3, 3),
    "decoder.conv_in.weight": (512, 4, 3, 3),
    "decoder.conv_out.weight": (3, 128, 3, 3),
    "encoder.down.2.downsample.conv.weight": (512, 512, 3, 3),
    "decoder.up.3.upsample.conv.weight": (512, 512, 3, 3),
}
FLUX_VAE = {**SDXL_VAE, "decoder.conv_in.weight": (512, 16, 3, 3)}


def flux2_vae(decoder=128, **changes):
    return {
        **SDXL_VAE,
        "encoder.conv_out.weight": (64, 512, 3, 3),
        "decoder.conv_in.weight": (4 * decoder, 32, 3, 3),
        "decoder.conv_out.weight": (3, decoder, 3, 3),
        "bn.running_mean": (128,),
        "bn.running_var": (128,),
        **changes,
    }


def write(path, shapes):
    header = {
        name: {"dtype": "F16", "shape": list(shape), "data_offsets": [0, 0]}
        for name, shape in shapes.items()
    }
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)
    return path


class FilesThatFit(unittest.TestCase):
    def test_a_smaller_flux2_decoder_fits_and_other_vaes_do_not(self):
        for shapes in (flux2_vae(), flux2_vae(96)):
            kind = candidates.classify_shapes(shapes)
            self.assertEqual(candidates.compatibility("vae_flux2", kind), "compatible")
        for shapes in (SDXL_VAE, FLUX_VAE, flux2_vae(**{"encoder.conv_out.weight": (64, 9, 3, 3)})):
            kind = candidates.classify_shapes(shapes)
            self.assertEqual(candidates.compatibility("vae_flux2", kind), "incompatible")

    def test_an_unfitting_file_says_why(self):
        with tempfile.TemporaryDirectory() as folder:
            flux = write(Path(folder) / "ae.safetensors", FLUX_VAE)
            sound = write(Path(folder) / "sound.safetensors", {"decoder.model.0.bias": (4,)})
            found = candidates.inspect_local_component("vae_sdxl", flux)
            self.assertEqual(found["compatibility"], "incompatible")
            self.assertEqual(found["reason"], "It works with 16 latent channels; this model has 4.")
            found = candidates.inspect_local_component("vae_sdxl", sound)
            self.assertEqual(found["compatibility"], "incompatible")
            wan = write(
                Path(folder) / "wan2.2.safetensors",
                {
                    "decoder.middle.0.residual.0.gamma": (4, 1, 1, 1),
                    "decoder.upsamples.0.upsamples.0.residual.2.weight": (4, 4, 3, 3, 3),
                },
            )
            found = candidates.inspect_local_component("template_vae", flux, wan)
            self.assertIn("another kind of VAE (planar)", found["reason"])
            # A sound model's own part, in a slot named after its place, is not judged as one.
            like = candidates.inspect_local_component("template_vae", sound, sound)
            self.assertEqual(like["compatibility"], "compatible")

    def test_encoders_named_by_openclip_and_umt5_are_told_apart(self):
        openclip = candidates.classify_shapes({"transformer.resblocks.0.ln_1.weight": (1280,)})
        self.assertEqual(candidates.compatibility("clip_g", openclip), "compatible")
        self.assertEqual(candidates.compatibility("clip_l", openclip), "incompatible")
        umt5 = candidates.classify_shapes(
            {
                "shared.weight": (256384, 4096),
                "encoder.block.23.layer.1.DenseReluDense.wi_1.weight": (10240, 4096),
            }
        )
        self.assertEqual(candidates.compatibility("clip_t5", umt5), "incompatible")

    def test_a_workflow_file_names_its_slot(self):
        slot = component_slots.slot_for
        self.assertEqual(slot("clip", "qwen_3_8b_fp8mixed.safetensors"), "clip_qwen3_8b")
        self.assertEqual(slot("vae", "full_encoder_small_decoder.safetensors"), "vae_flux2")
        self.assertEqual(
            slot("clip", "qwen3vl_8b_int8_convrot.safetensors", ("clip_qwen_image21",)),
            "clip_qwen_image21",
        )
        # A prompt writer is not the encoder of the picture.
        self.assertFalse(
            component_slots.fills("clip_minimax_h3_image", "qwen3.5_9b_w4a8_gptq.safetensors")
        )

    def test_the_layered_model_keeps_its_vae_with_transparency(self):
        layered, plain = "qwen_image_layered_vae.safetensors", "qwen_image_vae.safetensors"
        for name in (layered, plain):
            self.assertTrue(component_slots.fills("vae_qwen_image", name))
            self.assertEqual(component_slots.slot_for("vae", name), "vae_qwen_image")
        rgba, rgb = (
            {"vae_channels": 16, "vae_layout": kind, "vae_contract_valid": True}
            for kind in ("wan21_rgba", "wan21")
        )
        fits = candidates.compatibility
        self.assertEqual(fits("vae_qwen_image", rgba, layered), "compatible")
        self.assertEqual(fits("vae_qwen_image", rgb, layered), "incompatible")
        self.assertEqual(fits("vae_qwen_image", rgb, plain), "compatible")
        self.assertEqual(fits("vae_qwen_image", rgba, plain), "incompatible")

    def test_every_automatic_file_fills_its_slot(self):
        from ruinedfooocus.features.models.resource_defaults import RESOURCE_DEFAULTS

        for key, name in RESOURCE_DEFAULTS.items():
            if key != "clip_bernini_umt5":
                self.assertTrue(component_slots.fills(key, name), (key, name))


class InventoryTests(unittest.TestCase):
    """The slots of a checkpoint and what a choice does to them."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.vae = write(self.root / "vae" / "own.safetensors", SDXL_VAE)
        write(self.root / "vae" / "ae.safetensors", FLUX_VAE)
        write(self.root / "vae" / "flux2-vae_small.safetensors", flux2_vae(96))
        for name, width in (("l", 768), ("g", 1280)):
            write(
                self.root / "clip" / f"clip_{name}.safetensors",
                {"transformer.resblocks.0.ln_1.weight": (width,)},
            )
        self.paths = SimpleNamespace(
            paths={"path_clip": [str(self.root / "clip")], "path_vae": [str(self.root / "vae")]},
            get_abspath=Path,
            DOWNLOADABLE_FILES={},
            EXTENSIONS=[".safetensors"],
        )
        self.sdxl = write(
            self.root / "checkpoints" / "mix.safetensors",
            {
                "conditioner.embedders.0.x": (1,),
                "first_stage_model.x": (1,),
                "model.diffusion_model.x": (1,),
            },
        )

    def rows(self, choices=None, family="SDXL", checkpoint=None, values=None):
        state = component_profiles.component_inventory(
            checkpoint or self.sdxl, family, values or {}, self.paths, choices
        )
        return {row["key"]: row for row in state["rows"]}, state

    def freeze(self, choices, family="SDXL", checkpoint=None, values=None):
        return component_profiles.freeze_choices(
            checkpoint or self.sdxl, family, values or {}, self.paths, choices
        )

    def test_a_vae_of_your_own_replaces_the_built_in_one(self):
        rows, state = self.rows({"vae_sdxl": "own.safetensors"})
        self.assertEqual(rows["vae_sdxl"]["status"], "Installed")
        self.assertEqual(rows["clip_l"]["status"], "Embedded in checkpoint")
        parts = {item.key: item for item in capture_component_inventory(state)}
        self.assertTrue(parts["vae_sdxl"].explicit)
        self.assertFalse(parts["clip_l"].explicit)
        self.assertEqual(
            self.freeze({"vae_sdxl": "own.safetensors"}),
            {"clip_l": None, "clip_g": None, "vae_sdxl": "own.safetensors"},
        )

    def test_a_profile_wide_file_leaves_the_built_in_part(self):
        rows, _ = self.rows(values={"vae_sdxl": "own.safetensors"})
        self.assertEqual(rows["vae_sdxl"]["status"], "Embedded in checkpoint")

    def test_built_in_encoders_are_replaced_together(self):
        rows, _ = self.rows({"clip_l": "clip_l.safetensors"})
        self.assertTrue(rows["clip_l"]["incomplete"])
        with self.assertRaisesRegex(ValueError, "choose a file for each"):
            self.freeze({"clip_l": "clip_l.safetensors"})
        both = {"clip_l": "clip_l.safetensors", "clip_g": "clip_g.safetensors"}
        self.assertEqual(self.freeze(both), {**both, "vae_sdxl": None})

    def test_what_cannot_run_is_refused_with_the_reason(self):
        for choice, words in (
            ({"vae_sdxl": "ae.safetensors"}, "16 latent channels"),
            ({"vae_sdxl": "gone.safetensors"}, "not installed"),
            ({"vae_flux2": "own.safetensors"}, "It has: clip_l, clip_g, vae_sdxl"),
            ({"nonsense": None}, "It has: clip_l, clip_g, vae_sdxl"),
        ):
            with self.subTest(choice), self.assertRaisesRegex(ValueError, words):
                self.freeze(choice)
        # An older picture lists slots as automatic that this model does not have.
        self.assertNotIn("clip_t5", self.freeze({"clip_t5": None}))

    def test_a_saved_choice_for_a_slot_that_is_gone_is_left_out(self):
        identity = component_profiles.checkpoint_identity(self.sdxl)
        saved = {
            component_profiles.PROFILE_KEY: {
                identity: {"vae_flux2": "x.safetensors", "vae_sdxl": "own.safetensors"}
            }
        }
        rows, _ = self.rows(values=saved)
        self.assertEqual(rows["vae_sdxl"]["filename"], "own.safetensors")
        self.assertEqual(self.freeze(None, values=saved)["vae_sdxl"], "own.safetensors")

    def test_flux2_klein_has_its_own_encoder_slot(self):
        klein = write(
            self.root / "diffusion_models" / "flux-2-klein-9b-kv-fp8.safetensors", {"x": (1,)}
        )
        rows, _ = self.rows({"vae_flux2": "flux2-vae_small.safetensors"}, "Flux2", klein)
        self.assertEqual(list(rows), ["clip_qwen3_8b", "vae_flux2"])
        self.assertTrue(rows["vae_flux2"]["override"])
        self.assertEqual(rows["vae_flux2"]["filename"], "flux2-vae_small.safetensors")
        frozen = self.freeze({"vae_flux2": "flux2-vae_small.safetensors"}, "Flux2", klein)
        self.assertEqual(frozen["vae_flux2"], "flux2-vae_small.safetensors")
        with self.assertRaisesRegex(ValueError, "It has: clip_qwen3_8b, vae_flux2"):
            self.freeze({"clip_mistral3": "x.safetensors"}, "Flux2", klein)

    def test_the_list_offers_each_file_once(self):
        write(self.root / "vae" / "images" / "more.safetensors", SDXL_VAE)
        self.paths.paths["path_vae"].append(str(self.root / "vae" / "images"))
        names = [
            item["name"]
            for item in candidates.installed_candidates("vae_sdxl", self.paths)
            if item["compatibility"] == "compatible"
        ]
        self.assertEqual(sorted(names), ["images/more.safetensors", "own.safetensors"])

    def test_a_model_without_parts_says_so(self):
        with self.assertRaisesRegex(ValueError, "no text encoder or VAE to choose"):
            validate_component_slots({"vae_flux": "x"}, ())

    def test_family_slots_can_all_be_chosen(self):
        for family, slots in image_components.IMAGE_COMPONENTS.items():
            for key in (*slots["clip_names"], slots["vae_name"]):
                if key != "pixel_space":
                    self.assertTrue(component_slots.is_slot_name(key), (family, key))


class GraphTests(unittest.TestCase):
    """The loaders a choice reaches."""

    def setUp(self):
        relative = patch.object(ct, "_relative", side_effect=lambda path, folder: Path(path).name)
        relative.start()
        self.addCleanup(relative.stop)

    def test_each_file_goes_to_its_own_loader_input(self):
        prompt = {
            "clip": {
                "class_type": "DualCLIPLoader",
                "inputs": {
                    "clip_name1": "clip_l.safetensors",
                    "clip_name2": "t5xxl_fp16.safetensors",
                    "type": "flux",
                },
            }
        }
        self.assertEqual(
            ct._use_own_components(prompt, "clip", [("clip_t5", "/te/my-t5.gguf", "")]), []
        )
        self.assertEqual(prompt["clip"]["class_type"], "DualCLIPLoaderGGUF")
        self.assertEqual(
            prompt["clip"]["inputs"],
            {"clip_name1": "clip_l.safetensors", "clip_name2": "my-t5.gguf", "type": "flux"},
        )

    def test_the_prompt_writer_keeps_its_file(self):
        def loader(name):
            return {"class_type": "CLIPLoader", "inputs": {"clip_name": name, "type": "minimax"}}

        prompt = {
            "30": loader("qwen3vl_32b_minimax_h3_int8_convrot.safetensors"),
            "35": loader("qwen3.5_9b_w4a8_gptq.safetensors"),
        }
        parts = [("clip_minimax_h3_image", "/te/mine.safetensors", "")]
        self.assertEqual(ct._use_own_components(prompt, "clip", parts), [])
        self.assertEqual(prompt["30"]["inputs"]["clip_name"], "mine.safetensors")
        self.assertEqual(prompt["35"]["inputs"]["clip_name"], "qwen3.5_9b_w4a8_gptq.safetensors")

    def checkpoint_graph(self):
        return {
            "15": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "mix"}},
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["15", 1], "text": "x"}},
            "in": {"class_type": "VAEEncode", "inputs": {"vae": ["15", 2]}},
            "out": {"class_type": "VAEDecode", "inputs": {"vae": ["15", 2]}},
        }

    def test_a_checkpoint_graph_gets_a_loader_for_every_use(self):
        prompt = self.checkpoint_graph()
        left = ct._use_own_components(prompt, "vae", [("vae_sdxl", "/vae/fix.safetensors", "")])
        ct._replace_checkpoint_part(prompt, "15", "vae", left)
        self.assertEqual(prompt["rf:own-vae"]["inputs"], {"vae_name": "fix.safetensors"})
        for key in ("in", "out"):
            self.assertEqual(prompt[key]["inputs"]["vae"], ["rf:own-vae", 0])
        parts = [("clip_g", "/te/g.safetensors", ""), ("clip_l", "/te/l.safetensors", "")]
        left = ct._use_own_components(prompt, "clip", parts)
        ct._replace_checkpoint_part(prompt, "15", "clip", left)
        self.assertEqual(
            prompt["rf:own-clip"],
            {
                "class_type": "DualCLIPLoader",
                "inputs": {
                    "clip_name1": "l.safetensors",
                    "clip_name2": "g.safetensors",
                    "type": "sdxl",
                },
            },
        )
        self.assertEqual(ct._clip_source(prompt), ["rf:own-clip", 0])  # LoRAs patch this one.

    def test_a_choice_the_workflow_has_no_place_for_is_not_ignored(self):
        prompt = self.checkpoint_graph()
        prompt["15"]["class_type"] = "UNETLoader"
        with self.assertRaisesRegex(ValueError, "does not load the part you chose"):
            ct._replace_checkpoint_part(prompt, "15", "vae", [("vae_sdxl", "x", False)])

    def test_a_choice_comes_before_an_automatic_part(self):
        def part(key, path, explicit):
            return SimpleNamespace(
                key=key, category="clip", path=path, active=True, embedded=False, explicit=explicit
            )

        plan = SimpleNamespace(
            components=[part("clip_l", "/te/l", False), part("clip_t5", "/te/t5", True)]
        )
        choice = ct._components(plan)["clip"]
        self.assertTrue(choice.explicit)
        self.assertEqual(choice.parts, (("clip_t5", "/te/t5", ""),))


if __name__ == "__main__":
    unittest.main()
