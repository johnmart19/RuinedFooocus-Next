"""A1111-style text (Civitai, Forge, ComfyUI exports) becomes a reusable setup."""

import tempfile
from pathlib import Path
import unittest

from test_gallery_actions import Models
from ruinedfooocus.features.gallery.actions import resolve_resource, resolve_setup
from ruinedfooocus.features.gallery.generation_parameters import parse_generation_text
from ruinedfooocus.features.gallery.image_metadata import read_metadata

# Shape of the parameters text Civitai embeds in its PNGs (shortened prompt).
CIVITAI = """masterpiece, best quality, score_9, year 2025,
safe, 1girl, solo,
tight medium upper-body view, (open hand closest to viewer:1.5), foliage,

Negative prompt: cleavage, extra arms, worst quality,
low quality, censor
Steps: 30, Sampler: Euler A, CFG scale: 5, Global Seed: 101724454, Seed: 4203044058, Size: 960x1680, Model hash: cc10cba207, Model: NovaAnimeAMV8029B"""


class GenerationParameterTests(unittest.TestCase):
    def test_civitai_text_maps_every_reproducible_field(self):
        data = parse_generation_text(CIVITAI)
        self.assertTrue(data["prompt"].startswith("masterpiece, best quality"))
        self.assertTrue(data["prompt"].endswith("foliage,"))
        self.assertIn("(open hand closest to viewer:1.5)", data["prompt"])
        self.assertEqual(
            data["negative"], "cleavage, extra arms, worst quality,\nlow quality, censor"
        )
        self.assertEqual(
            {key: data[key] for key in ("steps", "cfg", "seed", "width", "height")},
            {"steps": 30, "cfg": 5.0, "seed": 4203044058, "width": 960, "height": 1680},
        )
        self.assertEqual((data["sampler_name"], data["scheduler"]), ("euler_ancestral", "normal"))
        self.assertEqual(data["base_model_name"], "NovaAnimeAMV8029B")
        self.assertEqual(data["base_model_hash"], "cc10cba207")
        # "Global Seed" is not the image seed.
        self.assertNotIn("global seed", data)
        self.assertEqual(read_metadata(CIVITAI)["seed"], 4203044058)

    def test_samplers_schedulers_quotes_and_non_parameter_text(self):
        text = 'a cat\nSteps: 20, Sampler: DPM++ 2M Karras, CFG scale: 7.5, Seed: 1, Size: 512x768, Lora hashes: "a: 1, b: 2", Clip skip: 2'
        data = parse_generation_text(text)
        self.assertEqual((data["sampler_name"], data["scheduler"]), ("dpmpp_2m", "karras"))
        self.assertEqual((data["clip_skip"], data["negative"]), (2, ""))
        scheduled = parse_generation_text(
            "a cat\nSteps: 20, Sampler: DPM++ 2M, Schedule type: Exponential, Seed: 3"
        )
        self.assertEqual(scheduled["scheduler"], "exponential")
        for value in ("just a prompt", '{"prompt": "json"}', "Steps: many", None, 12):
            with self.subTest(value=value):
                self.assertIsNone(parse_generation_text(value))

    def test_model_stem_and_autov2_hash_resolve_the_installed_file(self):
        with tempfile.TemporaryDirectory() as folder:
            models = Models(Path(folder))
            digest = "cc10cba2072f9d14104dba715bcf273456cae31e0930cb84bd4e1a9fac045051"
            models.files["checkpoints"]["NovaAnimeAMV8029B.safetensors"] = digest
            (Path(folder) / "NovaAnimeAMV8029B.safetensors").write_bytes(b"inert fixture")
            found = resolve_resource(models, "checkpoints", "NovaAnimeAMV8029B", "cc10cba207")
            self.assertEqual(found, "NovaAnimeAMV8029B.safetensors")
            with self.assertRaisesRegex(ValueError, "Cannot uniquely match"):
                resolve_resource(models, "checkpoints", "NovaAnimeAMV8029B", "0000000000")
            metadata, checkpoint, loras = resolve_setup(CIVITAI, models)
            self.assertEqual((checkpoint, loras), ("NovaAnimeAMV8029B.safetensors", []))
            self.assertEqual(metadata["steps"], 30)


if __name__ == "__main__":
    unittest.main()
