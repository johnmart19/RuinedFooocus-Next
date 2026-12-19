"""One ComfyUI class, several models: a file gets the template of its own variant."""

import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import template_classes
from ruinedfooocus.features.generation import comfy_templates as ct

# Flux 2 dev (Mistral 24B encoder) and Klein 4B/9B (Qwen3 4B/8B) share class Flux2.
FILES = {
    "image_flux2_text_to_image": {"class": "Flux2", "file": "flux2_dev_fp8mixed.safetensors"},
    "image_flux2_klein_text_to_image": {
        "class": "Flux2",
        "file": "flux-2-klein-base-4b.safetensors",
    },
    "image_flux2_text_to_image_9b": {
        "class": "Flux2",
        "file": "flux-2-klein-base-9b-fp8.safetensors",
    },
}


class TemplateVariantTests(unittest.TestCase):
    def closest(self, name):
        with patch.object(template_classes, "load", return_value=FILES):
            return ct.closest_variant(sorted(FILES), name)

    def test_size_and_variant_words_pick_the_template(self):
        for name, expected in (
            ("flux-2-klein-base-9b_int8_convrot.safetensors", ["image_flux2_text_to_image_9b"]),
            ("flux-2-klein-9b.safetensors", ["image_flux2_text_to_image_9b"]),
            ("flux-2-klein-4b-fp8.safetensors", ["image_flux2_klein_text_to_image"]),
            ("flux2_dev_Q4_K_M.gguf", ["image_flux2_text_to_image"]),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.closest(name), expected)

    def test_a_name_that_says_nothing_keeps_every_candidate(self):
        self.assertEqual(self.closest("MyMerge_v3.safetensors"), sorted(FILES))

    def test_storage_words_do_not_count(self):
        self.assertEqual(ct._variant_words("flux2_dev_fp8mixed.safetensors"), {"flux2", "dev"})
        self.assertIn("flux2", ct._variant_words("flux-2-klein-base-9b.safetensors"))


if __name__ == "__main__":
    unittest.main()
