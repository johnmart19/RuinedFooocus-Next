"""One ComfyUI class, several models: a file gets the template of its own variant."""

from pathlib import Path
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

    def edits(self, model):
        """(edit workflow, the file it insists on) for a Klein or Dev model."""
        rows = FILES | {
            "edit_dev": {"class": "Flux2", "file": "flux2_dev_fp8mixed.safetensors"},
            "edit_4b_base": {"class": "Flux2", "file": "flux-2-klein-base-4b-fp8.safetensors"},
            "edit_4b_quick": {"class": "Flux2", "file": "flux-2-klein-4b-fp8.safetensors"},
            "edit_9b_kv": {"class": "Flux2", "file": "flux-2-klein-9b-kv-fp8.safetensors"},
        }
        tags = {t: ["Image Edit" if t.startswith("edit") else "Text to Image"] for t in rows}
        index = {t: {"tags": tag, "usage": 900 * (t == "edit_dev")} for t, tag in tags.items()}
        with (
            patch.object(template_classes, "load", return_value=rows),
            patch.object(template_classes, "templates_for", return_value=list(rows)),
            patch.object(ct, "template_index", return_value=index),
            patch.object(ct, "_resolve", side_effect=Path),
            patch.object(ct, "native_class", return_value="Flux2"),
            patch.object(ct, "image_loaders", return_value=["1"]),
            patch.object(ct, "_names_file", side_effect=lambda t, name: rows[t]["file"] == name),
        ):
            template = ct.edit_template_for(model)
            return template, ct.own_model(template, model)

    def test_a_copy_under_another_name_edits_with_its_own_workflow_and_file(self):
        for name, expected in (
            ("flux-2-klein-4b_learned_int8mixed_tensorwise.safetensors", "edit_4b_quick"),
            ("flux-2-klein-base-4b.safetensors", "edit_4b_base"),
            ("flux-2-klein-4b-fp8.safetensors", "edit_4b_quick"),
            ("flux2_dev_Q4_K_M.gguf", "edit_dev"),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.edits(name), (expected, None))

    def test_a_name_that_says_nothing_keeps_every_candidate(self):
        self.assertEqual(self.closest("MyMerge_v3.safetensors"), sorted(FILES))

    def test_storage_words_do_not_count(self):
        self.assertEqual(ct._variant_words("flux2_dev_fp8mixed.safetensors"), {"flux2", "dev"})
        self.assertIn("flux2", ct._variant_words("flux-2-klein-base-9b.safetensors"))


if __name__ == "__main__":
    unittest.main()
