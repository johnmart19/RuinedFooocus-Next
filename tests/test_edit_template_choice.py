"""An edit uses the template made for its own model file, not one of its class."""

import unittest
from pathlib import Path
from unittest.mock import patch


class EditTemplateChoiceTests(unittest.TestCase):
    def test_the_template_naming_the_file_wins_over_a_more_used_one(self):
        from ruinedfooocus.backends.comfy import template_classes
        from ruinedfooocus.features.generation import comfy_templates as c

        index = {
            "image_flux2_dev_edit": {"tags": ["Image Edit"], "usage": 900},
            "image_flux2_klein_9b_kv_image_edit": {"tags": ["Image Edit"], "usage": 10},
            "image_flux2_t2i": {"tags": ["Text to Image"], "usage": 5000},
        }
        documents = {
            "image_flux2_dev_edit": {"nodes": [{"widgets_values": ["flux2_dev_fp8mixed.safetensors"]}]},
            "image_flux2_klein_9b_kv_image_edit": {
                "nodes": [{"widgets_values": ["flux-2-klein-9b-kv-fp8.safetensors"]}]
            },
        }  # fmt: skip
        with (
            patch.object(c, "_resolve", side_effect=Path),
            patch.object(c, "native_class", return_value="Flux2"),
            patch.object(template_classes, "templates_for", return_value=list(index)),
            patch.object(c, "template_index", return_value=index),
            # Klein KV's own template takes two images; one source still chooses it.
            patch.object(
                c,
                "image_loaders",
                side_effect=lambda t: ["1", "2"] if "klein" in t else ["1"],
            ),
            patch.object(c, "template_document", side_effect=lambda t: documents.get(t, {})),
        ):
            self.assertEqual(
                c.edit_template_for("flux-2-klein-9b-kv-fp8.safetensors"),
                "image_flux2_klein_9b_kv_image_edit",
            )
            # A file no template names: the most used edit template of its class.
            self.assertEqual(
                c.edit_template_for("my_flux2_finetune.safetensors"), "image_flux2_dev_edit"
            )

    def test_a_workflow_is_read_once_for_a_file(self):
        from ruinedfooocus.features.generation import comfy_templates as c

        read = {"nodes": [{"widgets_values": ["Read-Once.safetensors"]}]}
        with patch.object(c, "template_document", return_value=read) as document:
            for _ in range(3):
                self.assertTrue(c._names_file("read_once", "read-once.safetensors"))
        self.assertEqual(document.call_count, 1)

    def test_one_picture_does_not_get_a_workflow_for_two(self):
        # MiniMax H3's plain edit takes one picture, its character swap two.
        from ruinedfooocus.backends.comfy import template_classes
        from ruinedfooocus.features.generation import comfy_templates as c

        index = {
            "edit": {"tags": ["Image Edit"], "usage": 20},
            "character_swap": {"tags": ["Image Edit"], "usage": 90},
        }
        with (
            patch.object(c, "_resolve", side_effect=Path),
            patch.object(c, "native_class", return_value="MiniMaxH3"),
            patch.object(template_classes, "templates_for", return_value=list(index)),
            patch.object(c, "template_index", return_value=index),
            patch.object(c, "image_loaders", side_effect=lambda t: "1" if t == "edit" else "12"),
            patch.object(c, "template_document", return_value={"file": "h3.safetensors"}),
        ):
            self.assertEqual(c.edit_template_for("h3.safetensors"), "edit")
            self.assertEqual(c.edit_template_for("h3.safetensors", 2), "character_swap")


if __name__ == "__main__":
    unittest.main()


class FastOptionTests(unittest.TestCase):
    def test_a_speed_switch_is_turned_on_unless_the_user_chose_it(self):
        from ruinedfooocus.features.generation import comfy_templates as c

        found = [
            {"name": "Enable 4steps LoRA", "label": "Enable 4steps LoRA", "kind": "BOOLEAN", "default": False},
            {"name": "Turbo mode", "label": "Turbo mode", "kind": "BOOLEAN", "default": False},
            {"name": "Prompt enhance", "label": "Prompt enhance", "kind": "BOOLEAN", "default": False},
            {"name": "Steps", "label": "Steps", "kind": "INT", "default": 20},
        ]  # fmt: skip
        with patch.object(c, "options", return_value=found):
            self.assertEqual(c.fast_options("t"), {"Enable 4steps LoRA": True, "Turbo mode": True})
            self.assertEqual(
                c.fast_options("t", {"turbo mode": False}), {"Enable 4steps LoRA": True}
            )
