import unittest
from unittest.mock import patch

from ruinedfooocus.features.image_processing import native_background


class NativeBackgroundTests(unittest.TestCase):
    def test_hardware_selection_only_updates_background_removal(self):
        from types import SimpleNamespace

        from ruinedfooocus.server.routes import system

        settings = SimpleNamespace(
            default_settings={"cpu_everywhere": False}, save_settings=lambda: None
        )
        with (
            patch("ruinedfooocus.app.state.settings", settings, create=True),
            patch.object(system, "_hardware_payload", return_value={}),
        ):
            system.select_hardware_target(SimpleNamespace(target_id="rembg:cpu"))
            self.assertEqual(
                settings.default_settings, {"cpu_everywhere": False, "rembg_backend": "cpu"}
            )
            system.select_hardware_target(SimpleNamespace(target_id="rembg:auto"))
            self.assertEqual(settings.default_settings["rembg_backend"], "auto")

    def test_detects_both_formats_from_tensors(self):
        for key, name in (
            ("bb.layers.1.blocks.0.attn.relative_position_index", "BiRefNet"),
            ("decoder.pyramid_necks.0.weight", "BiRefNet v2"),
        ):
            with (
                self.subTest(name=name),
                patch.object(
                    native_background, "cached_safetensors_header", return_value={key: {}}
                ),
            ):
                self.assertEqual(native_background.validate_model("local.safetensors"), name)

    def test_name_cannot_turn_an_unrelated_weight_file_into_background_removal(self):
        with (
            patch.object(native_background, "cached_safetensors_header", return_value={}),
            self.assertRaises(ValueError),
        ):
            native_background.validate_model("birefnet-v2.safetensors")
