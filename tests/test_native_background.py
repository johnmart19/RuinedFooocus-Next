import unittest
from unittest.mock import patch

from ruinedfooocus.features.image_processing import native_background


class NativeBackgroundTests(unittest.TestCase):
    def painted_cutout(self, boxes, seen=None):
        """A girl (left) and a phone (right); the whole picture shows only the phone."""
        from PIL import Image

        size, girl, phone = (400, 200), (20, 40, 90, 180), (200, 30, 300, 190)
        whole, truth = Image.new("L", size, 0), Image.new("L", size, 0)
        whole.paste(255, phone)
        truth.paste(255, phone)
        truth.paste(255, girl)
        painted = Image.new("L", size, 0)
        for box in boxes:
            painted.paste(255, box)
        # The "picture" is its own answer: a part shows whatever stands in it.
        look = (lambda part: part) if seen is None else seen
        return native_background.keep_painted(truth, whole, painted, look)

    def test_a_painted_subject_is_kept_and_nothing_else(self):
        kept = self.painted_cutout([(35, 60, 75, 160)])
        self.assertEqual(kept.getpixel((50, 100)), 255)
        # Beyond the brush, but part of her; the phone nobody painted is gone.
        self.assertGreater(kept.getpixel((31, 100)), 200)
        self.assertEqual(kept.getpixel((250, 100)), 0)

    def test_several_painted_places_are_all_kept(self):
        kept = self.painted_cutout([(35, 60, 75, 160), (220, 60, 280, 160)])
        self.assertEqual((kept.getpixel((50, 100)), kept.getpixel((250, 100))), (255, 255))
        self.assertEqual(kept.getpixel((150, 100)), 0)

    def test_where_nothing_stands_out_the_paint_itself_counts(self):
        from PIL import Image

        kept = self.painted_cutout(
            [(320, 60, 380, 160)], seen=lambda part: Image.new("L", part.size, 0)
        )
        self.assertGreater(kept.getpixel((350, 100)), 250)
        self.assertEqual(kept.getpixel((250, 100)), 0)

    def test_a_stray_dot_changes_nothing(self):
        kept = self.painted_cutout([(5, 5, 7, 7)])
        self.assertEqual(kept.getpixel((250, 100)), 255)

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
