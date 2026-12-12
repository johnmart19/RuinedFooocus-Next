"""Large text encoders leave the GPU after encoding; the choice is a saved setting."""

from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

from ruinedfooocus.core.settings_schema import COMPUTE_CHOICES
from ruinedfooocus.backends.comfy.image_compute import ADVANCED_CONTROLS
from ruinedfooocus.features.generation import text_encoder_residency as residency

GIB = 2**30


def clip(size):
    return SimpleNamespace(patcher=SimpleNamespace(model_size=lambda: size))


class TextEncoderResidencyTests(unittest.TestCase):
    def test_choices_are_a_saved_compute_setting_shown_in_advanced_compute(self):
        self.assertEqual(COMPUTE_CHOICES[residency.KEY], residency.CHOICES)
        self.assertIn(residency.KEY, {key for key, _, _ in ADVANCED_CONTROLS})

    def test_auto_offloads_only_large_encoders(self):
        self.assertTrue(residency.should_offload(9.9 * GIB, "Auto"))
        self.assertTrue(residency.should_offload(8 * GIB, "Auto"))
        self.assertFalse(residency.should_offload(1.6 * GIB, "Auto"))
        self.assertTrue(residency.should_offload(1 * GIB, "Offload after encoding"))
        self.assertFalse(residency.should_offload(20 * GIB, "Keep on GPU"))

    def test_release_unloads_the_encoder_and_its_clones(self):
        memory = SimpleNamespace(unload_model_and_clones=Mock(), soft_empty_cache=Mock())
        modules = {
            "comfy": SimpleNamespace(model_management=memory),
            "comfy.model_management": memory,
        }
        large = clip(int(9.9 * GIB))
        with patch.dict(sys.modules, modules):
            self.assertEqual(residency.release_after_encoding(large, "Auto"), int(9.9 * GIB))
            memory.unload_model_and_clones.assert_called_once_with(large.patcher)
            memory.soft_empty_cache.assert_called_once_with()
            self.assertEqual(residency.release_after_encoding(clip(GIB), "Auto"), 0)
            self.assertEqual(residency.release_after_encoding(large, "Keep on GPU"), 0)
            self.assertEqual(residency.release_after_encoding(SimpleNamespace(), "Auto"), 0)
        self.assertEqual(memory.unload_model_and_clones.call_count, 1)

    def test_saved_setting_falls_back_to_auto(self):
        for saved, expected in (("Keep on GPU", "Keep on GPU"), ("bogus", "Auto"), (None, "Auto")):
            state = SimpleNamespace(
                settings=SimpleNamespace(default_settings={residency.KEY: saved})
            )
            with (
                self.subTest(saved=saved),
                patch.dict(sys.modules, {"ruinedfooocus.app.state": state}),
            ):
                with patch("ruinedfooocus.app.state", state, create=True):
                    self.assertEqual(residency.setting(), expected)


class AttentionAvailabilityTests(unittest.TestCase):
    def test_missing_optional_attention_packages_are_reported_without_gpu_work(self):
        from ruinedfooocus.backends.comfy import image_compute

        present = {"comfy_kitchen"}
        with patch(
            "importlib.util.find_spec",
            side_effect=lambda name: object() if name in present else None,
        ):
            self.assertEqual(image_compute.missing_attention_backends(), ["Flash", "Sage"])
        self.assertTrue(
            set(image_compute.ATTENTION_PACKAGES) <= set(COMPUTE_CHOICES["image_attention"])
        )
        self.assertEqual(
            set(image_compute.MISSING_ATTENTION_TEXT), set(image_compute.ATTENTION_PACKAGES)
        )


if __name__ == "__main__":
    unittest.main()
