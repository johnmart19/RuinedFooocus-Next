"""Upscaling a picture with transparency keeps it."""

import unittest


class UpscaleAlphaTests(unittest.TestCase):
    def test_alpha_is_scaled_to_the_upscaled_size(self):
        import torch

        from ruinedfooocus.features.image_processing.alpha_scale import scaled_alpha

        alpha = torch.zeros(1, 4, 4, 1)
        alpha[:, 1:3, 1:3, :] = 1.0  # an opaque square in a transparent frame
        decoded = torch.rand(1, 8, 8, 3)
        scaled = scaled_alpha(alpha, decoded)
        self.assertEqual(tuple(scaled.shape), (1, 8, 8, 1))
        self.assertGreaterEqual(float(scaled.min()), 0.0)
        self.assertLessEqual(float(scaled.max()), 1.0)
        self.assertGreater(float(scaled[0, 4, 4, 0]), 0.9)  # the centre stays opaque
        self.assertLess(float(scaled[0, 0, 0, 0]), 0.1)  # the corner stays clear
        merged = torch.cat([decoded, scaled], dim=-1)
        self.assertEqual(merged.shape[-1], 4)


class RefusedEditorResultTests(unittest.TestCase):
    def test_a_refused_result_is_removed_from_the_outputs(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import patch

        import ruinedfooocus.app.state as shared
        from ruinedfooocus.features.gallery import editor_outputs

        with tempfile.TemporaryDirectory() as temp:
            outputs = Path(temp) / "outputs"
            outputs.mkdir()
            written = outputs / "refused.png"
            written.write_bytes(b"png")
            elsewhere = Path(temp) / "source.png"
            elsewhere.write_bytes(b"png")
            manager = SimpleNamespace(model_paths={"temp_outputs_path": str(outputs)})
            with patch.object(shared, "path_manager", manager, create=True):
                editor_outputs.remove_unpublished_outputs([str(written), str(elsewhere)])
            self.assertFalse(written.exists())
            self.assertTrue(elsewhere.exists())  # never a file outside the outputs


if __name__ == "__main__":
    unittest.main()
