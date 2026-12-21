"""Model Library layer matching, finished-download reuse, cache leftovers, console."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ruinedfooocus.core import cache_maintenance, hub_download
from ruinedfooocus.features.models import model_library
from ruinedfooocus.server import console_buffer


class LayerFamilyTests(unittest.TestCase):
    def test_a_lora_without_a_named_base_takes_the_family_its_layers_fit(self):
        models = [
            {"path": "/m/sdxl.safetensors", "family": "SDXL"},
            {"path": "/m/qwen.safetensors", "family": "QwenImage"},
        ]
        with patch(
            "ruinedfooocus.features.models.lora_compat.layer_fit",
            side_effect=lambda checkpoint, lora: checkpoint == "/m/qwen.safetensors",
        ):
            found = model_library._layer_family({"path": "/l/lightning.safetensors"}, models)
        self.assertEqual(found, model_library.lineage("QwenImage"))


class FinishedDownloadTests(unittest.TestCase):
    def test_a_finished_file_is_reused_and_stale_ones_removed(self):
        data = b"model bytes"
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as folder:
            staging = Path(folder)
            good = staging / "hub-http-a.complete"
            good.write_bytes(data)
            stale = staging / "hub-http-b.complete"
            stale.write_bytes(b"other bytes")
            found = hub_download._finished_download(staging, len(data), digest, None)
            self.assertEqual(found, good)
            self.assertFalse(stale.exists())

    def test_a_finished_file_with_the_wrong_hash_is_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            staging = Path(folder)
            bad = staging / "hub-http-a.complete"
            bad.write_bytes(b"12345")
            self.assertIsNone(hub_download._finished_download(staging, 5, "0" * 64, None))
            self.assertFalse(bad.exists())

    def test_cache_cleanup_lists_leftover_finished_files(self):
        with tempfile.TemporaryDirectory() as folder:
            staging = Path(folder) / ("a" * 64)
            staging.mkdir()
            (staging / "hub-http-x.complete").write_bytes(b"1")
            (staging / "hub-http.part").write_bytes(b"1")
            names = sorted(p.name for p in cache_maintenance._retained_parts(Path(folder)))
            self.assertEqual(names, ["hub-http-x.complete", "hub-http.part"])


class ConsoleBufferTests(unittest.TestCase):
    def test_lines_are_numbered_and_progress_redraws_keep_the_last(self):
        start = console_buffer.lines_after()["last"]
        tee = console_buffer._Tee(io.StringIO())
        tee.write("loading model\nstep 1/30\rstep 30/30\n partial")
        result = console_buffer.lines_after(start)
        self.assertEqual(result["lines"], ["loading model", "step 30/30"])
        self.assertEqual(console_buffer.lines_after(result["last"])["lines"], [])


if __name__ == "__main__":
    unittest.main()


class LinkLayerFamilyTests(unittest.TestCase):
    def test_every_unnamed_lora_is_matched_against_all_installed_models(self):
        items = [
            {
                "kind": "checkpoints",
                "name": "qwen.safetensors",
                "path": "/m/qwen",
                "family": "QwenImage",
            },
            {
                "kind": "checkpoints",
                "name": "sdxl.safetensors",
                "path": "/m/sdxl",
                "family": "SDXL",
            },
            {"kind": "loras", "name": "a.safetensors", "path": "/l/a", "family": "SDXL"},
            {"kind": "loras", "name": "b.safetensors", "path": "/l/b", "family": None},
        ]
        for item in items:
            item.update(uses=[], used_by=[], missing=[], reasons=[], status="ready")
        with (
            patch.object(model_library, "_template_parts", return_value=([], [])),
            patch.object(model_library, "_training_family", return_value=None),
            patch.object(model_library, "_missing_components", return_value=None),
            patch.object(model_library, "_family_retired", return_value=False),
            patch(
                "ruinedfooocus.features.models.lora_compat.layer_fit",
                side_effect=lambda checkpoint, lora: checkpoint == "/m/qwen",
            ),
        ):
            model_library._link(items)
        self.assertEqual(items[3]["compatible"], ["qwen.safetensors"])
