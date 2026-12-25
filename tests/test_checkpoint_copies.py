"""Smaller copies of a checkpoint: what is in them, and what RF records about them."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from ruinedfooocus.features.models import checkpoint_tools, gpu_optimizer


class CopyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.cache = self.root / "cache"
        self.source = self.root / "model.safetensors"
        self.block = "blocks.0.attn.weight"
        generator = torch.Generator().manual_seed(1)
        self.weights = {
            self.block: torch.randn(1024, 1024, generator=generator),
            "norm.weight": torch.ones(4),
        }
        save_file(self.weights, str(self.source))

    def info(self):
        """The record of the source, as the model scan writes it."""
        return {
            "id": 7,
            "name": "v1",
            "baseModel": "Anima",
            "_rf_local_sha256": "A" * 64,
            "_rf_file_signature": [str(self.source), 1, 2, 3],
            "_rf_verified_native_source": {"artifact": "x"},
        }

    def record(self, result):
        path = (self.cache / Path(result["path"]).name).with_suffix(".json")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_a_copy_keeps_the_name_but_not_the_identity_of_its_source(self):
        # The record was thrown away with the source's signature in it: the copy lost its
        # name, picture and base model.
        for create, suffix in (
            (checkpoint_tools.create_bf16_copy, ".bf16"),
            (checkpoint_tools.create_fp16_copy, ".fp16"),
            (gpu_optimizer.create_fp8_copy, ".fp8"),
            (gpu_optimizer.create_int8_copy, ".int8"),
        ):
            with self.subTest(suffix):
                result = create(self.source, self.cache, model_info=self.info())
                self.assertEqual(result["path"].name, f"model{suffix}.safetensors")
                record = self.record(result)
                self.assertEqual((record["id"], record["baseModel"]), (7, "Anima"))
                self.assertFalse({"_rf_file_signature", "_rf_verified_native_source"} & set(record))
                digest = checkpoint_tools.check_weights(result["path"])["sha256"].upper()
                self.assertEqual(record["_rf_local_sha256"], digest)
                self.assertEqual(record["rf_source"]["name"], "model.safetensors")

    def test_the_fp8_copy_gives_the_weights_back(self):
        result = gpu_optimizer.create_fp8_copy(self.source, self.cache)
        copy = load_file(str(result["path"]))
        scale = copy["blocks.0.attn.weight_scale"]
        self.assertEqual((copy[self.block].dtype, scale.shape), (torch.float8_e4m3fn, ()))
        back = copy[self.block].float() * scale
        self.assertLess((back - self.weights[self.block]).abs().max().item(), 0.2)
        self.assertTrue(torch.equal(copy["norm.weight"], self.weights["norm.weight"]))
        self.assertEqual(
            json.loads(bytes(copy["blocks.0.attn.comfy_quant"].tolist())),
            {"format": "float8_e4m3fn"},
        )

    def test_a_copy_that_is_there_is_not_replaced(self):
        first = checkpoint_tools.create_bf16_copy(self.source, self.cache)
        before = first["path"].read_bytes()
        with self.assertRaises(FileExistsError):
            checkpoint_tools.create_bf16_copy(self.source, self.cache)
        self.assertEqual(first["path"].read_bytes(), before)

    def test_nothing_stays_when_the_copy_cannot_be_published(self):
        with (
            patch.object(checkpoint_tools, "publish", side_effect=[None, OSError("full")]),
            patch.object(Path, "unlink", autospec=True) as unlink,
            self.assertRaises(OSError),
        ):
            checkpoint_tools.publish_copy(
                self.source,
                (self.root / "c.safetensors", self.root / "c.json", None),
                self.root,
                self.source,
                ("a", "b"),
                {},
                None,
            )
        self.assertEqual([call.args[0].name for call in unlink.call_args_list], ["c.json"])


if __name__ == "__main__":
    unittest.main()
