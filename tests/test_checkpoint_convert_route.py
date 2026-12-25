"""Models -> Convert: the route makes a reduced copy beside the checkpoint."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from fastapi import FastAPI
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

import ruinedfooocus.app.state as shared
from ruinedfooocus.server.auth import require_owner_mode
from ruinedfooocus.server.routes import models as models_route


class CheckpointConvertRouteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.folder = root / "checkpoints"
        self.cache = root / "cache" / "checkpoints"
        self.folder.mkdir()
        self.cache.mkdir(parents=True)
        self.source = self.folder / "tiny.safetensors"
        save_file({"weight": np.linspace(-1, 1, 4096, dtype=np.float32)}, str(self.source))
        (self.cache / "tiny.json").write_text(json.dumps({"baseModel": "SDXL 1.0"}))
        self.updated = []
        self.models = SimpleNamespace(
            get_file=lambda kind, name: self.source if name == "tiny.safetensors" else None,
            cache_paths={"checkpoints": self.cache},
            model_dirs={"checkpoints": [self.folder]},
            update_all_models=lambda: self.updated.append(True),
        )
        app = FastAPI()
        app.include_router(models_route.router)
        app.dependency_overrides[require_owner_mode] = lambda: "owner"
        self.client = TestClient(app)

    def tearDown(self):
        self.temp.cleanup()

    def convert(self, name, dtype):
        with mock.patch.object(shared, "models", self.models, create=True):
            return self.client.post(
                f"/api/v1/models/checkpoints/{name}/convert", json={"target_dtype": dtype}
            )

    def test_fp16_copy_is_written_with_the_source_record(self):
        reply = self.convert("tiny.safetensors", "fp16")
        self.assertEqual(reply.status_code, 200, reply.text)
        self.assertEqual(reply.json()["filename"], "tiny.fp16.safetensors")
        self.assertTrue((self.folder / "tiny.fp16.safetensors").is_file())
        record = json.loads((self.cache / "tiny.fp16.json").read_text(encoding="utf-8"))
        self.assertEqual(record["baseModel"], "SDXL 1.0")
        self.assertEqual(self.updated, [True])

    def test_a_copy_in_a_subfolder_keeps_its_record(self):
        from ruinedfooocus.core.model_cache import model_cache_file

        inner = self.folder / "sub"
        inner.mkdir()
        source = inner / "tiny.safetensors"
        source.write_bytes(self.source.read_bytes())
        record = model_cache_file(self.models, "checkpoints", source, source=source)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.with_suffix(".json").write_text(json.dumps({"baseModel": "Pony"}))
        self.models.get_file = lambda kind, name: source
        reply = self.convert("sub/tiny.safetensors", "fp16")
        self.assertEqual(reply.status_code, 200, reply.text)
        copy = inner / "tiny.fp16.safetensors"
        kept = model_cache_file(self.models, "checkpoints", copy, source=copy)
        saved = json.loads(kept.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(saved["baseModel"], "Pony")

    def test_an_unknown_type_makes_no_copy(self):
        self.assertEqual(self.convert("tiny.safetensors", "int4").status_code, 400)
        self.assertEqual(list(self.folder.iterdir()), [self.source])

    def test_no_copy_reports_why(self):
        self.convert("tiny.safetensors", "fp16")
        reduced = self.folder / "tiny.fp16.safetensors"
        self.models.get_file = lambda kind, name: reduced
        reply = self.convert("tiny.fp16.safetensors", "fp16")
        self.assertEqual(reply.status_code, 400)
        self.assertIn("No FP32 tensors", reply.json()["detail"])

    def test_unknown_checkpoint_is_404(self):
        self.assertEqual(self.convert("missing.safetensors", "bf16").status_code, 404)


if __name__ == "__main__":
    unittest.main()
