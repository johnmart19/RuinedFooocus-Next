"""The bundled model metadata loads: every shard matches the digest the index records."""

import json
from pathlib import Path
import unittest

from ruinedfooocus.features.models.model_registry import metadata_digest

ROOT = Path(__file__).resolve().parents[1] / "ruinedfooocus" / "resources" / "model_metadata"


class ModelMetadataTests(unittest.TestCase):
    def test_every_shard_matches_its_recorded_digest(self):
        index = json.loads((ROOT / "index.json").read_text(encoding="utf-8"))
        for shard, record in index["shards"].items():
            with self.subTest(shard=shard):
                document = json.loads((ROOT / shard).read_text(encoding="utf-8"))
                self.assertEqual(metadata_digest(document), record["sha256"])

    def test_every_artifact_points_at_an_existing_shard_entry(self):
        index = json.loads((ROOT / "index.json").read_text(encoding="utf-8"))
        for artifact_id, record in index["artifacts"].items():
            with self.subTest(artifact=artifact_id):
                shard = json.loads((ROOT / record["path"]).read_text(encoding="utf-8"))
                self.assertIn(artifact_id, shard["artifacts"])
