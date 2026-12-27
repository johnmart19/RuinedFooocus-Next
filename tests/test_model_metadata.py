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

    def test_the_default_chat_model_is_known_and_runs_without_thinking(self):
        from ruinedfooocus.app.state import path_manager
        from ruinedfooocus.features.chat import llama_models, model_profiles
        from ruinedfooocus.features.models.model_registry import load_registry

        key = f"llm/{llama_models.DEFAULT_MODEL}"
        entry = path_manager.DOWNLOADABLE_FILES[key]
        artifact = load_registry().annotations_for(key, entry)
        self.assertEqual(artifact["artifact"]["sha256"], entry["sha256"])
        self.assertEqual(model_profiles.native_load_defaults(artifact), ["--reasoning-budget", "0"])

    def test_who_has_only_the_earlier_default_keeps_it(self):
        from unittest.mock import patch

        from ruinedfooocus.features.chat import llama_models as models

        new, old = models.DEFAULT_MODEL, models.EARLIER_DEFAULT
        for here, chosen in (([], new), ([old], old), ([old, new], new), (["other.gguf"], new)):
            files = {name: f"/models/{name}" for name in here}
            with patch.object(models, "local_models", return_value=files):
                self.assertEqual(models.default_model(), chosen, here)
