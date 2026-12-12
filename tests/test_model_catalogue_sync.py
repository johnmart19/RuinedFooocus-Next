"""Tests for core/model_catalogue.py and manifests consolidation."""

import unittest

from ruinedfooocus.core import model_catalogue
from ruinedfooocus.core.path import PathManager


class ModelCatalogueSyncTests(unittest.TestCase):
    def test_bundled_catalogue_loads_deterministically_and_passes_validation(self):
        entries, provenance = model_catalogue.load_catalogue()
        self.assertGreater(len(entries), 390)
        self.assertEqual(set(entries), set(provenance))
        self.assertEqual(model_catalogue.validate_catalogue(entries), [])
        self.assertIn(
            "controlnet/Qwen-Image-InstantX-ControlNet-Union.safetensors",
            entries,
        )
        self.assertEqual(
            provenance["controlnet/Qwen-Image-InstantX-ControlNet-Union.safetensors"],
            "comfyui_templates_synced.json",
        )

    def test_path_manager_exposes_catalogue_sources_and_synced_entries(self):
        manager = PathManager()
        self.assertIn(
            "loras/Qwen-Image-Lightning-4steps-V1.0.safetensors", manager.DOWNLOADABLE_FILES
        )
        self.assertEqual(
            manager.CATALOGUE_SOURCES["loras/Qwen-Image-Lightning-4steps-V1.0.safetensors"],
            "comfyui_templates_synced.json",
        )

    def test_rag_embedding_manifest_loads_from_model_catalogue_manifests(self):
        manifest_path = model_catalogue.manifests_directory() / "rag_embedding_models.json"
        self.assertTrue(manifest_path.is_file())
        data = model_catalogue.load_manifest("rag_embedding_models.json")
        self.assertEqual(data.get("schema_version"), 1)
        self.assertTrue(data.get("models"))

    def test_validate_catalogue_rejects_unsafe_filenames_and_bad_digests(self):
        issues = model_catalogue.validate_catalogue(
            {
                "bad/one": {
                    "url": "ftp://invalid.test/a.safetensors",
                    "path": "checkpoints",
                    "filename": "../escape.safetensors",
                    "size": -5,
                    "sha256": "not-a-sha",
                }
            }
        )
        self.assertEqual(len(issues), 5)

    def test_model_registry_accepts_both_downloadable_and_legacy_existing_states(self):
        from ruinedfooocus.features.models.model_registry import (
            ACTIVE_STATES,
            ModelRegistry,
            download_identity,
        )

        self.assertIn("downloadable", ACTIVE_STATES)
        self.assertIn("existing", ACTIVE_STATES)
        entry = {
            "url": "https://huggingface.co/org/repo/resolve/abc/demo.safetensors",
            "path": "path_loras",
            "filename": "demo.safetensors",
        }
        reg = ModelRegistry(
            {
                "schema_version": 1,
                "profiles": {"demo:p": {"display_name": "Demo"}},
                "benchmarks": [],
                "artifacts": [
                    {
                        "id": "downloadable:loras/demo.safetensors",
                        "catalogue_key": "loras/demo.safetensors",
                        "state": "downloadable",
                        "profile_id": "demo:p",
                        "role": "acceleration_lora",
                        "chat_weight": False,
                        "download_identity": download_identity(entry),
                        "artifact": {"bytes": 123, "sha256": "a" * 64},
                        "companions": {"text": [], "image": []},
                    }
                ],
            }
        )
        self.assertEqual(len(reg.entries()), 1)
        self.assertIsNotNone(reg.annotations_for("loras/demo.safetensors", entry))


if __name__ == "__main__":
    unittest.main()
