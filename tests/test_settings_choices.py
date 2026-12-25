"""Settings page: only choices that do something, and folder changes through the API."""

import copy
import tempfile
import unittest
from unittest.mock import patch

from ruinedfooocus.core.settings_schema import COMPUTE_CHOICES
from ruinedfooocus.core.settings_validation import validate_settings
from ruinedfooocus.packaging import hardware_inventory
from ruinedfooocus.server.routes import settings as route


class ComputeChoiceTests(unittest.TestCase):
    def shown(self, kind, system):
        with (
            patch.object(hardware_inventory, "installed_torch_kind", return_value=kind),
            patch("platform.system", return_value=system),
        ):
            return set(COMPUTE_CHOICES) - set(route._compute_choices(COMPUTE_CHOICES))

    def test_settings_without_effect_on_this_pc_are_left_out(self):
        nvidia_only = {"image_allocator", "image_cuda_graphs"}
        self.assertEqual(self.shown("cuda", "Windows"), set())
        self.assertEqual(self.shown("rocm", "Linux"), nvidia_only)
        self.assertEqual(self.shown("rocm", "Windows"), nvidia_only | {"image_pinned_memory"})

    def test_every_saved_value_still_loads(self):
        for key, choices in COMPUTE_CHOICES.items():
            for value in choices:
                self.assertEqual(validate_settings({key: value})[key], value)
        for key, values in {
            "llm_speculation": ("Auto", "Off"),
            "llm_ngram_speculation": ("On", "Off"),
            "llm_mmap": ("Auto", "Enabled", "Disabled"),
        }.items():
            for value in values:
                self.assertEqual(validate_settings({key: value})[key], value)

    def test_graphics_memory_for_other_programs_can_be_emptied(self):
        self.assertIsNone(validate_settings({"image_reserve_vram": None})["image_reserve_vram"])


class FolderRouteTests(unittest.TestCase):
    def test_a_folder_changes_and_goes_back_through_the_api(self):
        from fastapi.testclient import TestClient

        import ruinedfooocus.app.state as shared
        from ruinedfooocus.server.app import create_server_app

        manager = shared.path_manager
        saved = copy.deepcopy(manager.paths)
        client = TestClient(create_server_app(None))
        url = "/api/v1/settings/paths"

        def restore():
            manager.paths = saved
            manager.save_paths()
            manager.model_paths = manager.get_model_paths()

        self.addCleanup(restore)

        def lines():
            groups = client.get(url).json()["folders"]
            group = next(g for g in groups if g["key"] == "path_loras")
            return [line["path"] for line in group["lines"] if line["media"] == "video"]

        with tempfile.TemporaryDirectory() as folder:
            before = lines()
            put = lambda value: client.put(url, json={"paths": {"path_loras_video": value}})  # noqa: E731
            self.assertEqual(put([folder]).status_code, 200)
            self.assertEqual([len(before), len(lines())], [1, 1])
            self.assertNotEqual(lines(), before)
            refused = put([folder + "-missing"])
            self.assertEqual(refused.status_code, 400)
            self.assertIn("does not exist", refused.json()["detail"])
            self.assertEqual(put(None).status_code, 200)
            self.assertEqual(lines(), before)


if __name__ == "__main__":
    unittest.main()
