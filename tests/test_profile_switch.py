"""Switching and deleting settings profiles in Settings."""

import json
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from ruinedfooocus.core.paths import data_path
from ruinedfooocus.server.auth import require_owner_mode
from ruinedfooocus.server.routes import settings


class ProfileSwitchTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(settings.router)
        app.dependency_overrides[require_owner_mode] = lambda: "owner"
        self.client = TestClient(app)
        self.addCleanup(self.act, "switch", "default")

    def act(self, action, name):
        body = {"action": action, "name": name}
        return self.client.post(f"{settings.router.prefix}/profiles", json=body)

    def outputs(self, name):
        path = data_path("settings", *([] if name == "default" else [name]), "paths.json")
        return json.loads(path.read_text(encoding="utf-8"))["path_outputs"]

    def test_a_profile_keeps_its_own_folders(self):
        self.assertEqual(self.act("create", "second").status_code, 200)
        self.assertEqual(self.act("switch", "second").status_code, 200)
        first = self.outputs("default")
        other = str(data_path("other-outputs"))
        body = {"paths": {"path_outputs": other}}
        self.client.put(f"{settings.router.prefix}/paths", json=body)
        self.assertEqual(self.outputs("second"), other)
        self.assertEqual(self.outputs("default"), first)
        self.act("switch", "default")
        shown = self.client.get(f"{settings.router.prefix}/paths").json()["paths"]
        self.assertEqual(shown["path_outputs"], first)

    def test_chat_and_the_gallery_use_the_new_profile_at_once(self):
        import ruinedfooocus.app.state as shared

        held = shared.settings  # As the Gallery, Chat and the worker import it.
        self.act("create", "third")
        self.act("switch", "third")
        shared.settings.default_settings["archive_folders"] = ["E:/third"]
        shared.settings.save_settings()
        self.assertEqual(held.default_settings["archive_folders"], ["E:/third"])
        self.assertEqual(held.settings_path, data_path("settings", "third", "settings.json"))
        self.act("switch", "default")
        self.assertNotEqual(held.default_settings.get("archive_folders"), ["E:/third"])

    def test_a_deleted_profile_leaves_nothing_and_the_used_one_stays(self):
        self.act("create", "gone")
        self.act("use_next_launch", "gone")
        folder = data_path("settings", "gone")
        (folder / "chat-memory").mkdir()
        self.act("switch", "gone")
        self.assertEqual(self.act("delete", "gone").status_code, 400)
        self.act("switch", "default")
        self.assertEqual(self.act("delete", "gone").status_code, 200)
        self.assertFalse(folder.exists())
        startup = json.loads(data_path("settings", "startup.json").read_text(encoding="utf-8"))
        self.assertIsNone(startup["profile"])

    def test_the_profile_with_the_sign_in_of_this_run_stays(self):
        from unittest.mock import patch

        from ruinedfooocus.core import access_store

        self.act("create", "started")
        accounts = data_path("settings", "started", "access.json")
        accounts.write_text("{}", encoding="utf-8")
        with patch.object(access_store, "_path", return_value=accounts):
            self.assertEqual(self.act("delete", "started").status_code, 400)
        self.assertTrue(accounts.is_file())
        self.assertEqual(self.act("delete", "started").status_code, 200)

    def test_a_name_no_folder_can_have_says_so(self):
        for name in (".", "a:b", "con", "x" * 300):
            self.assertEqual(self.act("create", name).status_code, 400, name[:9])


if __name__ == "__main__":
    unittest.main()
