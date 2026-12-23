"""Chat: the assistant used at startup."""

import unittest
from types import SimpleNamespace
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

import ruinedfooocus.app.state as shared
from ruinedfooocus.server.auth import require_owner_mode
from ruinedfooocus.server.routes import chat


class StartupAssistantTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(chat.router)
        app.dependency_overrides[require_owner_mode] = lambda: "owner"
        self.client = TestClient(app)

    def test_only_the_picture_of_a_saved_assistant_is_served(self):
        from ruinedfooocus.core.paths import data_path
        from ruinedfooocus.features.chat.assistants import is_own_picture

        home = data_path("assistants").resolve() / "assistant-1"
        picture = "avatar-" + "a" * 64 + ".png"
        self.assertTrue(is_own_picture(home / picture))
        self.assertFalse(is_own_picture(home / "info.json"))
        self.assertFalse(is_own_picture(home.parent.parent / picture))

    def test_startup_assistant_is_saved_and_a_missing_one_is_ignored(self):
        settings = SimpleNamespace(default_settings={}, save_settings=mock.Mock())
        with mock.patch.object(shared, "settings", settings, create=True):
            url = "/api/v1/chat/assistants"
            self.assertEqual(self.client.get(url).json()["startup"], "__normal__")
            other = self.client.get(url).json()["assistants"][-1]["identity"]
            saved = self.client.put(f"{url}/startup", json={"identity": other})
            self.assertEqual(saved.status_code, 200, saved.text)
            settings.save_settings.assert_called_once()
            self.assertEqual(self.client.get(url).json()["startup"], other)
            missing = self.client.put(f"{url}/startup", json={"identity": "user:gone"})
            self.assertEqual(missing.status_code, 404)
            settings.default_settings["llama_assistant"] = "user:gone"
            self.assertEqual(self.client.get(url).json()["startup"], "__normal__")


if __name__ == "__main__":
    unittest.main()
