"""Another web site's page may not use RF, and the sign-in outlasts damage and profile switches."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ruinedfooocus.core import access_store, profile_store
from ruinedfooocus.server.app import create_server_app

EVIL = {"Origin": "https://evil.example", "Sec-Fetch-Site": "cross-site"}


def _args(**overrides):
    values = dict(
        auth=None,
        session_token=None,
        guest=False,
        api=False,
        mcp=False,
        api_key=None,
        share=False,
        listen=None,
        port=7860,
        frontend_dist=None,
        cpu=True,
        offline=True,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class _Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "access.json"
        for name, value in (("_last_good", None), ("_last_path", None), ("_started_with", None)):
            patcher = patch.object(access_store, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)


class ForeignPageTests(_Files):
    def setUp(self):
        super().setUp()
        patcher = patch.object(access_store, "_path", return_value=self.path)
        patcher.start()
        self.addCleanup(patcher.stop)
        env = patch.dict("os.environ", {"RF_UI_AUTH": "", "RF_SESSION_TOKEN": ""})
        env.start()
        self.addCleanup(env.stop)
        self.app = create_server_app(_args())

    def client(self, base="http://127.0.0.1:7860"):
        return TestClient(self.app, base_url=base)

    def test_another_site_is_refused(self):
        client = self.client()
        self.assertEqual(client.get("/api/v1/settings", headers=EVIL).status_code, 403)
        self.assertEqual(client.post("/api/v1/settings", headers=EVIL, json={}).status_code, 403)
        # An image or script tag sends no Origin.
        tag = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"}
        self.assertEqual(client.get("/api/v1/settings", headers=tag).status_code, 403)
        # A sandboxed frame says "null".
        self.assertEqual(
            client.get("/api/v1/settings", headers={"Origin": "null"}).status_code, 403
        )

    def test_another_site_cannot_listen(self):
        with self.assertRaises(WebSocketDisconnect):
            with self.client().websocket_connect("/api/v1/ws", headers=EVIL):
                pass

    def test_a_domain_pointed_at_this_pc_is_refused(self):
        self.assertEqual(
            self.client("http://evil.example").get("/api/v1/settings").status_code, 403
        )

    def test_rf_itself_and_programs_go_on(self):
        for base in ("http://127.0.0.1:7860", "http://localhost:7860", "http://mypc:7860"):
            client = self.client(base)
            own = {"Origin": base, "Sec-Fetch-Site": "same-origin"}
            self.assertEqual(client.get("/api/v1/settings", headers=own).status_code, 200, base)
            self.assertEqual(client.get("/api/v1/settings").status_code, 200, base)
        desktop = {"Origin": "http://tauri.localhost", "Sec-Fetch-Site": "cross-site"}
        self.assertEqual(self.client().get("/api/v1/settings", headers=desktop).status_code, 200)

    def test_a_valid_api_key_is_enough_from_anywhere(self):
        _id, key = access_store.new_api_key("client")
        for base in ("http://host.docker.internal:7860", "http://mypc.tail1234.ts.net:7860"):
            client = self.client(base)
            for headers in ({}, {"Origin": "chrome-extension://abc"}, EVIL):
                sent = {**headers, "Authorization": f"Bearer {key}"}
                self.assertNotEqual(client.get("/v1/models", headers=sent).status_code, 403)
        wrong = {**EVIL, "Authorization": "Bearer rf-wrong"}
        self.assertEqual(self.client().get("/v1/models", headers=wrong).status_code, 403)

    def test_a_reverse_proxy_may_change_the_host(self):
        for base, origin in (
            ("http://127.0.0.1:7860", "https://rf.example.com"),
            ("http://192.168.1.5", "https://192.168.1.5:8443"),
        ):
            page = {"Origin": origin, "Sec-Fetch-Site": "same-origin"}
            reply = self.client(base).get("/api/v1/settings", headers=page)
            self.assertNotEqual(reply.status_code, 403, base)

    def test_another_port_of_this_pc_is_another_site(self):
        page = {"Origin": "http://127.0.0.1:3000", "Sec-Fetch-Site": "same-site"}
        self.assertEqual(self.client().get("/api/v1/settings", headers=page).status_code, 403)

    def test_a_result_link_may_be_shown_elsewhere(self):
        shown = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors"}
        self.assertNotEqual(self.client().get("/v1/images/abc", headers=shown).status_code, 403)

    def test_an_own_domain_is_named_in_the_answer_and_can_be_allowed(self):
        client = self.client("http://rf.example.com")
        reply = client.get("/api/v1/settings")
        self.assertIn("RF_ALLOWED_HOSTS", reply.json()["detail"])
        with patch.dict("os.environ", {"RF_ALLOWED_HOSTS": "rf.example.com"}):
            self.assertEqual(client.get("/api/v1/settings").status_code, 200)

    def test_a_link_may_open_the_page_but_not_the_api(self):
        link = {
            "Sec-Fetch-Site": "cross-site",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Dest": "document",
        }
        self.assertNotEqual(self.client().get("/", headers=link).status_code, 403)
        self.assertEqual(self.client().get("/api/v1/settings", headers=link).status_code, 403)

    def test_a_password_in_any_language_is_just_wrong(self):
        app = create_server_app(_args(auth="user/пароль"))
        reply = TestClient(app).post(
            "/api/v1/auth/login", json={"username": "user", "password": "невірний"}
        )
        self.assertEqual(reply.status_code, 401)

    def test_sign_in_stays_on_while_open_to_the_network(self):
        app = create_server_app(_args(session_token="t", listen="0.0.0.0"))
        owner = TestClient(app, headers={"X-RF-Token": "t"})
        access_store.add_account("alice", "pass12")
        access_store.update(lambda data: data.__setitem__("require_login", True))
        reply = owner.put("/api/v1/access/options", json={"require_login": False})
        self.assertEqual(reply.status_code, 400)
        self.assertTrue(access_store.login_ready())


class StoredAccessTests(_Files):
    def test_a_file_damaged_while_running_keeps_the_sign_in(self):
        with patch.object(access_store, "_path", return_value=self.path):
            access_store.add_account("alice", "pass12")
            access_store.update(lambda data: data.__setitem__("require_login", True))
            self.path.write_text("{", encoding="utf-8")
            self.assertTrue(access_store.login_ready())

    def test_a_file_damaged_before_the_start_is_kept(self):
        self.path.write_text('{"accounts": {"al', encoding="utf-8")
        with patch.object(access_store, "_path", return_value=self.path):
            access_store.add_account("bob", "pass12")
        kept = list(self.folder.glob("access.json.damaged-*"))
        self.assertEqual(len(kept), 1)
        self.assertIn('"al', kept[0].read_text(encoding="utf-8"))

    def test_the_sign_in_does_not_follow_the_profile(self):
        import ruinedfooocus.app.state as shared

        first = SimpleNamespace(settings_path=self.folder / "a" / "settings.json")
        second = SimpleNamespace(settings_path=self.folder / "b" / "settings.json")
        with patch.object(shared, "settings", first):
            access_store.add_account("alice", "pass12")
            access_store.keep_for_this_run()
        with patch.object(shared, "settings", second):
            self.assertIn("alice", access_store.read()["accounts"])

    def test_every_use_of_a_key_is_counted_with_few_writes(self):
        with (
            patch.object(access_store, "_path", return_value=self.path),
            patch.object(access_store, "_uses", {}),
            patch.object(access_store, "_uses_saved", 0.0),
        ):
            key_id, _ = access_store.new_api_key("test")
            before = access_store.generation
            for _ in range(20):
                access_store.record_key_use(key_id, "127.0.0.1")
            self.assertEqual(access_store.generation - before, 1)
            keys = json.dumps(access_store.public_view())
            self.assertIn('"uses": 20', keys)


class DamagedProfileTests(_Files):
    def test_damaged_settings_do_not_stop_the_start(self):
        path = self.folder / "settings.json"
        path.write_bytes(b"\x00\x00\x00")
        self.assertEqual(profile_store.read_object(path), {})
        self.assertEqual(len(list(self.folder.glob("settings.json.damaged-*"))), 1)


if __name__ == "__main__":
    unittest.main()
