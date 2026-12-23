"""Settings -> API & Security: accounts, guest role, blocking, API keys and MCP."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from ruinedfooocus.core import access_store
from ruinedfooocus.server.app import create_server_app

TOKEN = "desktop-token"


def _args(**overrides):
    values = dict(
        auth=None,
        session_token=TOKEN,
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


class AccessSecurityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name) / "access.json"
        patcher = patch.object(access_store, "_path", return_value=path)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.app = create_server_app(_args())
        self.owner = TestClient(self.app, headers={"X-RF-Token": TOKEN})

    def test_passwords_are_hashed_and_verified(self):
        access_store.add_account("Alice", "secret1")
        raw = access_store._path().read_text(encoding="utf-8")
        self.assertNotIn("secret1", raw)
        self.assertEqual(access_store.verify("alice", "secret1"), ("Alice", "owner"))
        self.assertIsNone(access_store.verify("alice", "nope"))
        with self.assertRaises(ValueError):
            access_store.add_account("alice", "another")

    def test_fresh_profile_opens_without_a_password(self):
        with patch.dict("os.environ", {"RF_UI_AUTH": ""}):
            browser = TestClient(create_server_app(_args(session_token=None)))
        me = browser.get("/api/v1/auth/me").json()
        self.assertTrue(me["authenticated"])
        self.assertFalse(me["login_required"])
        self.assertFalse(me["desktop_lock"])
        self.assertEqual(browser.get("/api/v1/settings").status_code, 200)
        self.assertFalse(self.owner.get("/api/v1/auth/me").json()["login_required"])
        self.assertEqual(
            self.owner.put("/api/v1/access/options", json={"desktop_lock": True}).status_code,
            400,
        )

    def test_sign_in_needs_an_owner_and_then_applies(self):
        reply = self.owner.put("/api/v1/access/options", json={"require_login": True})
        self.assertEqual(reply.status_code, 400)
        profile = self.owner.post(
            "/api/v1/access/accounts", json={"username": "alice", "password": "pass12"}
        ).json()
        self.assertFalse(profile["require_login"])
        self.assertFalse(profile["desktop_lock"])
        self.assertFalse(TestClient(self.app).get("/api/v1/auth/me").json()["login_required"])
        state = self.owner.put("/api/v1/access/options", json={"require_login": True}).json()
        self.assertTrue(state["login_ready"])
        browser = TestClient(self.app)
        self.assertEqual(browser.get("/api/v1/settings").status_code, 401)
        login = browser.post("/api/v1/auth/login", json={"username": "alice", "password": "pass12"})
        self.assertEqual(login.status_code, 200)
        self.assertEqual(browser.get("/api/v1/settings").status_code, 200)
        # The last owner can't be blocked while sign-in is on.
        blocked = self.owner.patch("/api/v1/access/accounts/alice", json={"blocked": True})
        self.assertEqual(blocked.status_code, 400)
        sessions = self.owner.get("/api/v1/access").json()["sessions"]
        self.assertEqual([s["user"] for s in sessions], ["alice"])
        # The browser knows its account (the UI offers Sign out) and can sign out.
        self.assertEqual(browser.get("/api/v1/auth/me").json()["account"], "alice")
        self.assertIsNone(self.owner.get("/api/v1/auth/me").json()["account"])
        self.assertEqual(browser.post("/api/v1/auth/logout").status_code, 200)
        self.assertEqual(browser.get("/api/v1/settings").status_code, 401)

    def test_guest_accounts_stay_out_of_owner_pages(self):
        for name, role in (("alice", "owner"), ("guest", "guest")):
            self.owner.post(
                "/api/v1/access/accounts",
                json={"username": name, "password": "pass12", "role": role},
            )
        self.owner.put("/api/v1/access/options", json={"require_login": True})
        browser = TestClient(self.app)
        browser.post("/api/v1/auth/login", json={"username": "guest", "password": "pass12"})
        self.assertTrue(browser.get("/api/v1/auth/me").json()["guest"])
        self.assertEqual(browser.get("/api/v1/settings").status_code, 403)
        self.assertEqual(browser.get("/api/v1/access").status_code, 403)
        # Guests choose among installed models, LoRAs and embeddings, without file paths.
        listed = browser.get("/api/v1/models/installed?kind=all")
        self.assertEqual(listed.status_code, 200)
        for item in listed.json()["items"]:
            self.assertIn(item["kind"], ("checkpoints", "loras", "embeddings"))
            self.assertEqual(item["path"], item["name"])
        self.assertEqual(browser.get("/api/v1/models/installed?kind=vae").json()["items"], [])
        self.assertEqual(browser.post("/api/v1/models/refresh").status_code, 403)
        boot = browser.get("/api/v1/bootstrap").json()
        self.assertTrue(boot["health"]["guest"])
        self.assertIn("loras", boot)

    def test_blocking_an_account_signs_it_out(self):
        for name in ("alice", "bob"):
            self.owner.post(
                "/api/v1/access/accounts", json={"username": name, "password": "pass12"}
            )
        self.owner.put("/api/v1/access/options", json={"require_login": True})
        browser = TestClient(self.app)
        browser.post("/api/v1/auth/login", json={"username": "bob", "password": "pass12"})
        self.assertEqual(browser.get("/api/v1/settings").status_code, 200)
        self.owner.patch("/api/v1/access/accounts/bob", json={"blocked": True})
        self.assertEqual(browser.get("/api/v1/settings").status_code, 401)
        again = browser.post("/api/v1/auth/login", json={"username": "bob", "password": "pass12"})
        self.assertEqual(again.status_code, 401)

    def test_reserved_name_and_live_connections(self):
        reply = self.owner.post(
            "/api/v1/access/accounts", json={"username": "Local", "password": "pass12"}
        )
        self.assertEqual(reply.status_code, 400)
        with self.owner.websocket_connect("/api/v1/ws", headers={"X-RF-Token": TOKEN}):
            live = self.owner.get("/api/v1/access").json()["live"]
            self.assertEqual([(r["who"], r["kind"]) for r in live], [("Desktop app", "desktop")])
        self.assertEqual(self.owner.get("/api/v1/access").json()["live"], [])

    def test_blocked_addresses_and_loopback(self):
        self.assertEqual(
            self.owner.post("/api/v1/access/blocked-ips", json={"ip": "127.0.0.1"}).status_code,
            400,
        )
        state = self.owner.post("/api/v1/access/blocked-ips", json={"ip": "10.0.0.9"}).json()
        self.assertEqual(state["blocked_ips"], ["10.0.0.9"])
        remote = TestClient(self.app, client=("10.0.0.9", 5000))
        self.assertEqual(remote.get("/api/v1/health").status_code, 403)
        self.owner.delete("/api/v1/access/blocked-ips/10.0.0.9")
        self.assertEqual(remote.get("/api/v1/health").status_code, 200)

    def test_blocked_list_follows_saves_with_the_same_file_time(self):
        import os

        from ruinedfooocus.server.access import _Blocked

        blocked = _Blocked()

        def block(ip):
            access_store.update(lambda data: data.__setitem__("blocked_ips", [ip]))

        block("10.0.0.8")
        self.assertEqual(blocked.get(), {"10.0.0.8"})
        stat = os.stat(access_store._path())
        block("10.0.0.9")  # Same size; give it the same time stamp too.
        os.utime(access_store._path(), ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertEqual(blocked.get(), {"10.0.0.9"})

    def test_desktop_unlock_checks_owner_password(self):
        self.owner.post("/api/v1/access/accounts", json={"username": "alice", "password": "pass12"})
        self.owner.put("/api/v1/access/options", json={"desktop_lock": True})
        self.assertTrue(self.owner.get("/api/v1/auth/me").json()["desktop_lock"])
        bad = self.owner.post("/api/v1/auth/unlock", json={"username": "alice", "password": "x"})
        self.assertEqual(bad.status_code, 401)
        ok = self.owner.post(
            "/api/v1/auth/unlock", json={"username": "alice", "password": "pass12"}
        )
        self.assertEqual(ok.status_code, 200)

    def test_api_keys_protect_the_api_and_mcp(self):
        app = create_server_app(_args(api=True, mcp=True), install_legacy_routes=True)
        owner = TestClient(app, headers={"X-RF-Token": TOKEN})
        client = TestClient(app)
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
        self.assertEqual(client.post("/mcp", json=init).status_code, 200)
        made = owner.post("/api/v1/access/api-keys", json={"name": "Laptop"}).json()
        key = made["key"]
        self.assertNotIn(key, access_store._path().read_text(encoding="utf-8"))
        self.assertEqual(client.post("/mcp", json=init).status_code, 401)
        auth = {"Authorization": f"Bearer {key}"}
        reply = client.post("/mcp", json=init, headers=auth).json()
        self.assertEqual(reply["result"]["serverInfo"]["name"], "RuinedFooocus")
        tools = client.post(
            "/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=auth
        ).json()
        self.assertIn("generate_image", [t["name"] for t in tools["result"]["tools"]])
        self.assertEqual(client.get("/v1/models").status_code, 401)
        api_models = client.get("/v1/models", headers=auth)
        self.assertEqual(api_models.status_code, 200)
        call = {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "list_models", "arguments": {}},
        }
        reply = client.post("/mcp", json=call, headers=auth).json()["result"]
        self.assertFalse(reply["isError"], reply["content"])
        # The same models, as compact ids grouped by type; models RF downloads the
        # first time a request names them are a group of their own.
        grouped = {}
        for model in api_models.json()["data"]:
            kind = model.get("type") or "other"
            if model.get("installed") is False:
                kind += " (downloads on first use)"
            grouped.setdefault(kind, []).append(model["id"])
        self.assertEqual(json.loads(reply["content"][0]["text"]), grouped)
        listed = owner.get("/api/v1/access").json()["api_keys"][0]
        # initialize, tools/list, /v1/models, tools/call: the tool's inner API call isn't counted.
        self.assertEqual(listed["uses"], 4)
        self.assertNotIn("hash", listed)

    def test_mcp_reports_wrong_calls_as_errors(self):
        app = create_server_app(_args(api=True, mcp=True), install_legacy_routes=True)
        client = TestClient(app)

        def call(name, arguments):
            body = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": name, "arguments": arguments},
            }
            reply = client.post("/mcp", json=body).json()["result"]
            return reply["isError"], reply["content"][0]["text"]

        failed, text = call("generate_image", {"prompt": "x", "stepz": 3})
        self.assertTrue(failed)
        self.assertIn("Unknown argument: stepz", text)
        failed, text = call("upscale_image", {"image_base64": "aGk="})
        self.assertTrue(failed)
        self.assertIn("model is required", text)
        failed, text = call("generate_image", {"prompt": "x", "model": "image/none.safetensors"})
        self.assertTrue(failed)
        self.assertNotIn("{", text)

    def test_a_lora_takes_a_weight_or_a_strength(self):
        from ruinedfooocus.integrations.openai_api import LoraRequest

        self.assertEqual(LoraRequest(name="a", weight=0.5).strength, 0.5)
        self.assertEqual(LoraRequest(name="a", strength=0.7).strength, 0.7)

    def test_the_api_runs_every_mcp_tool_with_the_same_keys(self):
        app = create_server_app(_args(api=True, mcp=True), install_legacy_routes=True)
        owner = TestClient(app, headers={"X-RF-Token": TOKEN})
        client = TestClient(app)
        listed = client.get("/v1/rf/tools")
        self.assertEqual(listed.status_code, 200)
        names = [tool["name"] for tool in listed.json()["tools"]]
        self.assertIn("process_image", names)
        self.assertIn("list_media_models", names)
        reply = client.post("/v1/rf/tools/list_models", json={})
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(reply.json()["content"][0]["type"], "text")
        self.assertEqual(client.post("/v1/rf/tools/nope", json={}).status_code, 404)
        # Without a model the tool says where to find one instead of a 404 from the API.
        missing = client.post("/v1/rf/tools/upscale_image", json={"image_base64": "AAAA"})
        self.assertEqual(missing.status_code, 400)
        self.assertIn("list_models", missing.text)
        self.assertEqual(client.post("/v1/rf/tools/list_models", json=[1]).status_code, 400)
        key = owner.post("/api/v1/access/api-keys", json={"name": "Agent"}).json()["key"]
        self.assertEqual(client.get("/v1/rf/tools").status_code, 401)
        auth = {"Authorization": f"Bearer {key}"}
        self.assertEqual(
            client.post("/v1/rf/tools/list_models", json={}, headers=auth).status_code, 200
        )


if __name__ == "__main__":
    unittest.main()
