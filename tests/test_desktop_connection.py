"""The desktop app's page has another address than the RF it uses: what a browser does with
cookies and same-origin reading has to work with a token and CORS headers instead."""

from test_foreign_pages import EVIL, _args, _Files

from unittest.mock import patch

from fastapi.testclient import TestClient

from ruinedfooocus.core import access_store
from ruinedfooocus.server.app import create_server_app

APP = {"Origin": "http://tauri.localhost", "Sec-Fetch-Site": "cross-site"}
# What the app's <img> and <video> send.
PICTURE = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "no-cors", "Sec-Fetch-Dest": "image"}


class DesktopConnectionTests(_Files):
    def setUp(self):
        super().setUp()
        for patcher in (
            patch.object(access_store, "_path", return_value=self.path),
            patch.dict("os.environ", {"RF_UI_AUTH": "", "RF_SESSION_TOKEN": ""}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def client(self, **args):
        app = create_server_app(_args(**args))

        @app.get("/api/v1/broken")
        def broken():
            raise RuntimeError("no")

        # Before the page's own route, which takes every address.
        app.router.routes.insert(0, app.router.routes.pop())
        return TestClient(app, base_url="http://127.0.0.1:7860")

    def test_pictures_load_from_an_rf_without_a_token(self):
        client = self.client()
        token = client.get("/api/v1/auth/me", headers=APP).json()["token"]
        me = "/api/v1/auth/me"
        self.assertEqual(client.get(me, headers=PICTURE).status_code, 403)
        self.assertEqual(client.get(f"{me}?token={token}", headers=PICTURE).status_code, 200)
        # Only the app is told, and the token opens nothing where a sign-in is asked for.
        self.assertNotIn("token", client.get(me).json())
        self.assertEqual(client.get(me, headers=EVIL).status_code, 403)

    def test_the_app_signs_in_without_a_cookie(self):
        client = self.client(auth="me/secret")
        self.assertNotIn("token", client.get("/api/v1/auth/me", headers=APP).json())
        page = client.app.state.page_token
        self.assertEqual(
            client.get("/api/v1/settings", headers={**APP, "X-RF-Token": page}).status_code, 401
        )
        login = {"username": "me", "password": "secret"}
        self.assertNotIn("token", client.post("/api/v1/auth/login", json=login).json())
        client.cookies.clear()
        token = client.post("/api/v1/auth/login", json=login, headers=APP).json()["token"]
        client.cookies.clear()
        signed = {**APP, "X-RF-Token": token}
        me = client.get("/api/v1/auth/me", headers=signed).json()
        self.assertEqual((me["account"], me["login_required"]), ("me", False))
        picture = client.get(f"/api/v1/auth/me?token={token}", headers=PICTURE)
        self.assertTrue(picture.json()["authenticated"])
        with client.websocket_connect(f"/api/v1/ws?token={token}", headers=APP) as socket:
            self.assertEqual(socket.receive_json()["type"], "system.connected")
        client.post("/api/v1/auth/logout", headers=signed)
        self.assertTrue(client.get("/api/v1/auth/me", headers=signed).json()["login_required"])

    def test_the_app_can_read_refusals_and_errors(self):
        client = self.client(session_token="t")
        signed = {**APP, "X-RF-Token": "t"}
        too_large = {**signed, "Content-Length": str(10**12)}
        with self.assertLogs("uvicorn.error", "ERROR"):
            broken = client.get("/api/v1/broken", headers=signed)
        self.assertEqual(broken.status_code, 500)
        for answer in (broken, client.post("/api/v1/broken", headers=too_large, content=b"")):
            self.assertGreaterEqual(answer.status_code, 400)
            self.assertTrue(answer.json()["detail"])
            self.assertEqual(answer.headers["access-control-allow-origin"], APP["Origin"])
        # Another page is still told nothing.
        self.assertNotIn(
            "access-control-allow-origin", client.get("/api/v1/broken", headers=EVIL).headers
        )
