"""Focused CPU tests for the FastAPI + WebSocket backend."""

import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from ruinedfooocus.server.app import create_server_app


def _make_args(**overrides):
    defaults = dict(
        auth=None,
        session_token="test-secret-token",
        guest=False,
        api=False,
        api_key=None,
        listen=None,
        port=7860,
        frontend_dist=None,
        cpu=True,
        offline=True,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class ServerAuthAndHealthTests(unittest.TestCase):
    def test_workspace_suggestions_only_use_installed_prompt_models(self):
        from ruinedfooocus.server.routes.system import _models_by_purpose

        image = {"kind": "image", "installed": True}
        choices = [
            dict(image, value="anime missing", installed=False),
            dict(image, value="anime editor", edit_only=True),
            dict(image, value="anime video", kind="video"),
            dict(image, value="anime detector"),
            dict(image, value="model"),
        ]
        families = {"anime detector": "DETR", "model": "Anima"}
        found = _models_by_purpose(choices, lambda name: {"baseModel": families[name]})
        self.assertEqual(found["anime"], "model")

    def test_local_browser_uses_no_password_when_accounts_are_off(self):
        app = create_server_app(_make_args())
        with TestClient(
            app, base_url="http://127.0.0.1:7860", client=("127.0.0.1", 19000)
        ) as client:
            self.assertEqual(client.get("/api/v1/settings").status_code, 200)
            self.assertFalse(client.get("/api/v1/auth/me").json()["login_required"])
            self.assertEqual(
                client.get(
                    "/api/v1/settings", headers={"Origin": "https://other.test"}
                ).status_code,
                403,
            )
            self.assertEqual(
                client.get("/api/v1/settings", headers={"Host": "other.test"}).status_code, 401
            )
            with client.websocket_connect("ws://127.0.0.1:7860/api/v1/ws") as socket:
                self.assertEqual(socket.receive_json()["type"], "system.connected")

    def test_mcp_is_live_toggleable_without_remounting_the_api(self):
        from ruinedfooocus.server import access

        app = create_server_app(_make_args(api=True, mcp=False))
        access.install_mcp(app)
        client = TestClient(app)
        headers = {"X-RF-Token": "test-secret-token"}
        request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
        self.assertEqual(client.post("/mcp", json=request).status_code, 404)
        with patch.object(access, "_api_key_ok", return_value=True):
            enabled = client.put(
                "/api/v1/settings", json={"values": {"startup_mcp": True}}, headers=headers
            )
            self.assertEqual(enabled.status_code, 200, enabled.text)
            self.assertIn("tools", client.post("/mcp", json=request).json()["result"])
            self.assertEqual(client.post("/mcp", json=42).json()["error"]["code"], -32600)
            self.assertEqual(
                client.post(
                    "/mcp", json=request, headers={"Origin": "https://other.test"}
                ).status_code,
                403,
            )
            disabled = client.put(
                "/api/v1/settings", json={"values": {"startup_mcp": False}}, headers=headers
            )
            self.assertEqual(disabled.status_code, 200, disabled.text)
            self.assertEqual(client.post("/mcp", json=request).status_code, 404)

    def test_health_and_token_enforcement(self):
        app = create_server_app(_make_args(session_token="top-secret"))
        client = TestClient(app)

        health = client.get("/api/v1/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        # Without token -> 401 on protected routes
        unauth = client.get("/api/v1/settings")
        self.assertEqual(unauth.status_code, 401)

        # With X-RF-Token or Bearer -> 200
        authed = client.get("/api/v1/settings", headers={"X-RF-Token": "top-secret"})
        self.assertEqual(authed.status_code, 200)
        self.assertIn("active_profile", authed.json())

        bearer = client.get("/api/v1/settings", headers={"Authorization": "Bearer top-secret"})
        self.assertEqual(bearer.status_code, 200)

    def test_password_login_cookie_session(self):
        app = create_server_app(_make_args(auth="alice/hunter2", session_token=None))
        client = TestClient(app)

        self.assertEqual(client.get("/api/v1/settings").status_code, 401)
        bad = client.post("/api/v1/auth/login", json={"username": "alice", "password": "wrong"})
        self.assertEqual(bad.status_code, 401)

        ok = client.post("/api/v1/auth/login", json={"username": "alice", "password": "hunter2"})
        self.assertEqual(ok.status_code, 200)
        self.assertTrue(ok.json()["authenticated"])
        self.assertEqual(client.get("/api/v1/settings").status_code, 200)

        out = client.post("/api/v1/auth/logout")
        self.assertEqual(out.status_code, 200)
        self.assertEqual(client.get("/api/v1/settings").status_code, 401)

    def test_guest_mode_blocks_owner_endpoints(self):
        app = create_server_app(_make_args(guest=True, session_token="guest-tok"))
        client = TestClient(app)
        headers = {"X-RF-Token": "guest-tok"}
        self.assertEqual(client.get("/api/v1/gallery", headers=headers).status_code, 403)
        # Guests may list installed models to pick one, but not manage them.
        self.assertEqual(client.get("/api/v1/models/installed", headers=headers).status_code, 200)
        self.assertEqual(client.post("/api/v1/models/refresh", headers=headers).status_code, 403)
        self.assertEqual(client.get("/api/v1/settings", headers=headers).status_code, 403)


class ServerEndpointsAndMediaTests(unittest.TestCase):
    def setUp(self):
        self.token = "local-dev-token"
        self.headers = {"X-RF-Token": self.token}
        self.app = create_server_app(_make_args(session_token=self.token))
        self.client = TestClient(self.app)

    def test_a_known_problem_is_answered_with_its_reason(self):
        with patch(
            "ruinedfooocus.features.prompting.token_variation.cached_tokenizer",
            side_effect=ValueError("Make one picture first."),
        ):
            answer = self.client.post(
                "/api/v1/prompting/variations",
                headers=self.headers,
                json={"prompt": "a cat", "mode": "tokens", "checkpoint": "x"},
            )
        self.assertEqual(
            (answer.status_code, answer.json()["detail"]), (400, "Make one picture first.")
        )

    def test_editor_lists_an_upscaler_a_run_downloaded(self):
        import tempfile

        import ruinedfooocus.app.state as shared

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(shared.path_manager.model_paths, {"upscaler_path": [tmp]}),
        ):
            url = "/api/v1/editor/capabilities"
            before = self.client.get(url, headers=self.headers).json()["installed_upscalers"]
            self.assertNotIn("Fresh-2x.pth", before)
            # A job fetched it (no Downloads-panel refresh ran).
            (Path(tmp) / "Fresh-2x.pth").write_bytes(b"0")
            after = self.client.get(url, headers=self.headers).json()["installed_upscalers"]
        self.assertIn("Fresh-2x.pth", after)
        shared.path_manager.refresh_upscalers()

    def test_i18n_and_bootstrap(self):
        locales = self.client.get("/api/v1/i18n")
        self.assertEqual(locales.status_code, 200)
        self.assertIn("en", locales.json()["locales"])

        cat = self.client.get("/api/v1/i18n/en")
        self.assertEqual(cat.status_code, 200)
        self.assertEqual(cat.json()["locale"], "en")

        boot = self.client.get("/api/v1/bootstrap", headers=self.headers)
        self.assertEqual(boot.status_code, 200)
        body = boot.json()
        self.assertIn("checkpoints", body)
        self.assertIn("styles", body)
        self.assertIn("resolutions", body)

    def test_workspace_defers_prompt_model_scans_until_requested(self):
        from ruinedfooocus.server.routes import system

        hints = {"chat_models_installed": 2, "vision_model_installed": False}
        with patch.object(system, "prompt_model_availability", return_value=hints) as scan:
            response = self.client.get(
                "/api/v1/bootstrap?include_prompt_models=false", headers=self.headers
            )
            self.assertEqual(response.status_code, 200)
            scan.assert_not_called()
            full = self.client.get("/api/v1/bootstrap", headers=self.headers).json()
            scan.assert_called_once()
            self.assertEqual(full, response.json() | hints)
        response = self.client.get("/api/v1/prompting/model-availability", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json().keys(), hints.keys())

    def test_media_upload_and_path_traversal_blocked(self):
        # Disallowed file outside media roots must return 403
        forbidden = self.client.get(
            "/api/v1/media/file",
            params={"path": str(Path("launch.py").resolve())},
            headers=self.headers,
        )
        self.assertEqual(forbidden.status_code, 403)

        # Upload a real PNG and fetch it back via /api/v1/media/file
        buf = io.BytesIO()
        Image.new("RGB", (16, 16), (255, 100, 0)).save(buf, format="PNG")
        buf.seek(0)
        up = self.client.post(
            "/api/v1/media/upload",
            files={"file": ("sample.png", buf, "image/png")},
            headers=self.headers,
        )
        self.assertEqual(up.status_code, 200)
        uploaded = up.json()
        self.assertEqual((uploaded["width"], uploaded["height"]), (16, 16))

        fetched = self.client.get(uploaded["url"], headers=self.headers)
        self.assertEqual(fetched.status_code, 200)
        self.assertTrue(fetched.content.startswith(b"\x89PNG"))

    def _gallery_finds_folders_the_shared_index_never_saw(self):
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.features.gallery import index_store
        from ruinedfooocus.server.routes.gallery import _get_browser

        output = Path(shared.path_manager.model_paths["temp_outputs_path"]) / "2026-01-01"
        output.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(output / "older.png")
        self.addCleanup((output / "older.png").unlink)
        browser = _get_browser()
        browser._rf_checked_folders = None
        with index_store.index_connection(browser) as connection:  # Another profile scanned last.
            connection.execute("DELETE FROM images")
            connection.execute("UPDATE library_snapshot SET revision=5, roots='[\"x:/other\"]'")
            connection.commit()

        def names():
            items = self.client.get("/api/v1/gallery", headers=self.headers).json()["items"]
            return [item["filename"] for item in items]

        with patch.object(index_store, "incremental_scan", side_effect=OSError("locked")):
            self.assertEqual(names(), [])
        self.assertIn("older.png", names())

    def test_prompting_models_gallery_and_editor_session(self):
        styles = self.client.get("/api/v1/prompting/styles", headers=self.headers)
        self.assertEqual(styles.status_code, 200)
        self.assertIsInstance(styles.json()["styles"], list)

        baked = self.client.post(
            "/api/v1/prompting/styles/bake",
            json={"prompt": "a red fox", "negative_prompt": "", "styles": []},
            headers=self.headers,
        )
        self.assertEqual(baked.status_code, 200)
        self.assertEqual(baked.json()["prompt"], "a red fox")

        installed = self.client.get("/api/v1/models/installed", headers=self.headers)
        self.assertEqual(installed.status_code, 200)
        self.assertIn("items", installed.json())

        catalogue = self.client.get("/api/v1/models/catalogue", headers=self.headers)
        self.assertEqual(catalogue.status_code, 200)
        self.assertIn("items", catalogue.json())

        gallery = self.client.get("/api/v1/gallery", headers=self.headers)
        self.assertEqual(gallery.status_code, 200)
        self.assertIn("items", gallery.json())

        self._gallery_finds_folders_the_shared_index_never_saw()

        # 3D models upload (streamed to disk) for the Editor's media workflows; empty
        # files and unknown suffixes are refused.
        model = self.client.post(
            "/api/v1/media/upload",
            files={"file": ("mesh.glb", io.BytesIO(b"glTF" + bytes(60)), "model/gltf-binary")},
            headers=self.headers,
        )
        self.assertEqual(model.status_code, 200)
        self.assertEqual(model.json()["size"], 64)
        self.assertTrue(model.json()["path"].endswith(".glb"))
        empty = self.client.post(
            "/api/v1/media/upload",
            files={"file": ("clip.mp4", io.BytesIO(b""), "video/mp4")},
            headers=self.headers,
        )
        self.assertEqual(empty.status_code, 400)
        unknown = self.client.post(
            "/api/v1/media/upload",
            files={"file": ("tool.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
            headers=self.headers,
        )
        self.assertEqual(unknown.status_code, 400)

        # Create an editor session from a fresh upload, paint on it, and undo
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (10, 20, 30)).save(buf, format="PNG")
        buf.seek(0)
        up = self.client.post(
            "/api/v1/media/upload",
            files={"file": ("edit_src.png", buf, "image/png")},
            headers=self.headers,
        ).json()
        sess = self.client.post(
            "/api/v1/editor/sessions",
            json={"source": "upload", "path": up["path"]},
            headers=self.headers,
        )
        self.assertEqual(sess.status_code, 200)
        sid = sess.json()["session_id"]

        buf2 = io.BytesIO()
        Image.new("RGBA", (32, 32), (255, 255, 255, 255)).save(buf2, format="PNG")
        import base64

        b64_png = "data:image/png;base64," + base64.b64encode(buf2.getvalue()).decode("ascii")
        painted = self.client.post(
            f"/api/v1/editor/sessions/{sid}/paint",
            json={"image_data": b64_png, "save_to_gallery": False},
            headers=self.headers,
        )
        self.assertEqual(painted.status_code, 200)
        self.assertTrue(painted.json()["can_undo"])

        undone = self.client.post(f"/api/v1/editor/sessions/{sid}/undo", headers=self.headers)
        self.assertEqual(undone.status_code, 200)
        self.assertFalse(undone.json()["can_undo"])

    def test_websocket_connection_and_ping_pong(self):
        # Missing token fails handshake
        from starlette.websockets import WebSocketDisconnect

        with self.assertRaises(WebSocketDisconnect):
            with self.client.websocket_connect("/api/v1/ws"):
                pass

        with self.client.websocket_connect(f"/api/v1/ws?token={self.token}") as ws:
            hello = ws.receive_json()
            self.assertEqual(hello["type"], "system.connected")
            ws.send_text("ping")
            pong = ws.receive_json()
            self.assertEqual(pong["type"], "system.pong")

    def test_part_b_comfy_capabilities_and_routes(self):
        cfg = self.client.get("/api/v1/generation/model-config", headers=self.headers)
        self.assertEqual(cfg.status_code, 200)
        cfg_body = cfg.json()
        for key in (
            "family_flags",
            "image_guidance",
            "control_recipes",
            "controlnet_presets",
            "hires_upscalers",
            "reference_adapter",
        ):
            self.assertIn(key, cfg_body)

        caps = self.client.get("/api/v1/editor/capabilities", headers=self.headers)
        self.assertEqual(caps.status_code, 200)
        caps_body = caps.json()
        for key in (
            "upscalers",
            "depth_utilities",
            "filter_modes",
            "shader_effects",
            "composition_modes",
            "coco_classes",
        ):
            self.assertIn(key, caps_body)
        self.assertGreater(len(caps_body["depth_utilities"]), 0)
        # The Editor names upscaler files the way Create does.
        self.assertEqual(
            caps_body["upscaler_labels"]["RealESRGAN_x2plus.pth"], "2× General (RealESRGAN)"
        )
        self.assertNotIn("FSR", str(caps_body["upscaler_labels"]) + str(caps_body["upscalers"]))
        self.assertGreater(len(caps_body["shader_effects"]), 0)

        popular = self.client.get(
            "/api/v1/models/popular", params={"source": "ComfyUI"}, headers=self.headers
        )
        self.assertEqual(popular.status_code, 200)
        pop_body = popular.json()
        self.assertEqual(pop_body["source"], "ComfyUI")
        self.assertIn("ComfyUI", pop_body["sources"])
        self.assertIn("ComfyUI", pop_body["categories"])
        self.assertIsInstance(pop_body["items"], list)

        civitai = self.client.get(
            "/api/v1/models/popular", params={"source": "Civitai"}, headers=self.headers
        )
        self.assertEqual(civitai.status_code, 200)
        civ_body = civitai.json()
        self.assertEqual(civ_body["source"], "Civitai")
        self.assertIsInstance(civ_body["items"], list)
        self.assertNotIn("unpack", str(civ_body.get("status", "")))

        for kind in ("controlnets", "chat", "vae", "text_encoders"):
            res = self.client.get(
                "/api/v1/models/installed", params={"kind": kind}, headers=self.headers
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertIn("items", body)
            self.assertIn("total", body)

        chat_models = self.client.get("/api/v1/chat/models", headers=self.headers)
        self.assertEqual(chat_models.status_code, 200)
        cm_body = chat_models.json()
        self.assertIn("active_model", cm_body)
        self.assertIn("vision_projector", cm_body)

        # Assistant create + delete round-trip inside isolated test data dir
        created = self.client.post(
            "/api/v1/chat/assistants",
            json={"name": "Test Helper", "system": "Be brief and accurate."},
            headers=self.headers,
        )
        self.assertEqual(created.status_code, 200)
        ident = created.json()["identity"]
        self.assertTrue(ident.startswith("user:"))

        listed = self.client.get("/api/v1/chat/assistants", headers=self.headers)
        self.assertEqual(listed.status_code, 200)
        self.assertTrue(any(a["identity"] == ident for a in listed.json()["assistants"]))

        deleted = self.client.delete(f"/api/v1/chat/assistants/{ident}", headers=self.headers)
        self.assertEqual(deleted.status_code, 200)
        self.assertEqual(deleted.json()["deleted"], ident)

        # Settings update persists cleanly
        before = self.client.get("/api/v1/settings", headers=self.headers)
        self.assertEqual(before.status_code, 200)
        orig_port = before.json()["values"].get("startup_port", 7860)

        upd = self.client.put(
            "/api/v1/settings",
            json={"values": {"startup_port": 7899}},
            headers=self.headers,
        )
        self.assertEqual(upd.status_code, 200)
        self.assertEqual(upd.json()["values"]["startup_port"], 7899)

        after = self.client.get("/api/v1/settings", headers=self.headers)
        self.assertEqual(after.json()["values"]["startup_port"], 7899)
        self.assertGreater(len(after.json()["rag_embedding_choices"]), 0)
        self.assertIn("High", after.json()["reasoning_choices"]["chat_effort"])

        rag_upd = self.client.put(
            "/api/v1/settings",
            json={
                "values": {
                    "rag_embedding_device": "CPU",
                    "llm_chat_reasoning_effort": "High",
                }
            },
            headers=self.headers,
        )
        self.assertEqual(rag_upd.status_code, 200)
        self.assertEqual(rag_upd.json()["values"]["rag_embedding_device"], "CPU")
        self.assertEqual(rag_upd.json()["values"]["llm_chat_reasoning_effort"], "High")

        self.client.put(
            "/api/v1/settings",
            json={
                "values": {
                    "startup_port": orig_port,
                    "rag_embedding_device": before.json()["values"].get(
                        "rag_embedding_device", "Auto"
                    ),
                    "llm_chat_reasoning_effort": before.json()["values"].get(
                        "llm_chat_reasoning_effort", "Auto"
                    ),
                }
            },
            headers=self.headers,
        )

    def test_route_preview_names_the_workflow_a_job_would_run(self):
        from ruinedfooocus.features.generation import comfy_templates

        import sys
        import types

        # The worker module needs ComfyUI; the route only uses its job preparation.
        async_worker = types.SimpleNamespace(capture_image_data=lambda data: data)
        stub = patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": async_worker})
        stub.start()
        self.addCleanup(stub.stop)
        body = {"prompt": "p", "checkpoint": "krea2.safetensors"}
        with (
            patch.object(
                comfy_templates,
                "_candidate",
                return_value=("image_krea2_turbo_t2i_int8", "x", None),
            ) as candidate,
            patch.object(
                comfy_templates,
                "mode_templates",
                return_value=[("Text to Image", "image_krea2_turbo_t2i_int8")],
            ),
        ):
            found = self.client.post("/api/v1/generation/route", json=body, headers=self.headers)
        self.assertEqual(found.status_code, 200)
        self.assertEqual(found.json()["template"], "image_krea2_turbo_t2i_int8")
        self.assertIn("rows", found.json()["sampling"])
        self.assertIsInstance(found.json()["options"], list)
        self.assertTrue(found.json()["mode"])
        # The job's own settings are what is routed.
        self.assertEqual(candidate.call_args.args[0]["prompt"], "p")
        with (
            patch.object(comfy_templates, "_candidate", return_value="no template"),
        ):
            none = self.client.post("/api/v1/generation/route", json=body, headers=self.headers)
        self.assertEqual(none.json(), {"template": None, "mode": None, "reason": "no template"})

    def test_sampling_overrides_offline_toggle_and_chat_catalogue(self):
        # Sampling table returns valid choices and PUT /model-overrides updates & resets
        cfg = self.client.get("/api/v1/generation/model-config", headers=self.headers)
        self.assertEqual(cfg.status_code, 200)
        rows = cfg.json()["sampling"]["rows"]
        sampler_row = next((r for r in rows if r["key"] == "sampler_name"), None)
        scheduler_row = next((r for r in rows if r["key"] == "scheduler"), None)
        self.assertIsNotNone(sampler_row)
        self.assertEqual(sampler_row["kind"], "select")
        self.assertGreater(len(sampler_row["choices"]), 1)
        self.assertIsNotNone(scheduler_row)
        self.assertEqual(scheduler_row["kind"], "select")
        self.assertGreater(len(scheduler_row["choices"]), 1)

        alt_sampler = sampler_row["choices"][-1]
        edited = self.client.put(
            "/api/v1/generation/model-overrides",
            json={
                "checkpoint": "",
                "action": "edit",
                "field": "sampler_name",
                "value": alt_sampler,
            },
            headers=self.headers,
        )
        self.assertEqual(edited.status_code, 200)
        edited_sampler = next(
            r for r in edited.json()["sampling"]["rows"] if r["key"] == "sampler_name"
        )
        self.assertEqual(edited_sampler["value"], alt_sampler)

        reset = self.client.put(
            "/api/v1/generation/model-overrides",
            json={"checkpoint": "", "action": "reset_all"},
            headers=self.headers,
        )
        self.assertEqual(reset.status_code, 200)

        # One change here does not take over what was set for another model.
        import ruinedfooocus.app.state as state

        custom = state.performance_settings.CUSTOM_PERFORMANCE
        other = {"performance": custom, "performance_model": "other.safetensors"}
        with patch.dict(state.settings.default_settings, {**other, "custom_steps": 77}):
            answer = self.client.put(
                "/api/v1/generation/model-overrides",
                json={
                    "checkpoint": "",
                    "action": "edit",
                    "field": "sampler_name",
                    "value": alt_sampler,
                    "performance": custom,
                },
                headers=self.headers,
            )
            self.assertEqual(answer.status_code, 200)
            self.assertNotEqual(state.settings.default_settings["custom_steps"], 77)

        # A sampling edit returns the selected workflow's options, not Automatic's.
        with patch(
            "ruinedfooocus.features.generation.template_options.build_model_template_payload",
            side_effect=lambda name, picked="", locale="en": {"picked": picked, "options": []},
        ) as built:
            kept = self.client.put(
                "/api/v1/generation/model-overrides",
                json={
                    "checkpoint": "",
                    "action": "edit",
                    "field": "sampler_name",
                    "value": alt_sampler,
                    "workflow": "image_anima_lllite_depth_control_to_image",
                },
                headers=self.headers,
            )
        self.assertEqual(kept.status_code, 200)
        self.assertEqual(
            built.call_args.kwargs["picked"], "image_anima_lllite_depth_control_to_image"
        )
        self.assertEqual(
            kept.json()["templates"]["picked"], "image_anima_lllite_depth_control_to_image"
        )

        # Offline / Online toggle
        import ruinedfooocus.app.state as shared

        orig_offline = bool(shared.models.offline)
        try:
            with patch.object(shared.models, "start_metadata_updates"):
                online = self.client.post(
                    "/api/v1/system/offline",
                    json={"offline": False},
                    headers=self.headers,
                )
                self.assertEqual(online.status_code, 200)
                self.assertFalse(online.json()["offline"])
                self.assertFalse(self.client.get("/api/v1/health").json()["offline"])

                offline = self.client.post(
                    "/api/v1/system/offline",
                    json={"offline": True},
                    headers=self.headers,
                )
                self.assertEqual(offline.status_code, 200)
                self.assertTrue(offline.json()["offline"])
        finally:
            self.client.post(
                "/api/v1/system/offline",
                json={"offline": orig_offline},
                headers=self.headers,
            )

        # Chat models includes GGUF catalogue and runtime info
        cm = self.client.get("/api/v1/chat/models", headers=self.headers)
        self.assertEqual(cm.status_code, 200)
        cm_body = cm.json()
        for key in ("models", "catalogue", "active_model", "runtime_info", "selected"):
            self.assertIn(key, cm_body)

        # Model catalogue categorizes chat entries and refresh works
        chat_cat = self.client.get(
            "/api/v1/models/catalogue", params={"category": "chat"}, headers=self.headers
        )
        self.assertEqual(chat_cat.status_code, 200)
        self.assertTrue(all(item["category"] == "chat" for item in chat_cat.json()["items"]))

        refreshed = self.client.post("/api/v1/models/refresh", headers=self.headers)
        self.assertEqual(refreshed.status_code, 200)
        self.assertIn("upscalers", refreshed.json())

        # Editor validation errors return 400 cleanly
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (40, 50, 60)).save(buf, format="PNG")
        buf.seek(0)
        up = self.client.post(
            "/api/v1/media/upload",
            files={"file": ("ed_val.png", buf, "image/png")},
            headers=self.headers,
        ).json()
        sid = self.client.post(
            "/api/v1/editor/sessions",
            json={"source": "upload", "path": up["path"]},
            headers=self.headers,
        ).json()["session_id"]

        bad_outpaint = self.client.post(
            f"/api/v1/editor/sessions/{sid}/run",
            json={"action": "outpaint", "options": {"top": 0, "bottom": 0, "left": 0, "right": 0}},
            headers=self.headers,
        )
        self.assertEqual(bad_outpaint.status_code, 400)

        bad_compose = self.client.post(
            f"/api/v1/editor/sessions/{sid}/run",
            json={"action": "compose", "options": {}},
            headers=self.headers,
        )
        self.assertEqual(bad_compose.status_code, 400)

        # A file that is not a picture is refused with 415, not a server error.
        not_image = Path(up["path"]).with_name("ed_val.ini")
        not_image.write_text("[section]\nkey=value\n", encoding="utf-8")
        refused = self.client.post(
            "/api/v1/editor/sessions",
            json={"source": "upload", "path": str(not_image)},
            headers=self.headers,
        )
        self.assertEqual(refused.status_code, 415)
        item = self.client.get(
            "/api/v1/gallery/item", params={"path": str(not_image)}, headers=self.headers
        )
        self.assertEqual(item.status_code, 415)
        # A picture's details name where it is.
        picture = self.client.get(
            "/api/v1/gallery/item", params={"path": up["path"]}, headers=self.headers
        )
        self.assertEqual(picture.status_code, 200, picture.text)
        self.assertEqual(picture.json()["metadata"]["File Path"], str(Path(up["path"]).resolve()))

    def test_popular_comfyui_previews_and_media_serving(self) -> None:
        resp = self.client.get(
            "/api/v1/models/popular?source=ComfyUI",
            headers=self.headers,
        )
        self.assertEqual(resp.status_code, 200)
        items = resp.json().get("items", [])
        self.assertTrue(items, "Expected ComfyUI templates in popular items")
        preview_urls = [it.get("preview_url") for it in items if it.get("preview_url")]
        self.assertTrue(preview_urls, "Expected at least one ComfyUI template preview_url")
        media_resp = self.client.get(preview_urls[0], headers=self.headers)
        self.assertEqual(media_resp.status_code, 200)
        self.assertGreater(len(media_resp.content), 0)

    def test_hardware_and_resolved_paths_and_gallery_root(self) -> None:
        hw_resp = self.client.get("/api/v1/hardware", headers=self.headers)
        self.assertEqual(hw_resp.status_code, 200)
        hw = hw_resp.json()
        self.assertIsInstance(hw.get("adapters"), list)
        backends = hw.get("image_backends", [])
        backend_ids = {b.get("id") for b in backends if isinstance(b, dict)}
        self.assertEqual(backend_ids, {"auto", "rocm", "cuda", "xpu", "openvino", "cpu"})

        paths_resp = self.client.get("/api/v1/settings/paths", headers=self.headers)
        self.assertEqual(paths_resp.status_code, 200)
        pdata = paths_resp.json()
        self.assertTrue(pdata.get("app_root"))
        self.assertTrue(pdata.get("data_root"))
        resolved = pdata.get("resolved_paths", {})
        self.assertIsInstance(resolved, dict)
        self.assertTrue(resolved)
        for val in resolved.values():
            self.assertIsInstance(val, str)
            self.assertTrue(val)
            self.assertNotIn("WindowsPath(", val)

        gal_resp = self.client.get("/api/v1/gallery", headers=self.headers)
        self.assertEqual(gal_resp.status_code, 200)
        gdata = gal_resp.json()
        self.assertTrue(gdata.get("outputs_root"))
        self.assertIn("items", gdata)
        self.assertIn("total", gdata)
        self.assertIn("page", gdata)
        self.assertIn("pages", gdata)

    def test_bootstrap_default_preview_and_hardware_support_matrix(self) -> None:
        boot_resp = self.client.get("/api/v1/bootstrap", headers=self.headers)
        self.assertEqual(boot_resp.status_code, 200)
        default_img_url = boot_resp.json().get("default_image_url")
        self.assertTrue(default_img_url)
        img_resp = self.client.get(default_img_url, headers=self.headers)
        self.assertEqual(img_resp.status_code, 200)
        self.assertIn("image/png", img_resp.headers.get("content-type", ""))

        hw_resp = self.client.get("/api/v1/hardware", headers=self.headers)
        self.assertEqual(hw_resp.status_code, 200)
        matrix = hw_resp.json().get("support_matrix", {})
        group_ids = {g.get("id") for g in matrix.get("groups", [])}
        self.assertEqual(group_ids, {"image", "chat", "rembg"})

        sel_resp = self.client.post(
            "/api/v1/hardware/select",
            json={"target_id": "image:auto"},
            headers=self.headers,
        )
        self.assertEqual(sel_resp.status_code, 200)
        self.assertEqual(
            sel_resp.json().get("support_matrix", {}).get("groups", [{}])[0].get("id"), "image"
        )

    @patch("ruinedfooocus.packaging.hardware_inventory.detect_gpus")
    def test_hardware_does_not_offer_xpu_on_older_iris_xe(self, detect_gpus):
        detect_gpus.return_value = [
            {"vendor": "intel", "name": "11th Gen Core Processor GT2 [Iris Xe Graphics]"}
        ]
        # Unsupported rows are hidden unless asked for (Settings' switch).
        hidden = self.client.get("/api/v1/hardware", headers=self.headers).json()
        image = next(g for g in hidden["support_matrix"]["groups"] if g["id"] == "image")
        self.assertNotIn("image:xpu", [row["id"] for row in image["rows"]])
        response = self.client.get(
            "/api/v1/hardware?include_unavailable=true", headers=self.headers
        )
        self.assertEqual(response.status_code, 200)
        image = next(
            group for group in response.json()["support_matrix"]["groups"] if group["id"] == "image"
        )
        xpu = next(row for row in image["rows"] if row["id"] == "image:xpu")
        self.assertEqual(xpu["status"], "unavailable")
        self.assertFalse(xpu["canInstall"])
        refused = self.client.post(
            "/api/v1/hardware/select", json={"target_id": "image:xpu"}, headers=self.headers
        )
        self.assertEqual(refused.status_code, 400)

    def test_an_unknown_llama_build_is_not_saved(self):
        for route in ("select", "install"):
            with (
                patch("ruinedfooocus.server.routes.system._offline", return_value=False),
                patch(
                    "ruinedfooocus.packaging.startup_options.skip_dependency_install",
                    return_value=False,
                ),
            ):
                reply = self.client.post(
                    f"/api/v1/hardware/{route}",
                    json={"target_id": "llama:Nonsense"},
                    headers=self.headers,
                )
            self.assertEqual(reply.status_code, 400, reply.text)
        values = self.client.get("/api/v1/settings", headers=self.headers).json()["values"]
        self.assertNotEqual(values.get("llama_backend"), "Nonsense")

    def test_styles_changelog_cache_stats_and_editor_transform_capabilities(self) -> None:
        styles_resp = self.client.get("/api/v1/prompting/styles", headers=self.headers)
        self.assertEqual(styles_resp.status_code, 200)
        styles = styles_resp.json().get("styles", [])
        self.assertTrue(styles)
        first = styles[0]
        self.assertTrue(first.get("name"))
        self.assertTrue(first.get("label"))

        bake_resp = self.client.post(
            "/api/v1/prompting/styles/bake",
            json={"prompt": "a cat", "negative_prompt": "", "styles": [first["name"]]},
            headers=self.headers,
        )
        self.assertEqual(bake_resp.status_code, 200)
        self.assertIn("a cat", bake_resp.json().get("prompt", ""))

        log_resp = self.client.get("/api/v1/changelog", headers=self.headers)
        self.assertEqual(log_resp.status_code, 200)
        self.assertTrue(log_resp.json().get("markdown"))

        cache_resp = self.client.get("/api/v1/maintenance/cache-stats", headers=self.headers)
        self.assertEqual(cache_resp.status_code, 200)
        cdata = cache_resp.json()
        self.assertTrue(cdata.get("roots"))
        self.assertTrue(cdata.get("categories"))

        caps_resp = self.client.get("/api/v1/editor/capabilities", headers=self.headers)
        self.assertEqual(caps_resp.status_code, 200)
        caps = caps_resp.json()
        self.assertIn("resize", caps.get("transform_operations", []))
        self.assertIn("blend", caps.get("color_operations", []))
        self.assertIn("grow", caps.get("mask_operations", []))
        self.assertIn("wevisone_models", caps)
        self.assertIsInstance(caps["wevisone_models"], list)
        self.assertEqual(caps.get("curve_interpolations"), ["monotone_cubic", "linear"])

    def test_one_button_options_and_changed_options_apply(self) -> None:
        options = self.client.get("/api/v1/prompting/one-button/options", headers=self.headers)
        self.assertEqual(options.status_code, 200)
        self.assertIn("Standard", options.json()["presets"])
        made = self.client.post(
            "/api/v1/prompting/one-button",
            json={"preset": "Standard", "prefix": "TESTPREFIX", "suffix": "TESTSUFFIX"},
            headers=self.headers,
        )
        self.assertEqual(made.status_code, 200)
        prompt = made.json()["prompt"]
        self.assertTrue(prompt.startswith("TESTPREFIX"))
        self.assertIn("TESTSUFFIX", prompt)

    def test_variations_keep_prompt_syntax_and_offer_a_batch(self) -> None:
        made = self.client.post(
            "/api/v1/prompting/variations",
            json={"prompt": "a fox in a {snowy|misty} forest", "mode": "words", "count": 2},
            headers=self.headers,
        )
        self.assertEqual(made.status_code, 200)
        body = made.json()
        self.assertEqual(len(body["candidates"]), 2)
        self.assertTrue(all("{snowy|misty}" in text for text in body["candidates"]))
        self.assertEqual(body["batch_prompt"].count("\n---\n"), 2)

    def test_editor_curves_and_wevisone_routes_forward_options(self) -> None:
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (80, 120, 160)).save(buf, format="PNG")
        up = self.client.post(
            "/api/v1/media/upload",
            files={"file": ("curves.png", buf.getvalue(), "image/png")},
            headers=self.headers,
        )
        self.assertEqual(up.status_code, 200)
        sid = self.client.post(
            "/api/v1/editor/sessions",
            json={"source": "upload", "path": up.json()["path"]},
            headers=self.headers,
        ).json()["session_id"]

        captured = []

        def fake_images(api_payload, selected, owner=None):
            captured.append(dict(api_payload))
            return {"fake_job": True}

        with (
            patch("ruinedfooocus.app.api_runtime.images", side_effect=fake_images),
            patch(
                "ruinedfooocus.app.api_runtime.wait_for_result",
                return_value={"images": []},
            ),
        ):
            res_curves = self.client.post(
                f"/api/v1/editor/sessions/{sid}/run",
                json={
                    "action": "adjust-image",
                    "options": {
                        "utility_type": "image-curves",
                        "curve_master": [[0.0, 0.0], [0.5, 0.7], [1.0, 1.0]],
                        "curve_interpolation": "linear",
                    },
                },
                headers=self.headers,
            )
            self.assertEqual(res_curves.status_code, 200)

            res_matte = self.client.post(
                f"/api/v1/editor/sessions/{sid}/run",
                json={
                    "action": "wevisone-matte",
                    "tool_resource": "/models/clip/wevisone-2b.safetensors",
                    "options": {
                        "wevisone_query": "orange cat",
                        "wevisone_max_length": 2048,
                        "wevisone_output": "mask",
                    },
                },
                headers=self.headers,
            )
            self.assertEqual(res_matte.status_code, 200)

        self.assertEqual(len(captured), 2)
        self.assertEqual(captured[0]["controlnet"], {"type": "image-curves"})
        self.assertEqual(captured[0]["curve_interpolation"], "linear")
        self.assertEqual(captured[0]["curve_master"], [[0.0, 0.0], [0.5, 0.7], [1.0, 1.0]])
        self.assertEqual(captured[1]["controlnet"], {"type": "wevisone-matte"})
        self.assertEqual(captured[1]["wevisone_model"], "/models/clip/wevisone-2b.safetensors")
        self.assertEqual(captured[1]["wevisone_query"], "orange cat")
        self.assertEqual(captured[1]["wevisone_max_length"], 2048)
        self.assertEqual(captured[1]["wevisone_output"], "mask")

    def test_chat_vision_reviewers_fallback_and_image_tools_routing(self) -> None:
        models_resp = self.client.get("/api/v1/chat/models", headers=self.headers)
        self.assertEqual(models_resp.status_code, 200)
        mbody = models_resp.json()
        reviewer_ids = [r["value"] for r in mbody.get("vision_reviewers", [])]
        self.assertIn("auto", reviewer_ids)
        self.assertIn("florence", reviewer_ids)

        buf = io.BytesIO()
        Image.new("RGB", (32, 32), (200, 100, 50)).save(buf, format="PNG")
        up = self.client.post(
            "/api/v1/media/upload",
            files={"file": ("cat.png", buf.getvalue(), "image/png")},
            headers=self.headers,
        )
        self.assertEqual(up.status_code, 200)
        up_path = up.json()["path"]

        captured_chat = []

        def fake_chat(req_body, selected):
            captured_chat.append(req_body)
            return {"fake": True}

        with (
            patch(
                "ruinedfooocus.app.api_runtime.configured_chat_model",
                return_value=("chat/text-only.gguf", {"path": "C:/models/text-only.gguf"}),
            ),
            patch(
                "ruinedfooocus.features.chat.llama_vision.requested_vision",
                return_value=False,
            ),
            patch(
                "ruinedfooocus.server.routes.chat._caption_image_fallback",
                return_value="A warm orange square.",
            ) as mock_caption,
            patch("ruinedfooocus.app.api_runtime.chat", side_effect=fake_chat),
            patch(
                "ruinedfooocus.app.api_runtime.wait_for_result",
                return_value={"choices": [{"message": {"content": "I see an orange square."}}]},
            ),
        ):
            chat_resp = self.client.post(
                "/api/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "What is in this image?"}],
                    "images": [up_path],
                    "vision_reviewer": "florence",
                    "stream": False,
                },
                headers=self.headers,
            )
            self.assertEqual(chat_resp.status_code, 200)
            mock_caption.assert_called_once()
            self.assertEqual(len(captured_chat), 1)
            msg_text = captured_chat[0]["messages"][-1]["content"]
            self.assertIn("A warm orange square.", msg_text)

        submitted_tasks = []

        def fake_add_task(gen_data):
            submitted_tasks.append(dict(gen_data))
            return 999

        def fake_result(tid, **_kwargs):
            return ("results", [{"role": "assistant", "content": "Done."}])

        import sys

        fake_worker = SimpleNamespace(
            add_task=fake_add_task,
            registry=SimpleNamespace(result=fake_result),
            interrupt_processing=lambda _tid: None,
        )

        with (
            patch(
                "ruinedfooocus.app.api_runtime.configured_chat_model",
                return_value=("chat/text-only.gguf", {"path": "C:/models/text-only.gguf"}),
            ),
            patch(
                "ruinedfooocus.features.chat.llama_vision.requested_vision",
                return_value=False,
            ),
            patch(
                "ruinedfooocus.features.chat.llama_models.local_models",
                return_value={"qwen-vl.gguf": "C:/models/qwen-vl.gguf"},
            ),
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": fake_worker}),
        ):
            stream_resp = self.client.post(
                "/api/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": "Draw a red balloon"}],
                    "image_tool_mode": "run",
                    "force_image": False,
                    "update_create_prompt": True,
                    "vision_reviewer": "qwen-vl.gguf",
                    "image_detail": "high",
                    "images": [up_path],
                    "stream": True,
                },
                headers=self.headers,
            )
            self.assertEqual(stream_resp.status_code, 200)
            self.assertEqual(len(submitted_tasks), 1)
            task = submitted_tasks[0]
            self.assertFalse(task["force_image"])
            self.assertTrue(task["enable_image_generation"])
            self.assertTrue(task["update_create_prompt"])
            self.assertEqual(task["image_detail"], "high")
            self.assertEqual(task["image_source"], "Uploaded image")
            self.assertTrue(task["vision_enabled"])
            self.assertEqual(task["vision_model"], "C:/models/qwen-vl.gguf")


if __name__ == "__main__":
    unittest.main()


class EditorHistoryTests(unittest.TestCase):
    def test_a_full_history_store_drops_the_oldest(self) -> None:
        import tempfile

        from ruinedfooocus.features.gallery.editor_session import EditorSessionStore

        with tempfile.TemporaryDirectory() as tmp:
            image = Path(tmp) / "source.png"
            Image.new("RGB", (8, 8), "red").save(image)
            store = EditorSessionStore(Path(tmp) / "sessions", max_sessions=2)
            first = store.start(image, owner=("test",))
            store.start(image, owner=("test",))
            # Windows can give consecutive manifests the same modification time.
            import os

            for manifest in store.root.glob("*.json"):
                os.utime(manifest, (100, 100))
            third = store.start(image, owner=("test",))
            names = {path.stem for path in (Path(tmp) / "sessions").glob("*.json")}
            self.assertEqual(len(names), 2)
            self.assertNotIn(first.session_id, names)
            self.assertIn(third.session_id, names)


class WebSocketQueueTests(unittest.TestCase):
    def message(self, kind, job_id):
        return {"type": kind, "timestamp": 0, "payload": {"job_id": job_id}}

    def test_progress_is_merged_and_finish_events_are_kept(self) -> None:
        from ruinedfooocus.server import ws

        client = ws._Client(websocket=None, owner=("ui", "local"))
        client.push(self.message("job.progress", 1))
        client.push(self.message("job.progress", 1))
        client.push(self.message("job.progress", 2))
        self.assertEqual(len(client.pending), 2)
        with patch.object(ws, "MAX_PENDING", 3):
            client.push(self.message("job.completed", 1))
            client.push(self.message("job.failed", 2))
            client.push(self.message("job.progress", 3))
        kinds = [m["type"] for m in client.pending]
        self.assertIn("job.completed", kinds)
        self.assertIn("job.failed", kinds)
        self.assertLessEqual(len(client.pending), 3)


class CivitaiClassTests(unittest.TestCase):
    def test_civitai_listing_requests_the_selected_maturity_filter(self):
        from ruinedfooocus.features.models import popular_models

        with patch.object(popular_models, "_get_json", return_value={"items": []}) as request:
            for enabled in (False, True):
                popular_models.query(
                    "Civitai", "LoRAs", "Newest", "This week", include_mature=enabled
                )
                self.assertEqual(request.call_args.args[1]["nsfw"], str(enabled).lower())

    def test_file_classes_replace_labels_and_mark_login_files(self) -> None:
        import json
        import tempfile

        from ruinedfooocus.features.models import popular_models

        entries = [
            {"sha256": "a", "family": "SDXL", "base": "Illustrious"},
            {"sha256": "b", "family": "Krea2"},
            {"sha256": "c", "family": "SDXL"},
            {"sha256": "d", "family": "Anima"},
        ]
        classes = {
            "a": {"class": "SDXL"},
            "b": {"error": "login"},
            "c": {"class": "NoSuchClass"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "civitai-classes.json").write_text(json.dumps(classes), encoding="utf-8")
            rows = {"t": {"class": "SDXL"}}
            with (
                patch("ruinedfooocus.backends.comfy.template_classes.load", return_value=rows),
                patch("ruinedfooocus.core.secrets.get", return_value="") as secret,
            ):
                kept, hidden = popular_models.apply_file_classes(entries, tmp)
                secret.return_value = "stored-key"
                authenticated, _ = popular_models.apply_file_classes(entries, tmp)
                self.assertNotIn("needs_login", authenticated[1])
        self.assertEqual(hidden, 1)
        self.assertEqual([e["sha256"] for e in kept], ["a", "b", "d"])
        self.assertEqual(kept[0]["family_source"], "file")
        self.assertTrue(kept[1]["needs_login"])
        self.assertNotIn("family_source", kept[2])

    def test_civitai_picks_an_installable_lora_and_uses_hash_instead_of_rounded_size(self):
        from ruinedfooocus.features.models import popular_models

        selected = {
            "name": "usable.safetensors",
            "hashes": {"SHA256": "a" * 64},
            "downloadUrl": "https://civitai.com/api/download/models/1",
            "sizeKB": 30.1,
        }
        item = {
            "type": "LORA",
            "modelVersions": [
                {
                    "id": 1,
                    "baseModel": "SDXL",
                    "files": [
                        {"name": "training.zip", "primary": True},
                        selected,
                    ],
                }
            ],
        }
        with patch.object(popular_models, "supported_family", return_value="SDXL"):
            [entry] = popular_models.parse_civitai([item], "LoRAs")
        self.assertEqual(entry["file"], "usable.safetensors")
        self.assertIsNone(popular_models.verification_size(entry))

    def test_civitai_paid_versions_are_marked_and_video_loras_go_to_video(self):
        from ruinedfooocus.features.models import model_media, popular_models

        file = {
            "name": "slider.safetensors",
            "hashes": {"SHA256": "b" * 64},
            "downloadUrl": "https://civitai.com/api/download/models/3",
            "sizeKB": 1600,
        }
        item = {
            "type": "LORA",
            "name": "Slider",
            "modelVersions": [
                {
                    "id": 3,
                    "baseModel": "MiniMax H3",
                    "paidAccess": {"permanent": True},
                    "files": [file],
                }
            ],
        }
        with patch.object(popular_models, "supported_family", return_value="MiniMaxH3"):
            [entry] = popular_models.parse_civitai([item], "LoRAs")
        self.assertTrue(entry["paid"])
        manager = SimpleNamespace(
            get_model_folders=lambda folder: [],
            download_destination=lambda folder, name, media: f"models/{media}/{folder}/{name}",
        )
        # ComfyUI's templates say MiniMax H3 makes video; its name has no video word.
        with patch.object(model_media, "class_media", return_value="video"):
            path = popular_models.installed_path(entry, manager)
        self.assertEqual(Path(path).as_posix(), "models/video/loras/slider.safetensors")

    def test_civitai_video_base_names_map_to_the_classes_comfyui_detects(self):
        from ruinedfooocus.features.models import popular_models

        # The classes ComfyUI's workflow map lists, each runnable here.
        with (
            patch(
                "ruinedfooocus.backends.comfy.template_classes.known_classes",
                return_value={"WAN21_T2V", "WAN21_I2V", "WAN22_T2V", "LTXV", "LTXAV"},
            ),
            patch("ruinedfooocus.features.models.image_scope.retired_family", return_value=False),
        ):
            names = {
                "Wan Video 2.2 T2V-A14B": "WAN21_T2V",
                "Wan Video 2.2 I2V-A14B": "WAN21_I2V",
                "Wan Video 2.2 TI2V-5B": "WAN22_T2V",
                "LTXV": "LTXV",
                "LTXV 2.3": "LTXAV",
            }
            for name, model_class in names.items():
                self.assertEqual(popular_models.supported_family(name), model_class, name)

    def test_civitai_lycoris_counts_as_a_lora_and_upscalers_need_no_family(self):
        from ruinedfooocus.features.models import popular_models

        def item(kind, base, name, url_id):
            return {
                "type": kind,
                "name": name,
                "modelVersions": [
                    {
                        "id": url_id,
                        "baseModel": base,
                        "files": [
                            {
                                "name": name,
                                "type": "Model",
                                "hashes": {"SHA256": "c" * 64},
                                "downloadUrl": f"https://civitai.com/api/download/models/{url_id}",
                            }
                        ],
                    }
                ],
            }

        with patch.object(
            popular_models,
            "supported_family",
            side_effect=lambda base: "SDXL" if base == "SDXL 1.0" else None,
        ):
            loras = popular_models.parse_civitai(
                [item("LoCon", "SDXL 1.0", "lycoris.safetensors", 7)], "LoRAs"
            )
            upscalers = popular_models.parse_civitai(
                [item("Upscaler", "Upscaler", "4x.pth", 8)], "Upscalers"
            )
        self.assertEqual([e["file"] for e in loras], ["lycoris.safetensors"])
        self.assertEqual([e["file"] for e in upscalers], ["4x.pth"])

    def test_civitai_workflow_links_resolve_to_a_download_only_archive(self):
        from ruinedfooocus.features.models import popular_models

        file = {
            "name": "example.zip",
            "type": "Archive",
            "hashes": {"SHA256": "a" * 64},
            "downloadUrl": "https://civitai.com/api/download/models/2",
        }
        payload = {"type": "Workflows", "modelVersions": [{"id": 2, "files": [file]}]}
        with patch.object(popular_models, "_get_json", return_value=payload) as fetch:
            result = popular_models.resolve_civitai_download(
                "https://civitai.com/models/1/example?modelVersionId=2"
            )
        self.assertEqual(result["folder"], "workflows")
        self.assertEqual(result["filename"], "example.zip")
        fetch.assert_called_once_with("https://civitai.com/api/v1/models/1", {})


class CivitaiKeyTests(unittest.TestCase):
    def test_key_is_sent_only_to_civitai(self) -> None:
        import tempfile

        from ruinedfooocus.core import secrets

        with tempfile.TemporaryDirectory() as tmp:
            settings = SimpleNamespace(settings_path=Path(tmp) / "settings.json")
            with patch("ruinedfooocus.app.state.settings", settings, create=True):
                secrets.put(secrets.CIVITAI, "dummy-test-key")
                self.assertEqual(
                    secrets.auth_headers("https://civitai.com/api/download/models/1"),
                    {"Authorization": "Bearer dummy-test-key"},
                )
                self.assertEqual(secrets.auth_headers("https://huggingface.co/x"), {})
                self.assertEqual(secrets.auth_headers("https://civitai.com.evil.test/x"), {})
                secrets.put(secrets.CIVITAI, "")
                self.assertEqual(secrets.get(secrets.CIVITAI), "")

    def test_hub_downloads_use_the_saved_huggingface_token(self) -> None:
        import tempfile

        from ruinedfooocus.core import hub_download, secrets

        with tempfile.TemporaryDirectory() as tmp:
            settings = SimpleNamespace(settings_path=Path(tmp) / "settings.json")
            with patch("ruinedfooocus.app.state.settings", settings, create=True):
                self.assertIsNone(hub_download._saved_token())
                secrets.put(secrets.HUGGINGFACE, "hf_dummy")
                self.assertEqual(hub_download._saved_token(), "hf_dummy")
                source = Path(hub_download.__file__).read_text(encoding="utf-8")
                self.assertIn("build_hf_headers(token=_saved_token())", source)
                # Xet downloads run in a child process, which gets the token by environment.
                self.assertIn('env["RF_HF_TOKEN"] = token', source)
                child = (
                    Path(hub_download.__file__)
                    .with_name("hub_child.py")
                    .read_text(encoding="utf-8")
                )
                self.assertIn('token=os.environ.get("RF_HF_TOKEN") or None', child)

    def test_huggingface_token_is_sent_only_to_huggingface_and_route_saves_status(self) -> None:
        import tempfile

        from ruinedfooocus.core import secrets

        with tempfile.TemporaryDirectory() as tmp:
            settings = SimpleNamespace(settings_path=Path(tmp) / "settings.json")
            with patch("ruinedfooocus.app.state.settings", settings, create=True):
                secrets.put(secrets.HUGGINGFACE, "hf_dummy")
                self.assertEqual(
                    secrets.auth_headers(
                        "https://huggingface.co/org/model/resolve/main/file.safetensors"
                    ),
                    {"Authorization": "Bearer hf_dummy"},
                )
                self.assertEqual(
                    secrets.auth_headers("https://cdn-lfs.huggingface.co/repos/foo"),
                    {"Authorization": "Bearer hf_dummy"},
                )
                self.assertEqual(
                    secrets.auth_headers("https://civitai.com/api/download/models/1"), {}
                )
                self.assertEqual(secrets.auth_headers("https://huggingface.co.evil.test/x"), {})

                app = create_server_app(_make_args(session_token="hf-secret"))
                client = TestClient(app)
                headers = {"X-RF-Token": "hf-secret"}
                status = client.get("/api/v1/settings/huggingface-token", headers=headers)
                self.assertEqual(status.status_code, 200)
                self.assertEqual(status.json(), {"saved": True})
                self.assertNotIn("hf_dummy", status.text)

                cleared = client.put(
                    "/api/v1/settings/huggingface-token",
                    json={"key": ""},
                    headers=headers,
                )
                self.assertEqual(cleared.status_code, 200)
                self.assertEqual(cleared.json(), {"saved": False})
                self.assertEqual(secrets.get(secrets.HUGGINGFACE), "")


class ModelTaskTests(unittest.TestCase):
    def test_vram_estimate_uses_largest_model_plus_working_memory(self) -> None:
        from ruinedfooocus.features.models import model_tasks

        gib = 1024**3
        files = [
            {"folder": "diffusion_models", "bytes": 10 * gib},
            {"folder": "vae", "bytes": gib},
            {"folder": "clip", "bytes": 8 * gib},
        ]
        self.assertEqual(model_tasks.vram_estimate(files), 11 * gib + model_tasks.WORKING_BYTES)
        files[0]["bytes"] = None
        self.assertIsNone(model_tasks.vram_estimate(files))

    def test_descriptive_tags_are_not_tasks(self) -> None:
        from ruinedfooocus.features.models import model_tasks

        entry = {"tags": ["Image", "Image Edit", "Int8"]}
        self.assertEqual(model_tasks.task_tags(entry), ["Image Edit"])


class GenerationRecipeAndReferenceTests(unittest.TestCase):
    def test_model_config_and_job_settings_preserve_yaml_recipe_and_photomaker(self) -> None:
        from ruinedfooocus.server.routes.generation import _model_config_payload, job_settings
        from ruinedfooocus.server.schemas import GenerationJobRequest

        payload_cfg = _model_config_payload("")
        self.assertIn("supports_yaml_recipe", payload_cfg)
        self.assertIsInstance(payload_cfg["supports_yaml_recipe"], bool)
        self.assertIn("reference_adapter", payload_cfg)
        self.assertIn("models", payload_cfg["reference_adapter"])

        req = GenerationJobRequest(
            prompt="portrait of person photomaker",
            model_recipe_path="C:/recipes/sdxl.yaml",
            extra={"clip_layer_source": "recipe"},
            reference_adapter={
                "reference_adapter": "photomaker",
                "reference_adapter_model": "photomaker-v2.bin",
                "reference_adapter_strength": 1.0,
            },
        )
        gen = job_settings(req)
        self.assertEqual(gen["model_recipe_path"], "C:/recipes/sdxl.yaml")
        self.assertEqual(gen["clip_layer_source"], "recipe")
        self.assertEqual(gen["reference_adapter"], "photomaker")
        self.assertEqual(gen["reference_adapter_strength"], 1.0)

    def test_model_config_and_job_settings_scheduled_lora_fields(self) -> None:
        from ruinedfooocus.features.image_editing import lora_hooks
        from ruinedfooocus.server.routes.generation import _model_config_payload, job_settings
        from ruinedfooocus.server.schemas import GenerationJobRequest

        import ruinedfooocus.app.state as shared

        with (
            patch.object(shared.models, "get_models_by_path", return_value={"base": "SDXL"}),
            patch.object(shared.models, "get_model_base", return_value="SDXL"),
        ):
            payload_cfg = _model_config_payload("fake-sdxl.safetensors")
        hooks = payload_cfg["lora_hooks"]
        self.assertTrue(hooks["model"])
        self.assertIn("interpolations", hooks)
        self.assertEqual(hooks["interpolations"], list(lora_hooks.INTERPOLATIONS))
        self.assertIn("choices", hooks)
        self.assertIn("lora", hooks["choices"])
        self.assertIn("checkpoint", hooks["choices"])

        sched = {
            "lora_hook_mode": "keyframes",
            "lora_hook_source_type": "lora",
            "lora_hook_model": "detail.safetensors",
            "lora_hook_model_strength": 0.75,
            "lora_hook_clip_strength": 0.25,
            "lora_hook_schedule_clip": True,
            "lora_hook_keyframes": '[{"start":0,"strength":1},{"start":0.5,"strength":0.25}]',
            "lora_hook_interpolation": "ease_in_out",
            "lora_hook_start": 0.1,
            "lora_hook_end": 0.9,
            "lora_hook_strength_start": 1.0,
            "lora_hook_strength_end": 0.0,
            "lora_hook_keyframe_count": 6,
            "lora_hook_strengths": "[1,0.5,0]",
            "lora_hook_sources": (
                '[{"type":"checkpoint","name":"alt.safetensors",'
                '"model_strength":0.5,"clip_strength":0}]'
            ),
        }
        normalized, frames = lora_hooks.settings(sched)
        self.assertEqual(normalized["lora_hook_model_strength"], 0.75)
        self.assertTrue(normalized["lora_hook_schedule_clip"])
        self.assertEqual(frames, ((0.0, 1.0), (0.5, 0.25)))

        gen = job_settings(GenerationJobRequest(prompt="test", scheduled_lora=sched))
        for key in lora_hooks.FIELDS:
            self.assertIn(key, gen)

        audio_gen = job_settings(GenerationJobRequest(prompt="ambient synth", audio_duration=30.0))
        self.assertEqual(audio_gen["audio_duration"], 30.0)

    def test_upload_audio_and_job_settings_media_inputs(self) -> None:
        import struct
        import wave

        from ruinedfooocus.server.routes.generation import job_settings
        from ruinedfooocus.server.schemas import GenerationJobRequest

        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(struct.pack("<" + "h" * 160, *([0] * 160)))
        buf.seek(0)
        client = TestClient(create_server_app(_make_args(session_token="media-tok")))
        up = client.post(
            "/api/v1/media/upload",
            files={"file": ("voice.wav", buf, "audio/wav")},
            headers={"X-RF-Token": "media-tok"},
        )
        self.assertEqual(up.status_code, 200)
        wav_path = up.json()["path"]

        gen = job_settings(GenerationJobRequest(prompt="dub", media_audio=wav_path))
        self.assertEqual(gen["media_audio_path"], str(Path(wav_path).resolve()))

    def test_wildcards_items_and_audio_preview(self) -> None:
        import tempfile

        from ruinedfooocus.features.models import comfy_template_catalogue

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "wildcards"
            root.mkdir()
            (root / "colors.txt").write_text("red\nblue\n# comment\ngreen\n", encoding="utf-8")
            (root / "cp_character_full.txt").write_text("cyberpunk explorer\n", encoding="utf-8")
            mapping = {
                "colors": root / "colors.txt",
                "cp_character_full": root / "cp_character_full.txt",
            }
            with (
                patch("ruinedfooocus.core.util.get_wildcard_files", return_value=list(mapping)),
                patch(
                    "ruinedfooocus.features.prompting.wildcards.wildcard_files",
                    return_value=mapping,
                ),
            ):
                client = TestClient(create_server_app(_make_args(session_token="wc-tok")))
                res = client.get("/api/v1/prompting/wildcards", headers={"X-RF-Token": "wc-tok"})
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["wildcards"], ["colors", "cp_character_full"])
        by_name = {item["name"]: item for item in body["items"]}
        self.assertEqual(by_name["cp_character_full"]["group"], "Character")
        self.assertEqual(by_name["cp_character_full"]["label"], "Full character")
        self.assertEqual(by_name["cp_character_full"]["token"], "__cp_character_full__")
        self.assertEqual(by_name["cp_character_full"]["count"], 1)
        self.assertEqual(by_name["colors"]["group"], "General")
        self.assertEqual(by_name["colors"]["label"], "Colors")
        self.assertEqual(by_name["colors"]["count"], 3)
        self.assertEqual(by_name["colors"]["samples"], ["red", "blue", "green"])
        aud = comfy_template_catalogue.audio_preview("audio_ace_step_1_t2a_song")
        self.assertIsNotNone(aud)
        self.assertTrue(aud.is_file())
