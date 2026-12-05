"""Exercise the registered preview route with ordinary local stills."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from ruinedfooocus.features.image_processing import native_image_formats


class LastImageRouteTests(TestCase):
    def setUp(self):
        from ruinedfooocus.app import api

        root = Path(self.enterContext(TemporaryDirectory()))
        self.source = root / "preview.png"
        Image.new("RGBA", (40, 20), (24, 60, 150, 128)).save(self.source)
        self.app = FastAPI()
        self.app.auth = None
        self.client = self.enterContext(TestClient(self.app))
        self.enterContext(patch.object(api, "state", {"last_image": self.source}))
        self.enterContext(
            patch.object(
                api,
                "shared",
                SimpleNamespace(
                    server_app=self.app,
                    shared_cache={"browser": None},
                    path_manager=SimpleNamespace(model_paths={"cache_path": root / "cache"}),
                ),
            )
        )
        api.add_fastapi()

    def test_original_size_alpha_and_proportional_resizing(self):
        cases = (
            ({}, (40, 20), "PNG", "RGBA"),
            ({"w": 30}, (30, 15), "PNG", "RGBA"),
            ({"h": 15}, (30, 15), "PNG", "RGBA"),
            ({"w": 16, "h": 16, "format": "jpg"}, (16, 16), "JPEG", "RGB"),
            ({"format": "webp"}, (40, 20), "WEBP", "RGBA"),
            ({"format": "tiff"}, (40, 20), "TIFF", "RGBA"),
        )
        for params, size, kind, mode in cases:
            with self.subTest(params=params):
                response = self.client.get("/last_image", params=params)
                self.assertEqual(response.status_code, 200, response.text[:100])
                self.assertEqual(response.headers["content-type"], "image/" + kind.lower())
                with Image.open(BytesIO(response.content)) as decoded:
                    self.assertEqual(
                        (decoded.size, decoded.format, decoded.mode), (size, kind, mode)
                    )

    def test_proportional_target_is_checked_before_resizing(self):
        from ruinedfooocus.app import api

        # Exercise the policy at a fixture-sized budget with an ordinary resize.
        with patch.object(native_image_formats, "MAX_PIXELS", 1_800):
            self.assertEqual(self.client.get("/last_image", params={"w": 60}).status_code, 200)
            with patch.object(api.ImageOps, "fit") as resize:
                response = self.client.get("/last_image", params={"w": 62})
                self.assertEqual(response.status_code, 400)
                self.assertIn("pixels", response.json()["detail"])
                resize.assert_not_called()

    def test_local_clients_and_signed_in_owners_can_view_the_image(self):
        cross_site = {"Sec-Fetch-Site": "cross-site"}
        self.assertEqual(self.client.get("/last_image", headers=cross_site).status_code, 403)
        self.assertEqual(
            self.client.get("/last_image", headers={"Sec-Fetch-Site": "same-origin"}).status_code,
            200,
        )
        self.app.auth = {"owner": "test-password"}
        self.app.cookie_id = "fixture"
        self.app.tokens = {"fixture-token": "owner"}
        self.assertEqual(self.client.get("/last_image").status_code, 401)
        self.client.cookies.set("access-token-unsecure-fixture", "fixture-token")
        self.assertEqual(self.client.get("/last_image").status_code, 200)
