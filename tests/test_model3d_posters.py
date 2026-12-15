"""Pictures of 3D models for Gallery cards: rendered by the window, kept in the cache."""

import base64
import io
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from ruinedfooocus.server.app import create_server_app
from ruinedfooocus.server.routes import media as media_route


def _png():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "teal").save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class Model3DPosterTests(unittest.TestCase):
    def test_a_picture_is_kept_and_served_as_the_thumbnail(self):
        import ruinedfooocus.app.state as shared

        outputs = Path(shared.path_manager.model_paths["temp_outputs_path"])
        outputs.mkdir(parents=True, exist_ok=True)
        model = outputs / "poster_test.glb"
        model.write_bytes(b"glTF")
        self.addCleanup(model.unlink)
        client = TestClient(create_server_app(None))
        url = f"/api/v1/media/file?path={model.as_posix()}&thumb=1"
        self.assertEqual(client.get(url).status_code, 404)
        saved = client.post("/api/v1/media/poster", json={"path": str(model), "image": _png()})
        self.assertEqual(saved.status_code, 200, saved.text)
        thumb = client.get(url)
        self.assertEqual(thumb.status_code, 200)
        self.assertEqual(Image.open(io.BytesIO(thumb.content)).format, "WEBP")

    def test_only_3d_models_and_real_pictures_are_accepted(self):
        import ruinedfooocus.app.state as shared

        outputs = Path(shared.path_manager.model_paths["temp_outputs_path"])
        outputs.mkdir(parents=True, exist_ok=True)
        picture = outputs / "poster_test.png"
        Image.new("RGB", (8, 8)).save(picture)
        self.addCleanup(picture.unlink)
        client = TestClient(create_server_app(None))
        reply = client.post("/api/v1/media/poster", json={"path": str(picture), "image": _png()})
        self.assertEqual(reply.status_code, 400)
        self.assertTrue(media_route)


if __name__ == "__main__":
    unittest.main()
