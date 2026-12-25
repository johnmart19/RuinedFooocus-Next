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


def _cube(path, triangles=12, padding=0):
    """A red box as a GLB; ``triangles`` in its description may claim more."""
    import numpy as np

    from ruinedfooocus.features.generation.mesh_tools_pipeline import _write_glb

    points = np.float32([[x, y, z] for x in (-1, 1) for y in (-2, 2) for z in (-1, 1)])
    quads = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    corners = np.uint32([(q[0], q[1], q[2], q[0], q[2], q[3]) for q in quads]).reshape(-1)
    document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": points.nbytes + corners.nbytes}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": points.nbytes},
            {"buffer": 0, "byteOffset": points.nbytes, "byteLength": corners.nbytes},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 8, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": triangles * 3, "type": "SCALAR"},
        ],
        "materials": [{"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
        "nodes": [{"mesh": 0}],
    }
    _write_glb(path, document, points.tobytes() + corners.tobytes() + b"\0" * padding)


class ServerModelTests(unittest.TestCase):
    """The card's picture and the light copy, without a 3D view of the page."""

    def setUp(self):
        import ruinedfooocus.app.state as shared

        outputs = Path(shared.path_manager.model_paths["temp_outputs_path"])
        outputs.mkdir(parents=True, exist_ok=True)
        self.model = outputs / "server_model.glb"
        self.addCleanup(self.model.unlink, missing_ok=True)
        self.client = TestClient(create_server_app(None))

    def test_the_server_draws_the_picture_of_a_model(self):
        _cube(self.model)
        made = self.client.post("/api/v1/media/model-poster", json={"path": str(self.model)})
        self.assertEqual(made.json(), {"made": True})
        thumb = self.client.get(f"/api/v1/media/file?path={self.model.as_posix()}&thumb=1")
        image = Image.open(io.BytesIO(thumb.content)).convert("RGBA")
        red, green, _blue, alpha = image.getpixel((256, 256))
        self.assertTrue(alpha == 255 and red > 90 and green < 20, (red, green, alpha))
        self.assertEqual(image.getpixel((5, 256))[3], 0)

    def test_a_file_the_server_cannot_read_is_left_to_the_page(self):
        self.model.write_bytes(b"glTF")
        made = self.client.post("/api/v1/media/model-poster", json={"path": str(self.model)})
        self.assertEqual(made.json(), {"made": False})

    def test_a_light_copy_is_kept_beside_the_file_and_never_replaces_it(self):
        _cube(self.model)
        url = f"/api/v1/media/model-view?path={self.model.as_posix()}"
        file = f"/api/v1/media/model-view/file?path={self.model.as_posix()}"
        facts = self.client.get(url).json()
        self.assertEqual((facts["triangles"], facts["heavy"], facts["ready"]), (12, False, False))
        self.assertEqual(self.client.get(file).status_code, 404)
        original = self.model.read_bytes()
        self.assertEqual(self.client.post(url, content=original[:-4]).status_code, 400)
        self.assertEqual(self.client.post(url, content=b"<html>").status_code, 400)
        self.assertEqual(self.client.post(url, content=original).status_code, 200)
        self.assertTrue(self.client.get(url).json()["ready"])
        self.assertEqual(self.client.get(file).content, original)
        self.assertEqual(self.model.read_bytes(), original)
        # A changed file needs a new copy.
        _cube(self.model, triangles=400_000)
        facts = self.client.get(url).json()
        self.assertEqual((facts["heavy"], facts["ready"]), (True, False))


if __name__ == "__main__":
    unittest.main()
