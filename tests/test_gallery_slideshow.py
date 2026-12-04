"""The owner slideshow uses the local still-image index and file access."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.parse import unquote

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from ruinedfooocus.features.gallery.index_store import connect_index
from ruinedfooocus.features.gallery.slideshow import add_slideshow_route


class GallerySlideshowTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.outputs = self.root / "outputs"
        self.archive = self.root / "archive"
        self.index = self.root / "cache" / "images.db"
        self.outputs.mkdir()
        self.archive.mkdir()
        with closing(connect_index(self.index)):
            pass
        self.browser = SimpleNamespace(
            _database_path=self.index,
            path_manager=SimpleNamespace(
                model_paths={"temp_outputs_path": self.outputs, "cache_path": self.index.parent}
            ),
            needs_initial_scan=Mock(return_value=False),
            update_images=Mock(),
        )
        self.app = FastAPI()
        self.app.auth = None
        add_slideshow_route(
            self.app,
            self.browser,
            SimpleNamespace(default_settings={"archive_folders": [self.archive]}),
        )
        self.client = self.enterContext(TestClient(self.app, root_path="/rf"))

    def index_paths(self, *paths):
        with closing(connect_index(self.index)) as connection, connection:
            connection.executemany(
                "INSERT INTO images(fullpath,path,json) VALUES (?, ?, ?)",
                [(str(path), path.name, "{}") for path in paths],
            )

    def frame(self):
        return self.client.get("/gallery/slideshow/frame", follow_redirects=False)

    def test_owner_gets_local_archive_webp_without_searching_or_copying_the_original(self):
        source = self.archive / "example #1.webp"
        Image.new("RGB", (24, 16), (42, 180, 200)).save(source)
        self.index_paths(source)
        response = self.frame()
        self.assertEqual(response.status_code, 307)
        self.assertTrue(response.headers["location"].startswith("/rf/gradio_api/file="))
        self.assertEqual(
            unquote(response.headers["location"].split("file=", 1)[1]), source.as_posix()
        )
        self.browser.update_images.assert_not_called()

    def test_unavailable_or_outside_images_are_skipped_before_preview_decode(self):
        outside = self.root / "private.png"
        outside.touch()
        video = self.outputs / "clip.mp4"
        video.touch()
        self.index_paths(outside, video, self.outputs / "removed.png")
        with patch("ruinedfooocus.features.gallery.slideshow.display_image") as preview:
            self.assertEqual(self.frame().status_code, 404)
        preview.assert_not_called()

    def test_empty_index_initializes_once_and_keeps_frame_empty(self):
        self.browser.needs_initial_scan.return_value = True
        self.assertEqual(self.frame().status_code, 404)
        self.browser.update_images.assert_called_once_with(only_if_uninitialized=True)

    def test_login_is_required_before_accessing_the_gallery_index(self):
        self.app.auth = {"owner": "test-password"}
        self.app.cookie_id = "test"
        self.app.tokens = {"test-token": "owner"}
        self.assertEqual(self.frame().status_code, 401)
        self.browser.needs_initial_scan.assert_not_called()
        self.client.cookies.set("access-token-unsecure-test", "test-token")
        self.assertEqual(self.frame().status_code, 404)
        self.browser.needs_initial_scan.assert_called_once()
