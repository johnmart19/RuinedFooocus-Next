"""Which addresses answer with the app's page, and which are not found."""

import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from test_server_api import _make_args

from ruinedfooocus.server.app import create_server_app


class PageAddressTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        dist = Path(folder.name)
        (dist / "index.html").write_text("<title>page</title>", encoding="utf-8")
        (dist / "assets").mkdir()
        (dist / "assets" / "app.js").write_text("1", encoding="utf-8")
        self.client = TestClient(create_server_app(_make_args(frontend_dist=str(dist))))

    def test_the_page_and_its_files_are_served(self):
        for address in ("/", "/gallery-page"):
            self.assertIn("<title>page</title>", self.client.get(address).text)
        self.assertEqual(self.client.get("/assets/app.js").text, "1")

    def test_missing_files_and_schemas_are_not_the_page(self):
        for address in ("/openapi.json", "/docs", "/v1", "/api", "/assets/old.js", "/api/v1/none"):
            reply = self.client.get(address)
            self.assertEqual(reply.status_code, 404, address)
            self.assertNotIn("<title>", reply.text)


if __name__ == "__main__":
    unittest.main()
