"""Limits on what a request may send, restarting from a folder with spaces, forgotten MCP jobs."""

import ast
import asyncio
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from ruinedfooocus.integrations.web_access import BodyLimit

ROOT = Path(__file__).resolve().parents[1]


class BodyLimitTests(unittest.TestCase):
    def ask(self, chunks, headers=()):
        from starlette.applications import Starlette
        from starlette.responses import JSONResponse
        from starlette.routing import Route
        from starlette.testclient import TestClient

        async def read(request):
            return JSONResponse({"size": len(await request.body())})

        app = Starlette(routes=[Route("/", read, methods=["POST"])])
        app.add_middleware(BodyLimit, limit=1000)
        return TestClient(app).post("/", content=chunks, headers=dict(headers)).status_code

    def test_a_large_body_is_refused_with_and_without_its_length(self):
        self.assertEqual(self.ask(b"x" * 900), 200)
        self.assertEqual(self.ask(b"x" * 1100), 413)
        self.assertEqual(self.ask(iter([b"x" * 600, b"x" * 600])), 413)


class RestartTests(unittest.TestCase):
    def test_a_folder_with_spaces_restarts(self):
        source = (ROOT / "entry_with_update.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        again = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "start_again"
        )
        with tempfile.TemporaryDirectory(prefix="with some spaces ") as folder:
            script = Path(folder) / "again it is.py"
            script.write_text(
                "import os, sys\n"
                + ast.get_source_segment(source, again)
                + "\nif '--repair' in sys.argv:\n    print('second', sys.argv[1:])\n    sys.exit(7)\n"
                "start_again('--repair')\n",
                encoding="utf-8",
            )
            done = subprocess.run(
                [sys.executable, str(script), "a b"], capture_output=True, text=True, timeout=30
            )
        self.assertEqual(done.stdout.strip(), "second ['a b', '--repair']", done.stderr)
        self.assertEqual(done.returncode, 7)


class ForgottenMediaJobTests(unittest.TestCase):
    def test_a_job_nobody_waits_for_is_stopped(self):
        import ruinedfooocus.app
        from ruinedfooocus.features.chat import media_tools
        from ruinedfooocus.server import access
        from ruinedfooocus.server.routes import generation

        tool = next(iter(media_tools.MEDIA_TOOLS))
        request = SimpleNamespace(
            client=SimpleNamespace(host="127.0.0.1"),
            is_disconnected=AsyncMock(return_value=True),
        )
        with (
            patch.object(media_tools, "start", return_value=991),
            patch.dict(generation._JOBS, {991: {"status": "running", "owner": ("mcp", "x")}}),
            # The worker itself needs ComfyUI.
            patch.object(ruinedfooocus.app, "async_worker", create=True) as worker,
        ):
            with self.assertRaises(RuntimeError):
                asyncio.run(access._generate_media(request, {"tool": tool, "prompt": "p"}))
            worker.interrupt_processing.assert_called_once()
            self.assertEqual(generation._JOBS[991]["status"], "cancelled")

    def test_a_result_can_be_downloaded(self):
        from starlette.datastructures import URL

        from ruinedfooocus.features.chat import media_tools
        from ruinedfooocus.integrations import openai_api
        from ruinedfooocus.server import access
        from ruinedfooocus.server.routes import generation

        with tempfile.TemporaryDirectory() as folder:
            video = Path(folder) / "clip.mp4"
            video.write_bytes(b"x")
            request = SimpleNamespace(
                client=None,
                is_disconnected=AsyncMock(return_value=False),
                url=URL("http://127.0.0.1:7860/mcp?x=1"),
            )
            done = {"status": "completed", "images": [{"path": str(video)}]}
            with (
                patch.object(media_tools, "start", return_value=992),
                patch.dict(generation._JOBS, {992: done}),
                patch.object(openai_api, "publish_result", return_value="TOKEN") as publish,
            ):
                tool = next(iter(media_tools.MEDIA_TOOLS))
                (answer,) = asyncio.run(access._generate_media(request, {"tool": tool}))
        publish.assert_called_once_with(video)
        self.assertIn("clip.mp4", answer["text"])
        self.assertIn("http://127.0.0.1:7860/v1/images/TOKEN", answer["text"])
        self.assertNotIn(folder, answer["text"])


if __name__ == "__main__":
    unittest.main()
