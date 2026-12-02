"""The API keeps serving other requests while one is being prepared."""

import ast
import asyncio
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "ruinedfooocus/integrations/openai_api.py"


class EventLoopTests(unittest.TestCase):
    def test_async_handlers_prepare_requests_in_a_worker_thread(self):
        tree = ast.parse(API.read_text(encoding="utf-8"))
        handlers = [node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef)]
        self.assertTrue(handlers)
        for handler in handlers:
            for node in ast.walk(handler):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    # Preparation reads model files; run on the loop it stalls every request.
                    self.assertNotIn(node.func.id, ("submit", "select", "tool_reply"), handler.name)
        source = API.read_text(encoding="utf-8")
        self.assertEqual(source.count("job = await prepare("), 5)


class PreparationCancellationTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancelled_caller_keeps_preparation_serialized_until_its_worker_finishes(self):
        from ruinedfooocus.integrations.openai_api import RFImageToolRequest, create_apps

        loop = asyncio.get_running_loop()
        first_started = asyncio.Event()
        release_first = threading.Event()
        first_job = SimpleNamespace(cancelled=threading.Event())

        def image_tool(payload, *, owner):
            if payload["call"]["id"] == "first":
                loop.call_soon_threadsafe(first_started.set)
                if not release_first.wait(5):
                    raise TimeoutError("Test did not release the first preparation")
                return first_job
            return SimpleNamespace(cancelled=threading.Event())

        api, _ = create_apps(SimpleNamespace(image_tool=image_tool))
        endpoint = next(route.endpoint for route in api.routes if route.path == "/rf/image-tools")

        async def request(call_id, entered=None):
            if entered is not None:
                entered.set()
            return await endpoint(
                RFImageToolRequest(call={"id": call_id}, intent="preview", stream=True), None
            )

        # Count actual thread submissions without waiting for the OS to start the next thread.
        with patch.object(asyncio, "to_thread", wraps=asyncio.to_thread) as offload:
            first = asyncio.create_task(request("first"))
            waiters = []
            try:
                await asyncio.wait_for(first_started.wait(), timeout=5)
                first.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await first

                for call_id in ("queued-cancel", "next"):
                    entered = asyncio.Event()
                    waiters.append(asyncio.create_task(request(call_id, entered)))
                    await asyncio.wait_for(entered.wait(), timeout=5)
                self.assertEqual(offload.call_count, 1)

                waiters[0].cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await waiters[0]
                release_first.set()
                response = await asyncio.wait_for(waiters[1], timeout=5)
                self.assertEqual(response.status_code, 200)
                self.assertTrue(first_job.cancelled.is_set())
                self.assertEqual(offload.call_count, 2)
            finally:
                release_first.set()
                for task in (first, *waiters):
                    task.cancel()
                await asyncio.gather(first, *waiters, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
