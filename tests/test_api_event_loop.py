"""The API keeps serving other requests while one is being prepared."""

import ast
from pathlib import Path
import unittest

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

    def test_preparation_is_ordered_and_a_departed_callers_job_is_cancelled(self):
        source = API.read_text(encoding="utf-8")
        prepare = source[source.index("    preparation = asyncio.Lock()") :]
        prepare = prepare[: prepare.index("    async def events(job, request):")]
        self.assertIn("async with preparation:", prepare)
        self.assertIn("asyncio.to_thread(submit, operation, *args, **kwargs)", prepare)
        self.assertIn("pending.add_done_callback(_cancel_prepared)", prepare)
        self.assertIn("cancelled.set()", prepare)


if __name__ == "__main__":
    unittest.main()
