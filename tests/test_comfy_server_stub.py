"""ComfyUI PromptServer stand-in contract tests."""

import asyncio
import unittest
from unittest import mock


class ComfyServerStubTests(unittest.TestCase):
    def test_server_exposes_routes_and_disabled_asset_manager(self) -> None:
        from ruinedfooocus.backends.comfy.workflow_runner import _RouteTable, _Server

        srv = _Server()
        self.assertIsNotNone(srv.routes)
        self.assertFalse(srv.asset_manager.enabled)

        def dummy(request):
            return request

        self.assertIs(srv.routes.get("/test")(dummy), dummy)
        self.assertIs(srv.routes.post("/test")(dummy), dummy)

        fallback = _RouteTable()
        self.assertIs(fallback.get("/fallback")(dummy), dummy)
        self.assertIs(fallback.post("/fallback")(dummy), dummy)

    def test_nodes_chat_entrypoint_loads_against_server_stub(self) -> None:
        import sys
        from pathlib import Path

        comfy_root = str(Path(__file__).resolve().parents[1] / "repositories" / "ComfyUI")
        added = comfy_root not in sys.path
        if added:
            sys.path.insert(0, comfy_root)
        try:
            import comfy.cli_args

            comfy.cli_args.args.cpu = True
            import server
            from comfy_extras import nodes_chat
            from ruinedfooocus.backends.comfy.workflow_runner import _Server, _RouteTable

            stub = _Server()
            stub.routes = _RouteTable()
            with mock.patch.object(server.PromptServer, "instance", stub, create=True):
                ext = asyncio.run(nodes_chat.comfy_entrypoint())
                asyncio.run(ext.on_load())
                node_list = asyncio.run(ext.get_node_list())
            self.assertEqual([n.__name__ for n in node_list], ["ChatInput", "Chat"])
        finally:
            if added and comfy_root in sys.path:
                sys.path.remove(comfy_root)


if __name__ == "__main__":
    unittest.main()
