"""The shared access rules: API keys, sign-in limits, guests' files, sessions."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.server import security_policy as policy


def _request(host):
    return SimpleNamespace(client=SimpleNamespace(host=host), headers={})


class ApiKeyTests(unittest.TestCase):
    def _check(self, host, given="", launch=None, keys=(), match=None):
        with (
            patch("ruinedfooocus.core.access_store.read", return_value={"api_keys": list(keys)}),
            patch("ruinedfooocus.core.access_store.match_api_key", return_value=match),
            patch("ruinedfooocus.core.access_store.record_key_use") as used,
        ):
            return policy.api_key_ok(_request(host), given, launch), used

    def test_without_keys_only_this_computer_may_call(self):
        self.assertTrue(self._check("127.0.0.1")[0])
        self.assertTrue(self._check("::1")[0])
        # Another computer needs a key, also after the last key was deleted.
        self.assertFalse(self._check("192.168.1.20")[0])

    def test_a_stored_key_works_from_anywhere_and_is_counted(self):
        ok, used = self._check("192.168.1.20", "rf-key", keys=[{"id": "a"}], match="a")
        self.assertTrue(ok)
        used.assert_called_once_with("a", "192.168.1.20")

    def test_with_keys_a_missing_key_is_refused_also_locally(self):
        self.assertFalse(self._check("127.0.0.1", keys=[{"id": "a"}])[0])

    def test_the_launch_key_works(self):
        self.assertTrue(self._check("10.0.0.2", "secret", launch="secret")[0])
        self.assertFalse(self._check("10.0.0.2", "wrong", launch="secret")[0])

    def test_mcp_in_process_calls_are_not_counted_twice(self):
        token = policy.MCP_INNER.set(True)
        try:
            ok, used = self._check("127.0.0.1", "rf-key", keys=[{"id": "a"}], match="a")
        finally:
            policy.MCP_INNER.reset(token)
        self.assertTrue(ok)
        used.assert_not_called()


class DesktopPictureTests(unittest.TestCase):
    def test_the_apps_pictures_load_and_another_pages_do_not(self):
        from starlette.requests import HTTPConnection

        from ruinedfooocus.integrations.web_access import foreign_page

        def refused(query="", token="secret"):
            # What WebView2 sends for <img>: another site, no origin, no header of ours.
            state = SimpleNamespace(session_token=token, auth=None, guest=False)
            headers = {
                "host": "127.0.0.1:7865",
                "sec-fetch-site": "cross-site",
                "sec-fetch-mode": "no-cors",
                "sec-fetch-dest": "image",
            }
            scope = {
                "type": "http",
                "method": "GET",
                "scheme": "http",
                "path": "/api/v1/media/file",
                "query_string": query.encode(),
                "headers": [(k.encode(), v.encode()) for k, v in headers.items()],
                "client": ("127.0.0.1", 5000),
                "server": ("127.0.0.1", 7865),
                "app": SimpleNamespace(state=state),
            }
            return foreign_page(HTTPConnection(scope))

        self.assertEqual(refused("path=a.png&token=secret"), "")
        self.assertTrue(refused("path=a.png&token=guess"))
        self.assertTrue(refused("path=a.png"))
        self.assertTrue(refused("path=a.png&token=", token=""))


class ThrottleTests(unittest.TestCase):
    def test_five_failures_make_an_address_wait(self):
        throttle = policy.LoginThrottle()
        for _ in range(throttle.LIMIT - 1):
            throttle.failed("10.0.0.9")
        self.assertEqual(throttle.wait_seconds("10.0.0.9"), 0)
        throttle.failed("10.0.0.9")
        self.assertGreater(throttle.wait_seconds("10.0.0.9"), 0)
        self.assertEqual(throttle.wait_seconds("10.0.0.10"), 0)  # other addresses are free
        throttle.succeeded("10.0.0.9")
        self.assertEqual(throttle.wait_seconds("10.0.0.9"), 0)


class GuestFileTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp()).resolve()
        self.outputs = self.root / "outputs"
        self.outputs.mkdir()
        self.preview = self.root / "previews" / "model.jpg"
        self.preview.parent.mkdir()
        self.preview.write_bytes(b"x")
        self.owner_image = self.outputs / "owner.png"
        self.owner_image.write_bytes(b"x")
        self.guest_image = self.outputs / "guest.png"
        self.guest_image.write_bytes(b"x")
        patcher = patch.object(policy, "private_roots", return_value=[self.outputs])
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_guests_read_their_own_files_and_shared_pictures_only(self):
        guest = "account:visitor"
        policy.grant(guest, self.guest_image)
        self.assertTrue(policy.guest_may_read(self.guest_image, guest))
        self.assertTrue(policy.guest_may_read(self.preview, guest))
        self.assertFalse(policy.guest_may_read(self.owner_image, guest))
        # Another guest does not see the first one's files.
        self.assertFalse(policy.guest_may_read(self.guest_image, "account:other"))

    def test_the_owner_reads_everything(self):
        token = policy.CURRENT_GUEST.set(None)
        try:
            self.assertTrue(policy.guest_may_read(self.owner_image))
        finally:
            policy.CURRENT_GUEST.reset(token)

    def test_owner_keys_tell_accounts_and_anonymous_visitors_apart(self):
        self.assertEqual(policy.owner_key(("ui-login", "Visitor", "h")), "account:visitor")
        self.assertEqual(policy.owner_key(("ui", "local", "abc")), "session:abc")
        self.assertIsNone(policy.owner_key(("mcp", "127.0.0.1")))


class SessionExpiryTests(unittest.TestCase):
    def test_idle_or_old_sessions_expire(self):
        from ruinedfooocus.integrations.web_access import _session_expired

        now = 10_000_000.0
        self.assertFalse(_session_expired({"created": now - 3600, "last_seen": now - 60}, now))
        self.assertTrue(
            _session_expired({"created": now - 3600, "last_seen": now - 8 * 86400}, now)
        )
        self.assertTrue(_session_expired({"created": now - 31 * 86400, "last_seen": now}, now))


if __name__ == "__main__":
    unittest.main()


class ToolCatalogTests(unittest.TestCase):
    def test_the_table_names_real_tools(self):
        from ruinedfooocus.features.chat import media_tools
        from ruinedfooocus.server import tool_catalog
        from ruinedfooocus.server.access import MCP_TOOLS

        video = {"value": "v", "label": "v", "needs": [], "accepts": [], "from_prompt": True}
        with patch.object(media_tools, "installed", side_effect=lambda m: [video]):
            from ruinedfooocus.server.access import mcp_tools

            mcp = {tool["name"] for tool in mcp_tools()}
            rows = tool_catalog.rows()
        self.assertEqual({r["mcp"] for r in rows if r["mcp"]}, mcp)
        self.assertTrue({t["name"] for t in MCP_TOOLS} <= mcp)
        chat = {r["chat"] for r in rows if r["chat"]}
        self.assertTrue(set(media_tools.MEDIA_TOOLS) <= chat)
        self.assertFalse(any(r["needs_model"] for r in rows))


class AgentReferenceTests(unittest.TestCase):
    def test_the_agent_reference_names_every_mcp_tool(self):
        from ruinedfooocus.features.chat import media_tools
        from ruinedfooocus.server.access import MCP_TOOLS

        text = (Path(__file__).resolve().parents[1] / "docs" / "api-and-mcp.md").read_text(
            encoding="utf-8"
        )
        for name in [t["name"] for t in MCP_TOOLS] + list(media_tools.MEDIA_TOOLS):
            self.assertIn(f"`{name}`", text, name)
