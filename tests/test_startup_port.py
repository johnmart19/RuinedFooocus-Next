import socket
import unittest
from types import SimpleNamespace

from ruinedfooocus.app import startup_port


def _args(**values):
    base = {"backend_only": True, "api": False, "mcp": False, "listen": None, "port": 61305}
    base.update(values)
    return SimpleNamespace(**base)


DESKTOP = {"RF_DESKTOP": "1"}


class SavedPortTests(unittest.TestCase):
    def test_desktop_keeps_its_own_port_without_api_mcp_or_network(self):
        args = _args()
        startup_port.use_saved_port(args, {"startup_port": 7860}, DESKTOP)
        self.assertEqual(args.port, 61305)
        self.assertIsNone(args._fallback_port)

    def test_api_mcp_or_network_use_the_saved_port(self):
        for option in ({"api": True}, {"mcp": True}, {"listen": "0.0.0.0"}):
            args = _args(**option)
            startup_port.use_saved_port(args, {"startup_port": 7899}, DESKTOP)
            self.assertEqual(args.port, 7899, option)
            self.assertEqual(args._fallback_port, 61305, option)

    def test_an_unset_saved_port_means_7860(self):
        args = _args(api=True)
        startup_port.use_saved_port(args, {}, DESKTOP)
        self.assertEqual(args.port, 7860)

    def test_launchers_and_headless_servers_keep_an_explicit_port(self):
        args = _args(api=True)
        startup_port.use_saved_port(args, {"startup_port": 7899}, {})
        self.assertEqual(args.port, 61305)

    def test_a_taken_saved_port_falls_back_to_the_desktop_port(self):
        with socket.socket() as taken, socket.socket() as spare:
            taken.bind(("127.0.0.1", 0))
            taken.listen()
            spare.bind(("127.0.0.1", 0))
            free = spare.getsockname()[1]
            spare.close()
            args = _args(api=True, port=taken.getsockname()[1])
            args._fallback_port = free
            startup_port.configure_port(args)
            self.assertEqual(args.port, free)
            self.assertIsNone(args._fallback_port)


if __name__ == "__main__":
    unittest.main()
