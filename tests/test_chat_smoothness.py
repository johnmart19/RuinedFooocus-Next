"""A chat model leaves the desktop its share of the card; the user's own number wins."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.llama import context_fit, llama_server
from ruinedfooocus.core.settings_validation import validate_settings

GB = 1024**3


class ChatReserveTests(unittest.TestCase):
    def test_the_reserve_grows_with_the_card(self):
        with patch.object(llama_server.sys, "platform", "win32"):
            found = [llama_server.vram_margin_mb({}, size * GB) for size in (4, 8, 12, 24)]
        self.assertEqual(found, [768, 768, 1024, 1536])
        self.assertEqual(llama_server.vram_margin_mb({"llm_vram_margin_mb": 512}, 24 * GB), 512)
        self.assertEqual(llama_server.vram_margin_mb({}, None), 768)

    def test_an_emptied_field_means_automatic(self):
        self.assertIsNone(validate_settings({"llm_vram_margin_mb": None})["llm_vram_margin_mb"])

    def test_an_emptied_field_still_moves_experts_to_ram(self):
        # A model that does not fit keeps some experts in RAM, whatever the field says.
        for settings in ({}, {"llm_vram_margin_mb": None}):
            with (
                self.subTest(settings=settings),
                patch.object(context_fit, "gpu_weight_bytes", return_value=20 * GB),
                patch.object(context_fit, "needed_bytes", return_value=21 * GB) as needed,
                patch.object(context_fit, "cpu_expert_layers", return_value=(3, 2 * GB)),
                patch("ruinedfooocus.app.game_watch.running", return_value=None),
            ):
                server = SimpleNamespace(cpu_expert_bytes=0, drafter=())
                extra = llama_server.Server._experts_to_cpu(
                    server, "m.gguf", settings, [], 4096, 19 * GB
                )
            self.assertEqual(extra, ["--n-cpu-moe", "3"])
            self.assertEqual(needed.call_args.args[-1], 384)

    def test_a_drafter_that_does_not_fit_is_left_out(self):
        drafter = [
            "--spec-type",
            "draft-dflash",
            "--model-draft",
            "d.gguf",
            "--spec-draft-ngl",
            "999",
        ]
        extra = ["--mmproj", "p.gguf", *drafter, "-ot", "table=CPU"]
        without = ["--mmproj", "p.gguf", "-ot", "table=CPU"]
        # The model with its projector takes 18 GB, the drafter 2 GB more.
        weights = lambda _model, parts: (18 + 2 * bool(parts[1])) * GB
        for free, left in ((19, without), (21, extra)):
            with (
                self.subTest(free=free),
                patch.object(context_fit, "gpu_weight_bytes", side_effect=weights),
                patch.object(context_fit, "needed_bytes", side_effect=lambda _m, size, *_: size),
                patch.object(context_fit, "cpu_expert_layers", return_value=(0, 0)),
                patch("ruinedfooocus.app.game_watch.running", return_value=None),
            ):
                server = SimpleNamespace(cpu_expert_bytes=0, drafter=drafter)
                found = llama_server.Server._experts_to_cpu(
                    server, "m.gguf", {}, extra, 4096, free * GB
                )
            self.assertEqual(found, left)

    def test_the_users_own_layer_option_is_left_alone(self):
        for own in (["--gpu-layers", "20"], ["--n-gpu-layers=20"], ["-ngl", "20"]):
            server = SimpleNamespace(cpu_expert_bytes=0, drafter=())
            extra = llama_server.Server._experts_to_cpu(server, "m.gguf", {}, own, 4096, GB)
            self.assertEqual(extra, own)


class MeasuringTests(unittest.TestCase):
    def test_find_fastest_asks_its_engine_without_a_proxy(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        import threading

        from ruinedfooocus.backends.llama import drafter_bench

        class Engine(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"timings": {}}')

            def log_message(self, *_):
                pass

        engine = HTTPServer(("127.0.0.1", 0), Engine)
        self.addCleanup(engine.server_close)
        threading.Thread(target=engine.handle_request, daemon=True).start()
        with patch.dict("os.environ", {"http_proxy": "http://127.0.0.1:9", "no_proxy": ""}):
            self.assertEqual(drafter_bench._post(engine.server_port, {}), {"timings": {}})


if __name__ == "__main__":
    unittest.main()
