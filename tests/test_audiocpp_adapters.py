"""Fish Drama 3 tower adapters, fixed and switched per request, as audio.cpp's
main branch declares them (after release v0.9.8-mr3-acemusic, which declares
none). Stand-in specs and adapter files; no weights."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.audiocpp import models, runtime, server
from ruinedfooocus.features.generation import audiocpp_pipeline, template_options

HF = {"download": {"kind": "huggingface_snapshot", "repo": "audio-cpp/audio.cpp-gguf"}}
PACKAGE = {
    "id": "fish_drama3_small_iq3_xxs",
    "format": "gguf",
    "target_directory": "Drama3-small-GGUF",
    "files": ["Drama3-small-GGUF/drama3-small-IQ3_XXS.gguf"],
    "strip_prefix": "Drama3-small-GGUF",
}
# The installed release: no adapter options.
RELEASE = {
    "family": "fish_drama3",
    "tasks": ["tts", "clone"],
    "modes": ["offline", "streaming"],
    "options": {"request": [{"name": "temperature", "type": "float", "min": 0}]},
    "package_defaults": HF,
    "packages": [PACKAGE],
}
# audio.cpp main 0dfe49b (model_specs/fish_drama3.json), adapter options only.
MAIN = {
    **RELEASE,
    "options": {
        "request": [
            {"name": "temperature", "type": "float", "min": 0},
            {
                "name": "lora_id",
                "type": "string",
                "description": "SHA-256 of the Drama 3 tower adapter descriptor in lora_root.",
            },
        ],
        "session": [
            {"name": "lora", "type": "path", "description": "Fixed tower adapter folder."},
            {"name": "lora_scale", "type": "float", "min": 0, "default": 1.0},
            {"name": "lora_root", "type": "path", "description": "Root for per-request adapters."},
            {"name": "lora_max_rank", "type": "int", "min": 1, "max": 64, "default": 64},
        ],
    },
}
MODEL = "fish_drama3_small_iq3_xxs@tts"


class DramaAdapterTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        manager = SimpleNamespace(
            model_paths={"audio_cpp_path": str(self.root), "cache_path": str(self.root / "cache")}
        )
        self.spec = MAIN
        for item in (
            patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            patch.object(runtime, "specs", side_effect=lambda: [self.spec]),
            patch.object(runtime, "installed", return_value={"backend": "vulkan"}),
            patch.object(runtime, "status", return_value={"phase": "ready"}),
        ):
            item.start()
            self.addCleanup(item.stop)
        model = self.root / PACKAGE["files"][0]
        model.parent.mkdir(parents=True)
        model.write_bytes(b"gguf")
        server._SESSIONS.clear()
        self.addCleanup(server._SESSIONS.clear)
        models._ADAPTER_INFO.clear()

    def adapter(self, name, rank=8, alpha=16, weights=b"weights", **overrides):
        folder = models.adapters_root("fish_drama3") / name
        folder.mkdir(parents=True)
        (folder / "adapter.safetensors").write_bytes(weights)
        descriptor = {
            "format": models.TOWER_FORMAT,
            "rank": rank,
            "alpha": alpha,
            "sha256": hashlib.sha256(weights).hexdigest(),
            **overrides,
        }
        raw = (json.dumps(descriptor) + "\n").encode()
        (folder / "adapter.json").write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    def settings(self):
        return models.model_settings(MODEL)

    def run_with(self, adapters):
        """The session, load options, mode and request options a job builds."""
        settings = self.settings()
        gen_data = {"comfy_template_options": {"audiocpp_adapters": adapters}}
        session, load = audiocpp_pipeline.session_scopes(gen_data, settings)
        return (
            session,
            load,
            audiocpp_pipeline.run_mode(gen_data, settings),
            audiocpp_pipeline.adapter_request(gen_data, settings),
        )

    def entry(self):
        server.use_session(MODEL, *self._last)
        listed = next(e for e in models.installed_models(models.ALL_TASKS) if e["id"] == MODEL)
        return server._entry(listed)

    def test_the_installed_release_shows_no_adapter_controls(self):
        self.spec = RELEASE
        self.adapter("voice-a")
        self.assertEqual(self.settings()["adapters"], [])
        controls = template_options.audiocpp_options(self.settings())
        self.assertFalse(
            [c for c in controls if c["targets"][0]["template"] == "audiocpp_adapters"]
        )

    def test_main_adds_a_slot_with_rank_and_switching(self):
        slot = self.settings()["adapters"][0]
        self.assertEqual(
            (slot["name"], slot["scale"], slot["max_rank"], slot["switch_root"], slot["switch_id"]),
            ("lora", "lora_scale", "lora_max_rank", "lora_root", "lora_id"),
        )
        names = [
            c["name"]
            for c in template_options.audiocpp_options(self.settings())
            if c["targets"][0]["template"] == "audiocpp_adapters"
        ]
        self.assertEqual(names, ["lora_switching", "lora", "lora_max_rank", "lora_scale"])
        # lora_root and lora_id are never shown as plain options.
        shown = {o["name"] for o in self.settings()["options"] + self.settings()["session_options"]}
        self.assertFalse(shown & {"lora_root", "lora_id", "lora_max_rank"})

    def test_discovery_reads_tower_folders_and_their_descriptors(self):
        digest = self.adapter("voice-a", rank=8)
        self.adapter("broken-rank", rank=99)
        self.adapter("wrong-weights", sha256="0" * 64)
        stray = models.adapters_root("fish_drama3") / "loose.safetensors"
        stray.write_bytes(b"x")
        self.assertEqual(
            models.adapters("fish_drama3"), ["broken-rank", "voice-a", "wrong-weights"]
        )
        details = self.settings()["adapters"][0]["details"]
        self.assertEqual((details["voice-a"]["rank"], details["voice-a"]["digest"]), (8, digest))
        self.assertIsNone(details["voice-a"]["problem"])
        self.assertIn("rank", details["broken-rank"]["problem"])
        self.assertIn("sha256", details["wrong-weights"]["problem"])
        self.assertIn(
            "Adapter 'wrong-weights'",
            models.validate(MODEL, {}, None, {"lora": "wrong-weights"})[0],
        )

    def test_a_fixed_adapter_loads_with_the_session(self):
        self.adapter("voice-a", rank=8)
        session, load, mode, request = self.run_with(
            {"lora": "voice-a", "lora_scale": 0.5, "lora_max_rank": 16}
        )
        self.assertEqual(Path(session["lora"]).name, "voice-a")
        self.assertEqual((session["lora_scale"], session["lora_max_rank"]), (0.5, 16))
        self.assertNotIn("lora_root", session)
        self.assertEqual((load, mode, request), ({}, "offline", {}))
        self._last = (session, load, mode)
        entry = self.entry()
        self.assertEqual(entry["mode"], "offline")
        self.assertEqual(entry["session_options"]["fish_drama3.lora_scale"], 0.5)
        # A rank above the chosen maximum is refused before queuing.
        self.assertIn(
            "above the maximum rank 4",
            models.validate(MODEL, {}, None, {"lora": "voice-a", "lora_max_rank": 4})[0],
        )

    def test_switching_picks_adapters_per_request_without_reloading(self):
        a = self.adapter("voice-a", rank=4)
        b = self.adapter("voice-b", rank=16, weights=b"other")
        sessions, requests = [], []
        for chosen in ("voice-a", "voice-b", "voice-a", "None"):
            session, load, mode, request = self.run_with(
                {"lora_switching": True, "lora": chosen, "lora_scale": 1.0}
            )
            self.assertEqual(mode, "streaming")
            self.assertNotIn("lora", session)  # lora and lora_root are exclusive
            self._last = (session, load, mode)
            sessions.append(json.dumps(self.entry(), sort_keys=True))
            requests.append(request)
        self.assertEqual(len(set(sessions)), 1)  # one session for all four runs
        self.assertEqual(requests, [{"lora_id": a}, {"lora_id": b}, {"lora_id": a}, {}])
        entry = json.loads(sessions[0])
        self.assertEqual(entry["mode"], "streaming")
        root = Path(entry["session_options"]["fish_drama3.lora_root"])
        self.assertEqual(sorted(p.name for p in root.iterdir()), sorted([a, b]))
        self.assertTrue((root / a / "adapter.safetensors").is_file())
        self.assertEqual(entry["session_options"]["fish_drama3.lora_max_rank"], 16)  # largest
        # The switching root is RF's, never offered as an adapter.
        self.assertNotIn(".by-digest", models.adapters("fish_drama3"))

    def test_the_request_carries_the_digest_to_the_server(self):
        a = self.adapter("voice-a", rank=4)
        sent = []
        worker = SimpleNamespace(add_result=lambda *args: None)
        gen_data = {
            "task_id": 1,
            audiocpp_pipeline.MODEL_KEY: MODEL,
            "prompt": "Hello.",
            "comfy_template_options": {
                "audiocpp_adapters": {"lora_switching": True, "lora": "voice-a"}
            },
        }
        import sys

        with (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
            patch.object(
                server,
                "speech",
                side_effect=lambda m, t, options=None, **k: sent.append(options) or b"RIFF",
            ),
            patch("ruinedfooocus.core.media_files.audio_info", return_value={}),
        ):
            audiocpp_pipeline.pipeline().process(gen_data)
        self.assertEqual(sent, [{"lora_id": a}])
        self.assertEqual(server._SESSIONS[MODEL]["mode"], "streaming")


if __name__ == "__main__":
    unittest.main()
