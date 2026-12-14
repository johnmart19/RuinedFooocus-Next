"""audio.cpp: its release builds, model specs, packages and Create settings."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.audiocpp import models, runtime
from ruinedfooocus.features.generation import audiocpp_pipeline

SPEC = {
    "family": "kokoro_tts",
    "display_name": "Kokoro 82M",
    "description": "Kokoro text to speech.",
    "category": "tts",
    "tasks": ["tts"],
    "options": {
        "request": [
            {"name": "voice_id", "type": "enum", "values": ["af_heart", "bm_george"]},
            {"name": "speed", "type": "float", "default": 1},
            {"name": "seed", "type": "int"},
            {"name": "phonemes", "type": "string_list"},
        ]
    },
    "package_defaults": {
        "download": {"kind": "huggingface_snapshot", "repo": "audio-cpp/audio.cpp-gguf"}
    },
    "packages": [
        {
            "id": "kokoro_82m_q8_0",
            "format": "gguf",
            "target_directory": "Kokoro-82M-GGUF",
            "files": ["Kokoro-82M-GGUF/kokoro-82m-q8_0.gguf"],
            "strip_prefix": "Kokoro-82M-GGUF",
        },
        {
            "id": "kokoro_rknn",
            "format": "rknn",
            "target_directory": "Kokoro-82M-GGUF",
            "files": ["rk3588/generator.rknn"],
        },
    ],
}
ASR = dict(SPEC, family="qwen3_asr", category="asr", tasks=["asr"], packages=[])


class AudioCppTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        manager = SimpleNamespace(model_paths={"audio_cpp_path": str(self.root)})
        patches = [
            patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            patch.object(runtime, "specs", return_value=[SPEC, ASR]),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def tearDown(self):
        self.folder.cleanup()

    def test_release_assets_follow_the_gpu(self):
        with patch.object(runtime.platform, "system", return_value="Windows"):
            self.assertEqual(
                runtime.asset_names("v1", "vulkan"),
                ["audio-v1-bin-windows-x64-vulkan-portable.zip"],
            )
            self.assertEqual(
                runtime.asset_names("v1", "cuda"),
                [
                    "audio-v1-bin-windows-x64-cuda13.3.zip",
                    "audio-v1-cudart-windows-x64-cuda13.3.zip",
                ],
            )
        with patch.object(runtime.platform, "system", return_value="Linux"):
            self.assertEqual(
                runtime.asset_names("v1", "cpu"), ["audio-v1-bin-ubuntu-x64-cpu-portable.tar.gz"]
            )

    def test_catalogue_lists_downloadable_packages_and_install_state(self):
        rows = models.catalogue()
        self.assertEqual([row["family"] for row in rows], ["kokoro_tts"])
        self.assertEqual([package["id"] for package in rows[0]["packages"]], ["kokoro_82m_q8_0"])
        self.assertFalse(rows[0]["packages"][0]["installed"])
        target = self.root / "Kokoro-82M-GGUF" / "kokoro-82m-q8_0.gguf"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"gguf")
        self.assertTrue(models.catalogue()[0]["packages"][0]["installed"])
        installed = models.installed_models()
        self.assertEqual(installed[0]["id"], "kokoro_82m_q8_0")
        self.assertEqual(installed[0]["task"], "tts")
        self.assertEqual(installed[0]["path"], str(target.parent))

    def test_create_settings_come_from_the_spec_options(self):
        settings = models.model_settings("kokoro_82m_q8_0")
        options = {option["name"]: option for option in settings["options"]}
        self.assertEqual(set(options), {"voice_id", "speed"})  # seed and phonemes are RF's
        self.assertEqual(options["voice_id"]["kind"], "COMBO")
        self.assertEqual(options["voice_id"]["choices"], ["af_heart", "bm_george"])
        self.assertFalse(options["speed"]["advanced"])

    def test_create_model_values(self):
        self.assertEqual(audiocpp_pipeline.model_id("audiocpp:kokoro_82m_q8_0"), "kokoro_82m_q8_0")
        self.assertIsNone(audiocpp_pipeline.model_id("anima.safetensors"))


if __name__ == "__main__":
    unittest.main()
