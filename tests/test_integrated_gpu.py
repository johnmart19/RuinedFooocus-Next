import unittest
from unittest.mock import patch

from ruinedfooocus.packaging.hardware_inventory import identify_adapters, image_backend_choices
from ruinedfooocus.packaging.integrated_gpu import (
    automatic_openvino,
    is_integrated,
    openvino_gpu_supported,
)


def gpu(vendor, pci_id, name):
    return {"vendor": vendor, "pci_id": pci_id, "name": name}


IRIS = gpu("intel", "8086:9a49", "11th Gen Core Processor GT2 [Iris Xe Graphics]")
UHD = gpu("intel", "8086:46a6", "Intel(R) UHD Graphics")
HD4000 = gpu("intel", "8086:0166", "3rd Gen Core processor Graphics Controller")
ARC_A770 = gpu("intel", "8086:56a0", "DG2 [Arc A770]")
ARC_B580 = gpu("intel", "8086:e20b", "Battlemage G21 [Arc B580]")
CORE_ULTRA = gpu("intel", "8086:7d55", "Meteor Lake-P [Intel Arc Graphics]")
RX_7900 = gpu("amd", "1002:744c", "Navi 31 [Radeon RX 7900 XT/7900 XTX/7900M]")
PHOENIX = gpu("amd", "1002:15bf", "Phoenix1")
RADEON_GRAPHICS = gpu("amd", "1002:1638", "AMD Radeon(TM) Graphics")
STRIX_HALO = gpu("amd", "1002:1586", "Strix Halo [Radeon Graphics / Radeon 8050S / 8060S Graphics]")
UNKNOWN_APU = gpu("amd", "1002:ffff", "AMD Radeon 780M Graphics")
RTX = gpu("nvidia", "10de:2684", "AD102 [GeForce RTX 4090]")


class IntegratedGpuTests(unittest.TestCase):
    def test_integrated_and_discrete_intel_amd_nvidia(self):
        for card, integrated in (
            (IRIS, True),
            (UHD, True),
            (CORE_ULTRA, True),
            (ARC_A770, False),
            (ARC_B580, False),
            (PHOENIX, True),
            (RADEON_GRAPHICS, True),
            (STRIX_HALO, True),
            (UNKNOWN_APU, True),
            (RX_7900, False),
            (RTX, False),
        ):
            with self.subTest(card=card["name"]):
                self.assertIs(is_integrated(card), integrated)
        self.assertIsNone(is_integrated({"vendor": "intel"}))
        # Every adapter the inventory reports carries the flag.
        self.assertIs(identify_adapters([IRIS])[0]["integrated"], True)

    def test_openvino_gpu_plugin_covers_intel_gen9_and_newer_only(self):
        for card, supported in (
            (IRIS, True),
            (UHD, True),
            (ARC_A770, True),
            (HD4000, False),
            (PHOENIX, False),
            (RX_7900, False),
            (RTX, False),
        ):
            with self.subTest(card=card["name"]):
                self.assertIs(openvino_gpu_supported(card), supported)

    def test_automatic_uses_openvino_only_when_no_other_gpu_route_applies(self):
        for gpus, expected in (
            ([IRIS], True),
            ([UHD], True),
            ([IRIS, RTX], False),
            ([IRIS, RX_7900], False),
            ([CORE_ULTRA], False),  # PyTorch XPU supports Core Ultra
            ([ARC_A770], False),
            ([HD4000], False),
            ([PHOENIX], False),  # OpenVINO's GPU plugin is Intel-only
            ([], False),
        ):
            with self.subTest(gpus=[card["name"] for card in gpus]):
                self.assertIs(automatic_openvino(gpus), expected)

    def test_automatic_chat_uses_the_cpu_build_on_an_intel_igpu_without_xpu(self):
        from ruinedfooocus.packaging.integrated_gpu import chat_prefers_cpu

        for gpus, expected in (
            ([IRIS], True),
            ([UHD, HD4000], True),
            ([CORE_ULTRA], False),
            ([ARC_A770], False),
            ([IRIS, RTX], False),
            ([PHOENIX], False),
            ([], False),
        ):
            with self.subTest(gpus=[card["name"] for card in gpus]):
                self.assertIs(chat_prefers_cpu(gpus), expected)

    @patch.dict("os.environ", LLAMA_SERVER="")
    def test_chat_auto_resolves_to_cpu_on_iris(self):
        from ruinedfooocus.backends.llama import llama_server, llama_update

        with (
            patch("ruinedfooocus.packaging.hardware_inventory.detect_gpus", return_value=[IRIS]),
            patch.object(llama_update, "automatic_update_enabled", return_value=False),
            patch.object(llama_update, "selected_build", return_value=("b1", None)),
            patch.object(llama_server, "server_path", return_value="cpu/llama-server") as path,
            patch.object(llama_server, "runtime_environment", return_value={}),
        ):
            result = llama_server.resolve_runtime(True, "Auto")
        self.assertEqual(result[3], "CPU")
        self.assertIs(path.call_args.args[0], False)

    def test_openvino_choice_and_note_for_amd_and_old_intel(self):
        from ruinedfooocus.packaging import support_matrix

        self.assertNotIn("openvino", image_backend_choices([PHOENIX], "Windows", {}, "AMD64"))
        self.assertNotIn("openvino", image_backend_choices([HD4000], "Windows", {}, "AMD64"))
        self.assertIn("openvino", image_backend_choices([UHD], "Linux", {}, "x86_64"))
        self.assertEqual(
            support_matrix.image_unavailable_note([PHOENIX], "openvino", "Windows"),
            support_matrix.OPENVINO_AMD_NOTE,
        )
        self.assertEqual(
            support_matrix.image_unavailable_note([HD4000], "openvino", "Windows"),
            support_matrix.OPENVINO_LEGACY_NOTE,
        )

    def test_turbo_lora_chain_is_merged_and_vae_decode_moves_to_the_gpu(self):
        import json
        from types import SimpleNamespace

        from ruinedfooocus.backends.comfy import openvino_image
        from ruinedfooocus.features.generation import comfy_templates

        prompt = {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {"unet_name": "anima.safetensors", "weight_dtype": "default"},
            },
            "2": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": "base.safetensors",
                    "strength_model": 0.5,
                },
            },
            "3": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["2", 0],
                    "lora_name": "turbo.safetensors",
                    "strength_model": 1,
                },
            },
            "4": {
                "class_type": "KSampler",
                "inputs": {"model": ["3", 0], "latent_image": ["9", 0]},
            },
            "5": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
            "6": {"class_type": "VAEDecode", "inputs": {"samples": ["4", 0], "vae": ["5", 0]}},
        }
        folders = SimpleNamespace(get_full_path=lambda folder, name: f"{folder}/{name}")
        with (
            patch.dict("sys.modules", folder_paths=folders),
            patch.object(comfy_templates, "native_class", return_value="Anima"),
            patch(
                "ruinedfooocus.features.models.model_identity.cached_safetensors_header",
                return_value={"w": {"dtype": "BF16"}},
            ),
        ):
            graph, handled = openvino_image.accelerated_prompt(prompt, general=False)
            self.assertEqual(handled, {"4", "7"})
            node = graph["7"]
            self.assertEqual(node["class_type"], openvino_image.ANIMA_NODE)
            # Loader-first order, as ComfyUI applies them.
            self.assertEqual(
                json.loads(node["inputs"]["loras"]),
                [["base.safetensors", 0.5], ["turbo.safetensors", 1.0]],
            )
            self.assertEqual(graph["6"]["class_type"], openvino_image.VAE_NODE)
            self.assertEqual(graph["6"]["inputs"]["vae_name"], "qwen_image_vae.safetensors")
            self.assertEqual(prompt["6"]["class_type"], "VAEDecode")
            # A linked (not fixed) strength cannot be merged ahead of time.
            prompt["3"]["inputs"]["strength_model"] = ["8", 0]
            self.assertIsNone(openvino_image.accelerated_prompt(prompt, general=False))

    def test_automatic_route_accelerates_only_direct_anima(self):
        from ruinedfooocus.backends.comfy import openvino_image

        prompt = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "a.safetensors"}},
            "2": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}},
        }
        with patch.object(openvino_image, "_anima_source", return_value=None):
            self.assertIsNone(openvino_image.accelerated_prompt(prompt, general=False))
            general, _ = openvino_image.accelerated_prompt(prompt)
            self.assertEqual(general["3"]["class_type"], openvino_image.NODE)
        direct = {"folder": "checkpoints", "name": "a.safetensors"}
        with patch.object(openvino_image, "_anima_source", return_value=direct):
            graph, handled = openvino_image.accelerated_prompt(prompt, general=False)
            self.assertEqual(graph["3"]["class_type"], openvino_image.ANIMA_NODE)
            self.assertEqual(handled, {"2", "3"})
