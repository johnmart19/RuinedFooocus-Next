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
            self.assertEqual(node["class_type"], openvino_image.STATIC_NODE)
            # Loader-first order, as ComfyUI applies them.
            self.assertEqual(
                json.loads(node["inputs"]["loras"]),
                [["base.safetensors", 0.5], ["turbo.safetensors", 1.0]],
            )
            # The merged LoRA nodes no longer feed anything and are dropped.
            self.assertNotIn("2", graph)
            self.assertNotIn("3", graph)
            self.assertEqual(graph["6"]["class_type"], openvino_image.VAE_NODE)
            self.assertEqual(
                (graph["6"]["inputs"]["vae_folder"], graph["6"]["inputs"]["vae_name"]),
                ("vae", "qwen_image_vae.safetensors"),
            )
            self.assertEqual(prompt["6"]["class_type"], "VAEDecode")
            # A linked (not fixed) strength cannot be merged ahead of time.
            prompt["3"]["inputs"]["strength_model"] = ["8", 0]
            self.assertIsNone(openvino_image.accelerated_prompt(prompt, general=False))

    def test_automatic_route_accelerates_only_static_models(self):
        from ruinedfooocus.backends.comfy import openvino_image

        prompt = {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "a.safetensors"}},
            "2": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}},
        }
        with patch.object(openvino_image, "static_source", return_value=None):
            self.assertIsNone(openvino_image.accelerated_prompt(prompt, general=False))
            general, _ = openvino_image.accelerated_prompt(prompt)
            self.assertEqual(general["3"]["class_type"], openvino_image.NODE)
            # The general path still needs the checkpoint's own denoiser.
            self.assertEqual(general["1"]["class_type"], "CheckpointLoaderSimple")
        direct = ("1", {"folder": "checkpoints", "name": "a.safetensors"}, [])
        with patch.object(openvino_image, "static_source", return_value=direct):
            graph, handled = openvino_image.accelerated_prompt(prompt, general=False)
            self.assertEqual(graph["3"]["class_type"], openvino_image.STATIC_NODE)
            self.assertEqual(handled, {"2", "3"})

    def test_scheduler_nodes_follow_the_static_model(self):
        """SDXL Turbo's template feeds the model to SDTurboScheduler as well: left on
        the checkpoint, ComfyUI would load the whole FP32 denoiser into RAM."""
        from ruinedfooocus.backends.comfy import openvino_image

        prompt = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "turbo.safetensors"},
            },
            "2": {"class_type": "SDTurboScheduler", "inputs": {"model": ["1", 0], "steps": 1}},
            "3": {"class_type": "SamplerCustom", "inputs": {"model": ["1", 0], "sigmas": ["2", 0]}},
        }
        direct = ("1", {"folder": "checkpoints", "name": "turbo.safetensors"}, [])
        with patch.object(openvino_image, "static_source", return_value=direct):
            graph, _ = openvino_image.accelerated_prompt(prompt, general=False)
        self.assertEqual(graph["3"]["inputs"]["model"], ["4", 0])
        self.assertEqual(graph["2"]["inputs"]["model"], ["4", 0])
        self.assertEqual(graph["1"]["class_type"], openvino_image.CHECKPOINT_NODE)

    def test_preparing_refuses_when_free_ram_is_short(self):
        from pathlib import Path

        from ruinedfooocus.backends.comfy import openvino_static

        gb = 1024**3
        header = {
            "__metadata__": {},
            "model.diffusion_model.a": {"data_offsets": [0, 4 * gb]},
            "conditioner.b": {"data_offsets": [4 * gb, 6 * gb]},
        }
        self.assertEqual(openvino_static.denoiser_bytes(header), 4 * gb)
        with patch(
            "ruinedfooocus.features.models.model_identity.cached_safetensors_header",
            return_value=header,
        ):
            with self.assertRaisesRegex(RuntimeError, "about 6.0 GB of free RAM"):
                openvino_static._require_ram(Path("sdxl.safetensors"), available=5 * gb)
            openvino_static._require_ram(Path("sdxl.safetensors"), available=7 * gb)

    def test_cpu_retry_only_when_the_model_fits_in_ram_as_fp32(self):
        from types import SimpleNamespace

        from ruinedfooocus.backends.comfy import openvino_image

        graph = {
            "1": {
                "class_type": openvino_image.STATIC_NODE,
                "inputs": {"folder": "checkpoints", "name": "a"},
            },
            "2": {"class_type": "KSampler", "inputs": {}},
        }
        folders = SimpleNamespace(get_full_path=lambda folder, name: name)
        gb = 1024**3
        with (
            patch.dict("sys.modules", folder_paths=folders),
            patch("os.path.getsize", return_value=10 * gb),
        ):
            self.assertFalse(openvino_image.cpu_retry_fits(graph, available=12 * gb))
            self.assertTrue(openvino_image.cpu_retry_fits(graph, available=21 * gb))
            self.assertTrue(openvino_image.cpu_retry_fits({"2": graph["2"]}, available=0))

    def test_sampling_shift_and_checkpoint_vae_follow_the_static_model(self):
        """An SDXL v-prediction checkpoint: a sampling node between loader and sampler, and the
        VAE from the same checkpoint."""
        from types import SimpleNamespace

        from ruinedfooocus.backends.comfy import openvino_image
        from ruinedfooocus.features.generation import comfy_templates

        prompt = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "noob-vpred.safetensors"},
            },
            "2": {
                "class_type": "ModelSamplingDiscrete",
                "inputs": {"model": ["1", 0], "sampling": "v_prediction", "zsnr": False},
            },
            "3": {"class_type": "KSampler", "inputs": {"model": ["2", 0], "positive": ["5", 0]}},
            "4": {"class_type": "VAEDecode", "inputs": {"samples": ["3", 0], "vae": ["1", 2]}},
            "5": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 1], "text": "fox"}},
        }
        header = {
            "model.diffusion_model.w": {"dtype": "F16"},
            "conditioner.embedders.w": {"dtype": "F32"},
        }
        with (
            patch.dict("sys.modules", folder_paths=SimpleNamespace(get_full_path=lambda f, n: n)),
            patch.object(comfy_templates, "native_class", return_value="SDXL"),
            patch(
                "ruinedfooocus.features.models.model_identity.cached_safetensors_header",
                return_value=header,
            ),
        ):
            graph, handled = openvino_image.accelerated_prompt(prompt, general=False)
        self.assertEqual(graph["6"]["class_type"], openvino_image.STATIC_NODE)
        self.assertEqual(
            graph["7"],
            {
                "class_type": "ModelSamplingDiscrete",
                "inputs": {"model": ["6", 0], "sampling": "v_prediction", "zsnr": False},
            },
        )
        self.assertEqual(graph["3"]["inputs"]["model"], ["7", 0])
        self.assertNotIn("2", graph)
        self.assertEqual(graph["1"]["class_type"], openvino_image.CHECKPOINT_NODE)
        self.assertEqual(graph["5"]["inputs"]["clip"], ["1", 1])
        self.assertEqual(graph["4"]["class_type"], openvino_image.VAE_NODE)
        self.assertEqual(graph["4"]["inputs"]["vae_folder"], "checkpoints")
        self.assertEqual(handled, {"3", "6", "7"})


class UnlistedGpuTests(unittest.TestCase):
    """GPUs torchruntime's PCI database does not list still reach RF's rules."""

    def device_db(self, pci_ids):
        from torchruntime import device_db as real

        class Fake:
            GPU = real.GPU

            @staticmethod
            def get_pci_ids():
                return pci_ids

            @staticmethod
            def get_device_infos(ids):
                return [
                    real.GPU(
                        "8086", "Intel Corporation", "9a49", "Tiger Lake [Iris Xe Graphics]", False
                    )
                    for vendor, device in ids
                    if (vendor, device) == ("8086", "9a49")
                ]

            @staticmethod
            def get_linux_output():
                return ""

        return Fake

    def scan(self, pci_ids, names):
        from ruinedfooocus.packaging import hardware_inventory

        with (
            patch.object(hardware_inventory.platform, "system", return_value="Windows"),
            patch.object(hardware_inventory, "_windows_gpu_names", return_value=names),
        ):
            return hardware_inventory.scan_gpus(self.device_db(pci_ids))

    def test_unlisted_intel_gpus_keep_their_windows_name_and_family(self):
        from ruinedfooocus.packaging.vendor_admission import xpu_device_family_supported

        gpus = self.scan(
            [("8086", "9a49"), ("8086", "7d45"), ("8086", "e20d"), ("8086", "46d3")],
            {
                ("8086", "7d45"): "Intel(R) Graphics",
                ("8086", "e20d"): "Intel(R) Arc(TM) B580 Graphics",
                ("8086", "46d3"): "Intel(R) UHD Graphics",
            },
        )
        by_id = {gpu.device_id: gpu for gpu in gpus}
        self.assertEqual(set(by_id), {"9a49", "7d45", "e20d", "46d3"})
        self.assertEqual(by_id["7d45"].device_name, "Meteor Lake [Intel(R) Graphics]")
        self.assertFalse(by_id["7d45"].is_discrete)
        self.assertTrue(by_id["e20d"].is_discrete)
        self.assertFalse(by_id["46d3"].is_discrete)
        self.assertTrue(xpu_device_family_supported(by_id["7d45"].device_name))
        self.assertTrue(xpu_device_family_supported(by_id["e20d"].device_name))
        self.assertFalse(xpu_device_family_supported(by_id["46d3"].device_name))
        alder = {"vendor": "intel", "pci_id": "8086:46d3", "name": by_id["46d3"].device_name}
        self.assertTrue(automatic_openvino([alder]))

    def test_unlisted_gpu_without_an_os_name_is_still_kept(self):
        gpus = self.scan([("8086", "b0b0"), ("1414", "008c")], {})
        self.assertEqual([gpu.device_id for gpu in gpus], ["b0b0"])
        self.assertEqual(gpus[0].device_name, "Panther Lake [Intel GPU]")

    def test_lspci_names(self):
        from ruinedfooocus.packaging.hardware_inventory import _linux_gpu_names

        text = (
            "00:02.0 VGA compatible controller [0300]: Intel Corporation Meteor Lake-P "
            "[Intel Graphics] [8086:7d45] (rev 08)"
        )
        self.assertEqual(
            _linux_gpu_names(text),
            {("8086", "7d45"): "Intel Corporation Meteor Lake-P [Intel Graphics]"},
        )
