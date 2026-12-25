"""Autodetect: what a dropped file is, where it goes, and when it stays."""

import io
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from safetensors.torch import save_file

from ruinedfooocus.features.models import model_inbox as inbox


def tensors(shapes, dtype=torch.float16):
    return {name: torch.zeros(shape, dtype=dtype) for name, shape in shapes.items()}


def torch_zip(path, pickle_bytes):
    """A Torch-style zip archive whose data.pkl is given as raw pickle bytes."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", pickle_bytes)
        archive.writestr("archive/version", "3\n")


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def write(self, name, shapes, **metadata):
        path = self.root / name
        save_file(tensors(shapes), str(path), metadata=metadata or None)
        return path

    def test_lycoris_lokr_loha_and_plain_lora_are_adapters(self):
        lokr = self.write(
            "lokr.safetensors",
            {"lora_unet_blocks_0_q.lokr_w1": (4, 4), "lora_unet_blocks_0_q.lokr_w2": (64, 512)},
        )
        loha = self.write(
            "loha.safetensors",
            {"lora_unet_x.hada_w1_a": (8, 4), "lora_unet_x.hada_w2_a": (8, 4)},
        )
        lora = self.write(
            "lora.safetensors",
            {"lora_unet_x.lora_down.weight": (4, 8), "lora_unet_x.lora_up.weight": (8, 4)},
        )
        for path in (lokr, loha, lora):
            self.assertEqual(inbox._local_category(path), "loras", path.name)

    def test_a_motion_module_stays_with_its_reason(self):
        path = self.write(
            "motion.safetensors",
            {
                "down_blocks.0.motion_modules.0.temporal_transformer.proj_in.weight": (8, 8),
                # Motion LoRAs carry lora-like names that are not a ComfyUI LoRA.
                "down_blocks.0.motion_modules.0.x.to_k_lora.down.weight": (4, 8),
            },
        )
        self.assertIsNone(inbox._local_category(path))
        self.assertIn("AnimateDiff", inbox.unknown_reason(path))

    def test_textual_inversion_with_both_sdxl_encoders(self):
        path = self.write("ti.safetensors", {"clip_g": (2, 1280), "clip_l": (2, 768)})
        self.assertEqual(inbox._local_category(path), "embeddings")

    def test_a_hypernetwork_is_recognised_without_unpickling(self):
        path = self.root / "hn.pt"
        layers = {
            dim: [{"linear.0.weight": torch.zeros(2, dim), "linear.0.bias": torch.zeros(2)}]
            for dim in (320, 640, 768, 1280)
        }
        torch.save({**layers, "name": "hn", "layer_structure": [1, 2, 1]}, path)
        with (
            patch("pickle.loads", side_effect=AssertionError("unpickled")),
            patch("torch.load", side_effect=AssertionError("unpickled")),
        ):
            self.assertEqual(inbox._local_category(path), "hypernetworks")

    def test_a_pickle_naming_other_code_is_not_trusted(self):
        path = self.root / "yolo.pt"
        torch_zip(path, b"\x80\x02cultralytics.nn.tasks\nSegmentationModel\nq\x00.")
        self.assertIsNone(inbox._local_category(path))
        self.assertIn("YOLO", inbox.unknown_reason(path))
        # A pickle whose globals are outside the allow list is never a hypernetwork.
        other = self.root / "other.pt"
        torch_zip(other, b"\x80\x02cos\nsystem\nq\x00X\x0f\x00\x00\x00linear.0.weightq\x01.")
        self.assertIsNone(inbox._local_category(other))

    def test_an_esrgan_upscaler_is_found_by_spandrel(self):
        from spandrel.architectures.ESRGAN import ESRGAN

        model = ESRGAN(in_nc=3, out_nc=3, num_filters=8, num_blocks=1, scale=4)
        path = self.root / "up.safetensors"
        save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path))
        self.assertEqual(inbox._local_category(path), "upscale_models")

    def test_a_text_encoder_is_found_before_comfyuis_runtime_is_loaded(self):
        # At startup only the passive detector can run; it must not be limited to
        # the few types other callers review (Qwen3-VL 4B stayed in Autodetect).
        path = self.write("te.safetensors", {"model.layers.0.mlp.up_proj.weight": (8, 4)})
        with (
            patch(
                "ruinedfooocus.features.models.component_candidates.classify_shapes",
                return_value={},
            ),
            patch(
                "ruinedfooocus.features.models.native_text_identity.passive_native_text_type",
                return_value="QWEN3VL_4B",
            ) as passive,
        ):
            self.assertEqual(inbox._local_category(path), "text_encoders")
        self.assertIsNone(passive.call_args.kwargs["allowed_types"])

    def test_an_rgba_layer_autoencoder_is_called_a_vae(self):
        path = self.write(
            "H3 WEIGHT.safetensors",
            {"m.enc.conv_in.weight": (8, 4, 3, 3), "m.dec.attn.qkv.weight": (24, 8)},
        )
        self.assertIsNone(inbox._local_category(path))
        self.assertIn("VAE", inbox.unknown_reason(path))

    def test_a_vae_comfyui_cannot_load_says_so(self):
        path = self.write(
            "vae.safetensors",
            {"encoder.conv_in.weight": (8, 4, 3, 3), "decoder.conv_out.weight": (4, 8, 3, 3)},
        )
        self.assertIsNone(inbox._local_category(path))
        self.assertIn("VAE", inbox.unknown_reason(path))


class ScanTests(unittest.TestCase):
    """The watcher moves a file only after two scans saw it unchanged."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.inbox = self.root / "autodetect"
        self.inbox.mkdir()
        manager = MagicMock()
        manager.DOWNLOADABLE_FILES = {}
        manager.model_paths = {"cache_path": str(self.root / "cache")}
        manager.get_model_download_folder.side_effect = lambda category, media=None: str(
            self.root / "models" / (media or "images") / category
        )
        with patch.object(inbox, "load_registry", side_effect=inbox.RegistryError("none")):
            with redirect_stdout(io.StringIO()):
                self.sorter = inbox.InboxSorter(manager, offline=True)
        patcher = patch.object(inbox, "_inbox_media", return_value="images")
        patcher.start()
        self.addCleanup(patcher.stop)

    def lora(self, name="style.safetensors"):
        path = self.inbox / name
        save_file(
            tensors({"lora_unet_x.lora_down.weight": (4, 8), "lora_unet_x.lora_up.weight": (8, 4)}),
            str(path),
        )
        return path

    def scan(self):
        out = io.StringIO()
        with redirect_stdout(out):
            moved = self.sorter.scan([self.inbox])
        return moved, out.getvalue()

    def test_a_folder_named_in_settings_inside_autodetect_is_left_alone(self):
        chosen = self.inbox / "My video LoRAs"
        chosen.mkdir()
        mine = self.lora("My video LoRAs/walk.safetensors")
        other = self.lora()
        manager = self.sorter.manager
        manager.paths = {
            "path_inbox": [str(self.inbox)],
            "path_loras": ["../models/loras/"],
            "path_loras_video": [str(chosen)],
        }
        manager.get_abspath = lambda value: (self.root / "app" / value).resolve()
        self.scan()
        self.assertEqual(self.scan()[0], 1)
        self.assertTrue(mine.is_file())
        self.assertFalse(other.exists())

    def test_a_stable_file_moves_on_the_second_scan_with_its_sidecar(self):
        path = self.lora()
        path.with_suffix(".civitai.info").write_text("{}", encoding="utf-8")
        self.assertEqual(self.scan()[0], 0)
        self.assertEqual(self.scan()[0], 1)
        target = self.root / "models" / "images" / "loras" / "style.safetensors"
        self.assertTrue(target.is_file())
        self.assertTrue(target.with_suffix(".civitai.info").is_file())
        self.assertFalse(path.exists())
        # The move is recorded for Settings > Model Library (kept across restarts).
        (row,) = inbox.read_journal(self.sorter.manager)
        self.assertEqual(
            (row["source"], row["target"]), (str(path.resolve()), str(target.resolve()))
        )
        self.assertEqual((row["category"], row["media"]), ("loras", "images"))

    def split_set(self, count=2, present=None):
        names = [f"Big-Q3-{i:05d}-of-{count:05d}.gguf" for i in range(1, count + 1)]
        for name in names if present is None else present:
            (self.inbox / name).write_bytes(b"GGUF" + name.encode())
        return names

    def test_a_split_gguf_moves_as_one_set(self):
        names = self.split_set(3)
        with patch.object(self.sorter, "_category", return_value="llm"):
            self.assertEqual(self.scan()[0], 0)
            self.assertEqual(self.scan()[0], 1)
        target = self.root / "models" / "images" / "llm"
        self.assertEqual(sorted(p.name for p in target.iterdir()), names)
        self.assertEqual(list(self.inbox.iterdir()), [])
        self.assertEqual(len(inbox.read_journal(self.sorter.manager)), 3)

    def test_a_split_gguf_waits_for_its_missing_parts(self):
        names = self.split_set(2, present=["Big-Q3-00001-of-00002.gguf"])
        with patch.object(self.sorter, "_category", return_value="llm"):
            self.scan()
            self.assertEqual(self.scan()[0], 0)
        first = str((self.inbox / names[0]).resolve())
        self.assertIn("Big-Q3-00002-of-00002.gguf", self.sorter.kept[first])
        self.assertTrue((self.inbox / names[0]).exists())

    def test_a_later_part_alone_says_it_follows_the_first(self):
        path = self.inbox / "Big-Q3-00002-of-00002.gguf"
        path.write_bytes(b"GGUF")
        self.assertIn("moves with Big-Q3-00001-of-00002.gguf", inbox.unknown_reason(path))
        self.assertEqual(
            [p.name for p in inbox.split_parts(path)],
            ["Big-Q3-00001-of-00002.gguf", "Big-Q3-00002-of-00002.gguf"],
        )

    def test_a_growing_file_waits(self):
        path = self.lora()
        self.scan()
        with open(path, "ab") as handle:
            handle.write(b"\0" * 16)  # Still downloading.
        self.assertEqual(self.scan()[0], 0)
        self.assertTrue(path.exists())

    def test_an_existing_destination_is_never_overwritten(self):
        path = self.lora()
        target = self.root / "models" / "images" / "loras" / "style.safetensors"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"someone else's file")
        self.scan()
        moved, log = self.scan()
        self.assertEqual(moved, 0)
        self.assertTrue(path.exists())
        self.assertEqual(target.read_bytes(), b"someone else's file")
        self.assertIn("already exists", log)

    def test_an_unknown_file_stays_and_says_why(self):
        path = self.inbox / "motion.safetensors"
        save_file(tensors({"down_blocks.0.motion_modules.0.w": (2, 2)}), str(path))
        self.scan()
        moved, log = self.scan()
        self.assertEqual(moved, 0)
        self.assertTrue(path.exists())
        self.assertIn("AnimateDiff", log)
        self.assertIn("AnimateDiff", self.sorter.kept[str(path.resolve())])

    def test_partial_downloads_are_ignored(self):
        partial = self.inbox / "big.safetensors.crdownload"
        partial.write_bytes(b"\0" * 32)
        self.scan()
        self.assertEqual(self.scan()[0], 0)
        self.assertTrue(partial.exists())


if __name__ == "__main__":
    unittest.main()
