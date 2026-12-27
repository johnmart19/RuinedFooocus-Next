"""Video workflows: save-node kinds, optional start image, binding, results and Library."""

import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import workflow_templates as wt
from ruinedfooocus.core import media_files
from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.features.models import model_tasks


def node_class(required, output=True):
    class Node:
        OUTPUT_NODE = output

        @classmethod
        def INPUT_TYPES(cls):
            return {"required": required}

    return Node


CLASSES = {
    "SaveVideo": node_class({"video": ("VIDEO",), "filename_prefix": ("STRING", {})}),
    "SaveAnimatedWEBP": node_class(
        {"images": ("IMAGE",), "filename_prefix": ("STRING", {}), "fps": ("FLOAT", {})}
    ),
    "SaveAudioAdvanced": node_class({"audio": ("AUDIO",)}),
    "SaveGLB": node_class({"mesh": ("MESH,FILE_3D_GLB,FILE_3D",)}),
    "PreviewAny": node_class({"source": ("*",)}),
    "SaveImage": node_class({"images": ("IMAGE",), "filename_prefix": ("STRING", {})}),
    "LoadImage": node_class({"image": (["example.png"],)}, output=False),
    "VideoLatent": node_class(
        {
            "width": ("INT", {}),
            "height": ("INT", {}),
            "length": ("INT", {}),
            "start_image": ("IMAGE",),
        },
        output=False,
    ),
    "CreateVideo": node_class({"images": ("IMAGE",), "fps": ("FLOAT", {})}, output=False),
}


def video_document():
    """latent (optional start image) -> CreateVideo -> SaveVideo, the image bypassed."""
    return {
        "nodes": [
            {
                "id": 1,
                "type": "LoadImage",
                "mode": 4,
                "widgets_values": ["example.png", "image"],
                "outputs": [{"type": "IMAGE", "links": [1]}],
            },
            {
                "id": 2,
                "type": "VideoLatent",
                "mode": 0,
                "widgets_values": [1280, 704, 121],
                "inputs": [{"name": "start_image", "type": "IMAGE", "link": 1}],
                "outputs": [{"type": "IMAGE", "links": [2]}],
            },
            {
                "id": 3,
                "type": "CreateVideo",
                "mode": 0,
                "widgets_values": [24],
                "inputs": [{"name": "images", "type": "IMAGE", "link": 2}],
                "outputs": [{"type": "VIDEO", "links": [3]}],
            },
            {
                "id": 4,
                "type": "SaveVideo",
                "mode": 0,
                "widgets_values": ["video/ComfyUI"],
                "inputs": [{"name": "video", "type": "VIDEO", "link": 3}],
            },
        ],
        "links": [
            [1, 1, 0, 2, 0, "IMAGE"],
            [2, 2, 0, 3, 0, "IMAGE"],
            [3, 3, 0, 4, 0, "VIDEO"],
        ],
    }


class OutputKindTests(unittest.TestCase):
    def test_kinds_come_from_the_data_type_a_save_node_takes(self):
        kinds = {name: wt.output_kind(name, CLASSES[name]) for name in CLASSES}
        self.assertEqual(kinds["SaveVideo"], "video")
        self.assertEqual(kinds["SaveAnimatedWEBP"], "video")
        self.assertEqual(kinds["SaveAudioAdvanced"], "audio")
        self.assertEqual(kinds["SaveGLB"], "3d")
        self.assertEqual(kinds["SaveImage"], "image")
        self.assertIsNone(kinds["PreviewAny"])
        self.assertIsNone(kinds["LoadImage"])

    def test_a_video_template_converts_and_its_optional_image_opens_on_request(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "video.json"
            path.write_text(json.dumps(video_document()), encoding="utf-8")
            plain = wt.load(path, CLASSES)
            opened = wt.load(path, CLASSES, enable=("LoadImage",))
        self.assertEqual(plain.outputs, ["4"])
        self.assertNotIn("1", plain.prompt)
        self.assertNotIn("start_image", plain.prompt["2"]["inputs"])
        self.assertEqual(opened.prompt["2"]["inputs"]["start_image"], ["1", 0])
        self.assertEqual(wt.bypassed(video_document(), "LoadImage"), 1)


class BindingTests(unittest.TestCase):
    def test_seed_video_bounds_spatial_tiles_without_changing_stills(self):
        from ruinedfooocus.backends.comfy.rf_nodes import bound_video_vae

        prompt = {
            "s": {"class_type": "SeedVR2Conditioning", "inputs": {"vae_conditioning": ["i", 0]}},
            "i": {"class_type": "LoadImage", "inputs": {}},
            "d": {"class_type": "VAEDecode", "inputs": {"samples": ["s", 0]}},
            "other": {"class_type": "VAEDecode", "inputs": {"samples": ["i", 0]}},
        }
        ct._use_video_decode(prompt)
        bound_video_vae(prompt)
        self.assertEqual(prompt["d"]["inputs"]["tile_size"], 512)
        prompt["v"] = {"class_type": "LoadVideo", "inputs": {}}
        bound_video_vae(prompt)
        self.assertEqual(prompt["d"]["inputs"]["tile_size"], 512)
        prompt["s"]["inputs"]["vae_conditioning"] = ["v", 0]
        bound_video_vae(prompt)
        self.assertEqual(prompt["other"]["inputs"]["tile_size"], 512)
        self.assertEqual(
            prompt["d"]["inputs"], dict(ct.VIDEO_DECODE_TILES, tile_size=192, samples=["s", 0])
        )

    def test_void_only_wraps_conditioning_and_reuses_native_tiled_encode(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        from ruinedfooocus.backends.comfy.rf_nodes import RFVOIDTiledVAE, bound_video_vae

        prompt = {
            "c": {"class_type": "VOIDInpaintConditioning", "inputs": {"vae": ["v", 0]}},
            "d": {"class_type": "VAEDecodeTiled", "inputs": {"vae": ["v", 0]}},
        }
        bound_video_vae(prompt)
        bound_video_vae(prompt)
        self.assertEqual(len(prompt), 3)
        wrapper = prompt[prompt["c"]["inputs"]["vae"][0]]
        self.assertEqual(wrapper["class_type"], "RFVOIDTiledVAE")
        self.assertEqual(wrapper["inputs"]["vae"], ["v", 0])
        self.assertEqual(prompt["d"]["inputs"]["vae"], ["v", 0])
        tiled = Mock()
        tiled.return_value.encode.return_value = ({"samples": "latent"},)
        with patch.dict("sys.modules", nodes=SimpleNamespace(VAEEncodeTiled=tiled)):
            view = RFVOIDTiledVAE().wrap("original")[0]
            for pixels in ("mask", "video"):
                self.assertEqual(view.encode(pixels), "latent")
                tiled.return_value.encode.assert_called_with("original", pixels, 320, 64, 16, 4)

    def test_length_and_frame_rate_are_roles(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "video.json"
            path.write_text(json.dumps(video_document()), encoding="utf-8")
            flow = wt.load(path, CLASSES)
        found = ct.roles(flow)
        self.assertEqual((found["length"].node, found["length"].default), ("2", 121))
        self.assertEqual((found["width"].default, found["height"].default), (1280, 704))
        self.assertEqual(found["frame_rate"].default, 24)
        self.assertEqual(ct.frame_rate_controls(flow.prompt), [("3", "fps")])

    def test_video_decoding_looks_at_the_free_memory_first(self):
        prompt = {"d": {"class_type": "VAEDecode", "inputs": {"samples": ["s", 0]}}}
        ct._use_video_decode(prompt)
        self.assertEqual(prompt["d"]["class_type"], "RFVideoDecode")
        self.assertEqual(prompt["d"]["inputs"]["temporal_size"], 16)
        self.assertEqual(ct.free_before(prompt, "video"), ("d",))

    def test_the_largest_piece_that_fits_is_decoded(self):
        from ruinedfooocus.backends.comfy.rf_nodes import decode_piece

        def wan(shape):  # ComfyUI's estimate for the Wan 2.2 VAE in bf16
            return 8000 * shape[3] * shape[4] * 256 * 2

        clip = (1, 48, 13, 44, 80)  # 2 seconds at 1280x704: 13.4 GiB
        pieces = [decode_piece(wan, clip, gib * 1024**3, 16) for gib in (20, 14, 10, 5)]
        self.assertEqual(pieces, ["whole", 1024, None, None])
        self.assertEqual(decode_piece(wan, (1, 48, 13, 60, 80), 12 * 1024**3, 16), 768)
        self.assertIsNone(decode_piece(wan, clip, None, 16))

    def test_the_model_is_freed_before_a_video_decode_only(self):
        prompt = {
            "d": {"class_type": "VAEDecodeTiled", "inputs": {}},
            "s": {"class_type": "KSampler", "inputs": {}},
        }
        self.assertEqual(ct.free_before(prompt, "video"), ("d",))
        self.assertEqual(ct.free_before(prompt, None), ())

    def test_the_runner_frees_models_when_a_listed_node_starts(self):
        from ruinedfooocus.backends.comfy import workflow_runner

        import sys
        import types
        from unittest.mock import MagicMock

        management = types.SimpleNamespace(
            unload_all_models=MagicMock(), soft_empty_cache=MagicMock()
        )
        comfy = types.ModuleType("comfy")
        comfy.model_management = management
        server = workflow_runner._Server()
        server.free_before = frozenset({"d"})
        saved = {name: sys.modules.get(name) for name in ("comfy", "comfy.model_management")}
        sys.modules.update({"comfy": comfy, "comfy.model_management": management})
        try:
            server.send_sync("executing", {"node": "s"})
            management.unload_all_models.assert_not_called()
            server.send_sync("executing", {"node": "d"})
            management.unload_all_models.assert_called_once()
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module

    def test_previews_are_not_results(self):
        prompt = {
            "save": {"class_type": "SaveGLB", "inputs": {}},
            "look": {"class_type": "Preview3DAdvanced", "inputs": {}},
        }
        self.assertEqual(ct.result_outputs(prompt, ["save", "look"]), ["save"])


class AskedTooEarlyTests(unittest.TestCase):
    """A page may ask before ComfyUI can be imported: that answer is not kept."""

    NAMES = (
        *("media_loader_specs", "media_inputs", "frame_loaders", "edit_inputs", "runs_here"),
        *("image_loaders", "template_kind", "_media_defaults", "_defaults", "_file_kinds"),
        "_class_workflows",
    )

    def setUp(self):
        for name in self.NAMES:
            getattr(ct, name).cache_clear()
            self.addCleanup(getattr(ct, name).cache_clear)

    def test_a_video_model_runs_once_comfyui_is_there(self):
        prompt = {
            "1": {"class_type": "LoadImage", "inputs": {}},
            "2": {"class_type": "LoadImage", "inputs": {}},
            "3": {
                "class_type": "WanFirstLast",
                "inputs": {"start_image": ["1", 0], "end_image": ["2", 0]},
            },
            "4": {"class_type": "SaveVideo", "inputs": {"video": ["3", 0]}},
        }
        flow = wt.Workflow(prompt, [], ["4"])
        rows = {"video_x": {"class": "WAN", "file": "x.safetensors"}}

        def answers():
            return {
                "specs": bool(ct.media_loader_specs("video_x")),
                "inputs": ct.media_inputs("video_x"),
                "pair": ct.frame_loaders("video_x"),
                "edit": bool(ct.edit_inputs("video_x")),
                "images": ct.image_loaders("video_x"),
                "default": ct._media_defaults("video"),
                "kinds": ct._file_kinds(),
                "workflows": [row[0] for row in ct._class_workflows("WAN", "video")],
            }

        with (
            patch.object(ct, "template_index", return_value={"video_x": {"tags": []}}),
            patch.object(ct, "template_document", return_value={}),
            patch.object(ct, "_listed_models", return_value=(["x.safetensors"], ["x.safetensors"])),
            patch.object(ct, "_main_file", return_value="x.safetensors"),
            patch.object(ct.workflow_runner, "_nodes_ready", threading.Event()) as ready,
            patch("ruinedfooocus.backends.comfy.template_classes.load", return_value=rows),
            patch(
                "ruinedfooocus.backends.comfy.template_classes.freshness", return_value="current"
            ),
            patch.object(ct, "output_kinds", return_value=["video"]),
        ):
            with patch.object(ct, "workflow", side_effect=ImportError("no ComfyUI yet")):
                early = answers()
            self.assertFalse(any(early.values()), early)
            with patch.object(ct, "workflow", return_value=flow) as convert:
                self.assertEqual(
                    answers(),
                    {
                        "specs": True,
                        "inputs": ("video", 1, False),
                        "pair": ("1", "2"),
                        "edit": True,
                        "images": ("1", "2"),
                        "default": {"x.safetensors": "video_x"},
                        "kinds": {"x.safetensors": "video"},
                        "workflows": ["video_x"],
                    },
                )
                asked = convert.call_count
                answers()
                self.assertEqual(convert.call_count, asked)  # These are kept.
            for name in self.NAMES:
                getattr(ct, name).cache_clear()
            ready.set()
            with patch.object(ct, "workflow", side_effect=wt.MissingNode("gone")) as convert:
                answers()
                asked = convert.call_count
                answers()
                self.assertEqual(convert.call_count, asked)  # ComfyUI is there: a real answer.


class MediaFileTests(unittest.TestCase):
    def test_kind_by_suffix(self):
        self.assertEqual(media_files.suffix_kind("a.MP4"), "video")
        self.assertEqual(media_files.suffix_kind("a.flac"), "audio")
        self.assertEqual(media_files.suffix_kind("a.glb"), "3d")
        self.assertEqual(media_files.suffix_kind("a.png"), "image")

    def test_settings_sidecar_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "clip.mp4"
            clip.write_bytes(b"")
            media_files.write_parameters(clip, {"seed": 4, "comfy_media": "video"})
            self.assertTrue((Path(folder) / "clip.mp4.json").is_file())
            self.assertEqual(media_files.read_parameters(clip)["seed"], 4)
            self.assertIsNone(media_files.read_parameters(Path(folder) / "other.mp4"))

    def test_a_written_video_reports_its_size_and_poster_and_lists_in_the_library(self):
        try:
            import av
            import numpy as np
        except ImportError:
            self.skipTest("PyAV is installed with ComfyUI")
        from ruinedfooocus.features.gallery.imagebrowser import get_media_metadata

        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "clip.mp4"
            with av.open(str(clip), mode="w") as container:
                stream = container.add_stream("mpeg4", rate=8)
                stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
                for value in (0, 255):
                    frame = av.VideoFrame.from_ndarray(
                        np.full((48, 64, 3), value, dtype=np.uint8), format="rgb24"
                    )
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode():
                    container.mux(packet)
            info = media_files.video_info(clip)
            self.assertEqual((info["width"], info["height"]), (64, 48))
            self.assertEqual(info["frame_rate"], 8)
            poster = media_files.poster_file(clip, Path(folder) / "cache")
            self.assertTrue(poster.is_file())
            self.assertEqual(media_files.kind(clip), "video")
            media_files.write_parameters(clip, {"Prompt": "fox"})
            metadata = get_media_metadata(clip)
            self.assertEqual(metadata["media"], "video")
            self.assertEqual(json.loads(metadata["parameters"])["Prompt"], "fox")


class VramTests(unittest.TestCase):
    def test_video_working_memory_grows_with_length(self):
        files = [{"folder": "diffusion_models", "bytes": 10 * 1024**3}]
        still = model_tasks.vram_estimate(files)
        short = model_tasks.vram_estimate(files, (1280, 704, 25))
        long = model_tasks.vram_estimate(files, (1280, 704, 121))
        self.assertEqual(still, 10 * 1024**3 + model_tasks.WORKING_BYTES)
        self.assertLess(still, short)
        self.assertLess(short, long)

    def test_a_text_encoder_is_done_before_the_frames_need_memory(self):
        gib = 1024**3
        files = [
            {"folder": "diffusion_models", "bytes": 2 * gib},
            {"folder": "clip", "bytes": 6 * gib},
        ]
        # A short clip of a small model: the encoder is the peak, not both together.
        need = model_tasks.vram_estimate(files, (832, 480, 33))
        self.assertEqual(need, 6 * gib + model_tasks.ENCODING_BYTES)
        self.assertGreater(model_tasks.vram_estimate(files, (832, 480, 121)), need)


class SelectionTests(unittest.TestCase):
    def test_automatic_shows_inputs_that_only_work_together(self):
        with (
            patch.object(ct, "model_kind", return_value="video"),
            patch.object(ct, "template_for", return_value="multi"),
            patch.object(ct, "media_fields", return_value={}),
            patch.object(ct, "media_ways", return_value=[[], ["image", "video", "audio"]]),
        ):
            settings = ct.media_settings("m")
        self.assertEqual(settings["needs"], [])
        self.assertTrue(
            all(settings["from_" + key] for key in ("prompt", "image", "video", "audio"))
        )

    def test_selected_media_workflow_owns_its_fields_and_input_combinations(self):
        specs = {"images": 0, "videos": 1, "audios": 0, "optional_image": True}
        with (
            patch.object(ct, "model_kind", return_value="video"),
            patch.object(ct, "media_fields", return_value={"inputs": ["seed"]}) as fields,
            patch.object(ct, "media_loader_specs", return_value=specs),
        ):
            settings = ct.media_settings("m", "control")
            fields.assert_called_once_with("control")
            self.assertEqual(settings["ways"], [["video"], ["image", "video"]])
            self.assertEqual(settings["needs"], ["video"])
            self.assertEqual(settings["inputs"], ["seed"])
            self.assertTrue(settings["from_image"])
            self.assertFalse(settings["from_audio"])
            self.assertFalse(settings["from_prompt"])

    def test_a_video_model_picks_a_start_image_template_only_with_an_image(self):
        inputs = {
            "t2v": ("video", 0, False),
            "i2v": ("video", 1, False),
            "ti2v": ("video", 0, True),
        }
        with (
            patch.object(ct, "template_for", return_value="t2v"),
            patch.object(ct, "native_class", return_value="Wan"),
            patch(
                "ruinedfooocus.backends.comfy.template_classes.templates_for",
                return_value=["t2v", "i2v"],
            ),
            patch.object(ct, "media_inputs", side_effect=inputs.get),
            patch.object(ct, "template_index", return_value={}),
        ):
            self.assertEqual(ct.media_template_for("m.safetensors", False), "t2v")
            self.assertEqual(ct.media_template_for("m.safetensors", True), "i2v")
        with (
            patch.object(ct, "template_for", return_value="ti2v"),
            patch.object(ct, "native_class", return_value="Wan"),
            patch(
                "ruinedfooocus.backends.comfy.template_classes.templates_for",
                return_value=["ti2v"],
            ),
            patch.object(ct, "media_inputs", side_effect=inputs.get),
        ):
            self.assertEqual(ct.media_template_for("m.safetensors", True), "ti2v")
            self.assertEqual(ct.media_template_for("m.safetensors", False), "ti2v")

    def test_a_video_model_lists_only_the_video_tasks_create_runs(self):
        index = {
            "t2v": {"tags": ["Text to Video", "Video"]},
            "control": {"tags": ["ControlNet", "Video"]},
        }
        with (
            patch.object(ct, "_resolve", return_value=Path("m.safetensors")),
            patch.object(ct, "native_class", return_value="Wan"),
            patch.object(ct, "model_kind", return_value="video"),
            patch.object(ct, "template_for", return_value="t2v"),
            patch(
                "ruinedfooocus.backends.comfy.template_classes.templates_for",
                return_value=["t2v", "control"],
            ),
            patch.object(ct, "media_inputs", side_effect={"t2v": ("video", 0, True)}.get),
            patch.object(ct, "template_index", return_value=index),
        ):
            self.assertEqual(ct.modes("m.safetensors"), ["Text to Video"])
            self.assertEqual(ct.mode_templates("m.safetensors"), [("Text to Video", "t2v")])


class AudioAnd3DTests(unittest.TestCase):
    def test_audio_and_3d_kinds_and_library_suffixes(self):
        from ruinedfooocus.features.gallery import index_store

        for kind in ("image", "video", "audio", "3d"):
            self.assertIn(kind, ct.RUNNABLE_KINDS)
            self.assertIn(kind, index_store.KIND_ROWS)
        self.assertIn(".wav", media_files.LIBRARY_SUFFIXES)
        self.assertIn(".mp3", media_files.LIBRARY_SUFFIXES)
        self.assertIn(".glb", media_files.LIBRARY_SUFFIXES)

    def test_audio_duration_and_tags_role_detection_and_binding(self):
        audio_nodes = {
            **CLASSES,
            "EmptyAceStep1.5LatentAudio": node_class(
                {"seconds": ("FLOAT", {"min": 1, "max": 600})}, output=False
            ),
            "TextEncodeAceStepAudio1.5": node_class(
                {"tags": ("STRING", {}), "duration": ("FLOAT", {})}, output=False
            ),
            "KSampler": node_class(
                {"positive": ("CONDITIONING",), "latent_image": ("LATENT",)}, output=False
            ),
            "VAEDecodeAudio": node_class({"samples": ("LATENT",)}, output=False),
            "SaveAudioAdvanced": node_class({"audio": ("AUDIO",)}),
            "UNETLoader": node_class({"unet_name": (["ace.safetensors"],)}, output=False),
        }
        doc = {
            "nodes": [
                {
                    "id": 1,
                    "type": "UNETLoader",
                    "mode": 0,
                    "widgets_values": ["ace.safetensors"],
                    "outputs": [{"type": "MODEL", "links": []}],
                },
                {
                    "id": 2,
                    "type": "TextEncodeAceStepAudio1.5",
                    "mode": 0,
                    "widgets_values": ["ambient piano", 120],
                    "outputs": [{"type": "CONDITIONING", "links": [1]}],
                },
                {
                    "id": 3,
                    "type": "EmptyAceStep1.5LatentAudio",
                    "mode": 0,
                    "widgets_values": [120],
                    "outputs": [{"type": "LATENT", "links": [2]}],
                },
                {
                    "id": 5,
                    "type": "KSampler",
                    "mode": 0,
                    "inputs": [
                        {"name": "positive", "type": "CONDITIONING", "link": 1},
                        {"name": "latent_image", "type": "LATENT", "link": 2},
                    ],
                    "outputs": [{"type": "LATENT", "links": [3]}],
                },
                {
                    "id": 6,
                    "type": "VAEDecodeAudio",
                    "mode": 0,
                    "inputs": [{"name": "samples", "type": "LATENT", "link": 3}],
                    "outputs": [{"type": "AUDIO", "links": [4]}],
                },
                {
                    "id": 4,
                    "type": "SaveAudioAdvanced",
                    "mode": 0,
                    "inputs": [{"name": "audio", "type": "AUDIO", "link": 4}],
                },
            ],
            "links": [
                [1, 2, 0, 5, 0, "CONDITIONING"],
                [2, 3, 0, 5, 1, "LATENT"],
                [3, 5, 0, 6, 0, "LATENT"],
                [4, 6, 0, 4, 0, "AUDIO"],
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "audio.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
            flow = wt.load(path, audio_nodes)
        found = ct.roles(flow)
        self.assertEqual(found["positive"].widget, "tags")
        self.assertEqual(found["duration"].widget, "seconds")
        self.assertEqual(found["duration"].default, 120)
        self.assertEqual(
            ct.audio_duration_controls(flow.prompt), [("2", "duration"), ("3", "seconds")]
        )
        # Music models like YuE2 supply the actual length of their generated
        # conditioning. An old audio_duration in a replay must not break the link.
        flow.prompt["3"]["inputs"]["seconds"] = ["2", 1]
        self.assertNotIn("duration", ct.roles(flow))

    def test_audio_and_3d_sidecar_metadata(self):
        import struct
        import wave
        from ruinedfooocus.features.gallery.imagebrowser import get_media_metadata

        with tempfile.TemporaryDirectory() as folder:
            wav_path = Path(folder) / "clip.wav"
            with wave.open(str(wav_path), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(struct.pack("<" + "h" * 1600, *([0] * 1600)))
            media_files.write_parameters(wav_path, {"Prompt": "calm synth", "comfy_media": "audio"})
            meta_audio = get_media_metadata(wav_path)
            self.assertEqual(meta_audio["media"], "audio")
            self.assertGreater(meta_audio.get("duration", 0), 0)

            glb_path = Path(folder) / "mesh.glb"
            glb_path.write_bytes(b"glTF\x02\x00\x00\x00")
            media_files.write_parameters(glb_path, {"Prompt": "statue", "comfy_media": "3d"})
            meta_3d = get_media_metadata(glb_path)
            self.assertEqual(meta_3d["media"], "3d")
            self.assertEqual(meta_3d["file_size"], len(b"glTF\x02\x00\x00\x00"))

    def test_load_video_and_load_audio_specs_and_binding(self):
        nodes = {
            **CLASSES,
            "LoadVideo": node_class({"file": (["clip.mp4"],)}, output=False),
            "LoadAudio": node_class({"audio": (["voice.wav"],)}, output=False),
            "LipSync": node_class(
                {"model": ("MODEL",), "video": ("VIDEO",), "audio": ("AUDIO",)}, output=False
            ),
            "CheckpointLoaderSimple": node_class(
                {"ckpt_name": (["sync.safetensors"],)}, output=False
            ),
        }
        doc = {
            "nodes": [
                {
                    "id": 1,
                    "type": "CheckpointLoaderSimple",
                    "mode": 0,
                    "widgets_values": ["sync.safetensors"],
                    "outputs": [{"type": "MODEL", "links": [4]}],
                },
                {
                    "id": 2,
                    "type": "LoadVideo",
                    "mode": 0,
                    "widgets_values": ["clip.mp4"],
                    "outputs": [{"type": "VIDEO", "links": [1]}],
                },
                {
                    "id": 3,
                    "type": "LoadAudio",
                    "mode": 0,
                    "widgets_values": ["voice.wav"],
                    "outputs": [{"type": "AUDIO", "links": [2]}],
                },
                {
                    "id": 4,
                    "type": "LipSync",
                    "mode": 0,
                    "inputs": [
                        {"name": "model", "type": "MODEL", "link": 4},
                        {"name": "video", "type": "VIDEO", "link": 1},
                        {"name": "audio", "type": "AUDIO", "link": 2},
                    ],
                    "outputs": [{"type": "VIDEO", "links": [3]}],
                },
                {
                    "id": 5,
                    "type": "SaveVideo",
                    "mode": 0,
                    "widgets_values": ["video/ComfyUI"],
                    "inputs": [{"name": "video", "type": "VIDEO", "link": 3}],
                },
            ],
            "links": [
                [1, 2, 0, 4, 1, "VIDEO"],
                [2, 3, 0, 4, 2, "AUDIO"],
                [3, 4, 0, 5, 0, "VIDEO"],
                [4, 1, 0, 4, 0, "MODEL"],
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "sync_lipsync.json").write_text(json.dumps(doc), encoding="utf-8")
            with (
                patch.object(wt, "templates_root", return_value=root),
                patch.object(ct, "_node_class", side_effect=nodes.get),
                patch.object(
                    ct,
                    "workflow",
                    side_effect=lambda tid, with_image=False: wt.load(root / f"{tid}.json", nodes),
                ),
            ):
                ct.template_kind.cache_clear()
                ct.media_loader_specs.cache_clear()
                ct.media_inputs.cache_clear()
                try:
                    specs = ct.media_loader_specs("sync_lipsync")
                    self.assertEqual(
                        specs,
                        {
                            "kind": "video",
                            "images": 0,
                            "end_image": False,
                            "optional_image": False,
                            "videos": 1,
                            "audios": 1,
                        },
                    )
                    self.assertEqual(ct.media_inputs("sync_lipsync"), ("video", 0, False))

                    # Promptless compose succeeds with video and audio bound.
                    with (
                        patch.object(ct, "own_model", return_value=True),
                        patch(
                            "ruinedfooocus.backends.comfy.template_classes.load", return_value={}
                        ),
                    ):
                        prompt, _ = ct.compose(
                            "sync_lipsync",
                            "sync.safetensors",
                            {
                                ct.MEDIA_VIDEO_KEY: "staged-clip.mp4",
                                ct.MEDIA_AUDIO_KEY: "staged-voice.wav",
                            },
                        )
                    self.assertEqual(prompt["2"]["inputs"]["file"], "staged-clip.mp4")
                    self.assertEqual(prompt["3"]["inputs"]["audio"], "staged-voice.wav")

                    # The Editor runs the same workflow as shipped on a video and audio.
                    ct.edit_inputs.cache_clear()
                    self.assertEqual(
                        ct.edit_inputs("sync_lipsync"),
                        {"kind": "video", "images": 0, "videos": 1, "audios": 1, "models": 0},
                    )
                    prompt, _ = ct.compose_as_is(
                        "sync_lipsync",
                        {ct.MEDIA_VIDEO_KEY: "edit-clip.mp4", ct.MEDIA_AUDIO_KEY: "edit.wav"},
                        check=False,
                    )
                    self.assertEqual(prompt["2"]["inputs"]["file"], "edit-clip.mp4")
                    self.assertEqual(prompt["3"]["inputs"]["audio"], "edit.wav")
                finally:
                    ct.template_kind.cache_clear()
                    ct.media_loader_specs.cache_clear()
                    ct.media_inputs.cache_clear()
                    ct.edit_inputs.cache_clear()

    def test_template_canvas_ignores_linked_list_dimensions_without_type_error(self):
        linked = wt.Workflow(
            prompt={
                "1": {
                    "class_type": "EmptyLatentImage",
                    "inputs": {"width": ["10", 0], "height": ["11", 0], "batch_size": 1},
                },
                "2": {
                    "class_type": "Wan22ImageToVideoLatent",
                    "inputs": {"width": 1280, "height": 704, "length": ["12", 0]},
                },
            }
        )
        with patch.object(ct, "workflow", return_value=linked):
            self.assertEqual(ct.template_canvas("linked_flow"), (1280, 704, None))
        only_linked = wt.Workflow(
            prompt={
                "1": {
                    "class_type": "EmptyLatentImage",
                    "inputs": {"width": ["10", 0], "height": ["11", 0], "batch_size": 1},
                }
            }
        )
        with patch.object(ct, "workflow", return_value=only_linked):
            self.assertIsNone(ct.template_canvas("only_linked_flow"))

    def test_audio_and_3d_catalogue_categories_and_media_template_fallback(self):
        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue, model_tasks

        self.assertEqual(catalogue.CATEGORIES.get("Audio templates"), "Music & SFX")
        self.assertEqual(catalogue.CATEGORIES.get("3D templates"), "3D Model")
        audio_ids = {entry["template"] for entry in catalogue.entries("Audio templates")}
        threed_ids = {entry["template"] for entry in catalogue.entries("3D templates")}
        self.assertIn("audio_ace_step_1_t2a_instrumentals", audio_ids)
        self.assertIn("audio_ace_step_1_m2m_editing", audio_ids)
        self.assertIn("audio_yue2_music_cover", audio_ids)
        self.assertIn("3d_triposplat_image_to_gaussian_splat", threed_ids)
        self.assertEqual(catalogue.template_media("3d_triposplat_image_to_gaussian_splat"), "3d")
        task_names = {name for name, _ in model_tasks.tasks()}
        self.assertIn("Text to Audio", task_names)
        self.assertIn("Image to 3D", task_names)

        with (
            patch.object(ct, "_resolve", return_value=Path("tripo.safetensors")),
            patch.object(ct, "_defaults", return_value={}),
            patch.object(ct, "_media_defaults", return_value={}),
            patch.object(ct, "native_class", return_value="TripoSplat"),
            patch(
                "ruinedfooocus.backends.comfy.template_classes.templates_for",
                return_value=["3d_triposplat_image_to_gaussian_splat"],
            ),
            patch.object(ct, "text_to_image", return_value=False),
            patch.object(ct, "from_prompt", return_value=False),
            patch.object(ct, "media_inputs", return_value=("3d", 1, False)),
        ):
            self.assertEqual(
                ct.template_for("tripo.safetensors"), "3d_triposplat_image_to_gaussian_splat"
            )

        with (
            patch.object(ct, "_resolve", return_value=Path("triposplat_fp16.safetensors")),
            patch.object(ct, "_defaults", return_value={}),
            patch.object(
                ct,
                "_media_defaults",
                return_value={
                    "triposplat_fp16.safetensors": "3d_triposplat_image_to_gaussian_splat"
                },
            ),
            patch.object(ct, "native_class", return_value="TripoSplat"),
            patch(
                "ruinedfooocus.backends.comfy.template_classes.templates_for",
                return_value=[
                    "3d_idol_image_to_gaussian_splat",
                    "3d_triposplat_image_to_gaussian_splat",
                ],
            ),
            patch.object(ct, "text_to_image", return_value=False),
            patch.object(ct, "from_prompt", return_value=False),
        ):
            self.assertEqual(
                ct.template_for("triposplat_fp16.safetensors"),
                "3d_triposplat_image_to_gaussian_splat",
            )

    def test_color_widget_value_is_preserved_during_workflow_conversion(self):
        class RenderNode:
            OUTPUT_NODE = False

            @classmethod
            def INPUT_TYPES(cls):
                return {
                    "required": {
                        "render_style": ("COMBO", {"options": ["color", "clay"]}),
                        "background": ("COLOR", {"default": "#000000"}),
                    }
                }

        doc_linked = {
            "nodes": [
                {
                    "id": 1,
                    "type": "RenderNode",
                    "mode": 0,
                    "widgets_values": ["color", "#848484"],
                    "outputs": [{"type": "IMAGE", "links": [1]}],
                },
                {
                    "id": 2,
                    "type": "SaveImage",
                    "mode": 0,
                    "inputs": [{"name": "images", "type": "IMAGE", "link": 1}],
                },
            ],
            "links": [[1, 1, 0, 2, 0, "IMAGE"]],
        }
        flow = wt.convert(
            doc_linked,
            {
                "RenderNode": RenderNode,
                "SaveImage": node_class({"images": ("IMAGE",)}),
            },
        )
        self.assertEqual(flow.prompt["1"]["inputs"]["background"], "#848484")


if __name__ == "__main__":
    unittest.main()


class MaskResultTests(unittest.TestCase):
    def test_a_mask_preview_of_a_video_is_saved_as_a_video_at_its_frame_rate(self):
        prompt = {
            "1": {"class_type": "GetVideoComponents", "inputs": {"video": ["0", 0]}},
            "2": {"class_type": "SAM3_Detect", "inputs": {"image": ["1", 0]}},
            "3": {"class_type": "MaskPreview", "inputs": {"masks": ["2", 0]}},
        }
        wt._save_masks(prompt, "3")
        self.assertEqual(prompt["3"]["class_type"], "SaveVideo")
        self.assertEqual(prompt["3:rf_video"]["inputs"]["fps"], ["1", 2])
        self.assertEqual(prompt["3:rf_masks"]["inputs"]["mask"], ["2", 0])

    def test_a_mask_preview_of_an_image_is_saved_as_an_image(self):
        prompt = {"3": {"class_type": "MaskPreview", "inputs": {"masks": ["2", 0]}}}
        wt._save_masks(prompt, "3")
        self.assertEqual(prompt["3"]["class_type"], "SaveImage")
        self.assertEqual(prompt["3"]["inputs"]["images"], ["3:rf_masks", 0])

    def test_a_mask_preview_beside_a_saved_image_is_left_alone(self):
        document = {
            "nodes": [
                {
                    "id": 1,
                    "type": "LoadImage",
                    "widgets_values": ["x.png", "image"],
                    "inputs": [],
                    "outputs": [],
                },
                {
                    "id": 2,
                    "type": "MaskPreview",
                    "widgets_values": [],
                    "inputs": [{"name": "masks", "link": 1}],
                    "outputs": [],
                },
                {
                    "id": 3,
                    "type": "SaveImage",
                    "widgets_values": ["ComfyUI"],
                    "inputs": [{"name": "images", "link": 2}],
                    "outputs": [],
                },
            ],
            "links": [[1, 1, 1, 2, 0, "MASK"], [2, 1, 0, 3, 0, "IMAGE"]],
        }

        def node(inputs, output=False):
            return type(
                "Node",
                (),
                {"INPUT_TYPES": staticmethod(lambda: {"required": inputs}), "OUTPUT_NODE": output},
            )

        classes = {
            "LoadImage": node({"image": (["x.png"], {}), "upload": ("IMAGEUPLOAD", {})}),
            "MaskPreview": node({"masks": ("MASK", {})}, output=True),
            "SaveImage": node({"images": ("IMAGE", {}), "filename_prefix": ("STRING", {})}, True),
        }
        flow = wt.convert(document, classes)
        self.assertEqual(flow.outputs, ["3"])
        self.assertEqual(flow.prompt["2"]["class_type"], "MaskPreview")
