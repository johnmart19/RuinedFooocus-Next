"""What RF says each model file is: moves, hidden copies, chat helpers, LoRA families."""

import errno
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ruinedfooocus.core import file_moves
from ruinedfooocus.features.chat import llama_vision
from ruinedfooocus.features.chat.gguf_metadata import chat_family
from ruinedfooocus.features.generation import comfy_templates
from ruinedfooocus.features.models import comfy_template_catalogue, library_files, model_library
from ruinedfooocus.features.models.embedding_browser import is_prompt_embedding
from ruinedfooocus.features.models.selection import clean_trigger_words


def safetensors(path, tensors):
    header = json.dumps(
        {name: {"dtype": "F16", "shape": shape, "data_offsets": [0, 0]} for name, shape in tensors}
    ).encode()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(struct.pack("<Q", len(header)) + header)
    return Path(path)


class MoveTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.source = self.folder / "a.safetensors"
        self.source.write_bytes(b"weights")
        self.target = self.folder / "b.safetensors"

    def test_a_file_in_use_stays_and_leaves_no_copy(self):
        in_use = PermissionError(13, "in use")
        in_use.winerror = 32
        with patch.object(file_moves.os, "replace", side_effect=in_use):
            with self.assertRaises(PermissionError):
                file_moves.move(self.source, self.target)
        self.assertEqual(os.listdir(self.folder), ["a.safetensors"])

    def test_another_drive_copies_and_a_locked_original_drops_the_copy(self):
        real, calls = os.replace, []

        def replace(source, target):
            calls.append(source)
            if len(calls) == 1:
                raise OSError(18, "other drive")
            real(source, target)

        with patch.object(file_moves.os, "replace", replace):
            file_moves.move(self.source, self.target)
        self.assertEqual(os.listdir(self.folder), ["b.safetensors"])
        calls.clear()
        remove = Path.unlink

        def unlink(path, missing_ok=False):
            if path == self.target:
                raise PermissionError(13, "in use")
            remove(path, missing_ok=missing_ok)

        with (
            patch.object(file_moves.os, "replace", replace),
            patch.object(Path, "unlink", unlink),
            self.assertRaises(PermissionError),
        ):
            file_moves.move(self.target, self.source)
        self.assertTrue(self.target.is_file())
        self.assertFalse(self.source.exists())

    def test_a_finished_file_never_takes_the_place_of_another(self):
        def exfat(source, target):  # Such a drive has no hard links; Linux says EPERM.
            raise PermissionError(errno.EPERM, "Operation not permitted")

        for system, link in (("nt", None), ("posix", os.link), ("posix", exfat)):
            with (
                self.subTest(system=system, link=link),
                patch.object(file_moves.os, "name", system),
                patch.object(file_moves.os, "link", link),
            ):
                file_moves.publish(self.source, self.target)
                self.assertEqual(os.listdir(self.folder), ["b.safetensors"])
                with open(self.source, "wb") as other:
                    other.write(b"other")
                with self.assertRaises(FileExistsError):
                    file_moves.publish(self.source, self.target)
                with open(self.target, "rb") as kept:
                    self.assertEqual(kept.read(), b"weights")
                os.remove(self.source)
                os.rename(self.target, self.source)


class LibraryFileTests(unittest.TestCase):
    def test_every_file_is_listed_and_a_hidden_copy_says_so(self):
        root = Path(tempfile.mkdtemp())
        used = safetensors(root / "images" / "m.safetensors", [("a", [1])])
        copy = safetensors(root / "3d" / "m.safetensors", [("a", [1])])
        voice = root / "audio" / "voice.gguf"
        voice.parent.mkdir()
        voice.write_bytes(b"GGUF")
        listed = [
            dict(library_files._row(used, "checkpoints", "images"), label="M", family="SDXL"),
        ]
        roots = [
            {"setting": "diffusion_models", "path": str(root / "images")},
            {"setting": "diffusion_models", "path": str(root / "3d")},
            {"setting": "audio_cpp", "path": str(root / "audio")},
        ]
        rows = library_files.unlisted(roots, listed)
        self.assertEqual(
            [(row["kind"], row["path"]) for row in rows],
            [("checkpoints", str(copy)), ("audio_cpp", str(voice))],
        )
        self.assertTrue(rows[0]["shadowed"])
        self.assertIn(str(used.parent), rows[0]["reasons"][0])

    def test_a_chat_model_names_its_drafter_and_projector(self):
        from ruinedfooocus.features.chat import draft_models, llama_vision
        from ruinedfooocus.features.models import library_files

        def row(name, kind):
            return dict(
                name=name, path=f"/m/{name}", kind=kind, status="ready", uses=[], used_by=[],
                reasons=[],
            )  # fmt: skip

        rows = [row("chat.gguf", "chat"), row("draft.gguf", "drafter")]
        rows += [row("eyes.gguf", "projector"), row("alone.gguf", "drafter")]
        # Specified after the real functions: a call they do not take fails here as well.
        with (
            patch.object(
                draft_models,
                "drafters_for",
                autospec=True,
                return_value=[(Path("/m/draft.gguf"), "draft-dflash")],
            ),
            patch.object(llama_vision, "local_projector", autospec=True, return_value="eyes.gguf"),
        ):
            library_files.link_chat(rows, ["/m"])
        self.assertEqual(rows[0]["uses"], ["draft.gguf", "eyes.gguf"])
        self.assertEqual(rows[1]["used_by"], ["chat.gguf"])
        self.assertEqual(rows[3]["reasons"], ["No installed chat model uses it"])

    def test_a_split_models_parts_count_with_its_first(self):
        root = Path(tempfile.mkdtemp())
        first = root / "Big-Q4_K-00001-of-00002.gguf"
        second = root / "Big-Q4_K-00002-of-00002.gguf"
        first.write_bytes(b"x" * 10)
        second.write_bytes(b"x" * 30)
        size = library_files.whole_model(first, [second])
        self.assertEqual((size["size_bytes"], size["file_bytes"]), (40, 10))
        row = library_files._row(first, "chat", "chat", parts=size["parts"])
        self.assertEqual(library_files.unlisted([{"setting": "llm", "path": str(root)}], [row]), [])

    def test_a_wan_lora_is_wans_when_the_upscaler_built_on_it_comes_first(self):
        models = [
            {"path": "relay", "family": "RelayVSR"},
            {"path": "wan", "family": "Wan 2.2 5B"},
        ]
        with patch("ruinedfooocus.features.models.lora_compat.layer_fit", return_value=True):
            self.assertEqual(model_library._layer_family({"path": "lora"}, models), "Wan 2.2 5B")


class EditModelTests(unittest.TestCase):
    def test_the_file_says_whether_a_model_only_edits(self):
        for name, variant in {
            "qwen_image_edit_fp8_e4m3fn.safetensors": "edit",
            "Qwen-Image-Edit-2511-Q4_K_M.gguf": "edit",
            "boogu_image_edit_int8_convrot.safetensors": "edit",
            "flux1-dev-kontext_fp8_scaled.safetensors": "edit",
            "hidream_e1_1_bf16.safetensors": "edit",
            "qwen_image_layered_bf16.safetensors": "layers",
            "qwen_image_2512_fp8_e4m3fn.safetensors": "",
            "flux-2-klein-9b-kv-fp8.safetensors": "",
            "omnigen2_fp16.safetensors": "",
            "CollectorsEdition_v2.safetensors": "",
            "merge-T2I-Edit.safetensors": "",
        }.items():
            self.assertEqual(comfy_templates.name_variant(name), variant, name)

    def test_a_renamed_qwen_edit_2511_is_known_by_its_weights(self):
        folder = Path(tempfile.mkdtemp())
        renamed = safetensors(folder / "favourite.safetensors", [("__index_timestep_zero__", [1])])
        plain = safetensors(folder / "plain.safetensors", [("img_in.weight", [1])])
        self.assertTrue(comfy_templates.edit_only(renamed))
        self.assertEqual(comfy_templates.model_variant(plain), "")

    def test_an_edit_model_keeps_only_the_workflows_made_for_it(self):
        files = {
            "edit": {"file": "qwen_image_edit_2509.safetensors"},
            "draw": {"file": "qwen_image_2512.safetensors"},
        }
        with patch("ruinedfooocus.backends.comfy.template_classes.load", return_value=files):
            self.assertEqual(comfy_templates._of_variant(["edit", "draw"], "edit"), ["edit"])
            self.assertEqual(comfy_templates._of_variant(["edit", "draw"], ""), ["edit", "draw"])
            self.assertEqual(comfy_templates._of_variant(["draw"], "edit"), ["draw"])

    def test_a_download_goes_to_the_models_own_folder_not_the_asking_pages(self):
        for name, media in {
            "qwen_image_edit_2509_int8_convrot.safetensors": "images",
            "minimax_h3_image_pruned_int8_convrot.safetensors": "images",
            "chrono_edit_14B_fp16.safetensors": "images",
            "wan2.2_ti2v_5B_fp16.safetensors": "video",
            "hunyuan3d-dit-v2_fp16.safetensors": "3d",
        }.items():
            item = {"name": name, "media": "3d"}
            self.assertEqual(comfy_template_catalogue._own_media(item), media, name)


class DistilledSamplingTests(unittest.TestCase):
    def test_a_distilled_file_takes_its_siblings_steps_not_the_base_models(self):
        rows = {
            "t2i": {"class": "Flux2", "file": "flux-2-klein-base-9b-fp8.safetensors"},
            "edit": {"class": "Flux2", "file": "flux-2-klein-9b-fp8.safetensors"},
        }
        with (
            patch("ruinedfooocus.backends.comfy.template_classes.load", return_value=rows),
            patch.object(
                comfy_templates,
                "template_sampling",
                return_value={"steps": 4, "cfg": 1, "sampler_name": "euler"},
            ),
        ):
            sampling = comfy_templates.distilled_sampling
            self.assertEqual(
                sampling("flux-2-klein-9b-kv-fp8.safetensors", "t2i"), {"steps": 4, "cfg": 1}
            )
            self.assertEqual(sampling("flux-2-klein-base-9b-fp8.safetensors", "t2i"), {})
            self.assertEqual(sampling("flux-2-klein-4b-fp8.safetensors", "t2i"), {})
            self.assertEqual(sampling("flux-2-klein-9b-kv-fp8.safetensors", "edit"), {})


class NameTests(unittest.TestCase):
    def test_chat_families_come_from_the_name(self):
        for name, family in {
            "Qwen3.8-27B-UD-Q4_K_XL.gguf": "Qwen3.8",
            "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf": "Qwen4",
            "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf": "Gemma 4",
            "Gemma4-26B-A4B-QAT-Uncensored-Q4_K_M.gguf": "Gemma 4",
            "gpt-oss-20b-MXFP4.gguf": "gpt-oss",
            "MiniCPM-V-4_7-1B-Q4_K_M.gguf": "MiniCPM-V 4.7",
            "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf": "Muse Glimmer 1.5",
            "Inkling-2-Mini-UD-Q4_K_M.gguf": "Inkling 2",
            "LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf": "LFM3",
            "SmolVLM-256M-Instruct-Q8_0.gguf": "SmolVLM",
            "SmolVLM2-256M-Video-Instruct-Q8_0.gguf": "SmolVLM2",
        }.items():
            self.assertEqual(chat_family(name), family, name)

    def test_projectors_match_by_the_name_after_mmproj(self):
        folder = Path(tempfile.mkdtemp())
        for name in (
            "mmproj-MiniCPM-V-4_7-1B-f16-16x.gguf",
            "SmolVLM2-256M-Video-Instruct-GGUF-mmproj-SmolVLM2-256M-Video-Instruct-Q8_0.gguf",
        ):
            (folder / name).write_bytes(b"GGUF")

        class Folders:
            def get_model_folders(self, _category):
                return [folder]

        found = [
            llama_vision.local_projector(Folders(), model)
            for model in (
                "MiniCPM-V-4_7-1B-Q4_K_M.gguf",
                "SmolVLM2-256M-Video-Instruct-Q8_0.gguf",
                "SmolVLM-256M-Instruct-Q8_0.gguf",
            )
        ]
        self.assertTrue(found[0].startswith("mmproj-MiniCPM"))
        self.assertTrue(found[1].startswith("SmolVLM2"))
        self.assertIsNone(found[2])

    def test_trigger_words_lose_stray_spaces_and_commas(self):
        self.assertEqual(
            clean_trigger_words([" hanfu,  long sleeves", "X-ART, ", "", "X-ART"]),
            ["hanfu, long sleeves", "X-ART"],
        )
        self.assertEqual(
            clean_trigger_words(["red hair", "\u0279\u1d09\u0250\u0265 p\u01dd\u0279"]),
            ["red hair"],
        )
        self.assertEqual(clean_trigger_words(None), [])

    def test_a_workflows_fixed_conditioning_is_no_prompt_embedding(self):
        folder = Path(tempfile.mkdtemp())
        fixed = safetensors(folder / "marigold.safetensors", [("conditioning", [1, 338, 3584])])
        words = safetensors(folder / "lazy.safetensors", [("clip_g", [1]), ("clip_l", [1])])
        self.assertFalse(is_prompt_embedding(fixed))
        self.assertTrue(is_prompt_embedding(words))


class FileLabelTests(unittest.TestCase):
    def test_a_file_name_reads_like_a_name(self):
        from ruinedfooocus.features.models.selection import checkpoint_records, file_label

        for name, label in (
            ("pixal3d_int8_convrot.safetensors", "Pixal3D"),
            ("boogu_image_edit_int8_convrot.safetensors", "Boogu Image Edit"),
            ("wan2.2_ti2v_5B_fp16.safetensors", "Wan2.2 ti2v 5B"),
            ("WAI-Illustrious-17.safetensors", "WAI-Illustrious-17"),
        ):
            self.assertEqual(file_label(name), label)
        both = checkpoint_records(["omnigen2_fp16.safetensors", "omnigen2_int8.safetensors"])
        self.assertEqual([row["label"] for row in both], ["OmniGen2 fp16", "OmniGen2 int8"])


if __name__ == "__main__":
    unittest.main()
