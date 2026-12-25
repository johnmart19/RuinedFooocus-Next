"""Settings > Profiles & Storage: folders for each kind of model and each media."""

import os
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from ruinedfooocus.backends.comfy import model_paths
from ruinedfooocus.core import model_folders
from ruinedfooocus.core.model_folders import media_of
from ruinedfooocus.core.path import PathManager
from ruinedfooocus.features.models import folder_settings, media_sort, model_media


class FolderSettingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name).resolve()
        (self.base / "app").mkdir()
        environment = patch.dict(os.environ, RF_DATA_DIR=str(self.base / "app"))
        environment.start()
        self.addCleanup(environment.stop)
        # The folders of the manager the other tests use come back afterwards.
        chosen = patch.object(model_folders, "_CHOSEN", {})
        chosen.start()
        self.addCleanup(chosen.stop)
        self.manager = PathManager()
        self.models = self.base / "app" / "models"

    def folder(self, *parts):
        path = self.base.joinpath(*parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def change(self, **changes):
        self.manager.paths = folder_settings.changed_paths(self.manager, changes)
        self.manager.save_paths()
        self.manager.model_paths = self.manager.get_model_paths()

    def lines(self, key):
        group = next(g for g in folder_settings.describe(self.manager) if g["key"] == key)
        return [(line["media"], line["path"], line["origin"]) for line in group["lines"]]

    def test_each_media_has_its_own_line(self):
        rows = self.lines("path_checkpoints")
        self.assertEqual([row[0] for row in rows], ["images", "video", "audio", "3d"])
        self.assertEqual(rows[0][1:], (str(self.models / "images" / "checkpoints"), "default"))
        # A type only pictures use has one line; Chat's models have no media.
        self.assertEqual([row[0] for row in self.lines("path_embeddings")], ["images"])
        for key in ("path_llm", "path_outputs", "path_cache", "path_presets", "path_audio_cpp"):
            with self.subTest(key):
                self.assertEqual([row[0] for row in self.lines(key)], [None])
                self.assertEqual(self.lines(key)[0][2], "default")

    def test_a_folder_for_only_images_is_listed_and_gets_the_downloads(self):
        mine = self.folder("My pictures", "models")
        (mine / "a.safetensors").write_bytes(b"x")
        old = self.models / "images" / "checkpoints" / "old.safetensors"
        old.write_bytes(b"kept")
        self.change(path_checkpoints_images=[str(mine)])
        roots = self.manager.get_model_folders("checkpoints")
        self.assertIn(mine, roots)
        self.assertNotIn(old.parent, roots)
        self.assertIn(self.models / "3d" / "checkpoints", roots)
        self.assertIn("a.safetensors", self.manager.get_folder_list("checkpoints"))
        self.assertEqual(old.read_bytes(), b"kept")
        for media in ("images", None):
            place = self.manager.download_destination("checkpoints", "n.safetensors", media=media)
            self.assertEqual(place, mine / "n.safetensors")
        video = self.manager.download_destination("checkpoints", "v.safetensors", media="video")
        self.assertEqual(video.parent, self.models / "video" / "checkpoints")
        self.assertEqual(media_of(mine / "a.safetensors"), "images")
        self.assertEqual(self.lines("path_checkpoints")[0], ("images", str(mine), "own"))

    def test_the_choice_is_saved_and_none_brings_the_default_back(self):
        mine = self.folder("loras")
        default = "../models/video/loras/"
        self.change(path_loras_video=[default, str(mine)])
        again = PathManager()
        self.assertEqual(again.paths["path_loras_video"], [default, str(mine)])
        rows = [row for row in self.lines("path_loras") if row[0] == "video"]
        self.assertEqual([row[2] for row in rows], ["default", "own"])
        self.change(path_loras_video=[default])  # Only the default left: nothing to save.
        self.assertNotIn("path_loras_video", self.manager.paths)
        self.change(path_loras_video=[str(mine)])
        self.change(path_loras_video=None)
        self.assertNotIn("path_loras_video", self.manager.paths)

    def test_a_kind_saved_as_one_folder_takes_folders_for_each_media(self):
        mine = self.folder("vae")
        self.change(path_vae_audio=[str(mine)])
        self.assertIn(mine, self.manager.get_model_folders("vae"))
        self.assertEqual(self.manager.get_model_download_folder("vae", media="audio"), mine)
        self.assertEqual(
            self.manager.get_model_download_folder("vae"), self.models / "images" / "vae"
        )

    def test_a_folder_for_every_media_keeps_working_beside_it(self):
        shared, mine = self.folder("shared"), self.folder("only 3d")
        self.change(path_checkpoints=[str(shared)], path_checkpoints_3d=[str(mine)])
        roots = self.manager.get_model_folders("checkpoints")
        self.assertIn(mine, roots)
        self.assertIn(shared / "images", roots)
        folder = self.manager.get_model_download_folder
        self.assertEqual(folder("checkpoints", media="3d"), mine)
        self.assertEqual(folder("checkpoints", media="images"), shared / "images")
        self.assertNotEqual(folder("checkpoints"), mine)
        rows = self.lines("path_checkpoints")
        self.assertIn(("images", str(shared / "images"), "inside"), rows)
        self.assertIn((None, str(shared), "own"), rows)

    def test_one_folder_for_two_media_belongs_to_neither(self):
        both = self.folder("both", "video")
        self.change(path_checkpoints_images=[str(both)], path_checkpoints_video=[str(both)])
        self.assertIsNone(media_of(both / "x.safetensors"))
        self.assertEqual(self.manager.get_model_folders("checkpoints").count(both), 1)

    def test_a_folder_that_cannot_be_used_is_refused(self):
        a_file = self.base / "file.txt"
        a_file.write_text("x")
        before = dict(self.manager.paths)
        for value in (["Z:/not here"], [str(self.base / "missing")], [str(a_file)], ["loras"]):
            with self.assertRaises(ValueError):
                self.change(path_loras_images=value)
        for changes in (
            {"path_outputs": [str(self.base)]},
            {"path_loras": []},
            {"path_nothing": str(self.base)},
        ):
            with self.assertRaises(ValueError):
                self.change(**changes)
        self.assertEqual(self.manager.paths, before)

    def test_a_saved_folder_on_a_missing_drive_does_not_block_other_changes(self):
        gone, mine = self.folder("gone"), self.folder("mine")
        self.change(path_loras_images=[str(gone)])
        gone.rmdir()
        self.change(path_loras_images=[str(gone), str(mine)])
        self.assertIn(mine, self.manager.get_model_folders("loras"))

    def test_sorting_moves_nothing_out_of_or_into_a_chosen_folder(self):
        shared = self.folder("shared")
        mine = shared / "sdxl"
        mine.mkdir()
        flat = self.models / "checkpoints"
        flat.mkdir(parents=True)
        files = [
            mine / "wan_video.safetensors",
            flat / "photo.safetensors",
            self.models / "images" / "checkpoints" / "left.safetensors",
        ]
        for path in files:
            path.write_bytes(b"x")
        self.change(
            path_checkpoints=["../models/checkpoints/", str(shared)],
            path_checkpoints_images=[str(mine)],
        )
        with patch.object(model_media, "template_file_media", return_value={}):
            result = media_sort.run(self.manager, family_of=lambda _: None)
        self.assertEqual(result["moved"], 0, result)
        self.assertTrue(all(path.is_file() for path in files))
        self.assertIn(str(files[1]), [row["path"] for row in result["kept"]])

    def test_autodetect_uses_the_chosen_folder(self):
        mine = self.folder("video loras")
        self.change(path_loras_video=[str(mine)])
        self.assertEqual(self.manager.get_model_download_folder("loras", media="video"), mine)
        self.assertEqual(
            self.manager.get_model_download_folder("loras", media="images"),
            self.models / "images" / "loras",
        )

    def test_comfyui_forgets_a_folder_that_is_no_longer_used(self):
        native = ModuleType("folder_paths")
        native.models_dir = str(self.base / "comfy")
        native.folder_names_and_paths = {"loras": (["native"], set())}
        native.filename_list_cache = {"loras": "old"}

        def add(name, path, is_default=False):
            listed = native.folder_names_and_paths.setdefault(name, ([], set()))[0]
            if path in listed:
                listed.remove(path)
            listed.insert(0, path)

        native.add_model_folder_path = add
        mine = self.folder("mine")
        self.change(path_loras_images=[str(mine)])
        with (
            patch.dict("sys.modules", folder_paths=native),
            patch.object(model_paths, "_REGISTERED", {}),
        ):
            model_paths.register_image_model_paths(self.manager)
            listed = native.folder_names_and_paths["loras"][0]
            self.assertEqual(listed[0], str(mine))
            self.change(path_loras_images=None)
            model_paths.register_image_model_paths(self.manager)
        self.assertNotIn(str(mine), listed)
        self.assertIn("native", listed)
        self.assertNotIn("loras", native.filename_list_cache)


if __name__ == "__main__":
    unittest.main()
