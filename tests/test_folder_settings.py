"""Settings > Profiles & Storage: folders for each kind of model and each media."""

import json
import os
import subprocess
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

    def test_the_page_is_told_when_a_new_folder_is_sorted(self):
        everything, videos = self.folder("Loras"), self.folder("Video loras")

        def sorts(**changes):
            before = dict(self.manager.paths)
            self.change(**changes)
            return folder_settings.sorts_new_folder(self.manager, before, self.manager.paths)

        with patch.object(media_sort, "enabled", return_value=True):
            self.assertTrue(sorts(path_loras=["../models/loras/", str(everything)]))
            self.assertFalse(sorts(path_loras_video=[str(videos)]))
            self.assertFalse(sorts(path_loras=["../models/loras/"]))
        with patch.object(media_sort, "enabled", return_value=False):
            self.assertFalse(sorts(path_loras=["../models/loras/", str(everything)]))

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

    def sort(self):
        with patch.object(model_media, "template_file_media", return_value={}):
            return media_sort.run(self.manager, family_of=lambda _: None)

    def test_sorting_leaves_every_other_folder_named_in_settings(self):
        inside, both = self.folder("app", "models", "SDXL"), self.folder("AI")
        chat = self.folder("AI", "llm")
        files = [inside / "a.safetensors", chat / "chat.gguf"]
        for path in files:
            path.write_bytes(b"x")
        self.change(
            path_checkpoints=["../models/checkpoints/", str(inside), str(both)],
            path_llm=str(chat),
        )
        self.sort()
        self.assertTrue(all(path.is_file() for path in files))

    def test_sorting_leaves_folders_of_the_user_in_models(self):
        empty, full = self.models / "New", self.models / "Mine"
        empty.mkdir()
        full.mkdir()
        (full / "a.safetensors").write_bytes(b"x")
        self.sort()
        self.assertTrue(empty.is_dir())
        self.assertTrue((full / "a.safetensors").is_file())

    def test_sorting_leaves_a_linked_folder_on_its_drive(self):
        real, link = self.folder("other drive", "loras"), self.models / "loras"
        (real / "a.safetensors").write_bytes(b"x")
        if os.name == "nt":
            command = ["cmd", "/c", "mklink", "/J", str(link), str(real)]
            subprocess.run(command, check=True, capture_output=True)
        else:
            link.symlink_to(real, target_is_directory=True)
        result = self.sort()
        self.assertEqual((result["moved"], result["failed"]), (0, []))
        self.assertTrue((real / "a.safetensors").is_file())
        self.assertIn("a.safetensors", self.manager.get_folder_list("loras"))

    def test_a_chosen_folder_around_the_apps_own_changes_nothing_else(self):
        self.change(path_loras_images=[str(self.models)])
        for media in ("video", "3d"):
            place = self.manager.get_model_download_folder("loras", media=media)
            self.assertEqual(place, self.models / media / "loras")
        self.assertEqual(media_of(self.models / "3d" / "loras" / "x.gguf"), "3d")

    def test_one_folder_for_every_media_and_for_one(self):
        both = self.folder("loras")
        (self.folder("loras", "video") / "v.safetensors").write_bytes(b"x")
        self.change(path_loras=[str(both)], path_loras_images=[str(both)])
        roots = self.manager.get_model_folders("loras")
        self.assertIn("v.safetensors", self.manager.get_model_filenames(roots))
        place = self.manager.get_model_download_folder
        self.assertEqual(place("loras", media="video"), both / "video")
        self.assertEqual(place("loras", media="images"), both)

    def test_the_first_download_into_a_folder_for_every_media(self):
        both = self.folder("loras")
        self.change(path_loras=[str(both)])
        place = self.manager.get_model_download_folder("loras", media="video")
        self.assertEqual(place, both / "video")
        model_folders.ensure_model_root(place, required=True)
        self.assertTrue(place.is_dir())
        # Not made when the folder itself is away, nor in one Settings does not name.
        for other in (self.base / "away" / "video", self.folder("other") / "video"):
            with self.assertRaises(NotADirectoryError):
                model_folders.ensure_model_root(other, required=True)

    def test_a_subfolder_named_like_a_media_stays_with_the_chosen_one(self):
        mine = self.folder("mine")
        self.change(path_loras_images=[str(mine)])
        self.assertEqual(media_of(mine / "3d" / "style.safetensors"), "images")

    def test_an_outputs_folder_that_cannot_be_made_is_refused(self):
        a_file = self.base / "file.txt"
        a_file.write_text("x")
        with self.assertRaises(ValueError):
            self.change(path_outputs=str(a_file / "outputs"))
        self.change(path_outputs=str(self.base / "new" / "outputs"))
        self.assertTrue((self.base / "new" / "outputs").is_dir())

    def test_rf_starts_while_the_drive_of_the_outputs_is_away(self):
        a_file = self.base / "file.txt"
        a_file.write_text("x")
        away = str(a_file / "outputs")  # Cannot be made, like one on a missing drive.
        paths = json.loads(self.manager.settings_path.read_text(encoding="utf-8"))
        self.manager.settings_path.write_text(json.dumps({**paths, "path_outputs": away}))
        manager = PathManager()
        self.assertEqual(manager.model_paths["temp_outputs_path"], self.base / "app" / "outputs")
        self.assertEqual(manager.paths["path_outputs"], away)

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
            patch.object(model_paths, "use_rf_folders"),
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
