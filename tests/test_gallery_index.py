"""The Gallery index: folders that are away, refreshes beside other work, and what is read
from each kind of file."""

import io
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from ruinedfooocus.features.gallery import imagebrowser, index_store

A1111 = (
    "a red fox in snow\nNegative prompt: blurry\n"
    "Steps: 20, Sampler: Euler a, CFG scale: 7, Seed: 5, Size: 16x8, Model: foo"
)


class IndexCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.outputs = self.root / "outputs"
        self.archive = self.root / "archive"
        for folder in (self.outputs, self.archive):
            folder.mkdir()

    def picture(self, path, parameters=None, **options):
        info = PngInfo()
        if parameters is not None:
            info.add_text("parameters", parameters)
        Image.new("RGB", (16, 8), (200, 10, 10)).save(path, pnginfo=info, **options)
        return path


class RouteCase(IndexCase):
    """The Gallery's routes on folders and an index of their own."""

    def setUp(self):
        super().setUp()
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.server.routes import gallery

        self.route = gallery
        self.browser = imagebrowser.ImageBrowser.__new__(imagebrowser.ImageBrowser)
        self.browser.scan_failed = False
        self.browser._database_path = self.root / "images.db"
        self.browser.path_manager = SimpleNamespace(
            paths={"path_outputs": self.outputs}, get_abspath=Path
        )
        index_store.connect_index(self.browser._database_path).close()
        for one in (
            patch.dict(shared.shared_cache, {"browser": self.browser}),
            patch.dict(shared.path_manager.model_paths, {"temp_outputs_path": self.outputs}),
            patch.dict(shared.settings.default_settings, {"archive_folders": [str(self.archive)]}),
        ):
            one.start()
            self.addCleanup(one.stop)

    def listing(self, q=""):
        return self.route.list_gallery(q=q, folder="", sort="name", page=1, page_size=48, kind="")

    def names(self, q=""):
        found = self.listing(q)
        names = [item["filename"] for item in found["items"]]
        self.assertEqual(found["total"], len(names))
        return names

    def rows(self):
        with index_store.index_connection(self.browser) as connection:
            return connection.execute("SELECT count(*) FROM images").fetchone()[0]


class AwayFolderTests(RouteCase):
    def test_a_missing_archive_folder_does_not_empty_the_gallery(self):
        self.picture(self.outputs / "a.png")
        self.archive.rmdir()
        self.assertEqual(self.names(), ["a.png"])
        with patch.object(self.browser, "update_images") as scan:
            self.assertEqual(self.names(), ["a.png"])
        scan.assert_not_called()  # One scan is enough while the folder is away.
        self.picture(self.outputs / "b.png")
        self.assertIn(str(self.archive), self.browser.update_images())
        self.assertFalse(self.browser.scan_failed)
        self.assertEqual(self.names(), ["a.png", "b.png"])

    def test_a_folder_that_is_away_keeps_its_rows_and_comes_back(self):
        self.picture(self.outputs / "a.png")
        self.picture(self.archive / "old.png")
        self.assertEqual(self.names(), ["a.png", "old.png"])
        away = self.archive.rename(self.root / "unplugged")
        self.assertEqual(self.names(), ["a.png"])
        self.browser.update_images()
        self.assertEqual(self.names(), ["a.png"])
        self.assertEqual(self.rows(), 2)
        away.rename(self.archive)
        self.assertEqual(self.names(), ["a.png", "old.png"])

    def test_with_no_folder_there_the_index_stays(self):
        self.picture(self.outputs / "a.png")
        self.names()
        self.archive.rmdir()
        self.outputs.rename(self.root / "unplugged")
        self.assertEqual(self.names(), [])
        self.browser.update_images()
        self.assertTrue(self.browser.scan_failed)
        self.assertEqual(self.rows(), 1)

    def test_a_deleted_file_still_leaves_the_index(self):
        self.picture(self.outputs / "a.png")
        self.names()
        (self.outputs / "a.png").unlink()
        self.assertEqual(self.names(), [])
        self.assertEqual(self.rows(), 0)


class WhileRefreshingTests(RouteCase):
    def test_the_page_and_a_new_picture_do_not_wait_for_a_refresh(self):
        self.picture(self.outputs / "a.png")
        self.names()
        self.picture(self.outputs / "slow.png")
        reading, go_on = threading.Event(), threading.Event()
        self.addCleanup(go_on.set)
        real = imagebrowser.get_png_metadata

        def slow(path):
            reading.set()
            go_on.wait(30)
            return real(path)

        with patch.object(imagebrowser, "get_png_metadata", side_effect=slow):
            refresh = threading.Thread(target=self.browser.update_images)
            refresh.start()
            self.assertTrue(reading.wait(10))
            done = threading.Event()
            seen = []

            def work():
                seen.append(self.names())
                new = self.picture(self.outputs / "new.png")
                self.browser.add_image(new, new.name, {"width": 16}, commit=True)
                seen.append(self.names())
                done.set()

            worker = threading.Thread(target=work)
            worker.start()
            finished = done.wait(10)
            go_on.set()
            worker.join()
            refresh.join()
        self.assertTrue(finished)
        self.assertEqual(seen, [["a.png"], ["a.png", "new.png"]])
        self.assertFalse(self.browser.scan_failed)
        self.assertEqual(self.names(), ["a.png", "new.png", "slow.png"])


class SearchTests(RouteCase):
    def test_words_are_found_before_and_after_a_refresh(self):
        self.picture(self.outputs / "a.png", json.dumps({"Prompt": "Кіт на вікні"}))
        self.names()
        new = self.picture(self.outputs / "b.png")
        saved = {"parameters": json.dumps({"Prompt": "Чорний КІТ"})}
        self.browser.add_image(new, new.name, saved, commit=True)
        self.assertEqual(self.names("кіт"), ["a.png", "b.png"])
        self.assertEqual(self.names("кіт чорний"), ["b.png"])
        self.assertEqual(self.names("Prompt"), [])
        # Its file is what a refresh reads.
        self.picture(new, json.dumps({"Prompt": "a red fox"}))
        self.browser.update_images()
        self.assertEqual((self.names("fox"), self.names("чорний")), (["b.png"], []))

    def test_the_kept_text_and_the_metadata_find_the_same(self):
        self.picture(self.outputs / "a.png", json.dumps({"Prompt": "x" * 5000 + " end 100%"}))
        self.names()
        with patch("ruinedfooocus.features.gallery.index_store.matches", return_value=False):
            self.assertEqual(self.names("END 100%"), ["a.png"])
            self.assertEqual(self.names("a_png"), [])

    def test_an_index_of_an_older_version_keeps_working(self):
        self.picture(self.outputs / "a.png", json.dumps({"Prompt": "fox", "width": 16}))
        self.picture(self.outputs / "plain.png")
        self.names()
        with sqlite3.connect(self.browser._database_path) as old:
            old.execute("DROP TABLE image_text")
            old.execute("CREATE TABLE image_search(image INTEGER PRIMARY KEY, text text)")
            old.execute("CREATE TABLE image_search_state(id integer, revision integer)")
            old.execute(
                "UPDATE images SET json=? WHERE path='plain.png'",
                (json.dumps({"file_path": "plain.png"}),),
            )
        old.close()
        self.assertEqual(self.names("fox"), ["a.png"])
        self.browser.update_images()
        self.assertEqual([item["width"] for item in self.listing()["items"]], [16, 16])
        with index_store.index_connection(self.browser) as connection:
            tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
        self.assertFalse({"image_search", "image_search_state"} & tables)


class FileKindTests(RouteCase):
    def item(self, name):
        (found,) = [item for item in self.listing()["items"] if item["filename"] == name]
        return found

    def test_a1111_text_gives_the_prompt_and_model(self):
        self.picture(self.outputs / "a.png", A1111)
        jpeg = Image.new("RGB", (16, 8))
        for name, order in (("be.jpg", "utf-16-be"), ("le.jpg", "utf-16-le")):
            exif = Image.Exif()
            exif[0x8769] = {0x9286: b"UNICODE\0" + A1111.encode(order)}
            jpeg.save(self.outputs / name, exif=exif)
        for name in ("a.png", "be.jpg", "le.jpg"):
            with self.subTest(name):
                item = self.item(name)
                self.assertEqual((item["prompt"], item["model"]), ("a red fox in snow", "foo"))
                self.assertEqual((item["width"], item["seed"]), (16, 5))
                shown = self.route.get_gallery_item(str(self.outputs / name))["metadata"]
                self.assertEqual(shown["Negative Prompt"], "blurry")
                self.assertEqual(shown["Settings"]["Steps"], 20)

    def test_other_text_and_plain_pictures_have_no_prompt_but_a_size(self):
        self.picture(self.outputs / "note.png", "holiday 2024")
        self.picture(self.outputs / "plain.png")
        for name in ("note.png", "plain.png"):
            item = self.item(name)
            self.assertEqual((item["prompt"], item["width"], item["height"]), ("", 16, 8))
        shown = self.route.get_gallery_item(str(self.outputs / "note.png"))["metadata"]
        self.assertEqual(shown["parameters"], "holiday 2024")

    def test_a_phone_photo_has_the_size_it_is_shown_at(self):
        exif = Image.Exif()
        exif[274] = 6
        path = self.outputs / "phone.jpg"
        Image.new("RGB", (40, 30)).save(path, exif=exif)
        found = imagebrowser.get_media_metadata(path)
        self.assertEqual((found["width"], found["height"]), (30, 40))

    def test_a_small_copy_keeps_the_picture_s_look(self):
        import numpy as np

        from ruinedfooocus.features.gallery.thumbnails import grid_thumbnail_batch

        ramp = np.tile(np.linspace(0, 65535, 1200).astype(np.uint16), (1100, 1))
        deep, photo = self.root / "deep.png", self.root / "photo.jpg"
        Image.fromarray(ramp).save(deep)
        noise = np.random.default_rng(0).integers(0, 256, (1100, 1100, 3), np.uint8)
        Image.fromarray(noise).save(photo, icc_profile=b"profile")
        with grid_thumbnail_batch(self.root / "cache") as thumbnail:
            with Image.open(thumbnail(deep)) as copy:
                middle = copy.convert("L").getpixel((copy.width // 2, 5))
            with Image.open(thumbnail(photo)) as copy:
                self.assertEqual(copy.info.get("icc_profile"), b"profile")
        self.assertAlmostEqual(middle, 128, delta=3)

    def test_animations_are_listed(self):
        frames = [Image.new("RGB", (16, 8), color) for color in ("red", "blue")]
        for name in ("a.gif", "a.webp", "a.png"):
            frames[0].save(self.outputs / name, save_all=True, append_images=frames[1:])
        self.assertEqual(self.names(), ["a.gif", "a.png", "a.webp"])
        self.assertNotIn("Skipped", self.browser.update_images())
        shown = self.route.get_gallery_item(str(self.outputs / "a.gif"))["metadata"]
        self.assertEqual(shown["Settings"]["Frames"], 2)

    def test_a_picture_that_was_cut_short_is_left_out(self):
        data = io.BytesIO()
        Image.effect_noise((64, 64), 50).save(data, "PNG")
        (self.outputs / "cut.png").write_bytes(data.getvalue()[:-600])
        (self.outputs / "more.png").write_bytes(data.getvalue() + b"added by another program")
        self.assertEqual(self.names(), ["more.png"])


class DeleteTests(RouteCase):
    def test_a_file_in_use_is_reported_and_stays(self):
        from fastapi import HTTPException

        path = self.picture(self.outputs / "a.png")
        self.names()
        with patch.object(Path, "unlink", side_effect=PermissionError(13, "in use")):
            with self.assertRaises(HTTPException) as caught:
                self.route.delete_gallery_item(str(path))
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(self.names(), ["a.png"])
        self.route.delete_gallery_item(str(path))
        self.assertEqual(self.names(), [])


if __name__ == "__main__":
    unittest.main()
