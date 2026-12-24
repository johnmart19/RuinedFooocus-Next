"""Deleting in the Gallery can be undone."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

from ruinedfooocus.core import recycle_bin


class LinuxTrashTests(unittest.TestCase):
    def test_files_of_one_name_all_come_back(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.dict(os.environ, {"XDG_DATA_HOME": str(root / "data")}):
                for number in (1, 2):
                    picture = root / str(number) / "a b.png"
                    picture.parent.mkdir()
                    picture.write_text(str(number))
                    recycle_bin._recycle_linux(picture)
                    self.assertFalse(picture.exists())
            trash = root / "data" / "Trash"
            found = {}
            for record in (trash / "info").iterdir():
                line = record.read_text(encoding="utf-8").splitlines()[1]
                found[(trash / "files" / record.stem).read_text()] = Path(unquote(line[5:]))
            self.assertEqual(found["1"], root / "1" / "a b.png")
            self.assertEqual(found["2"], root / "2" / "a b.png")

    def test_a_file_that_cannot_move_stays_without_a_record(self):
        with tempfile.TemporaryDirectory() as folder:
            picture = Path(folder) / "a.png"
            picture.write_text("x")
            with (
                patch.dict(os.environ, {"XDG_DATA_HOME": folder}),
                patch.object(recycle_bin.os, "rename", side_effect=OSError("busy")),
                self.assertRaises(OSError),
            ):
                recycle_bin._recycle_linux(picture)
            self.assertTrue(picture.exists())
            self.assertEqual(list((Path(folder) / "Trash" / "info").iterdir()), [])


class RouteTests(unittest.TestCase):
    def delete(self, target, **options):
        from ruinedfooocus.server.routes import gallery

        class Connection:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def execute(self, *_):
                pass

            commit = execute

        with (
            patch.object(gallery, "_get_browser"),
            patch.object(gallery, "gallery_folder_paths", return_value=[target.parent.resolve()]),
            patch(
                "ruinedfooocus.features.gallery.index_store.index_connection",
                return_value=Connection(),
            ),
        ):
            return gallery.delete_gallery_item(str(target), **options)

    def test_nothing_is_lost_unless_it_was_asked_for(self):
        from fastapi import HTTPException

        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "a.png"
            target.write_text("x")
            with (
                patch.object(recycle_bin, "can_recycle", return_value=False),
                self.assertRaises(HTTPException) as refused,
            ):
                self.delete(target, permanent=False)
            self.assertEqual(refused.exception.status_code, 409)
            self.assertTrue(target.exists())
            with (
                patch.object(recycle_bin, "can_recycle", return_value=True),
                patch.object(recycle_bin, "recycle") as recycle,
            ):
                self.assertTrue(self.delete(target, permanent=False)["recycled"])
            self.assertEqual(recycle.call_args_list[0].args[0], target.resolve())
            self.assertFalse(self.delete(target, permanent=True)["recycled"])
            self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
