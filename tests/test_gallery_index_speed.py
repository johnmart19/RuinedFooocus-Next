"""A large Library refresh reads each folder once and rewrites only changed rows."""

import json
import os
from pathlib import Path
import tempfile
import unittest

from PIL import Image, PngImagePlugin

from ruinedfooocus.core.cache_contract import canonical_path_key
from ruinedfooocus.features.gallery import index_store


def picture(path, prompt):
    path.parent.mkdir(parents=True, exist_ok=True)
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", json.dumps({"Prompt": prompt}))
    Image.new("RGB", (4, 4), (10, 20, 30)).save(path, pnginfo=info)


def reader(path):
    with Image.open(path) as image:
        return {"parameters": image.info["parameters"]}


class GalleryIndexSpeedTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name) / "outputs"
        for day in ("2026-11-30", "2026-12-01"):
            for index in range(3):
                picture(self.root / day / f"{day}_{index}.png", f"castle {day} {index}")
        picture(self.root / "top.png", "forest")
        (self.root / "notes.txt").write_text("not media")
        self.connection = index_store.connect_index(Path(self.folder.name) / "images.db")

    def tearDown(self):
        self.connection.close()
        self.folder.cleanup()

    def test_unchanged_refresh_parses_and_writes_nothing(self):
        first = index_store.incremental_scan(self.connection, [self.root], reader)
        self.assertEqual((first.count, first.parsed), (7, 7))
        changes = self.connection.total_changes
        calls = []
        second = index_store.incremental_scan(
            self.connection, [self.root], lambda path: calls.append(path) or reader(path)
        )
        self.assertEqual((second.count, second.parsed, second.reused), (7, 0, 7))
        self.assertEqual(calls, [])
        # One temporary "seen" row per file, the snapshot revision and the
        # search state; no image row or search line was rewritten.
        self.assertEqual(self.connection.total_changes - changes, second.count + 2)

    def test_identities_and_relative_paths_match_per_file_resolution(self):
        index_store.incremental_scan(self.connection, [self.root], reader)
        rows = self.connection.execute("SELECT fullpath, path, identity FROM images").fetchall()
        for fullpath, relative, identity in rows:
            self.assertEqual(identity, canonical_path_key(fullpath))
            self.assertEqual(Path(self.root, relative), Path(fullpath))
        self.assertIn(os.path.join("2026-12-01", "2026-12-01_2.png"), {row[1] for row in rows})

    def test_changed_and_removed_files_are_found(self):
        index_store.incremental_scan(self.connection, [self.root], reader)
        changed = self.root / "2026-12-01" / "2026-12-01_0.png"
        picture(changed, "a different prompt that is longer")
        (self.root / "top.png").unlink()
        result = index_store.incremental_scan(self.connection, [self.root], reader)
        self.assertEqual((result.count, result.parsed, result.removed), (6, 1, 1))
        stored = self.connection.execute(
            "SELECT json FROM images WHERE identity=?", (canonical_path_key(changed),)
        ).fetchone()[0]
        self.assertIn("a different prompt", stored)

    def test_pages_read_the_signature_index_and_search_reads_metadata(self):
        index_store.incremental_scan(self.connection, [self.root], reader)
        self.assertTrue(
            self.connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name='image_signature'"
            ).fetchone()
        )
        count, pages, page, rows = index_store.page_snapshot(self.connection, 1, "", 4)
        self.assertEqual((count, pages, page, len(rows)), (7, 2, 1, 4))
        count, *_ = index_store.page_snapshot(self.connection, 1, "castle", 100)
        self.assertEqual(count, 6)
        # A search page past the end is clamped to the last one.
        count, pages, page, rows = index_store.page_snapshot(self.connection, 9, "castle", 4)
        self.assertEqual((count, pages, page, len(rows)), (6, 2, 2, 2))
        self.assertEqual(len(rows[0]), 5)
        self.assertEqual(
            index_store.page_snapshot(self.connection, 3, "no such words", 4), (0, 1, 1, [])
        )
        self.assertEqual(index_store.page_snapshot(self.connection, 99, "", 4)[2], 2)
        plan = " ".join(
            row[-1]
            for row in self.connection.execute(
                f"EXPLAIN QUERY PLAN SELECT count(*) FROM images WHERE {index_store.IMAGE_ROWS}"
            )
        )
        self.assertIn("COVERING INDEX image_signature", plan)

    def test_search_reads_current_search_lines_and_matches_values_only(self):
        index_store.incremental_scan(self.connection, [self.root], reader)
        self.assertTrue(index_store._search_is_current(self.connection))
        lines = self.connection.execute("SELECT count(*) FROM image_search").fetchone()[0]
        self.assertEqual(lines, 7)
        # Prompt text, case-insensitively, and the file path are found.
        self.assertEqual(index_store.page_snapshot(self.connection, 1, "CASTLE", 100)[0], 6)
        self.assertEqual(index_store.page_snapshot(self.connection, 1, "top.png", 100)[0], 1)
        # Key names are not values: "prompt" is a key in every image here.
        self.assertEqual(index_store.page_snapshot(self.connection, 1, "prompt", 100)[0], 0)
        # Nested JSON values are read as the characters they encode.
        picture(self.root / "unicode.png", "Café on a hill")
        index_store.incremental_scan(self.connection, [self.root], reader)
        self.assertEqual(index_store.page_snapshot(self.connection, 1, "café", 100)[0], 1)

    def test_changed_and_removed_files_update_their_search_lines(self):
        index_store.incremental_scan(self.connection, [self.root], reader)
        picture(self.root / "2026-12-01" / "2026-12-01_0.png", "a lighthouse at dusk")
        (self.root / "top.png").unlink()
        index_store.incremental_scan(self.connection, [self.root], reader)
        self.assertEqual(index_store.page_snapshot(self.connection, 1, "lighthouse", 9)[0], 1)
        self.assertEqual(index_store.page_snapshot(self.connection, 1, "forest", 9)[0], 0)
        self.assertEqual(
            self.connection.execute("SELECT count(*) FROM image_search").fetchone()[0], 6
        )

    def test_search_falls_back_to_metadata_when_lines_are_not_current(self):
        index_store.incremental_scan(self.connection, [self.root], reader)
        # A row written without a refresh (an older build, a direct insert).
        self.connection.execute(
            "INSERT INTO images(fullpath,path,json) VALUES(?,?,?)",
            (str(self.root / "extra.png"), "extra.png", json.dumps({"Prompt": "castle extra"})),
        )
        self.connection.commit()
        self.assertFalse(index_store._search_is_current(self.connection))
        self.assertEqual(index_store.page_snapshot(self.connection, 1, "castle", 100)[0], 7)

    def test_search_text_skips_hashes_and_flags(self):
        text = index_store.search_text(
            "day/a.png",
            json.dumps(
                {
                    "parameters": json.dumps(
                        {"Prompt": "Red Fox", "seed": 42, "hash": "ab" * 32, "flag": True}
                    )
                }
            ),
        )
        self.assertEqual(text.splitlines(), ["day/a.png", "red fox", "42"])

    def test_suffix_filter_matches_the_media_suffixes_in_any_case(self):
        check = index_store._suffix_filter("?")
        for name, expected in (
            ("a.PNG", 1),
            ("b.jpeg", 1),
            ("c.WebP", 1),
            ("d.avif", 1),
            ("e.mp4", 0),
            ("f.png.txt", 0),
            ("png", 0),
        ):
            arguments = (name,) * check.count("?")
            value = self.connection.execute(f"SELECT {check}", arguments).fetchone()[0]
            self.assertEqual(value, expected, name)


if __name__ == "__main__":
    unittest.main()
