"""The Gallery finds a prompt in any script, by any of its words."""

import json
from pathlib import Path
import tempfile
import unittest

from ruinedfooocus.features.gallery.index_store import (
    KIND_ROWS,
    connect_index,
    folder_rows,
    incremental_scan,
    matches,
)


def words(text):
    return "\n".join(text.casefold().split())


class GallerySearchTests(unittest.TestCase):
    def setUp(self):
        inner = {"Prompt": 'Кіт на вікні, "вечір" 100%', "seed": 4242, "model": "anima_base"}
        # As the index keeps it: JSON inside JSON, other scripts as \uXXXX codes.
        self.raw = json.dumps({"parameters": json.dumps(inner), "width": 832})

    def found(self, text, path="2026-12-24/cat.png"):
        return matches(self.raw, path, words(text))

    def test_other_scripts_are_found_without_regard_to_case(self):
        for text in ("Кіт", "КІТ", "вікні кіт", '"вечір"', "100%", "4242", "anima cat.png"):
            with self.subTest(text):
                self.assertTrue(self.found(text))

    def test_every_word_must_be_there_and_signs_are_not_wildcards(self):
        for text in ("Кіт море", "animaXbase", "anima%base", "42_2"):
            with self.subTest(text):
                self.assertFalse(self.found(text))

    def test_field_names_do_not_find_every_picture(self):
        self.assertFalse(self.found("Prompt"))
        self.assertFalse(self.found("parameters"))

    def test_a_file_without_settings_is_found_by_its_name(self):
        self.assertTrue(matches(None, "x/Море.png", words("море")))
        self.assertTrue(matches("not json", "x.png", words("json")))


class GalleryFolderTests(unittest.TestCase):
    """Profiles share one index: each shows, and refreshes, only its own folders."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("mine", "mine-too", "theirs"):
            (self.root / name).mkdir()
            (self.root / name / "a.png").write_bytes(b"x")
        self.connection = connect_index(self.root / "images.db")
        self.addCleanup(self.connection.close)

    def scan(self, *names):
        return incremental_scan(
            self.connection, [self.root / name for name in names], lambda path: {}
        )

    def shown(self, *names):
        inside, prefixes = folder_rows([self.root / name for name in names])
        rows = self.connection.execute(
            f"SELECT fullpath FROM images WHERE {KIND_ROWS['image']} AND {inside}", prefixes
        )
        return sorted(Path(row[0]).parent.name for row in rows)

    def test_only_the_asked_folders_are_shown(self):
        self.scan("mine", "mine-too", "theirs")
        self.assertEqual(self.shown("mine"), ["mine"])
        self.assertEqual(self.shown("mine", "theirs"), ["mine", "theirs"])
        self.assertEqual(self.shown(), [])

    def test_a_recording_is_no_midi_file(self):
        for name in ("song.wav", "notes.mid"):
            (self.root / "mine" / name).write_bytes(b"x")
        self.scan("mine")
        for kind, count in (("audio", 2), ("recording", 1)):
            rows = self.connection.execute(f"SELECT path FROM images WHERE {KIND_ROWS[kind]}")
            self.assertEqual(len(rows.fetchall()), count)

    def test_a_refresh_leaves_another_profiles_rows_and_drops_its_own_deleted_files(self):
        self.scan("theirs")
        self.scan("mine")
        self.assertEqual(self.shown("theirs"), ["theirs"])
        (self.root / "mine" / "a.png").unlink()
        self.assertEqual(self.scan("mine").removed, 1)
        self.assertEqual(self.shown("mine"), [])


if __name__ == "__main__":
    unittest.main()
