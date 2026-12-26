"""Music: which styles a model knows is read from its makers' pages, not kept by hand."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ruinedfooocus.features.models import music_styles as styles

GENRES = frozenset(styles.all_genres(Path("not-there")))
MANY = sorted(GENRES)[:40]


class Now:
    """A thread that runs at once."""

    def __init__(self, target, **_):
        self.start = target


class FakePages:
    def __init__(self, models=None, projects=None, texts=None):
        self.models, self.projects, self.texts, self.asked = (
            models or {},
            projects or {},
            texts or {},
            [],
        )

    def genres(self):
        raise OSError("busy")

    def model(self, repository):
        self.asked.append(repository)
        if repository not in self.models:
            raise OSError("not found")
        return self.models[repository]

    def project(self, repository):
        return self.projects[repository]

    def model_file(self, repository, path):
        return self.texts[path]

    project_file = model_file


class ReadingTests(unittest.TestCase):
    def test_spellings_of_a_genre_are_the_same(self):
        self.assertIn("drum and bass", styles.found_genres("Fast Drum & Bass, 174 BPM", GENRES))
        self.assertIn("lo fi", {styles.plain("Lo-Fi")})
        self.assertIn("hip hop", styles.found_genres("lazy Hip-Hop beat", GENRES))

    def test_a_word_list_counts_by_its_numbers(self):
        text = json.dumps(
            {"tags": [{"tag": "phonk", "tracks": 5}, {"tag": "techno", "tracks": 2560}]}
        )
        found, total = styles.counts([("words.json", text)], GENRES)
        self.assertEqual((found["phonk"], found["techno"], total), (5, 2560, 2565))

    def test_lyrics_of_an_example_are_not_its_style(self):
        text = json.dumps([{"caption": "slow jazz", "lyrics": "let us techno all night"}])
        self.assertEqual(styles.counts([("examples.json", text)], GENRES)[0], {"jazz": 1})

    def test_how_well_a_style_is_known(self):
        known = {"counts": {"techno": 2560, "phonk": 5}, "total": 1_000_000}
        self.assertEqual(
            [styles.level(known, one) for one in ("techno", "phonk", "eurobeat")],
            ["known", "little", "none"],
        )

    def test_a_tokenizer_is_no_word_list(self):
        listed = [("text/vocab.json", 3_000_000), ("acestep/genres_vocab.txt", 4_800_434)]
        self.assertEqual(styles.choose_files(listed), ["acestep/genres_vocab.txt"])


class LookupTests(unittest.TestCase):
    def test_the_trail_leads_from_the_file_to_its_makers(self):
        pages = FakePages(
            models={
                "Pack/Song": ([], "see github.com/Comfy-Org/tools", ["Makers/Song"]),
                "Makers/Song": ([], "Code: https://github.com/makers/song-1.5.git", []),
            },
            projects={"makers/song-1.5": [("genres.txt", 5000)]},
            texts={"genres.txt": "\n".join(MANY * 5)},
        )
        found = styles.look_up("Pack/Song", GENRES, pages)
        self.assertEqual(found["source"], "https://github.com/makers/song-1.5")
        self.assertGreaterEqual(len(found["counts"]), 20)

    def test_a_few_words_by_chance_are_no_list(self):
        pages = FakePages(
            models={"A/B": ([("prompt.md", 500)], "", [])}, texts={"prompt.md": "jazz\nmetal"}
        )
        self.assertEqual(styles.look_up("A/B", GENRES, pages)["counts"], {})

    def test_the_result_is_kept_and_survives_a_day_without_network(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            good = FakePages(
                models={"A/B": ([("genres.txt", 5000)], "", [])},
                texts={"genres.txt": "\n".join(MANY * 5)},
            )
            styles.known_styles("A/B", folder=folder, pages=good, start=Now)
            kept = styles.known_styles("A/B", folder=folder, pages=FakePages(), start=Now)
            self.assertTrue(kept["counts"])
            self.assertEqual(good.asked, ["A/B"])
            with (
                patch.object(styles, "KEEP_SECONDS", -1),
                patch.object(styles._kept, "__defaults__", (-1,)),
            ):
                styles.known_styles("A/B", folder=folder, pages=FakePages(), start=Now)
            kept = styles.known_styles("A/B", folder=folder, offline=True)
            self.assertTrue(kept["counts"])

    def test_offline_nothing_is_asked(self):
        with tempfile.TemporaryDirectory() as folder:
            pages = FakePages()
            self.assertIsNone(
                styles.known_styles(
                    "A/B", offline=True, folder=Path(folder), pages=pages, start=Now
                )
            )
            self.assertEqual(pages.asked, [])


class AdviceTests(unittest.TestCase):
    def _advice(self, text):
        found = {
            "one": {"counts": {"techno": 900, "phonk": 2}, "total": 100_000, "source": "x"},
            "two": {"counts": {"phonk": 900, "brazilian phonk": 200}, "total": 100_000},
        }
        with (
            patch.object(styles, "_folder", return_value=Path("not-there")),
            patch.object(styles, "repository_of", return_value="one"),
            patch.object(styles, "known_styles", side_effect=lambda name, **_: found[name]),
            patch.object(
                styles,
                "singers",
                return_value=[("t1", "One", "a", "one"), ("t2", "Two", "b", "two")],
            ),
        ):
            return styles.advice("a.safetensors", text)

    def test_a_weak_style_names_the_model_that_knows_it(self):
        advice = self._advice("Brazilian Phonk, 130 BPM")
        self.assertEqual(advice["asked"], [{"name": "brazilian phonk", "level": "none"}])
        self.assertEqual([one["title"] for one in advice["better"]], ["Two"])

    def test_a_model_that_knows_the_wider_style_helps(self):
        self.assertEqual([one["title"] for one in self._advice("drift phonk")["better"]], ["Two"])

    def test_names_are_written_as_people_write_them(self):
        self.assertEqual(self._advice("r&b")["asked"][0]["name"], "r&b")

    def test_a_known_style_needs_no_note(self):
        advice = self._advice("dark techno")
        self.assertEqual((advice["asked"][0]["level"], advice["better"]), ("known", []))


if __name__ == "__main__":
    unittest.main()
