"""Music: playing notes in lyrics, and one song length for every model."""

import unittest

from ruinedfooocus.features.generation import song_text


class LyricsTests(unittest.TestCase):
    NOTED = """[Verse 2]
Lights go low  (stay here)
(20-30 s instrumental - bass + cowbell)

[Hook 2 - darker, wider imagery]
Sing it loud -- sing it LOUD!
[Bridge: drums drop out] Hold on (whispered, panning)
[Guitar Solo]
la la la, la la la"""

    def test_notes_are_found(self):
        self.assertEqual(
            song_text.directions(self.NOTED),
            [
                "darker, wider imagery",
                "drums drop out",
                "20-30 s instrumental - bass + cowbell",
                "whispered, panning",
            ],
        )
        self.assertEqual(
            song_text.directions(self.NOTED, tags=False),
            ["20-30 s instrumental - bass + cowbell", "whispered, panning"],
        )

    def test_only_the_notes_go(self):
        self.assertEqual(
            song_text.without_directions(self.NOTED).split("\n"),
            [
                "[Verse 2]",
                "Lights go low  (stay here)",
                "[Instrumental]",
                "",
                "[Hook 2]",
                "Sing it loud -- sing it LOUD!",
                "[Bridge] Hold on",
                "[Guitar Solo]",
                "la la la, la la la",
            ],
        )

    def test_a_model_that_reads_notes_in_tags_keeps_them(self):
        kept = song_text.without_directions(self.NOTED, tags=False)
        self.assertIn("[Hook 2 - darker, wider imagery]", kept)
        self.assertIn("[Bridge: drums drop out] Hold on", kept)
        self.assertNotIn("cowbell", kept)

    def test_lyrics_without_notes_stay_as_they_are(self):
        text = "[Verse 1]\nНочь,  ночь...\n\n\n[Drop]\n(Ooh, ooh)\nVerse one of many"
        self.assertEqual(song_text.directions(text), [])
        self.assertEqual(song_text.without_directions(text), text)


class ControlTests(unittest.TestCase):
    def options(self):
        return song_text.plain_options(
            [
                {"name": "w", "label": "Lyrics", "kind": "STRING", "default": "Sample song"},
                {
                    "name": "d", "label": "Maximum duration (seconds)", "kind": "INT",
                    "default": 60, "min": -(2**63), "max": 2**63 - 1,
                },
                {"name": "x", "label": "Text: duration", "kind": "FLOAT", "advanced": True},
            ]
        )  # fmt: skip

    def test_every_singing_model_has_the_same_two_controls(self):
        words, length, other = self.options()
        self.assertEqual((words["default"], words["multiline"]), ("", True))
        self.assertEqual((length["label"], length["default"]), ("Song length", 240))
        self.assertEqual((length["min"], length["max"]), (1, 600))
        self.assertEqual(other["label"], "Text: duration")

    def test_a_job_gets_them_also_when_nothing_was_set(self):
        options = self.options()
        self.assertEqual(song_text.with_song(options, {}), {"w": "", "d": 240})
        given = {"w": "[Hook]\nHey", "d": 90}
        self.assertEqual(song_text.with_song(options, given), given)

    def test_api_labels_and_backing_vocals_survive(self):
        given = {"Lyrics": "[Verse 2]\n(Stay here)\n[Drop]", "Song length": 121}
        self.assertEqual(song_text.with_song(self.options(), given), given)

    def test_native_ranges_and_model_specific_song_lengths(self):
        for name, maximum, default in (
            ("audio_yue2_music_cover", 900, 360),
            ("rf_audio_yue2_ftw_text2music", 900, 480),
            ("audio_minimax_music_3", 360, 240),
        ):
            options = self.options()
            options[1].update(max=maximum, step=0.04)
            length = song_text.plain_options(options, name)[1]
            self.assertEqual(
                (length["max"], length["default"], length["step"]), (maximum, default, 0.04)
            )

    def test_a_model_that_plans_its_songs_gets_auto(self):
        choices = ["Automatic", "C major"]
        options = song_text.plain_options(
            [
                {"name": "4.shift", "label": "Shift", "kind": "FLOAT", "default": 3},
                {"name": "9.bpm", "label": "Song: bpm", "kind": "INT", "default": 0, "min": 0},
                {
                    "name": "9.keyscale",
                    "label": "Song: keyscale",
                    "kind": "COMBO",
                    "default": "Automatic",
                    "choices": choices,
                },
                {"name": "9.lyrics", "label": "Lyrics", "kind": "STRING", "default": "la"},
                {"name": "9.song_seconds", "label": "Song: s", "kind": "FLOAT", "default": 0},
            ]
        )
        self.assertEqual(
            [one["label"] for one in options],
            ["Lyrics", "Song length", "Tempo (BPM)", "Key", "Shift"],
        )
        self.assertEqual([one["default"] for one in options[1:4]], [None, None, None])
        self.assertEqual(options[3]["choices"], ["C major"])
        # Nothing set: the workflow's own "automatic" stays.
        self.assertEqual(song_text.with_song(options, {}), {"9.lyrics": ""})

    def test_the_kind_of_plan_shows_only_with_a_plan(self):
        options = song_text.plain_options(
            [
                {"name": "mode", "label": "Mode", "kind": "COMBO", "choices": ["full", "melody"]},
                {"name": "v", "label": "Plan the melody first", "kind": "BOOLEAN"},
            ]
        )
        self.assertEqual([one["name"] for one in options], ["v", "mode"])
        self.assertEqual(options[1]["requires_all"], [{"key": "v", "value": True}])

    def test_a_model_that_does_not_sing_is_left_alone(self):
        options = [{"name": "d", "label": "Duration", "kind": "FLOAT", "default": 5}]
        self.assertEqual(song_text.plain_options([dict(options[0])]), options)
        self.assertEqual(song_text.with_song(options, {"a": 1}), {"a": 1})


if __name__ == "__main__":
    unittest.main()
