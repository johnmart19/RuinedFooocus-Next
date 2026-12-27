"""Music: lyrics without stage directions, and one song length for every model."""

import unittest

from ruinedfooocus.features.generation import song_text


class LyricsTests(unittest.TestCase):
    def test_directions_become_parts_and_are_not_sung(self):
        text = """[Intro - spoken / whispered over build]

Lights go low
(brief beat swell, then drop phrase)

Drop phrase (whispered / chopped):
GO! GO!

[Hook 2 - darker, wider imagery]
Sing it loud (sing it loud)
(20-30 s instrumental - bass + cowbell)
[Pre-Chorus]
Higher
(she smiles)

[GUITAR SOLO]"""
        self.assertEqual(
            song_text.plain_lyrics(text).split("\n"),
            [
                "[Intro]", "", "Lights go low", "[Instrumental]", "", "GO! GO!", "",
                "[Chorus]", "Sing it loud (sing it loud)", "[Instrumental]", "[Pre-Chorus]",
                "Higher", "", "[Solo]",
            ],
        )  # fmt: skip

    def test_plain_lyrics_and_unknown_tags_stay(self):
        text = "[Verse 1]\nНочь\n\n[Whistling]\nla la"
        self.assertEqual(song_text.plain_lyrics(text), "[Verse]\nНочь\n\n[Whistling]\nla la")
        self.assertEqual(song_text.plain_lyrics(None), "")

    def test_two_directions_in_a_row_are_one_part(self):
        text = "(drums drop)\n\n(second drop, sub-bass)\n[Chorus]"
        self.assertEqual(song_text.plain_lyrics(text), "[Instrumental]\n\n[Chorus]")

    def test_tags_and_words_on_one_line(self):
        text = (
            "[Intro] [Fast guitar riff] [Sudden stop]\n\n"
            "[Verse 1] [Heavy guitars] Walking down the empty road tonight Nobody is waiting "
            "at the door I'm counting every light Until I reach the shore\n"
            "[Pre-Chorus] [Build-up with snare rolls] Higher now!\n"
            "[Epic Guitar Solo] [Very fast picking]\n"
            "[Bridge / Breakdown] (Voice: Radio Filter) Wake up. (wake up!)\n[End]"
        )
        self.assertEqual(
            song_text.plain_lyrics(text).split("\n"),
            [
                "[Intro]", "", "[Verse]", "Walking down the empty road tonight",
                "Nobody is waiting at the door I'm counting every light",
                "Until I reach the shore", "[Pre-Chorus]", "Higher now!", "[Solo]",
                "[Bridge]", "Wake up. (wake up!)",
            ],
        )  # fmt: skip

    def test_effects_and_times_are_no_parts(self):
        text = (
            "[Intro - 0:00-0:30 | filtered]\nGo\n[Vocal effect: Distorted]\nFeel it\n"
            "[Instrumental: Heavy pulses]\n[Whisper]\nOver\n[SFX: Radio Static]\n[Fade out]\n[End]"
        )
        self.assertEqual(song_text.plain_lyrics(text), "[Intro]\nGo\nFeel it\n[Instrumental]\nOver")

    def test_headings_without_brackets(self):
        text = (
            "Verse 1\n\nDrop so hard tonight\nPre-Chorus\nHook me up\n"
            "Chorus / Drop Hook\nBridge of light\nFinal Drop / Hook (Harder)\nGo\n"
            "Intro \u2013 acoustic guitar, distant snare\n[Outro] [Halftime breakdown]\nBye"
        )
        self.assertEqual(
            song_text.plain_lyrics(text).split("\n"),
            [
                "[Verse]", "", "Drop so hard tonight", "[Pre-Chorus]", "Hook me up", "[Chorus]",
                "Bridge of light", "[Chorus]", "Go", "[Intro]", "[Outro]", "Bye",
            ],
        )  # fmt: skip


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

    def test_a_model_that_does_not_sing_is_left_alone(self):
        options = [{"name": "d", "label": "Duration", "kind": "FLOAT", "default": 5}]
        self.assertEqual(song_text.plain_options([dict(options[0])]), options)
        self.assertEqual(song_text.with_song(options, {"a": 1}), {"a": 1})


if __name__ == "__main__":
    unittest.main()
