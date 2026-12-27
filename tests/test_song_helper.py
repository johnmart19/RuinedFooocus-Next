"""Music: the chat model improves a style or lyrics and never loses the user's words."""

import unittest
from unittest.mock import MagicMock, patch

import ruinedfooocus.app.state  # noqa: F401 - the pipeline expects the package loaded
from ruinedfooocus.features.generation import song_text
from ruinedfooocus.features.prompting import song_helper

from tests.test_chat_turns import pipeline_module

RUN = "ruinedfooocus.features.prompting.local_model.run_prompt"
LYRICS = "[Verse 1]\nWalking down the empty road\nCounting every light\n[Chorus]\nDnB all night"


class SongHelperTests(unittest.TestCase):
    def test_the_style_gets_the_directions_of_the_lyrics(self):
        with patch(RUN, return_value='"Fast drums,\n\n174 BPM."') as run:
            result = song_helper.improve_style("drum and bass", "[Bridge: drums drop out]\nHey")
        self.assertEqual(result, "Fast drums, 174 BPM.")
        self.assertIn("drums drop out", run.call_args.args[0])

    def test_lyrics_are_written_from_an_idea(self):
        with patch(RUN, return_value="<think>hm</think>```\n**[Verse 1]**\nRain (rain)\n```"):
            self.assertEqual(
                song_helper.improve_lyrics("pop", "", "rain"), "[Verse 1]\nRain (rain)"
            )

    def test_each_model_gets_the_text_its_makers_describe(self):
        caption = (
            "**Global Metadata**\nHouse, 124 BPM.\n\nVocal Details: none\n\nArrangement:\nIntro"
        )
        with patch(RUN, return_value=caption) as run:
            text = song_helper.improve_style("house", writer="minimax")
            self.assertIn("exactly these three parts", run.call_args.kwargs["instruction"])
        self.assertEqual(
            text.split("\n"),
            ["Global Metadata: House, 124 BPM.", "Vocal Details: none", "Arrangement: Intro"],
        )
        with patch(RUN, return_value="Instrumental, house, 124 BPM") as run:
            song_helper.improve_style("house", writer="yue2")
            self.assertIn("ONE line", run.call_args.kwargs["instruction"])
            song_helper.improve_lyrics("house", "", "sun", writer="yue2")
            self.assertIn("only these: [Intro]", run.call_args.kwargs["instruction"])
            song_helper.improve_lyrics("house", "", "sun", writer="ace")
            self.assertIn("soft piano", run.call_args.kwargs["instruction"])

    def test_the_tempo_and_key_asked_for_stay(self):
        with patch(RUN, return_value="Ukrainian, metal, F# minor, G major, 120 BPM"):
            self.assertEqual(
                song_helper.improve_style("metal, 150 bpm, D minor", writer="yue2"),
                "Ukrainian, metal, F# minor, G major, 150 BPM",
            )
        with patch(RUN, return_value="**Metal** in G major, 150 BPM"):
            self.assertEqual(
                song_helper.improve_style("metal, 150 bpm, F# minor"),
                "Metal in F# minor, 150 BPM",
            )

    def test_tidying_sends_the_lyrics_as_they_are(self):
        text = "[Verse 2 - whispered]\nHey -- (hey!)\n\nHey"
        with patch(RUN, return_value=text) as run:
            self.assertEqual(song_helper.improve_lyrics("", text), text)
        self.assertEqual(run.call_args.args[0], text)

    def test_notes_move_only_where_the_model_would_sing_them(self):
        text = "[Chorus - full band]\nHey (hey!)"
        self.assertEqual(song_helper.move_notes(text, "ace"), (text, []))
        self.assertEqual(
            song_helper.move_notes(text, "yue2"), ("[Chorus]\nHey (hey!)", ["full band"])
        )

    def test_tidying_keeps_the_words(self):
        tidy = LYRICS.replace("DnB", "drum and bass")
        with patch(RUN, return_value=tidy):
            self.assertIn("drum and bass all night", song_helper.improve_lyrics("", LYRICS))
        with patch(RUN, return_value="[Verse]\nA wholly new song"), self.assertRaises(ValueError):
            song_helper.improve_lyrics("", LYRICS)

    def test_a_wish_may_change_words(self):
        with patch(RUN, return_value="[Verse]\nA wholly new song"):
            self.assertIn("new song", song_helper.improve_lyrics("", LYRICS, "make it new"))

    def test_nothing_to_go_by_and_no_model_say_so(self):
        with self.assertRaises(ValueError):
            song_helper.improve_style("", "")
        with patch(RUN, side_effect=RuntimeError("no model")), self.assertRaises(ValueError) as e:
            song_helper.improve_style("pop")
        self.assertIn("Chat", str(e.exception))

    def test_directions_leave_sung_echoes_out(self):
        found = song_text.directions("[Bridge: drums drop out]\nHey (I'm just a ghost)\n[Verse 2]")
        self.assertEqual(found, ["drums drop out"])


class WritingTests(unittest.TestCase):
    """The chat model writes a text of its own; a rewrite of a prompt only adds words."""

    def _run(self, reply, reason="stop"):
        llama_pipeline = pipeline_module()
        stopped = type("InterruptProcessingException", (Exception,), {})

        asked = {}

        def answer(parameters, collect):
            asked.update(parameters)
            collect({"choices": [{"delta": {"content": reply}, "finish_reason": reason}]})

        llama = MagicMock()
        llama.llm.handle_chat_completions.side_effect = answer
        prepared = MagicMock(settings={"llm_hp_max_tokens": 256})
        with (
            patch.object(llama_pipeline, "pipeline", return_value=llama),
            patch.object(llama_pipeline, "service_pipeline", return_value=None),
            patch.object(
                llama_pipeline,
                "model_management",
                MagicMock(InterruptProcessingException=stopped),
            ),
        ):
            text = llama_pipeline.run_llama.__wrapped__(
                None, "rain", instruction="Write.", write=6000, prepared=prepared
            )
        return text, asked

    def test_the_whole_answer_comes_back(self):
        text, asked = self._run("[Verse]\nRain on the road")
        self.assertEqual(text, "[Verse]\nRain on the road")
        self.assertEqual((asked["max_tokens"], "response_format" in asked), (6000, False))

    def test_an_answer_cut_off_is_an_error(self):
        with self.assertRaises(RuntimeError):
            self._run("[Verse]\nRain", "length")

    def test_the_chosen_model_is_used(self):
        with patch(RUN, return_value="Fast drums.") as run:
            song_helper.improve_style("pop", model="C:/big.gguf")
        self.assertEqual(run.call_args.kwargs["model"], "C:/big.gguf")


if __name__ == "__main__":
    unittest.main()
