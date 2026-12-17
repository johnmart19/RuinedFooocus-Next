import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ruinedfooocus.backends.audiocpp import server
from ruinedfooocus.features.generation import audiocpp_pipeline


class AudioCppProgressTests(unittest.TestCase):
    def test_only_new_native_lines_report_real_yue2_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory)
            log = cache / "server.log"
            log.write_text("[TIMING ts=123] yue2.nar_ms 2\n", encoding="utf-8")
            stages = []
            _, on_event = audiocpp_pipeline._progress_reporter(stages.append, "Music")
            with (
                patch.object(server, "_cache", return_value=cache),
                server.watch_progress(on_event),
            ):
                with log.open("a", encoding="utf-8") as out:
                    out.write(
                        "[TRACE ts=123] server.model.id yue2@music\n"
                        "[TRACE ts=123] runtime.load.phase loaded\n"
                        "[TRACE ts=123] yue2.request stop_after=audio abc=generated\n"
                        "[TIMING ts=123] yue2.plan_ms 1\n"
                        "[TIMING ts=123] yue2.semantic.abc_generate_ms 18\n"
                        "[TIMING ts=123] yue2.semantic_ms 36\n"
                        "[TIMING ts=123] yue2.nar_ms 20\n"
                    )
            self.assertEqual(
                stages,
                [
                    "Loading audio.cpp model...",
                    "Running Music with audio.cpp...",
                    "Preparing song conditioning...",
                    "Generating the musical score...",
                    "Generating music tokens...",
                    "Synthesizing audio from music tokens...",
                    "Decoding the audio waveform...",
                ],
            )

    def test_a_semantic_only_request_does_not_claim_to_render_audio(self):
        stages = []
        _, on_event = audiocpp_pipeline._progress_reporter(stages.append, "Music")
        on_event("yue2.request", "stop_after=semantic abc=none")
        on_event("yue2.plan_ms", "1")
        on_event("yue2.semantic_ms", "1")
        self.assertEqual(stages, ["Preparing song conditioning...", "Generating music tokens..."])

    def test_a_supplied_score_does_not_report_score_generation(self):
        stages = []
        _, on_event = audiocpp_pipeline._progress_reporter(stages.append, "Music")
        on_event("yue2.request", "stop_after=abc abc=provided")
        on_event("yue2.plan_ms", "1")
        self.assertEqual(stages, ["Preparing song conditioning..."])
