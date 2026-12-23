"""Chat's model knows which media switches at the message box are on and off."""

import unittest

from ruinedfooocus.server.routes.chat import _switched_off
from ruinedfooocus.server.schemas import ChatCompletionRequest


class ChatSwitchTests(unittest.TestCase):
    def note(self, **values):
        return _switched_off(ChatCompletionRequest(messages=[], **values))

    def test_only_what_is_off_is_named(self):
        note = self.note(image_tool_mode="text", media_tools=["video"])
        off = note.partition("switches are off now")[2]
        self.assertIn('"Image", "3D", "Audio"', off)
        self.assertNotIn('"Video"', off)
        self.assertNotIn(
            '"Image"', self.note(image_tool_mode="run", media_tools=[]).partition("off now")[2]
        )

    def test_what_is_on_is_named_too(self):
        # Told only what is off, the model asked to turn on Video, which was on.
        self.assertIn(
            'turned on "Video": when asked',
            self.note(image_tool_mode="text", media_tools=["video"]),
        )
        self.assertNotIn("turned on", self.note(image_tool_mode="text", media_tools=[])[:40])

    def test_nothing_is_said_when_all_is_on_or_there_are_no_switches(self):
        self.assertEqual(self.note(image_tool_mode="run", media_tools=["video", "3d", "audio"]), "")
        self.assertEqual(self.note(image_tool_mode="text"), "")
        self.assertEqual(self.note(image_tool_mode="text", media_tools=[], compact=True), "")


if __name__ == "__main__":
    unittest.main()
