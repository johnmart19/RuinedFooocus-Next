"""The Image to prompt panel shows translated text, never a raw marker."""

import unittest


class DescribePanelTextTests(unittest.TestCase):
    def test_no_markdown_text_joins_two_translated_values(self):
        from pathlib import Path

        source = (
            Path(__file__)
            .resolve()
            .parents[1]
            .joinpath("ruinedfooocus/features/prompting/ui_caption.py")
            .read_text(encoding="utf-8")
        )
        # The browser translates a value holding one marker and shows a second raw.
        for statement in source.split("gr.Markdown(")[1:]:
            call = statement.split("\n            )\n")[0].split("\n\n")[0]
            self.assertLessEqual(call.count("str(translate_ui("), 1, call)


if __name__ == "__main__":
    unittest.main()
