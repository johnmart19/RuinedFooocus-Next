"""The Image to prompt panel shows translated text, never a raw marker."""

import unittest


class DescribePanelTextTests(unittest.TestCase):
    def test_no_markdown_text_joins_two_translated_values(self):
        import gradio as gr

        from ruinedfooocus.features.prompting import ui_caption

        with gr.Blocks(analytics_enabled=False) as app:
            prompt = gr.Textbox(value="prompt")
            preview = gr.Image(type="filepath")
            ui_caption.add_describe_controls(prompt, preview, allow_upload=True)
        texts = [
            str(block.value)
            for block in app.blocks.values()
            if isinstance(block, gr.Markdown) and block.value
        ]
        self.assertTrue(texts)
        # The browser translates a value holding one marker and shows a second raw.
        for text in texts:
            self.assertLessEqual(text.count("__i18n__"), 1, text)


if __name__ == "__main__":
    unittest.main()
