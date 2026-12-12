"""Slow events must not cover groups of controls with Gradio's full overlay."""

import unittest

import gradio as gr

from ruinedfooocus.ui import progress_policy


class ProgressPolicyTests(unittest.TestCase):
    def build(self):
        with gr.Blocks(analytics_enabled=False) as app:
            boxes = [gr.Textbox() for _ in range(5)]
            button, search, status = gr.Button(), gr.Textbox(), gr.Markdown()
            events = dict(
                many=button.click(lambda: [""] * 5, outputs=boxes),
                typing=search.input(lambda text: (text, text), inputs=search, outputs=boxes[:2]),
                single=button.click(lambda: "", outputs=boxes[0]),
                spot=button.click(lambda: [""] * 5, outputs=boxes, show_progress_on=status),
                chosen=button.click(lambda: [""] * 5, outputs=boxes, show_progress="hidden"),
            )
        functions = {name: app.fns[event["id"]] for name, event in events.items()}
        return app, functions

    def test_blocking_events_become_minimal_and_reach_the_browser_config(self):
        app, functions = self.build()
        self.assertEqual(progress_policy.apply(app), 2)
        modes = {name: function.show_progress for name, function in functions.items()}
        self.assertEqual(
            modes,
            dict(many="minimal", typing="minimal", single="full", spot="full", chosen="hidden"),
        )
        configured = {item["id"]: item["show_progress"] for item in app.config["dependencies"]}
        self.assertEqual(configured[functions["many"]._id], "minimal")
        self.assertFalse(any(progress_policy.blocking(f) for f in app.fns.values()))

    def test_wiring_check_reports_an_unfixed_blocking_event(self):
        from tools.check_ui_wiring import _check

        app, _ = self.build()
        problems = [line for line in _check(app) if "full progress overlay" in line]
        self.assertEqual(len(problems), 2)
        progress_policy.apply(app)
        self.assertFalse([line for line in _check(app) if "full progress overlay" in line])


if __name__ == "__main__":
    unittest.main()
