"""The Edit panel's task controls choose the backend action without duplicates."""

from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class TaskMappingTests(unittest.TestCase):
    def setUp(self):
        from ruinedfooocus.features.gallery.ui_workspace import EditorWorkspace

        self.workspace = EditorWorkspace

    def test_each_choice_runs_one_backend_action_and_shows_it_back(self):
        resolve, show = self.workspace.resolve_action, self.workspace.task_for_action
        cases = {
            ("prompt-edit", None, None): "prompt-edit",
            ("inpaint", None, None): "inpaint",
            ("upscale", None, None): "upscale",
            ("generate", None, None): "generate",
            ("background", "remove-background", None): "remove-background",
            ("background", "background", "select-background"): "select-background",
            ("background", "background", "generate-background"): "generate-background",
            ("background", "compose", None): "compose",
        }
        for (task, step, source), action in cases.items():
            self.assertEqual(resolve(task, step, source), action)
            shown = show(action)
            self.assertEqual(shown[0], task)
            if task == "background":
                self.assertEqual(shown[1], step)
                if source:
                    self.assertEqual(shown[2], source)
        # Power-ups tools set by code show as the Power-up tool task.
        for action in ("depth-map", "restore-seedvr2", "adjust-image"):
            self.assertEqual(show(action), ("generate", None, None))
        self.assertTrue(set(cases.values()) <= set(self.workspace.ACTIONS))

    def test_every_action_explains_itself(self):
        guide = self.workspace.task_guidance
        steps = [
            str(guide(action)) for action in ("remove-background", "select-background", "compose")
        ]
        # Translation markers until shown; their keys name the text.
        self.assertIn("step_1_of_3", steps[0])
        self.assertIn("step_2_of_3", steps[1])
        self.assertIn("step_3_of_3", steps[2])
        self.assertIn("Face landmarks", guide("generate", "Face landmarks", "en"))
        self.assertIn("choose_a_tool_in_power_ups", str(guide("generate", "None")))


class PanelTests(unittest.TestCase):
    def test_duplicates_of_power_ups_are_gone_and_steps_advance(self):
        source = (ROOT / "ruinedfooocus/features/gallery/ui_workspace.py").read_text("utf-8")
        panel = source[source.index("self.task = gr.Radio(") :]
        panel = panel[: panel.index("self.task_help")]
        for duplicate in ("Depth map", "Restore still image", "Adjust image", "Face landmarks"):
            self.assertNotIn(duplicate, panel)
        self.assertNotIn("self.quick_tool", source)
        self.assertIn('"remove-background": "select-background"', source)
        self.assertIn('"select-background": "compose"', source)
        self.assertIn('"generate-background": "compose"', source)
        app = (ROOT / "ruinedfooocus/ui/app.py").read_text("utf-8")
        self.assertIn(
            "editor_workspace.action,\n                *editor_workspace.reference_outputs_from",
            app,
        )


class LiveFindingTests(unittest.TestCase):
    """Problems found by running each action in the browser."""

    def setUp(self):
        self.source = (ROOT / "ruinedfooocus/features/gallery/ui_workspace.py").read_text("utf-8")

    def test_a_model_that_cannot_inpaint_says_so(self):
        from unittest.mock import patch

        from ruinedfooocus.features.gallery.ui_workspace import EditorWorkspace

        with patch(
            "ruinedfooocus.features.image_editing.ui.checkpoint_features",
            return_value={"inpaint": False},
        ):
            self.assertFalse(EditorWorkspace.can_inpaint("anima.safetensors"))
        self.assertIn("This image model cannot inpaint.", self.source)

    def test_inpaint_returns_to_prompt_editing_with_a_note(self):
        self.assertIn('"inpaint": "prompt-edit",', self.source)
        self.assertIn("To change another area, choose Inpaint selected area", self.source)

    def test_a_detector_that_found_nothing_is_reported(self):
        self.assertIn('utility.get("face_count") == 0 or utility.get("mask_empty")', self.source)

    def test_background_steps_stay_on_the_edit_tab(self):
        utility = self.source[self.source.index("            utility = {") :][:200]
        self.assertNotIn("remove-background", utility)
        app = (ROOT / "ruinedfooocus/ui/app.py").read_text("utf-8")
        navigate = app[app.index("            utility = quick_tool or action in (") :][:200]
        self.assertNotIn("remove-background", navigate)
        selected = self.source[self.source.index("_editor_selected_background") :]
        self.assertIn('| {self.action: "compose"}', selected)


if __name__ == "__main__":
    unittest.main()
