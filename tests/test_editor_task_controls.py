"""The Edit panel's task controls choose the backend action without duplicates."""

from types import SimpleNamespace
import unittest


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


class NavigationTests(unittest.TestCase):
    def test_background_steps_keep_their_guide_on_the_edit_tab(self):
        import gradio as gr

        from ruinedfooocus.features.gallery.ui_workspace import EditorWorkspace
        from ui_test_helpers import function_from

        workspace = SimpleNamespace(
            QUICK_TOOLS=EditorWorkspace.QUICK_TOOLS,
            action_label=EditorWorkspace.action_label,
            panel="panel",
            destination="destination",
        )
        navigate = function_from(
            "ruinedfooocus/ui/app.py",
            "navigate",
            dict(
                gr=gr,
                t=str,
                workspace=workspace,
                top_tabs="top",
                image_stage="stage",
                image_tools_tab="image-tools-tab",
                editor_tools_tab="editor-tools-tab",
                create_tabs="tabs",
                run_button="run",
            ),
        )
        for action in ("remove-background", "select-background", "generate-background", "compose"):
            with self.subTest(action=action):
                self.assertEqual(
                    navigate("editor", action=action)["tabs"]["selected"], "editor-tools"
                )
        for action in ("depth-map", "restore-seedvr2", "adjust-image"):
            with self.subTest(action=action):
                self.assertEqual(
                    navigate("editor", action=action)["tabs"]["selected"], "image-tools"
                )
        tool = next(iter(EditorWorkspace.QUICK_TOOLS))
        self.assertEqual(
            navigate("editor", action="generate", tool=tool)["tabs"]["selected"], "image-tools"
        )
        self.assertEqual(navigate("create", action="generate")["tabs"]["selected"], "generation")


class InpaintSupportTests(unittest.TestCase):
    def test_a_model_that_cannot_inpaint_says_so(self):
        # The Edit panel shows the refusal (test_editor_workspace_events).
        from unittest.mock import patch

        from ruinedfooocus.features.gallery.ui_workspace import EditorWorkspace

        for features, expected in (({"inpaint": False}, False), ({"inpaint": True}, True)):
            with patch(
                "ruinedfooocus.features.image_editing.ui.checkpoint_features",
                return_value=features,
            ):
                self.assertIs(EditorWorkspace.can_inpaint("anima.safetensors"), expected)


if __name__ == "__main__":
    unittest.main()
