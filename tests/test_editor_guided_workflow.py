"""The Editor's guided workflow drives the real cursor through bound events and worker publication."""

import asyncio
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import test_editor_workspace_events as fixtures
from ruinedfooocus.features.image_editing import image_workflows


class GuidedWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.ui = fixtures.EditorWorkspaceEventTests()
        self.ui.setUp()
        self.addCleanup(self.ui.doCleanups)
        self.workspace = self.ui.workspace
        self.ui.run_request.side_effect = self.worker
        self.enterContext(
            patch(
                "ruinedfooocus.features.image_editing.ui_guidance.family_for_checkpoint",
                return_value="SD1",
            )
        )

    def worker(self, data):
        """Copy fixture; an upscale step returns its exact captured target size."""
        step = data.get(image_workflows.KEY)
        self.ui.worker_mode = (
            "completed" if data.get("_editor_action") == "compose" else ("owned-copy-result")
        )
        if step is not None and step.action == "upscale":
            target = step.parameters["target_width"], step.parameters["target_height"]
            data = dict(data, input_image=data["input_image"].resize(target))
        yield from self.ui.run_fixture_worker(data)

    def value(self, session, control):
        return self.ui.value(session, control)

    def start(self, session, preset="background-replacement", background="select"):
        return self.ui.call(
            session,
            self.ui.event(self.workspace.workflow_start),
            {
                self.workspace.workflow_preset: preset,
                self.workspace.workflow_background: background,
            },
        )

    def run_step(self, session, *, background=None, task="workflow"):
        action = self.value(session, self.workspace.action)
        values = self.ui.request_values(session, action, background=background)
        values.update(
            _editor_task=task,
            _editor_workflow=self.value(session, self.workspace.workflow),
            prompt="a calm studio portrait",
            base_model_name="fixture.safetensors",
        )
        function = self.ui.event(self.ui.remote["run"])

        async def run():
            result, _ = await self.ui.api(session, function, {self.ui.values: values})
            await self.ui.finish(session, function, result)

        asyncio.run(run())
        return action

    def test_background_workflow_runs_each_step_in_order_and_finishes(self):
        session = self.ui.session()
        self.ui.open_library(session)
        started = self.start(session)
        cursor = self.value(session, self.workspace.workflow)
        self.assertEqual(cursor.next_action, "remove-background")
        self.assertEqual(started[self.workspace.action], "remove-background")

        ran = []
        expected = ["remove-background", "select-background", "compose", "prompt-edit", "upscale"]
        for position, action in enumerate(expected):
            with self.subTest(step=action):
                cursor = self.value(session, self.workspace.workflow)
                self.assertEqual(cursor.position, position)
                self.assertEqual(self.value(session, self.workspace.action), action)
                ran.append(
                    self.run_step(
                        session,
                        background=self.ui.background() if action == "select-background" else None,
                    )
                )
        self.assertEqual(ran, expected)
        # The last step closes the workflow and returns to an ordinary edit.
        self.assertIsNone(self.value(session, self.workspace.workflow))
        self.assertEqual(self.value(session, self.workspace.action), "prompt-edit")
        self.assertIn("finished", str(self.value(session, self.workspace.notice)))
        context = self.value(session, self.workspace.context)
        history = self.ui.store.snapshot(context["session_id"], owner=session.owner)
        operations = [step["operation"] for step in history.steps][-5:]
        self.assertEqual(operations, expected)
        workflow_ids = {
            step["parameters"]["workflow"]["workflow_id"] for step in history.steps[-5:]
        }
        self.assertEqual(len(workflow_ids), 1)
        self.assertEqual(history.current.frame.size, (146, 242))

    def test_skip_keeps_a_cut_out_subject_and_stale_cursor_refuses_to_run(self):
        session = self.ui.session()
        self.ui.open_library(session)
        started = self.start(session)
        # The panel itself switches to the running state, without a State change event.
        self.assertIn("Step 1 of 5", started[self.workspace.workflow_progress])
        self.assertTrue(started[self.workspace.workflow_skip]["visible"])
        self.assertTrue(started[self.workspace.workflow_end]["visible"])
        self.assertFalse(started[self.workspace.workflow_start]["visible"])
        # The fixture image is already partly transparent: skipping keeps it as the subject.
        self.ui.call(session, self.ui.event(self.workspace.workflow_skip))
        cursor = self.value(session, self.workspace.workflow)
        context = self.value(session, self.workspace.context)
        self.assertEqual((cursor.position, cursor.next_action), (1, "select-background"))
        self.assertEqual(cursor.foreground_id, context["source_id"])
        self.assertEqual(self.value(session, self.workspace.action), "select-background")

        # An edit outside the workflow invalidates its cursor; Run says why.
        ended = self.ui.call(session, self.ui.event(self.workspace.workflow_end))
        self.assertIsNone(self.value(session, self.workspace.workflow))
        self.assertTrue(ended[self.workspace.workflow_start]["visible"])
        self.assertFalse(ended[self.workspace.workflow_skip]["visible"])
        self.assertFalse(ended[self.workspace.workflow_end]["visible"])
        self.assertIn("1. Cut out the subject", ended[self.workspace.workflow_progress])
        self.start(session, preset="portrait-enhancement")
        self.assertEqual(self.value(session, self.workspace.action), "prompt-edit")
        self.run_step(session)
        self.assertEqual(self.value(session, self.workspace.workflow).position, 1)
        self.ui.call(session, self.ui.event(self.workspace.undo))
        values = self.ui.request_values(session, "upscale")
        values.update(
            _editor_task="workflow", _editor_workflow=self.value(session, self.workspace.workflow)
        )
        with self.assertRaisesRegex(ValueError, "changed outside the guided workflow"):
            self.workspace.build_request(values, request=session.request)

    def test_finished_step_keeps_the_workflow_view_even_before_the_cursor_lands(self):
        session = self.ui.session()
        self.ui.open_library(session)
        chosen = self.ui.call(
            session,
            self.ui.event(self.workspace.task, name="input", callback="choose_task"),
            {self.workspace.task: "workflow"},
        )
        # The manual background task's chips do not show under the guided workflow.
        self.assertFalse(chosen[self.workspace.background_step]["visible"])
        self.assertFalse(chosen[self.workspace.background_source]["visible"])
        self.assertTrue(chosen[self.workspace.workflow_panel]["visible"])
        self.start(session)
        first = self.value(session, self.workspace.workflow)
        self.run_step(session)
        self.assertEqual(self.value(session, self.workspace.action), "select-background")
        refresh = self.ui.event(self.workspace.action, "change", "action_context")
        for cursor in (self.value(session, self.workspace.workflow), first):
            with self.subTest(position=cursor.position):
                # The refresh may read the cursor from before the step finished.
                session.state[self.workspace.workflow._id] = cursor
                updates = self.ui.call(session, refresh)
                self.assertEqual(updates[self.workspace.task], "workflow")
                self.assertTrue(updates[self.workspace.workflow_panel]["visible"])
                self.assertFalse(updates[self.workspace.background_step]["visible"])

    def test_exact_current_step_under_another_chip_still_advances_the_workflow(self):
        session = self.ui.session()
        self.ui.open_library(session)
        self.start(session)
        self.run_step(session, task="background")
        cursor = self.value(session, self.workspace.workflow)
        self.assertEqual((cursor.position, cursor.next_action), (1, "select-background"))
        context = self.value(session, self.workspace.context)
        history = self.ui.store.snapshot(context["session_id"], owner=session.owner)
        self.assertEqual(history.steps[-1]["parameters"]["workflow"]["position"], 0)

    def test_opaque_subject_cannot_skip_background_removal(self):
        from PIL import Image

        path = self.ui.root / "opaque.png"
        Image.new("RGBA", (16, 16), (1, 2, 3, 255)).save(path)
        owner = self.ui.session().owner
        snapshot = self.ui.store.start(path, owner=owner)
        cursor = image_workflows.begin_workflow(
            self.ui.store, snapshot.session_id, "background-replacement", owner=owner
        )
        with self.assertRaisesRegex(ValueError, "opaque|no existing transparency"):
            image_workflows.skip_background_removal(self.ui.store, cursor, owner=owner)

    def test_view_and_engine_helpers_describe_the_concrete_sequences(self):
        self.assertEqual(
            image_workflows.sequence_actions("background-replacement", "generate"),
            ("remove-background", "generate-background", "compose", "prompt-edit", "upscale"),
        )
        self.assertEqual(
            image_workflows.sequence_actions("portrait-enhancement"), ("prompt-edit", "upscale")
        )
        progress, skip, start, end = self.workspace.workflow_view(
            None, "portrait-enhancement", "select"
        )
        self.assertIn("1. Refine with a prompt", progress)
        self.assertIn("2. Upscale", progress)
        self.assertEqual((skip, start, end), (False, True, False))
        with self.assertRaises(ValueError):
            image_workflows.completed_step(object(), "operation")
        step = image_workflows.WorkflowStep(
            ticket=SimpleNamespace(operation_id="draft"), action="upscale", parameters_json="{}"
        )
        with self.assertRaises(ValueError):
            image_workflows.completed_step(step, None)


if __name__ == "__main__":
    unittest.main()
