"""Sampling panel edits."""

import unittest


class WorkflowDefaultsTests(unittest.TestCase):
    """Editing one value keeps the others the panel showed (a workflow's own sampling)."""

    def _apply(self, action, field, value, current):
        from types import SimpleNamespace

        from ruinedfooocus.features.models.sampling_table import apply_sampling_table_action

        settings = SimpleNamespace(
            MODEL_PERFORMANCE="Model Defaults",
            CUSTOM_PERFORMANCE="Own settings",
            get_perf_options=lambda *a: {
                "custom_steps": 20,
                "cfg": 8.0,
                "sampler_name": "dpmpp_2m_sde",
                "scheduler": "karras",
            },
        )
        shown = {"custom_steps": 30, "cfg": 5.0, "sampler_name": "euler", "scheduler": "normal"}
        return apply_sampling_table_action(
            {"action": action, "field": field, "value": value},
            settings,
            "Model Defaults",
            "Hunyuan3D",
            "hy3d",
            current,
            ["euler", "dpmpp_2m_sde"],
            ["normal", "karras"],
            defaults=shown,
        )

    def test_edit_changes_only_that_value(self):
        shown = {"custom_steps": 30, "cfg": 5.0, "sampler_name": "euler", "scheduler": "normal"}
        selection, values = self._apply("edit", "custom_steps", 60, dict(shown))
        self.assertEqual(selection, "Own settings")
        self.assertEqual(
            (values["cfg"], values["sampler_name"], values["scheduler"]), (5.0, "euler", "normal")
        )
        self.assertEqual(int(values["custom_steps"]), 60)

    def test_reset_goes_back_to_the_workflow_value(self):
        current = {"custom_steps": 60, "cfg": 5.0, "sampler_name": "euler", "scheduler": "normal"}
        selection, values = self._apply("reset_field", "custom_steps", None, current)
        self.assertEqual(int(values["custom_steps"]), 30)
        self.assertEqual(selection, "Model Defaults")

    def test_nonfinite_and_boolean_values_do_not_replace_workflow_defaults(self):
        current = {"custom_steps": 30, "cfg": 5.0}
        for value in ("nan", "inf", "-inf", True):
            with self.subTest(value=value):
                self.assertEqual(
                    self._apply("edit", "cfg", value, current), ("Model Defaults", current)
                )


if __name__ == "__main__":
    unittest.main()
