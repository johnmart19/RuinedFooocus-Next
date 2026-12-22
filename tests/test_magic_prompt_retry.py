"""Ideogram's prompt writer sometimes returns broken JSON: RF asks it again."""

import unittest
from unittest.mock import patch

from ruinedfooocus.features.generation import comfy_templates as ct

BROKEN = "The magic prompt returned no valid JSON, try another seed: {"


class MagicPromptRetryTests(unittest.TestCase):
    def run_with(self, failures, message=BROKEN):
        prompt = {
            "1": {"class_type": "Ideogram46MagicPrompt", "inputs": {"seed": ["9", 0]}},
            "2": {"class_type": "KSampler", "inputs": {"seed": 7}},
        }
        seeds = []

        def run(workflow, _outputs, **_options):
            seeds.append((workflow["1"]["inputs"]["seed"], workflow["2"]["inputs"]["seed"]))
            if len(seeds) <= failures:
                raise ct.workflow_runner.WorkflowError(message)
            raise StopIteration  # Far enough: the pictures are read next.

        pipe = ct.pipeline.__new__(ct.pipeline)
        pipe.template_id = "ideogram"
        with (
            patch.object(ct.workflow_runner, "run", run),
            patch.object(ct, "free_before", return_value=None),
            patch.object(ct, "safe_template_kind", return_value="image"),
        ):
            try:
                pipe._run({}, None, prompt, [])
            except StopIteration:
                return seeds, None
            except ct.workflow_runner.WorkflowError as error:
                return seeds, error

    def test_a_broken_answer_is_asked_for_again_with_the_pictures_seed_kept(self):
        seeds, error = self.run_with(2)
        self.assertIsNone(error)
        self.assertEqual(seeds, [(["9", 0], 7), (1, 7), (2, 7)])

    def test_it_gives_up_after_three_and_never_repeats_other_errors(self):
        seeds, error = self.run_with(9)
        self.assertEqual(len(seeds), ct.MAGIC_PROMPT_TRIES)
        self.assertIn("no valid JSON", str(error))
        seeds, error = self.run_with(9, "Out of memory")
        self.assertEqual(len(seeds), 1)


if __name__ == "__main__":
    unittest.main()
