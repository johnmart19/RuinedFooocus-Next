"""The seed of a job goes to every sampler, except one the user set, and an input RF
fills itself is not offered as an option."""

import unittest
from types import SimpleNamespace

from ruinedfooocus.features.generation import comfy_templates


def control(name, node, widget):
    return SimpleNamespace(name=name, node=node, widget=widget, also=())


class WorkflowSeedTests(unittest.TestCase):
    def setUp(self):
        self.flow = SimpleNamespace(
            controls=[control("noise_seed", "1", "noise_seed"), control("seed", "2", "seed")]
        )
        self.prompt = {
            "1": {"class_type": "SamplerCustom", "inputs": {"noise_seed": 3}},
            "2": {"class_type": "KSampler", "inputs": {"seed": 77}},
            "3": {"class_type": "KSampler", "inputs": {"seed": 5}},
        }

    def seeds(self, chosen):
        by_hand = comfy_templates._set_by_hand(self.flow, chosen)
        comfy_templates._use_seed(self.prompt, 9, by_hand)
        return [next(iter(node["inputs"].values())) for node in self.prompt.values()]

    def test_every_sampler_gets_the_jobs_seed(self):
        self.assertEqual(self.seeds({}), [9, 9, 9])

    def test_a_seed_the_author_named_stays_as_the_user_set_it(self):
        self.assertEqual(self.seeds({"seed": 77}), [9, 77, 9])

    def test_a_seed_named_by_its_node_stays_too(self):
        self.assertEqual(self.seeds({"3.seed": 5}), [9, 9, 5])


if __name__ == "__main__":
    unittest.main()
