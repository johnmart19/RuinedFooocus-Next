"""Recipe sampling shifts and the CFG range follow their publishers."""

import unittest

from ruinedfooocus.features.models.model_recommendations import validated
from ruinedfooocus.features.models.resource_defaults import load_family_recipe

SAMPLERS, SCHEDULERS = ("euler", "er_sde", "lcm"), ("normal", "beta", "simple")


class RecipeSamplingShiftTests(unittest.TestCase):
    def test_recipe_shift_is_validated_with_the_sampling_values(self):
        recipe = dict(custom_steps=30, cfg=3.8, sampler_name="er_sde", scheduler="beta")
        self.assertEqual(
            validated(recipe | {"sampling_shift": 8}, SAMPLERS, SCHEDULERS)["sampling_shift"], 8
        )
        for shift in (0, 101, float("inf"), True, "8"):
            with self.subTest(shift=shift):
                values = validated(recipe | {"sampling_shift": shift}, SAMPLERS, SCHEDULERS)
                self.assertNotIn("sampling_shift", values)

    def test_cfg_reaches_flux_fill_guidance_and_no_further(self):
        self.assertEqual(validated({"cfg": 30}, SAMPLERS, SCHEDULERS), {"cfg": 30})
        self.assertEqual(validated({"cfg": 30.5}, SAMPLERS, SCHEDULERS), {})

    def test_flux_one_recipes_send_their_template_guidance_as_cfg(self):
        for recipe_id, guidance in (
            ("native-flux-1-d-kontext-dev", 2.5),
            ("native-fluxinpaint-fill-dev", 30),
        ):
            with self.subTest(recipe=recipe_id):
                recipe = load_family_recipe(recipe_id)
                controls = {
                    row["node"]: row["values"] for row in recipe["source_workflow_controls"]
                }
                self.assertEqual(controls["FluxGuidance"], [guidance])
                self.assertEqual(recipe["sampling"]["cfg"], guidance)


if __name__ == "__main__":
    unittest.main()
