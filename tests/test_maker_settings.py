"""Which steps, CFG and sampler a model runs with: ComfyUI's workflow for the file, then
its maker's recommendation, then the family's workflow."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.features.models.model_recommendations import extract

SAMPLERS = ("euler", "euler_ancestral", "dpmpp_2m")
SCHEDULERS = ("normal", "karras", "simple")


def card(text, **options):
    return extract({"description": text}, SAMPLERS, SCHEDULERS, **options)


class CardTests(unittest.TestCase):
    NOVA = "<p>Sampler: Euler a Normal</p><p>Steps: 20~30</p><p>CFG Scale: 4~6</p>"

    def test_a_range_takes_the_makers_own_value_inside_it(self):
        found = card(self.NOVA, examples={"custom_steps": 30, "cfg": 5})
        self.assertEqual((found["custom_steps"], found["cfg"]), (30, 5))
        self.assertEqual((found["sampler_name"], found["scheduler"]), ("euler_ancestral", "normal"))

    def test_a_range_without_examples_takes_its_middle(self):
        found = card(self.NOVA, examples={"custom_steps": 60})
        self.assertEqual((found["custom_steps"], found["cfg"]), (25, 5))

    def test_a_page_with_old_versions_below_uses_the_newest(self):
        page = "<p>Steps: 15-30</p><p>CFG scale: 5-7</p><p>V11</p><p>Steps: 25-40</p>"
        self.assertNotIn("custom_steps", card(page))
        self.assertEqual(card(page, newest_first=True)["custom_steps"], 23)


class OrderTests(unittest.TestCase):
    def own(self, name, *, official=None, chosen=None, turbo=False, family="Anima"):
        details = {"recommended": {"custom_steps": 30, "cfg": 5, "sampler_name": "euler"}}
        settings = SimpleNamespace(
            sampling_choices=lambda: (SAMPLERS, SCHEDULERS),
            model_recommendations=SimpleNamespace(details=lambda *_a: details),
        )
        switch = [{"kind": "BOOLEAN", "label": "Turbo mode", "name": "t", "default": turbo}]
        with (
            patch.dict(
                "sys.modules",
                {"ruinedfooocus.app.state": SimpleNamespace(performance_settings=settings)},
            ),
            patch(
                "ruinedfooocus.backends.comfy.template_classes.template_for_file",
                return_value=official,
            ),
            patch("ruinedfooocus.backends.comfy.template_classes.load", return_value={}),
            patch.object(ct, "options", return_value=switch),
            patch.object(ct, "native_class", return_value=family),
        ):
            return ct.own_sampling(name, "t2i", chosen)

    def test_a_custom_model_runs_as_its_maker_recommends(self):
        found = self.own("NovaAnime.safetensors")
        self.assertEqual((found["steps"], found["cfg"], found["sampler_name"]), (30, 5, "euler"))

    def test_euler_on_an_sdxl_card_means_the_plain_schedule(self):
        self.assertEqual(self.own("WAI.safetensors", family="SDXL")["scheduler"], "normal")
        self.assertNotIn("scheduler", self.own("NovaAnime.safetensors"))

    def test_comfyuis_own_file_keeps_its_workflow(self):
        self.assertEqual(self.own("krea2_turbo_fp8_scaled.safetensors", official="k"), {})

    def test_a_turbo_switch_brings_its_own_steps(self):
        self.assertEqual(self.own("NovaAnime.safetensors", chosen={"t": True}), {})
        self.assertEqual(self.own("NovaAnime.safetensors", turbo=True), {})
        self.assertTrue(self.own("NovaAnime.safetensors", chosen={"t": False}, turbo=True))


if __name__ == "__main__":
    unittest.main()
