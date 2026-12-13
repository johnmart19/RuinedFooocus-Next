"""Actual native combined/model-as-LoRA/float-list hook bodies and admission."""

import ast
from copy import deepcopy
import json
import sys
from types import SimpleNamespace as NS
import unittest

import torch

from ruinedfooocus.features.generation import image_preparation as assets
from ruinedfooocus.features.image_editing import lora_hooks, lora_hook_sources
from ruinedfooocus.features.gallery.image_metadata import render_values
from ruinedfooocus.integrations.openai_api import ImageRequest
import test_api_native_inpaint as api_fixture
import test_native_lora_hooks as fixtures
from test_native_model_coverage import NATIVE
from test_native_variant_defaults import write_header


class CombinedHookSourceTests(unittest.TestCase):
    def setUp(self):
        self.files = fixtures.NativeLoraHookTests()
        self.files.setUp()
        self.addCleanup(self.files.doCleanups)
        self.root = self.files.root
        (self.root / "checkpoints").mkdir()
        self.source = write_header(self.root / "checkpoints/blend.safetensors", {"opaque": [1]})
        self.files.key_weight.return_value = (torch.zeros(2, 2), None, None)

    def capture(self, **values):
        return self.files.capture(**values)

    def test_native_model_as_lora_difference_preserves_source_and_uses_baseline_weight(self):
        tree = ast.parse((NATIVE / "comfy/lora.py").read_text(encoding="utf-8"))
        node = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "calculate_weight"
        )
        scope = dict(
            torch=torch,
            comfy=NS(
                model_management=NS(
                    cast_to_device=lambda value, device, dtype, **_: value.to(
                        device=device, dtype=dtype
                    )
                )
            ),
            weight_adapter=NS(WeightAdapterBase=type("Adapter", (), {})),
        )
        exec(
            compile(
                ast.Module(body=[node], type_ignores=[]), "native model-as-LoRA difference", "exec"
            ),
            scope,
        )
        source = self.files.source_model_weights["model"]
        before = source.clone()
        baseline = torch.full_like(source, 0.4)
        result = scope["calculate_weight"](
            [(0.25, ("model_as_lora", (source,)), 1.0, None, None)],
            baseline.clone(),
            "model",
            original_weights={"model": [(baseline, None)]},
        )
        self.assertTrue(torch.allclose(result, torch.full_like(result, 0.8)))
        self.assertTrue(torch.equal(source, before))
        self.assertTrue(torch.equal(baseline, torch.full_like(baseline, 0.4)))

    def test_scheduled_clip_capture_keeps_extra_sources(self):
        values = dict(
            lora_hook_mode="keyframes",
            lora_hook_schedule_clip=True,
            lora_hook_clip_strength=0,
            lora_hook_sources=json.dumps(
                [dict(type="lora", name="schedule.safetensors", clip_strength=-1)]
            ),
        )
        captured = self.capture(
            gligen_model="layout.pt",
            **{key: value for key, value in values.items() if key != "lora_hook_mode"},
        )
        self.assertTrue(captured[lora_hooks.KEY].settings()["lora_hook_schedule_clip"])
        self.assertEqual(len(captured[lora_hooks.KEY].sources), 2)

    def test_bounded_sources_and_float_values_reject_unsafe_or_inert_requests(self):
        for values in (
            dict(lora_hook_sources="{}"),
            dict(lora_hook_sources=json.dumps([dict(type="lora", name="owned.pt")] * 8)),
            dict(lora_hook_sources='[{"type":"lora","name":"../outside.pt"}]'),
            dict(lora_hook_sources='[{"type":"unknown","name":"owned.pt"}]'),
            dict(lora_hook_sources='[{"type":"lora","name":"owned.pt","unknown":1}]'),
            dict(lora_hook_strengths="[]"),
            dict(lora_hook_strengths="[true]"),
            dict(lora_hook_strengths="[NaN]"),
            dict(lora_hook_strengths="[21]"),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.capture(**values)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            self.capture(lora_hook_model_strength=0, lora_hook_clip_strength=0)

    def test_card_source_copy_preserves_original_cards_and_order_and_saved_values_are_json_only(
        self,
    ):
        cards = [("one.png", "0.75 - detail.safetensors"), ("two.png", "-0.5 - other.sft")]
        before = deepcopy(cards)
        text = lora_hook_sources.selected_sources(cards)
        self.assertEqual(cards, before)
        rows = json.loads(text)
        self.assertEqual([row["name"] for row in rows], ["detail.safetensors", "other.sft"])
        self.assertEqual([row["model_strength"] for row in rows], [0.75, -0.5])
        saved = lora_hooks.replay_values(
            dict(lora_hook_mode="off", lora_hook_model="", lora_hook_sources=text)
        )
        self.assertEqual(saved["lora_hook_mode"], "off")
        self.assertEqual(json.loads(saved["lora_hook_sources"]), rows)
        exported = render_values(dict(saved, prompt="literal", _lora_hook_plan=object()))
        self.assertNotIn(lora_hooks.KEY, exported)
        json.dumps(exported)

    def test_typed_public_api_captures_checkpoint_and_multiple_native_sources(self):
        api = api_fixture.NativeInpaintApiTests()
        api.setUp()
        self.addCleanup(api.doCleanups)
        state = sys.modules["ruinedfooocus.app.state"]
        state.path_manager.get_model_folders = self.files.manager.get_model_folders
        row = dict(
            type="checkpoint",
            name="blend.safetensors",
            model_strength=-0.25,
            clip_strength=0.5,
            mode="floats",
            strengths=[0, 1, 0],
        )
        payload = dict(
            prompt="literal",
            size="512x512",
            lora_hook_mode="keyframes",
            lora_hook_model="schedule.safetensors",
            lora_hook_sources=json.dumps([row]),
        )
        request = ImageRequest(**payload)
        self.assertEqual(request.lora_hook_sources, payload["lora_hook_sources"])
        response = api.client.post("/images/generations", json=payload)
        self.assertEqual(response.status_code, 200, response.text)
        captured = api.prepared[-1]
        self.assertEqual(len(captured[lora_hooks.KEY].sources), 2)
        self.assertEqual(
            [source.category for source in captured[lora_hooks.KEY].sources],
            ["loras", "checkpoints"],
        )
        self.assertEqual(
            len(
                [
                    item
                    for item in captured[assets.KEY].artifacts
                    if item.role.startswith("lora-hook")
                ]
            ),
            2,
        )


if __name__ == "__main__":
    unittest.main()
