"""DynamicVRAM loading keeps never-loaded Linear weights runnable."""

import ast
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from ruinedfooocus.backends.comfy.missing_weights import (
    install_missing_linear_weights,
    oriented_missing_weight,
)

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(os.environ.get("RF_TEST_COMFY_SOURCE", ROOT / "repositories/ComfyUI"))


def upstream_ops():
    """The pinned upstream class, without importing Comfy's device initialization."""
    source = UPSTREAM / "comfy/ops.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "disable_weight_init"
    )
    memory = SimpleNamespace(aimdo_enabled=False)
    namespace = {
        "torch": torch,
        "comfy": SimpleNamespace(memory_management=memory),
        "CastWeightBiasOp": type("CastWeightBiasOp", (), {}),
    }
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
    module = ModuleType("comfy.ops")
    module.disable_weight_init = namespace["disable_weight_init"]
    package = ModuleType("comfy")
    package.ops = module
    return module, memory, {"comfy": package, "comfy.ops": module}


class MissingLinearWeightTests(unittest.TestCase):
    def setUp(self):
        self.ops, self.memory, modules = upstream_ops()
        self.linear = self.ops.disable_weight_init.Linear
        scope = patch.dict(sys.modules, modules)
        scope.start()
        self.addCleanup(scope.stop)

    def load(self, state, *, in_features=3, out_features=5, dynamic=True):
        self.memory.aimdo_enabled = dynamic
        layer = self.linear(in_features, out_features)
        missing = []
        layer._load_from_state_dict(state, "", {}, True, missing, [], [])
        return layer, missing

    def test_pinned_lazy_loader_still_transposes_a_missing_weight(self):
        """Remove this patch once upstream allocates (out_features, in_features)."""
        layer, missing = self.load({})
        self.assertEqual(missing, ["weight", "bias"])
        self.assertEqual(tuple(layer.weight.shape), (3, 5))

    def test_missing_weight_runs_as_zero_linear(self):
        install_missing_linear_weights()
        layer, missing = self.load({})
        self.assertEqual(missing, ["weight", "bias"])
        self.assertEqual(tuple(layer.weight.shape), (5, 3))
        self.assertFalse(layer.weight.requires_grad)
        output = torch.nn.functional.linear(torch.ones(2, 3), layer.weight, layer.bias)
        self.assertTrue(torch.equal(output, torch.zeros(2, 5)))

    def test_loaded_weights_are_untouched(self):
        install_missing_linear_weights()
        weight, bias = torch.arange(15.0).reshape(5, 3), torch.arange(5.0)
        layer, missing = self.load({"weight": weight, "bias": bias})
        self.assertEqual(missing, [])
        self.assertTrue(torch.equal(layer.weight, weight))
        self.assertTrue(torch.equal(layer.bias, bias))

    def test_square_and_legacy_layers_keep_native_behaviour(self):
        install_missing_linear_weights()
        square, _ = self.load({}, in_features=4, out_features=4)
        self.assertEqual(tuple(square.weight.shape), (4, 4))
        legacy, _ = self.load({}, dynamic=False)
        self.assertEqual(tuple(legacy.weight.shape), (5, 3))

    def test_install_is_idempotent(self):
        install_missing_linear_weights()
        first = self.linear.__dict__["_load_from_state_dict"]
        install_missing_linear_weights()
        self.assertIs(self.linear.__dict__["_load_from_state_dict"], first)
        self.assertTrue(oriented_missing_weight(first)._ruinedfooocus_oriented)


if __name__ == "__main__":
    unittest.main()
