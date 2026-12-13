"""Every ComfyUI node RF's template graph edits insert is a required snapshot schema."""

import ast
import json
import re
import unittest
from pathlib import Path

from ruinedfooocus.backends.comfy.required_nodes import GRAPH_EDIT_NODES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "ruinedfooocus/features/generation/comfy_templates.py"
RF_NODES = {"RFAMDFSRUpscale"}  # RF's own nodes, registered by rf_nodes.py


def inserted_nodes():
    """Node names comfy_templates writes into a graph."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=False):
                if (
                    isinstance(key, ast.Constant)
                    and key.value == "class_type"
                    and isinstance(value, ast.Constant)
                    and isinstance(value.value, str)
                ):
                    names.add(value.value)
        # Patch tables and appended (class, inputs) pairs: ("CFGNorm", {...}).
        if (
            isinstance(node, ast.Tuple)
            and len(node.elts) == 2
            and isinstance(node.elts[0], ast.Constant)
            and isinstance(node.elts[0].value, str)
            and isinstance(node.elts[1], ast.Dict)
            and re.fullmatch(r"[A-Z][A-Za-z0-9_]+", node.elts[0].value)
        ):
            names.add(node.elts[0].value)
    source = SOURCE.read_text(encoding="utf-8")
    names.update(re.findall(r'"(CreateHook\w+|CombineHooks\d)"', source))
    names.update(re.findall(r'"(ModelSampling\w+)"', source))
    return names


class RequiredNodeTests(unittest.TestCase):
    def test_graph_edit_nodes_are_listed(self):
        missing = inserted_nodes() - GRAPH_EDIT_NODES - RF_NODES
        self.assertFalse(missing, f"add to required_nodes.GRAPH_EDIT_NODES: {sorted(missing)}")

    def test_bundled_snapshot_requires_them(self):
        snapshot = json.loads(
            (ROOT / "ruinedfooocus/features/models/native_snapshot.json").read_text(
                encoding="utf-8"
            )
        )
        required = set(snapshot["manifest"]["required_contracts"]["schemas"])
        self.assertFalse(
            GRAPH_EDIT_NODES - required,
            "regenerate the bundled snapshot (docs/integrations/native-image-snapshot.md)",
        )


if __name__ == "__main__":
    unittest.main()
