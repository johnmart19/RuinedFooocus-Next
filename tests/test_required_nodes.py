"""Every ComfyUI node RF's template graph edits insert is a required snapshot schema."""

import ast
import re
import unittest
from pathlib import Path

from ruinedfooocus.backends.comfy.required_nodes import GRAPH_EDIT_NODES

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "ruinedfooocus/features/generation/comfy_templates.py"
# Graphs RF builds whole: the Editor's GPU mesh tools.
GRAPHS = ROOT / "ruinedfooocus/features/generation/mesh_tools_pipeline.py"
RF_NODES = {"RFAMDFSRUpscale", "RFBlockMappedLora"}  # RF's own nodes, registered by rf_nodes.py


def inserted_nodes():
    """Node names comfy_templates writes into a graph."""
    names = _class_types(GRAPHS)
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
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
    names.update(_class_types(SOURCE))
    source = SOURCE.read_text(encoding="utf-8")
    names.update(re.findall(r'"(CreateHook\w+|CombineHooks\d)"', source))
    names.update(re.findall(r'"(ModelSampling\w+)"', source))
    return names


def _class_types(path):
    """Every ``"class_type": "Node"`` a module writes, and every node it adds with
    ``_node(prompt, key, "Node", ...)``."""
    source = path.read_text(encoding="utf-8")
    return set(re.findall(r'"class_type":\s*"(\w+)"', source)) | set(
        re.findall(r'_node\(\s*prompt,\s*[^,]+,\s*"(\w+)"', source)
    )


class RequiredNodeTests(unittest.TestCase):
    def test_graph_edit_nodes_are_listed(self):
        missing = inserted_nodes() - GRAPH_EDIT_NODES - RF_NODES
        self.assertFalse(missing, f"add to required_nodes.GRAPH_EDIT_NODES: {sorted(missing)}")

    def test_update_import_check_covers_builtin_nodes(self):
        from ruinedfooocus.packaging.native_sources import required_builtin_nodes

        checked = set(required_builtin_nodes())
        self.assertEqual(
            {n for n in GRAPH_EDIT_NODES if not n.startswith("RF")} - checked,
            {"UnetLoaderGGUF", "CLIPLoaderGGUF", "VAELoaderGGUF"},
        )
        self.assertIn("KSampler", checked)


if __name__ == "__main__":
    unittest.main()
