"""Exercise the pipeline router without importing or executing native factories."""

import ast
import builtins
from pathlib import Path
from types import SimpleNamespace


_SOURCE = Path(__file__).resolve().parents[1] / "ruinedfooocus/features/generation/pipelines.py"


def pipeline_update(scope):
    """Bind the real router and use inert factories from the test namespace."""

    def import_factory(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name.startswith("ruinedfooocus.features.") and len(fromlist or ()) == 1:
            member = fromlist[0]
            if member.endswith("_pipeline") and member in scope:
                return SimpleNamespace(**{member: scope[member]})
            module = name.rsplit(".", 1)[-1]
            if member == "pipeline" and module in scope:
                return scope[module]
        return builtins.__import__(name, globals, locals, fromlist, level)

    scope["__builtins__"] = dict(vars(builtins), __import__=import_factory)
    names = {"_native_image_pipeline", "_select_image_pipeline", "update"}
    if "selected_pipeline" not in scope:
        names.add("selected_pipeline")
    tree = ast.parse(_SOURCE.read_text(encoding="utf-8"))
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(_SOURCE), "exec"), scope)
    return scope["update"]
