"""Every import of an RF module or name resolves, including imports inside functions."""

import ast
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def _module_path(name):
    path = ROOT.joinpath(*name.split("."))
    for candidate in (path.with_suffix(".py"), path / "__init__.py"):
        if candidate.is_file():
            return candidate
    return path if path.is_dir() else None


_CACHE = {}


def _names(path, cache=_CACHE):
    if path not in cache:
        if path.is_dir():
            names = {child.stem for child in path.iterdir()}
        else:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            names = set()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    names.update(
                        n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)
                    )
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    names.update((a.asname or a.name).split(".")[0] for a in node.names)
                elif isinstance(node, (ast.If, ast.Try)):
                    for inner in ast.walk(node):
                        if isinstance(inner, (ast.FunctionDef, ast.ClassDef)):
                            names.add(inner.name)
                        elif isinstance(inner, (ast.Import, ast.ImportFrom)):
                            names.update((a.asname or a.name).split(".")[0] for a in inner.names)
                        elif isinstance(inner, ast.Assign):
                            names.update(
                                n.id
                                for t in inner.targets
                                for n in ast.walk(t)
                                if isinstance(n, ast.Name)
                            )
            if path.name == "__init__.py":
                names |= {child.stem for child in path.parent.iterdir()}
        cache[path] = names
    return cache[path]


class ImportTests(unittest.TestCase):
    def test_rf_imports_resolve(self):
        problems = []
        files = [
            *ROOT.joinpath("ruinedfooocus").rglob("*.py"),
            *ROOT.joinpath("tests").glob("*.py"),
        ]
        for file in files:
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                where = f"{file.relative_to(ROOT)}:{getattr(node, 'lineno', 0)}"
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                    "ruinedfooocus"
                ):
                    path = _module_path(node.module)
                    if path is None:
                        problems.append(f"{where} {node.module}")
                        continue
                    for alias in node.names:
                        if (
                            alias.name != "*"
                            and alias.name not in _names(path)
                            and _module_path(f"{node.module}.{alias.name}") is None
                        ):
                            problems.append(f"{where} {node.module}.{alias.name}")
                elif isinstance(node, ast.Import):
                    problems += [
                        f"{where} {a.name}"
                        for a in node.names
                        if a.name.startswith("ruinedfooocus") and _module_path(a.name) is None
                    ]
        self.assertEqual(problems, [])


if __name__ == "__main__":
    unittest.main()
