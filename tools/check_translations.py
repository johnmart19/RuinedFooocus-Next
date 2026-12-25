"""Validate static UI extraction and shipped catalogues without loading the app.

Run ``venv/Scripts/python tools/check_translations.py``. --extract adds new English
messages; it never changes existing IDs or overwrites translated strings.
"""

import argparse
import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ruinedfooocus.core.translation_manager import TranslationManager, read_json


def localized_files():
    """Non-UI modules with server text or static properties marked for translation."""
    return sorted(
        path
        for path in (ROOT / "ruinedfooocus").rglob("*.py")
        if "vendor" not in path.parts
        and re.search(r"\b(?:localize|translate_ui)\s*\(", path.read_text(encoding="utf-8-sig"))
    )


def localize_nodes(tree):
    for call in ast.walk(tree):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id in ("localize", "translate_ui")
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, str)
        ):
            yield call.args[0]


def schema_nodes(tree):
    """Presentation columns of declarative controls; keys/defaults stay opaque."""
    for node in ast.walk(tree):
        rows, columns = None, ()
        # Category labels/reasons reach localize() through variables; extract their
        # presentation fields without importing caches.
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "Category"
        ):
            for index in (1, 4):
                if (
                    index < len(node.args)
                    and isinstance(node.args[index], ast.Constant)
                    and isinstance(node.args[index].value, str)
                ):
                    yield node.args[index]
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "ADVANCED_CONTROLS"
            for target in node.targets
        ):
            rows = node.value
            columns = (1, 2)
        elif (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Tuple)
            and isinstance(node.iter, (ast.Tuple, ast.List))
        ):
            rows = node.iter
            columns = tuple(
                i
                for i, name in enumerate(node.target.elts)
                if isinstance(name, ast.Name) and name.id in ("label", "info", "help_text")
            )
        if isinstance(rows, (ast.Tuple, ast.List)):
            for row in rows.elts:
                if isinstance(row, (ast.Tuple, ast.List)):
                    for index in columns:
                        if (
                            index < len(row.elts)
                            and isinstance(row.elts[index], ast.Constant)
                            and isinstance(row.elts[index].value, str)
                        ):
                            yield row.elts[index]


def messages():
    """English texts of the Python code that pages show; each must be registered."""
    schema_files = [
        ROOT / "ruinedfooocus/core/settings_schema.py",
        ROOT / "ruinedfooocus/backends/comfy/image_compute.py",
        ROOT / "ruinedfooocus/core/cache_maintenance.py",
    ]
    for path in schema_files:
        for node in schema_nodes(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if re.search(r"[a-zA-Z]", node.value):
                yield "settings", node.value, str(path.relative_to(ROOT)), node.lineno
    for path in localized_files():
        feature = path.parent.name if path.parent.parent.name == "features" else "shell"
        for node in localize_nodes(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if re.search(r"[a-zA-Z]", node.value):
                yield feature, node.value, str(path.relative_to(ROOT)), node.lineno


# t("..."), also when Prettier wraps the call or the text is a plain `template`.
FRONTEND_TEXT = re.compile(r'\bt\(\s*(?:"((?:[^"\\]|\\.)+)"|`([^`$\\]+)`)', re.S)
# UI text that reaches t() through a value: error fallbacks shown in toasts
# (pushToast translates its message), ["key", "Label"] lists and label/hint/title
# properties that components pass to t() or to RfSelect (which translates labels).
# t(condition ? "A" : "B"): both texts.
FRONTEND_TERNARY = re.compile(r'\bt\([^()"]*\?\s*"([^"\\]+)"\s*:\s*"([^"\\]+)"\s*\)')
FRONTEND_VALUES = re.compile(
    r'(?:\.message\s*:\s*|\[\s*"[a-z0-9_:.-]+",\s*|\b(?:label|hint|title)\s*:\s*)"([A-Z][^"\\]*)"'
)


def frontend_messages():
    """English texts the desktop UI shows through t(); each must be registered."""
    for path in sorted((ROOT / "frontend/src").rglob("*.ts*")):
        if "__tests__" in path.parts:
            continue
        source = path.read_text(encoding="utf-8")
        for pattern in (FRONTEND_TEXT, FRONTEND_VALUES, FRONTEND_TERNARY):
            for match in pattern.finditer(source):
                number = source.count("\n", 0, match.start()) + 1
                for text in (group for group in match.groups() if group is not None):
                    text = text.replace('\\"', '"')
                    if re.search(r"[a-zA-Z]", text):
                        yield "desktop", text, str(path.relative_to(ROOT)), number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    root = ROOT / "ruinedfooocus/resources/translations"
    aliases = read_json(root / "legacy-keys.json")
    english = read_json(root / "en.json")
    missing = []
    for feature, text, path, line in [*messages(), *frontend_messages()]:
        if text not in aliases:
            key = feature + "." + (re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "text")
            if key in english and english[key].strip() != text.strip() and args.extract:
                raise ValueError(f"ID collision for {text!r}; choose a stable explicit ID")
            aliases[text] = key
            english.setdefault(key, text)
            missing.append(f"{path}:{line}: {text}")
    if args.extract:
        for name, data in (("en.json", english), ("legacy-keys.json", aliases)):
            (root / name).write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )
    elif missing:
        raise SystemExit("Unregistered UI strings:\n" + "\n".join(missing))
    manager = TranslationManager(legacy_root=root / "no-custom-catalogues")
    if manager.errors:
        raise SystemExit("\n".join(manager.errors))
    for locale, values in manager.translations.items():
        translated = sum(value != english[key] for key, value in values.items() if key in english)
        print(
            f"{locale}: {len(values)} entries, {translated} differ from English; {len(english) - len(values)} missing entries use English"
        )


if __name__ == "__main__":
    main()
