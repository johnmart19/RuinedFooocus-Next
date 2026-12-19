"""Template media is found through the templates package's own manifest API."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.backends.comfy import template_package


class TemplatePackageTests(unittest.TestCase):
    def core(self, root: Path):
        files = {"one-2.webp": root / "b" / "one-2.webp", "one-1.webp": root / "a" / "one-1.webp"}
        for path in files.values():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")
        core = ModuleType("comfyui_workflow_templates_core")
        assets = [SimpleNamespace(filename=name) for name in [*files, "one.json", "one-1.mp3"]]
        core.get_template_entry = lambda tid: (
            SimpleNamespace(assets=assets) if tid == "one" else None
        )

        def asset_path(tid, name):
            if name not in files:
                raise FileNotFoundError(name)
            return str(files[name])

        core.get_asset_path = asset_path
        core.iter_assets = lambda: iter((name, str(path)) for name, path in files.items())
        return core

    def test_assets_come_from_the_manifest_first_numbered_first(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.dict(sys.modules, {"comfyui_workflow_templates_core": self.core(root)}):
                template_package.media_roots.cache_clear()
                found = template_package.template_assets("one", ".webp")
                self.assertEqual([path.name for path in found], ["one-1.webp", "one-2.webp"])
                self.assertEqual(template_package.template_assets("one", ".mp3"), [])
                self.assertEqual(template_package.template_assets("other", ".webp"), [])
                self.assertEqual({path.name for path in template_package.media_roots()}, {"a", "b"})
            template_package.media_roots.cache_clear()

    def test_without_the_package_nothing_is_found(self):
        with patch.dict(sys.modules, {"comfyui_workflow_templates_core": None}):
            template_package.media_roots.cache_clear()
            self.assertEqual(template_package.template_assets("one", ".webp"), [])
            self.assertEqual(template_package.media_roots(), ())
        template_package.media_roots.cache_clear()


if __name__ == "__main__":
    unittest.main()
