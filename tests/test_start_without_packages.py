"""With the venv folder deleted, RF starts with a few bootstrap packages and must get as far as
installing the rest. Saved settings are read before that, so their checks may not need more."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]

START = """
import importlib.abc, json, os, sys

allowed = set(sys.stdlib_module_names) | {"ruinedfooocus", "version", "_cffi_backend"}
allowed |= set(json.loads(sys.argv[1]))


class OnlyBootstrap(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] not in allowed:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


sys.meta_path.insert(0, OnlyBootstrap())
saved = json.loads(sys.argv[2])
sys.argv = ["entry_with_update.py"]
source = open("ruinedfooocus/app/bootstrap.py", encoding="utf-8").read()
before_install, found, _ = source.partition("\\nprepare_environment(skip_install)\\n")
assert found, "the package installation has another name now"
names = {"__name__": "rf_start", "__file__": os.path.abspath("ruinedfooocus/app/bootstrap.py")}
exec(compile(before_install, "bootstrap.py", "exec"), names)

from ruinedfooocus.core.settings_schema import validate_known

validate_known(saved)
print("READY TO INSTALL")
"""


class StartWithoutPackagesTests(unittest.TestCase):
    def test_saved_settings_are_read_before_the_packages_are_there(self):
        from ruinedfooocus.features.image_editing import krea_style, lora_hooks
        from ruinedfooocus.features.image_editing import native_control_recipes as recipes
        from ruinedfooocus.features.image_processing import wevisone
        from ruinedfooocus.features.image_processing.depth_utilities import FACE_OUTPUT_DEFAULTS
        from ruinedfooocus.features.image_processing.still_image_utilities import ADJUSTMENTS

        saved = {
            key: value
            for feature in (recipes, krea_style, lora_hooks, wevisone, *ADJUSTMENTS)
            for key, value in feature.DEFAULTS.items()
        } | dict(FACE_OUTPUT_DEFAULTS)
        self.assertIn("control_recipe", saved)
        locked = (ROOT / "requirements_versions.txt").read_text(encoding="utf-8")
        packages = re.findall(r"^([A-Za-z0-9_.-]+)==", locked, re.M)
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [
                    *(sys.executable, "-c", textwrap.dedent(START)),
                    *(json.dumps(packages), json.dumps(saved)),
                ],
                cwd=ROOT,
                env={**os.environ, "RF_DATA_DIR": folder, "PYTHONPATH": str(ROOT)},
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        self.assertIn("READY TO INSTALL", result.stdout, result.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
