"""Regenerate resources/comfy_template_classes.json for the installed template data.

Run ``venv/Scripts/python tools/update_template_classes.py`` after a ComfyUI or
template-package update. It reads each open-source image template's model file
header from Hugging Face (range requests, no weights) and classifies it with the
pinned ComfyUI's detector; ComfyUI is imported on the CPU.
"""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
    sys.argv = [sys.argv[0], "--cpu"]
    sys.path.insert(0, str(ROOT / "repositories" / "ComfyUI"))
    import comfy.cli_args

    comfy.cli_args.args.cpu = True
    import nodes  # noqa: F401  ComfyUI's model classes register on import.

    from ruinedfooocus.backends.comfy import template_classes, workflow_templates

    destination = template_classes.regenerate(
        workflow_templates.templates_root(), template_classes.bundled_path()
    )
    print(destination)


if __name__ == "__main__":
    main()
