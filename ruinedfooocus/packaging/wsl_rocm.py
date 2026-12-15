"""Opting in to AMD's ROCm 10.2 technical preview under WSL, once.

ROCm on WSL is AMD's preview (it can fail on Ryzen APUs), so the first install
asks before choosing it. Any of these counts as yes: --rocm10 or
TORCH_PLATFORM=rocm10.2 (a ROCm backend picked in Settings sets it), an earlier yes
(remembered in the data folder), or answering the launcher's question in a
terminal. Later starts keep the installed ROCm without asking.
"""

import os
import sys

MARKER = "rocm-wsl-preview-accepted"

QUESTION = (
    "\nAMD ROCm 10.2 under WSL is AMD's technical preview. It runs RX 5000 to 9000 GPUs;\n"
    "AMD reports that Ryzen APUs can fail under WSL with it (run those natively).\n"
    "Install ROCm for your GPU now? [y/N] "
)

REFUSED = (
    "ROCm under WSL was not chosen, so the GPU runtime was not installed. To use your AMD "
    "GPU, start ./RuinedFooocus.sh in a terminal and answer y, or start once with "
    "./RuinedFooocus.sh --rocm10. To run on the CPU instead, start with --cpu."
)


def accepted(args, *, marker, environ=os.environ, ask=None, interactive=None):
    """Whether ROCm may be installed under WSL; remembers a yes given in a terminal."""
    if getattr(args, "rocm10", False):
        return True
    if getattr(args, "_user_torch_platform", None) == "rocm10.2":
        return True
    if environ.get("TORCH_PLATFORM") == "rocm10.2":
        return True
    if marker.exists():
        return True
    if interactive is None:
        interactive = sys.stdin is not None and sys.stdin.isatty()
    if not interactive:
        return False
    answer = (ask or input)(QUESTION).strip().lower()
    if answer not in ("y", "yes"):
        return False
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()
    return True
