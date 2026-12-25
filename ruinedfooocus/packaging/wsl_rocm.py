"""Opting in to AMD's ROCm 10.2 technical preview under WSL, once.

ROCm on WSL is AMD's preview (it can fail on Ryzen APUs), so the first install
asks before choosing it; without a yes RF runs on the CPU. Any of these counts as yes: --rocm10 or
TORCH_PLATFORM=rocm10.2 (a ROCm backend picked in Settings sets it), an earlier yes
(remembered in the data folder), or answering the launcher's question in a
terminal. Later starts keep the installed ROCm, or a no, without asking again.
"""

import os
import sys

MARKER = "rocm-wsl-preview-accepted"
DECLINED = "rocm-wsl-preview-declined"

QUESTION = (
    "\nAMD ROCm 10.2 under WSL is AMD's technical preview. AMD lists RX 7000 and 9000 GPUs;\n"
    "RF also tries it on RX 5000 and 6000 and uses the CPU if it does not work.\n"
    "AMD reports that Ryzen APUs can fail under WSL with it (run those natively).\n"
    "Install ROCm for your GPU now? [y/N] "
)

REFUSED = (
    "ROCm under WSL was not chosen. To use your AMD GPU, start once with "
    "./RuinedFooocus.sh --rocm10"
)


def accepted(args, *, marker, environ=os.environ, ask=None, interactive=None):
    """Whether ROCm may be installed under WSL; remembers the answer given in a terminal."""
    if getattr(args, "rocm10", False):
        return True
    if getattr(args, "_user_torch_platform", None) == "rocm10.2":
        return True
    if environ.get("TORCH_PLATFORM") == "rocm10.2":
        return True
    if marker.exists():
        return True
    declined = marker.with_name(DECLINED)
    if declined.exists():
        return False
    if interactive is None:
        interactive = sys.stdin is not None and sys.stdin.isatty()
    if not interactive:
        return False
    answer = (ask or input)(QUESTION).strip().lower()
    yes = answer in ("y", "yes")
    marker.parent.mkdir(parents=True, exist_ok=True)
    (marker if yes else declined).touch()
    return yes
