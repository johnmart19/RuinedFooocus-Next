"""Which llama.cpp build Automatic takes."""


def preferred_backend(system, choice="Auto", *, gpu=True):
    """Prefer Vulkan independently of image Torch; activation must verify devices."""
    if not gpu or choice == "CPU":
        return "CPU"
    if choice == "Auto" and system in ("Windows", "Linux"):
        return "Vulkan"
    return choice
