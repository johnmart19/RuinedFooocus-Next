"""Speculative-decoding depth per GPU vendor (Settings > Hardware & Runtime).

How many tokens a drafter or a model's own MTP head guesses per step decides
whether speculation helps: deep drafts pay off where verification is cheap,
short ones where it is not. Defaults are what was measured; every value can be
changed in Settings, and Speculation Off turns it off for every model.

Measured on an RX 7900 XTX with Vulkan, llama.cpp b13559, same 600-token answer:
- Muse Glimmer 1.5 with its DFlash drafter: 98 tok/s drafting 3, 80 at 4 and 7,
  61 at 15, 47 without (Unsloth also drafts 3 on ROCm and Vulkan).
- Qwen4-35B-A3B with its MTP head: 190-196 tok/s drafting 2, 132 without.
NVIDIA keeps the publisher's block_size - 1 for drafters (not measured here).
"""

# 0 for "drafter": the drafter's own block_size - 1 (the publisher's depth).
DEFAULT_PROFILES = {
    "amd": {"drafter": 3, "mtp": 2},
    "nvidia": {"drafter": 0, "mtp": 2},
    "intel": {"drafter": 3, "mtp": 2},
    "apple": {"drafter": 3, "mtp": 2},
    "cpu": {"drafter": 3, "mtp": 2},
}
VENDORS = tuple(DEFAULT_PROFILES)
LIMITS = {"drafter": (0, 32), "mtp": (1, 8)}


def validate_profiles(value):
    """The saved per-vendor table, checked: unknown vendors and keys are refused."""
    if not isinstance(value, dict):
        raise ValueError("llm_spec_profiles: a table of GPU vendors.")
    result = {}
    for vendor, row in value.items():
        if vendor not in VENDORS or not isinstance(row, dict):
            raise ValueError(f"llm_spec_profiles: unknown GPU vendor {vendor!r}.")
        clean = {}
        for key, number in row.items():
            low, high = LIMITS.get(key, (None, None))
            if low is None or isinstance(number, bool) or not isinstance(number, int):
                raise ValueError(f"llm_spec_profiles.{vendor}.{key}: a whole number.")
            if not low <= number <= high:
                raise ValueError(f"llm_spec_profiles.{vendor}.{key}: {low} to {high}.")
            clean[key] = number
        result[vendor] = clean
    return result


def profile(settings, vendor):
    """{"drafter": n, "mtp": n} for a vendor: the saved row over the default."""
    saved = settings.get("llm_spec_profiles") if isinstance(settings, dict) else None
    row = (saved or {}).get(vendor) if isinstance(saved, dict) else None
    return {**DEFAULT_PROFILES.get(vendor, DEFAULT_PROFILES["cpu"]), **(row or {})}


def runtime_vendor(backend, system=None):
    """The GPU vendor llama.cpp runs on for a backend: CUDA, ROCm and SYCL name it;
    Vulkan and Auto run on the first discrete GPU, else the integrated one."""
    import platform

    system = system or platform.system()
    backend = str(backend or "Auto")
    if backend == "CPU":
        return "cpu"
    if backend.startswith("CUDA"):
        return "nvidia"
    if backend.startswith("ROCm"):
        return "amd"
    if backend.startswith("SYCL"):
        return "intel"
    if system == "Darwin":
        return "apple"
    try:
        from ruinedfooocus.packaging.hardware_inventory import detect_gpus

        gpus = [gpu for gpu in detect_gpus() if gpu.get("vendor") in VENDORS]
    except Exception:
        gpus = []
    discrete = [gpu for gpu in gpus if not gpu.get("integrated")]
    chosen = (discrete or gpus or [{"vendor": "cpu"}])[0]
    return chosen["vendor"]
