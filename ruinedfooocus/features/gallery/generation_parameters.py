"""Read A1111-style generation text into saved-setup metadata.

Civitai, Forge, A1111 and many ComfyUI exports write one "parameters" text:
prompt lines, an optional "Negative prompt:" block, then one settings line that
starts with "Steps:". Only the fields this app can reproduce are kept; the rest
(hires fix, ADetailer, "Global Seed" and similar) are ignored.
"""

import re

# key: value pairs of the settings line; a value may be quoted and contain commas.
_PAIR = re.compile(r'\s*([A-Za-z][\w \-/.()]*?):\s*("(?:\\.|[^\\"])*"|[^,]*)(?:,|$)')
_SETTINGS = re.compile(r"^Steps:\s*\d")
_NEGATIVE = "Negative prompt:"

# A1111 sampler names to native names; a scheduler suffix is read separately.
SAMPLERS = {
    "euler a": "euler_ancestral",
    "euler": "euler",
    "heun": "heun",
    "lms": "lms",
    "ddim": "ddim",
    "ddpm": "ddpm",
    "dpm2": "dpm_2",
    "dpm2 a": "dpm_2_ancestral",
    "dpm fast": "dpm_fast",
    "dpm adaptive": "dpm_adaptive",
    "dpm++ 2s a": "dpmpp_2s_ancestral",
    "dpm++ sde": "dpmpp_sde",
    "dpm++ 2m": "dpmpp_2m",
    "dpm++ 2m sde": "dpmpp_2m_sde",
    "dpm++ 3m sde": "dpmpp_3m_sde",
    "unipc": "uni_pc",
    "uni pc": "uni_pc",
    "lcm": "lcm",
    "restart": "restart",
}
SCHEDULERS = {
    "karras": "karras",
    "exponential": "exponential",
    "sgm uniform": "sgm_uniform",
    "simple": "simple",
    "normal": "normal",
    "beta": "beta",
    "beta57": "beta57",
    "ddim": "ddim_uniform",
    "linear quadratic": "linear_quadratic",
    "kl optimal": "kl_optimal",
}


def is_generation_text(value):
    return isinstance(value, str) and any(
        _SETTINGS.match(line.strip()) for line in value.strip().splitlines()[-3:]
    )


def _number(value, kind):
    try:
        number = kind(value)
    except (TypeError, ValueError):
        return None
    return number


def _sampler(value):
    """Native sampler and an optional scheduler from names such as "DPM++ 2M Karras"."""
    name = re.sub(r"\s+", " ", value.strip().lower())
    for scheduler in sorted(SCHEDULERS, key=len, reverse=True):
        if name.endswith(" " + scheduler) and name[: -len(scheduler) - 1] in SAMPLERS:
            return SAMPLERS[name[: -len(scheduler) - 1]], SCHEDULERS[scheduler]
    native = name.replace(" ", "_").replace("+", "p")
    return SAMPLERS.get(name, native), None


def parse_generation_text(text):
    """Saved-setup metadata from A1111-style text, or None when it is not that format."""
    if not is_generation_text(text):
        return None
    lines = text.strip().splitlines()
    index = max(i for i, line in enumerate(lines) if _SETTINGS.match(line.strip()))
    body, settings = lines[:index], " ".join(line.strip() for line in lines[index:])
    negative_at = next(
        (i for i, line in enumerate(body) if line.lstrip().startswith(_NEGATIVE)), None
    )
    if negative_at is None:
        prompt, negative = "\n".join(body), ""
    else:
        prompt = "\n".join(body[:negative_at])
        negative = "\n".join(body[negative_at:]).lstrip()[len(_NEGATIVE) :]
    pairs = {}
    for key, value in _PAIR.findall(settings):
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] == '"':
            value = value[1:-1].replace('\\"', '"')
        pairs[key.strip().lower()] = value
    data = {"prompt": prompt.strip(), "negative": negative.strip()}
    for key, target, kind in (
        ("steps", "steps", int),
        ("cfg scale", "cfg", float),
        ("seed", "seed", int),
        ("clip skip", "clip_skip", int),
    ):
        number = _number(pairs.get(key), kind)
        if number is not None:
            data[target] = number
    size = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", pairs.get("size", ""))
    if size:
        data["width"], data["height"] = int(size[1]), int(size[2])
    scheduler = None
    if pairs.get("sampler"):
        data["sampler_name"], scheduler = _sampler(pairs["sampler"])
    schedule = re.sub(r"\s+", " ", pairs.get("schedule type", "").strip().lower())
    if schedule in SCHEDULERS:
        scheduler = SCHEDULERS[schedule]
    # "Automatic" or no schedule: ComfyUI's KSampler default.
    data["scheduler"] = scheduler or "normal"
    if pairs.get("model"):
        data["base_model_name"] = pairs["model"]
    if re.fullmatch(r"[0-9a-fA-F]{10}|[0-9a-fA-F]{64}", pairs.get("model hash", "")):
        data["base_model_hash"] = pairs["model hash"].lower()
    return data
