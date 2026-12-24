"""Speculative-decoding drafters that run beside a chat model in llama.cpp.

A drafter is its own small GGUF; its header decides what it is, never its name:
- DFlash family (DFlash, DFlash-2, DSpark: all report ``dflash``): draft-dflash.
- EAGLE3: draft-eagle3.
- A separate MTP head (Gemma 4's ``gemma4-assistant``, Unsloth's ``mtp-*.gguf``):
  draft-mtp with --model-draft. Qwen4 carries its MTP head inside the model.

A drafter belongs to a model by file name (``dflash-<model>.gguf``, another quant
of the same model) or by the model names in both headers: drafters name their
target in ``general.base_model.0.name`` or ``general.name`` ("Qwen4 35B A3B",
"gpt-oss-20b"), and a fine-tune names the model it came from the same way, so a
base drafter also pairs with an abliterated variant.
"""

import re
from functools import lru_cache
from pathlib import Path
from ruinedfooocus.core.remembered import remembered

# GGUF architecture -> llama.cpp's --spec-type for it. DFlash-2 and DSpark files
# report "dflash" too; draft-dflash picks the right head from the drafter.
SPEC_TYPES = {
    "dflash": "draft-dflash",
    "dflash2": "draft-dflash",
    "dspark": "draft-dflash",
    "eagle3": "draft-eagle3",
}
MTP_SPEC = "draft-mtp"
PREFIXES = tuple(f"{name}-" for name in (*SPEC_TYPES, "mtp"))
# Auto's order when a model has several drafters. Measured on an RX 7900 XTX:
# a model's own MTP head beat a DFlash drafter (Qwen4: 190 against 93-140 tok/s);
# separate MTP heads, DFlash and EAGLE3: backends/llama/speculation.py.
PREFERENCE = (MTP_SPEC, "draft-dflash", "draft-eagle3")
DRAFT_TOKENS = 15  # The most a drafter is asked for (Muse's DFlash-2: block 16 - 1).
# A quantization at the end of a GGUF name: Q4_K_M, UD-Q3_K_XL, IQ4_XS, Q8_0, BF16...
_QUANT = re.compile(r"[-_.](?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|BF16|F16|F32|MXFP4(?:_MOE)?)$", re.I)
_NAME_KEYS = {
    "general.architecture",
    "general.name",
    "general.basename",
    "general.base_model.0.name",
}


@remembered("names")
def _names(path, signature):
    from ruinedfooocus.features.models.gguf_metadata import read_scalar_strings

    return read_scalar_strings(path, _NAME_KEYS, max_string_bytes=1024)


@lru_cache(maxsize=512)
def _header(path, signature):
    try:
        return _names(path, signature)
    except (OSError, ValueError):
        return {}


def _strings(path):
    path = Path(path)
    try:
        stat = path.stat()
    except OSError:
        return {}
    if path.suffix.lower() != ".gguf":
        return {}
    return _header(str(path), (stat.st_size, stat.st_mtime_ns))


def spec_type(path):
    """llama.cpp's --spec-type for a drafter GGUF, else None (not a drafter)."""
    architecture = _strings(path).get("general.architecture", "")
    if architecture in SPEC_TYPES:
        return SPEC_TYPES[architecture]
    # A separate MTP head: its own architecture ("gemma4-assistant") with NextN layers.
    if architecture.endswith("-assistant") or (
        Path(path).name.lower().startswith("mtp-")
        and _model_numbers(path, "nextn_predict_layers").get("nextn_predict_layers", 0) > 0
    ):
        return MTP_SPEC
    return None


def drafter_architecture(path):
    """The drafter architecture of a GGUF file, else None (kept for the model list)."""
    return _strings(path).get("general.architecture") if spec_type(path) else None


def is_drafter_name(name):
    return Path(str(name)).name.lower().startswith(PREFIXES)


def base_name(name):
    """A GGUF's model name without its split part and quantization:
    "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf" -> "Qwen4-35B-A3B"."""
    from ruinedfooocus.features.chat import gguf_split

    name = Path(str(name)).name
    found = gguf_split.part(name)
    stem = found[0] if found else Path(name).stem
    return _QUANT.sub("", stem)


def _normal(text):
    """Comparable model name: "Qwen4 35B A3B" and "Qwen4-35B-A3B" are the same."""
    text = re.sub(r"(?i)[-_ ]?(instruct|it|chat)$", "", str(text or "").strip())
    return re.sub(r"[^a-z0-9.]", "", text.casefold())


def _up_to_size(text):
    """A name cut after its size ("Gemma4-26B-A4B-QAT-Uncensored-HauhauCS" ->
    "Gemma4-26B-A4B"): an abliterated or other fine-tune of the same model keeps the
    base model's tokenizer and layout, so its drafters still work (Find fastest
    measures how well)."""
    match = re.match(r"(?i)^(.*?\d+(?:\.\d+)?b(?:[-_ ]?a\d+(?:\.\d+)?b)?)(?=$|[-_ .])", text)
    return match.group(1) if match else None


def _model_names(path):
    """Names a model answers to: its own, cut after its size, and for a fine-tune
    its base model's (header: base model, or base name plus size label)."""
    strings = _strings(path)
    own = base_name(Path(path).name)
    texts = [own, _up_to_size(own)]
    for key in ("general.name", "general.basename", "general.base_model.0.name"):
        if strings.get(key):
            texts += [strings[key], _up_to_size(strings[key])]
    if strings.get("general.basename") and strings.get("general.size_label"):
        texts.append(f"{strings['general.basename']}-{strings['general.size_label']}")
    names = {_normal(text) for text in texts if text}
    return {name for name in names if len(name) >= 4}


def _drafter_targets(path):
    """Names of the model a drafter is made for: its file name without the drafter
    prefix, and the target its header names."""
    name = Path(path).name
    prefix = next((p for p in PREFIXES if name.lower().startswith(p)), "")
    strings = _strings(path)
    targets = {_normal(base_name(name[len(prefix) :]))} if prefix else set()
    for key in ("general.base_model.0.name", "general.name"):
        if strings.get(key):
            targets.add(_normal(strings[key]))
    # Published names that describe the drafter ("...-it-dflash-Q8_0",
    # "...-speculator.eagle3-Q8_0") still start with the model's name.
    stem = re.split(r"(?i)[-_.](?:dflash2?|dspark|eagle3|speculator|mtp)\b", base_name(name))[0]
    targets.add(_normal(stem))
    return {target for target in targets if len(target) >= 4}


def drafters_for(model, folders=()):
    """Every drafter for a chat model, best first: [(path, spec type), ...]."""
    model = Path(model)
    roots = list(dict.fromkeys([model.parent, *(Path(folder) for folder in folders)]))
    names = _model_names(model)
    found = {}
    for root in roots:
        try:
            files = sorted(root.glob("*.gguf"))
        except OSError:
            continue
        for path in files:
            if path.name == model.name:
                continue
            kind = spec_type(path)
            if not kind:
                continue
            exact = path.name.lower().endswith("-" + model.name.lower())
            if exact or names & _drafter_targets(path):
                found[path.resolve()] = (0 if exact else 1, PREFERENCE.index(kind), kind)
    ranked = sorted(found.items(), key=lambda item: (item[1][0], item[1][1], item[0].name))
    return [(path, kind) for path, (_, _, kind) in ranked]


def drafter_for(model, folders=(), choice=None):
    """(drafter path, spec type) for a chat model, or None. ``choice`` is the user's
    pick for this model: a drafter's file name, or "None" for no drafter."""
    if choice == "None":
        return None
    found = drafters_for(model, folders)
    if choice and choice != "Auto":
        found = [item for item in found if item[0].name == choice] or found
    elif is_moe(model):
        # Auto on a MoE model: only an MTP head. A separate drafter sped up code but
        # slowed the prose Chat mostly writes (prompts, reviews) on every MoE model
        # measured (RX 7900 XTX, depth 3): gpt-oss-20b DFlash 156-163 vs 194-200
        # tok/s, Inkling-2-Mini DSpark 68-70 vs 76-77, Gemma 4 26B-A4B DFlash and
        # EAGLE3 121-146 vs 139-144. On dense models it pays: Qwen3.8-27B DFlash2
        # 63-110 vs 42, Muse Glimmer DFlash 98 vs 47. Find fastest measures it anyway.
        found = [item for item in found if item[1] == MTP_SPEC]
    return found[0] if found else None


def is_moe(model):
    """True for a mixture-of-experts model (its header counts experts)."""
    return _model_numbers(model, "expert_count").get("expert_count", 0) > 1


def _model_numbers(path, *suffixes):
    """{suffix: value} of ``<architecture>.<suffix>`` keys in a GGUF header."""
    try:
        stat = Path(path).stat()
    except OSError:
        return {}
    return dict(_cached_numbers(str(path), (stat.st_size, stat.st_mtime_ns), suffixes))


@lru_cache(maxsize=512)
def _cached_numbers(path, signature, suffixes):
    try:
        return tuple(tuple(item) for item in _numbers(path, signature, suffixes))
    except (OSError, ValueError):
        return ()


@remembered("numbers")
def _numbers(path, signature, suffixes):
    from ruinedfooocus.features.models.gguf_metadata import (
        read_scalar_numbers,
        read_scalar_strings,
    )

    architecture = read_scalar_strings(path, {"general.architecture"}).get("general.architecture")
    if not architecture:
        return []
    found = read_scalar_numbers(path, [f"{architecture}.{suffix}" for suffix in suffixes])
    return [[key.removeprefix(f"{architecture}."), value] for key, value in found.items()]


def built_in_mtp(model):
    """True for a model with its own multi-token prediction head (Qwen4's NextN)."""
    if spec_type(model):  # A separate MTP head is a drafter, not a chat model.
        return False
    return _model_numbers(model, "nextn_predict_layers").get("nextn_predict_layers", 0) > 0


def split_choice(choice):
    """("Built-in", 3) from "Built-in@3": Find fastest saves the depth that won with
    the drafter; (choice, None) without one."""
    name, _, depth = str(choice or "Auto").partition("@")
    return name, int(depth) if depth.isdigit() and 0 < int(depth) <= 32 else None


def drafter_choice(settings, model):
    """The user's drafter for this model in Settings: a file name, "None" or "Auto"."""
    choices = (settings or {}).get("llm_drafter_choice")
    if not isinstance(choices, dict):
        return "Auto"
    return choices.get(Path(str(model)).name, "Auto")


def ngram_arguments(settings):
    """N-gram self-speculation drafts from text already in the context: no model."""
    if (settings or {}).get("llm_ngram_speculation") != "On":
        return []
    return [
        "--spec-ngram-mod-n-match",
        "24",
        "--spec-ngram-mod-n-min",
        "48",
        "--spec-ngram-mod-n-max",
        "64",
    ]


def drafter_arguments(model, *, gpu, folders=(), backend=None, settings=None):
    """llama-server arguments for speculative decoding: the model's own MTP head when
    it has one (llama.cpp skips that head unless asked), else its drafter (the user's
    pick, else the best match), plus n-gram self-speculation when it is on. Depths
    come from Settings per GPU vendor; Speculation Off turns all of it off."""
    from ruinedfooocus.backends.llama.speculation import profile, runtime_vendor

    settings = settings or {}
    if settings.get("llm_speculation") == "Off":
        return []
    depths = profile(settings, runtime_vendor(backend) if gpu else "cpu")
    ngram = ngram_arguments(settings)
    kinds, arguments = [], []
    choice, depth = split_choice(drafter_choice(settings, model))
    if built_in_mtp(model) and choice in ("Auto", "Built-in"):
        # A separate drafter of the same model (Unsloth's DFlash for Qwen4) is slower
        # than the built-in head: 190-196 against 93-140 tok/s, RX 7900 XTX.
        kinds.append(MTP_SPEC)
        arguments += ["--spec-draft-n-max", str(depth or depths["mtp"])]
    else:
        found = drafter_for(model, folders, None if choice == "Built-in" else choice)
        if found is not None:
            path, kind = found
            if kind == MTP_SPEC:
                tokens = depths["mtp"]
            else:
                # A DFlash drafter predicts at most block_size - 1 tokens per step.
                block = _model_numbers(path, "block_size").get("block_size")
                limit = block - 1 if block and block > 1 else DRAFT_TOKENS
                tokens = min(depths["drafter"] or DRAFT_TOKENS, limit)
            if depth:
                tokens = depth
            kinds.append(kind)
            arguments += [
                "--model-draft",
                str(path),
                "--spec-draft-n-max",
                str(tokens),
                "--spec-draft-ngl",
                "999" if gpu else "0",
            ]
    if ngram:
        kinds.append("ngram-mod")
        arguments += ngram
    if not kinds:
        return []
    return ["--spec-type", ",".join(kinds), *arguments]


def lookup_table_arguments(model):
    """Keep an n-gram lookup table (Qwen4's "engram", ~11.5 GB in its own split part)
    in system RAM: only the core weights belong in VRAM."""
    if _model_numbers(model, "ple.layers"):
        return ["-ot", "per_layer_token_embd=CPU"]
    return []
