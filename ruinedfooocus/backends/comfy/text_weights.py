"""Whether a ComfyUI model's text encoder reads "(text:1.5)" prompt weights.

CLIP and T5 tokenizers parse the syntax into per-token weights. Most chat-model
encoders (Qwen-Image, Z-Image, Krea 2, Flux 2/3, Ideogram, MiniMax, ...) are built
with ``disable_weights=True`` and pass the brackets and numbers to the model as
literal text. ComfyUI is asked directly, so a new model class is covered as soon
as the pinned ComfyUI knows it:

1. build the class's tokenizer and compare "a (cat:1.5)" with "a cat": no extra
   tokens in any encoder stream mean the syntax is parsed;
2. when the tokenizer needs files from the model itself, follow its source:
   only ``sd1_clip.SDTokenizer`` parses weights, wrappers pass the text to the
   tokenizers they name, and ``disable_weights=True`` turns parsing off;
3. otherwise unknown (None): the prompt is passed unchanged.
"""

from __future__ import annotations

import functools
from collections import Counter
import inspect
import logging
import re
import sys

_DISABLED = re.compile(r"disable_weights\s*=\s*True")
# A tokenizer class named in source: tokenizer=LensGptOssTokenizer, sd1_clip.SDTokenizer(...)
_NAMED_TOKENIZER = re.compile(r"\b((?:\w+\.)?\w*Tokenizer\w*)\b")
_PROBE = "a (cat:1.5)"
_PLAIN = "a cat"
_LITERAL_EXTRA = 3


def _stream_ids(tokens) -> dict:
    """Token ids per encoder stream ({"l": [...], "qwen25_7b": [...]}), weights dropped."""

    def collect(value, found):
        if isinstance(value, tuple) and len(value) >= 2 and isinstance(value[0], int):
            found.append(value[0])
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item, found)
        return found

    if not isinstance(tokens, dict):
        tokens = {"": tokens}
    return {
        key: ids
        for key, value in tokens.items()
        if isinstance(value, (list, tuple)) and (ids := collect(value, []))
    }


def _reads(tokenizer) -> bool:
    """The syntax is parsed: "a (cat:1.5)" gives no encoder stream tokens that
    "a cat" lacks. One stream that keeps the brackets as text (Kandinsky 5's Qwen beside
    its CLIP-L) makes the prompt literal; a stream that parses the syntax but does
    not apply the weight (Anima's Qwen beside its T5) is fine."""
    weighted = _stream_ids(tokenizer.tokenize_with_weights(_PROBE))
    plain = _stream_ids(tokenizer.tokenize_with_weights(_PLAIN))
    if not weighted or weighted.keys() != plain.keys():
        return False
    # Parsing splits "a " from "cat", which a BPE tokenizer may encode one token
    # differently; brackets, colon and number kept as text add at least three.
    # Counted as tokens the plain prompt lacks, so padding (at the end, or in the
    # middle as LongCat's template does) cancels out.
    return all(
        sum((Counter(weighted[key]) - Counter(plain[key])).values()) < _LITERAL_EXTRA
        for key in weighted
    )


def _source(obj) -> str:
    try:
        return inspect.getsource(obj)
    except (OSError, TypeError):
        return ""


def _resolve(name: str, klass):
    """A class named in ``klass``'s source: "X" from its module, "mod.X" through it."""
    module = sys.modules.get(klass.__module__)
    value = module
    for part in name.split("."):
        value = getattr(value, part, None)
        if value is None:
            return None
    return value if isinstance(value, type) else None


def _named_classes(klass, source: str) -> list[type]:
    found = []
    for name in dict.fromkeys(_NAMED_TOKENIZER.findall(source)):
        value = _resolve(name, klass)
        if value is not None and value is not klass and "tokenize_with_weights" in dir(value):
            found.append(value)
    return found


def _parses(klass, depth=0) -> bool | None:
    """Whether ``klass.tokenize_with_weights`` parses weights, read from ComfyUI's
    source: only ``sd1_clip.SDTokenizer`` parses them; a wrapper passes the text to
    the tokenizers it names; ``disable_weights=True`` anywhere on the way, or a
    method that builds its tokens itself, takes the syntax literally."""
    if depth > 6:
        return None
    sd1 = sys.modules.get("comfy.sd1_clip")
    owner = next((k for k in klass.__mro__ if "tokenize_with_weights" in k.__dict__), None)
    if owner is None:
        return None
    chain = klass.__mro__[: klass.__mro__.index(owner) + 1]
    sources = "\n".join(_source(k) for k in chain if sd1 is None or k.__module__ != sd1.__name__)
    if _DISABLED.search(sources):
        return False
    if sd1 is not None and owner is getattr(sd1, "SDTokenizer", None):
        return True
    method = _source(owner.__dict__["tokenize_with_weights"])
    wrapper = sd1 is not None and owner is getattr(sd1, "SD1Tokenizer", None)
    if not wrapper and "super().tokenize_with_weights" in method:
        base = klass.__mro__[klass.__mro__.index(owner) + 1]
        base_owner = next(k for k in base.__mro__ if "tokenize_with_weights" in k.__dict__)
        if sd1 is None or base_owner is not getattr(sd1, "SD1Tokenizer", None):
            return _parses(base, depth + 1)
        # SAM 3: the base is the wrapper, and the inner tokenizer is named here.
        wrapper = True
    if not wrapper and ".tokenize_with_weights(" not in method:
        return False  # Builds its tokens itself, every one at weight 1.0.
    inner = _named_classes(klass, sources)
    if not inner:
        # SD1Tokenizer's default inner tokenizer is SDTokenizer itself.
        return True if wrapper else None
    answers = {_parses(k, depth + 1) for k in inner}
    return answers.pop() if len(answers) == 1 else (False if False in answers else None)


_NAMED = re.compile(r"comfy\.text_encoders\.(\w+)\.(\w*Tokenizer\w*)")


def _named_tokenizers_agree(config) -> bool | None:
    """A class that picks its tokenizer from the encoder's weights (Flux 2: Klein
    4B, Klein 8B or Mistral) names the candidates in ``clip_target``: the answer
    when they all agree, None otherwise."""
    import importlib

    try:
        source = inspect.getsource(config.clip_target)
    except (OSError, TypeError):
        return None
    answers = set()
    for module_name, class_name in set(_NAMED.findall(source)):
        try:
            module = importlib.import_module(f"comfy.text_encoders.{module_name}")
            reads = _parses(getattr(module, class_name))
        except Exception:
            return None
        if reads is None:
            return None
        answers.add(reads)
    return answers.pop() if len(answers) == 1 else None


@functools.lru_cache(maxsize=None)
def honours_weights(native_class: str | None) -> bool | None:
    """True when ``native_class`` (a ``comfy.supported_models`` class name, as the
    template map records it) reads prompt weights, False when its encoder takes
    them literally, None when ComfyUI cannot tell without the model's files."""
    if not native_class:
        return None
    try:
        import comfy.supported_models as supported
    except Exception:  # ComfyUI not importable here (CPU tests, early start-up).
        return None
    config = getattr(supported, native_class, None)
    if config is None:
        return None
    try:
        instance = config.__new__(config)
        instance.unet_config, instance.unet_extra_config, instance.sampling_settings = {}, {}, {}
        target = config.clip_target(instance, {})
        tokenizer_class = target.tokenizer
    except Exception:  # Chosen from the encoder's weights: ask every candidate.
        return _named_tokenizers_agree(config)
    try:
        tokenizer = tokenizer_class(embedding_directory=None, tokenizer_data={})
        return _reads(tokenizer)
    except Exception as error:  # Needs the encoder's own tokenizer files.
        logging.debug(
            "[Prompt] %s tokenizer not built (%s); reading its source", native_class, error
        )
    return _parses(tokenizer_class)
