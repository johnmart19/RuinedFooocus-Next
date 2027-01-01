"""Create's image generation through official ComfyUI templates.

The template is chosen by ComfyUI's own model class of the selected file (read from
its tensor header) and the class of each template's model file
(`backends/comfy/template_classes.py`), so new ComfyUI models need no RF names. The
template runs as ComfyUI ships it: RF fills in prompts, seed, size, sampling values
and model files, adds LoRAs as standard LoRA nodes, and hands the graph to ComfyUI's
executor. A request no template can run is refused with the reason.
"""

from concurrent.futures import TimeoutError  # Python 3.10 has another one of its own.
from contextlib import contextmanager
from dataclasses import replace
from functools import cache, lru_cache, wraps
import copy
import json
import logging
import math
import time
import re
import sys
from pathlib import Path

import numpy as np

from ruinedfooocus.core.remembered import remembered
from ruinedfooocus.backends.comfy import workflow_runner, workflow_templates as wt
from ruinedfooocus.features.image_processing import turnaround

MODEL_LOADERS = {
    "UNETLoader": "diffusion_models",
    "UnetLoaderGGUF": "diffusion_models",
    "CheckpointLoaderSimple": "checkpoints",
    # Hunyuan3D 2.1 and Stable Video Diffusion: the model with its own CLIP vision.
    "ImageOnlyCheckpointLoader": "checkpoints",
}
TEXT_WIDGETS = ("text", "prompt", "negative_prompt")
# Names template authors give a promoted subgraph input that carries the prompt.
PROMPT_INPUTS = ("prompt", "positive_prompt", "text")
# ComfyUI class whose official template is the plain checkpoint graph (checkpoint ->
# text encode -> KSampler -> VAE decode). A single-file checkpoint whose own class has
# no official template (SD 1.5, SD 2.0, SSD-1B, ...) runs this graph.
BASIC_GRAPH_CLASS = "SDXL"


_failed = [0]


def _could_not_tell():
    """An answer given without a workflow being read. Before ComfyUI's nodes are there it is
    no answer to keep (``_kept``): a video model stayed "not runnable" until a restart."""
    if not workflow_runner.nodes_ready():
        _failed[0] += 1


def _kept(function):
    """``functools.cache`` for answers read from the workflows, except those of a call in
    which one could not be read yet."""
    answers = {}

    @wraps(function)
    def answer(*args, **named):
        key = (args, tuple(sorted(named.items())))
        if key in answers:
            return answers[key]
        before = _failed[0]
        value = function(*args, **named)
        if _failed[0] == before:
            answers[key] = value
        return value

    answer.cache_clear = answers.clear
    return answer


@lru_cache(maxsize=1)
def template_index():
    """{template id: index entry} for open-source image templates ComfyUI ships, then
    RF's own templates (`wt.rf_templates_root`) for classes without an official one."""
    entries = {}
    for root, owned in wt.template_roots():
        if not (root / "index.json").is_file():
            continue
        for category in json.loads((root / "index.json").read_text(encoding="utf-8")):
            for entry in category.get("templates", []):
                name = entry.get("name")
                if owned and (not str(name).startswith(wt.RF_PREFIX) or name in entries):
                    continue
                if (
                    entry.get("mediaType") in ("image", "audio")
                    and "API" not in (entry.get("tags") or [])
                    and entry.get("openSource") is not False
                ):
                    entries[name] = dict(entry, category=category.get("title"), rf=owned)
    return entries


def template_document(template_id) -> dict:
    """A template's saved workflow (official or RF's own); OSError when there is none."""
    path = wt.template_file(template_id)
    if path is None:
        raise FileNotFoundError(f"no template {template_id}")
    return json.loads(path.read_text(encoding="utf-8"))


@cache
def text_to_image(template_id):
    """Create runs templates ComfyUI tags Text to Image that load no input image."""
    if "Text to Image" not in (template_index().get(template_id, {}).get("tags") or []):
        return False
    try:
        document = template_document(template_id)
    except (OSError, ValueError):
        return False
    return not any(
        node.get("type") in ("LoadImage", "LoadImageMask") for node in _doc_nodes(document)
    )


# Kinds of result Create runs, decided from ComfyUI save nodes (``wt.output_kind``).
RUNNABLE_KINDS = ("image", "video", "audio", "3d")
# Loaders of inputs the user supplies (image, video, audio, 3D model).
INPUT_LOADERS = (
    "LoadImage",
    "LoadImageMask",
    "LoadVideo",
    "LoadAudio",
    "Load3D",
    "Load3DAdvanced",
)
# ComfyUI's 3D model loaders; both read model_file from the input/3d folder.
MODEL_3D_LOADERS = ("Load3D", "Load3DAdvanced")
# Request keys: the kind of result the chosen template makes, and staged input media.
MEDIA_KEY = "comfy_media"
MEDIA_IMAGE_KEY = "_comfy_media_image"
MEDIA_END_IMAGE_KEY = "_comfy_media_end_image"
MEDIA_VIDEO_KEY = "_comfy_media_video"
MEDIA_AUDIO_KEY = "_comfy_media_audio"
MEDIA_MODEL_KEY = "_comfy_media_model"
# Request keys for the user's input video, audio and 3D model files.
MEDIA_PATH_KEYS = ("media_video_path", "media_audio_path", "media_model_path")
# Request keys for a video's length (frames), frame rate, and an audio clip's duration.
LENGTH_KEY = "video_length"
FRAME_RATE_KEY = "video_frame_rate"
AUDIO_DURATION_KEY = "audio_duration"


def _node_class(class_type):
    try:
        import nodes

        return nodes.NODE_CLASS_MAPPINGS.get(class_type)
    except ImportError:
        return None


def output_kinds(prompt, outputs) -> list:
    """The kind (image, video, audio, 3d) of each result node."""
    return [
        wt.output_kind(prompt[key]["class_type"], _node_class(prompt[key]["class_type"])) or "image"
        for key in outputs
    ]


@cache
def template_kind(template_id, with_image=False):
    """What the template makes: image, video, audio or 3d, read from its save node."""
    kind, error = _kind_or_error(template_id, with_image)
    if kind is None:
        raise wt.TemplateError(error)
    return kind


@remembered("kind or error")
def _kind_or_error(template_id, with_image):
    """(kind, None) or (None, why): a workflow that writes only text is known for good.
    Not kept, it loaded all of ComfyUI's nodes before the first page of every start."""
    try:
        return [_template_kind(template_id, with_image), None]
    except wt.TemplateError as error:
        return [None, str(error)]


def _template_kind(template_id, with_image):
    flow = workflow(template_id, with_image)
    media = [
        kind
        for kind in output_kinds(flow.prompt, result_outputs(flow.prompt, flow.outputs))
        if kind != "image"
    ]
    return media[0] if media else "image"


@remembered("input loaders")
def _loaders_or_error(template_id, with_image):
    try:
        return [_find_input_loaders(template_id, with_image), None]
    except wt.TemplateError as error:
        return [None, str(error)]


def _input_loaders(template_id, with_image=False):
    found, error = _loaders_or_error(template_id, with_image)
    if found is None:
        raise wt.TemplateError(error)
    return list(found)


def _find_input_loaders(template_id, with_image):
    """The user-input loaders (LoadImage, LoadVideo...) the template's run graph keeps."""
    flow = workflow(template_id, with_image)
    prompt = wt.prune(flow.prompt, result_outputs(flow.prompt, flow.outputs))
    return sorted(
        node["class_type"] for node in prompt.values() if node["class_type"] in INPUT_LOADERS
    )


# The input a start or an end picture goes to, as ComfyUI's nodes name it.
_FRAME_INPUT = re.compile(r"^(?:clip_vision_)?(start|first|end|last)(?:_(?:image|frame))?$")


def _frame_side(prompt, loader):
    """Whether a picture is the "first" or the "last" of a video, from where it goes: an
    input that says so, a guide at frame 0 or -1 (LTX), or its place in the batch of
    frames that a video starts and ends with (VACE). None when nothing says."""
    seen, queue = {loader}, [loader]
    while queue:
        key = queue.pop(0)
        for target, node in prompt.items():
            for name, value in node["inputs"].items():
                if not (isinstance(value, list) and str(value[0]) == key):
                    continue
                if found := _FRAME_INPUT.match(name):
                    return "first" if found[1] in ("start", "first") else "last"
                frame = node["inputs"].get("frame_idx")
                if name == "image" and frame in (0, -1):
                    return "first" if frame == 0 else "last"
                if node["class_type"] == "BatchImagesNode":
                    batch = [item for item in node["inputs"] if item.startswith("images.")]
                    batch.sort(key=lambda item: int(re.sub(r"\D", "", item) or 0))
                    if len(batch) > 1 and name in (batch[0], batch[-1]):
                        return "first" if name == batch[0] else "last"
                if target not in seen:
                    seen.add(target)
                    queue.append(target)
    return None


def _frame_pair(prompt):
    """(first, last): the two picture loaders of a graph that makes a video between them,
    or None for any other graph (references, one picture, six key frames)."""
    loaders = [key for key, node in prompt.items() if node["class_type"] == "LoadImage"]
    if len(loaders) != 2:
        return None
    sides = {_frame_side(prompt, key): key for key in loaders}
    return (sides["first"], sides["last"]) if set(sides) == {"first", "last"} else None


def _frame_loaders(template_id):
    if template_kind(template_id) != "video":
        return None
    flow = workflow(template_id)
    return _frame_pair(wt.prune(flow.prompt, result_outputs(flow.prompt, flow.outputs)))


@_kept
def frame_loaders(template_id):
    """``_frame_pair`` of a video template."""
    try:
        return _frame_loaders(template_id)
    except Exception:  # ComfyUI not loaded or a node missing: not runnable here.
        _could_not_tell()
        return None


def takes_end_image(template_id):
    """Whether a workflow makes a video from its first and its last picture."""
    return bool((media_loader_specs(template_id) or {}).get("end_image"))


@remembered("media")
def _media_loader_specs(template_id):
    try:
        kind = template_kind(template_id)
    except wt.TemplateError:  # It makes text only: known for good, unlike a missing ComfyUI.
        return None
    if kind == "image" or kind not in RUNNABLE_KINDS:
        return None
    loaders = _input_loaders(template_id)
    if set(loaders) - {"LoadImage", "LoadVideo", "LoadAudio"}:
        return None
    images = loaders.count("LoadImage")
    videos = loaders.count("LoadVideo")
    audios = loaders.count("LoadAudio")
    if images > 1 and _shape(template_id)["views"]:
        images = 1
    end_image = images == 2 and _frame_loaders(template_id) is not None
    if end_image:
        images = 1  # The start picture; the end picture is an input of its own.
    if images > 1 or videos > 1 or audios > 1:
        return None
    optional = False
    if not images:
        document = template_document(template_id)
        optional = (
            bool(wt.bypassed(document, "LoadImage"))
            and _input_loaders(template_id, True).count("LoadImage") == 1
        )
    return {
        "kind": kind,
        "images": images,
        "end_image": end_image,
        "optional_image": optional,
        "videos": videos,
        "audios": audios,
    }


@_kept
def media_loader_specs(template_id):
    """Input requirements for a video, audio or 3D template Create can run, else None.

    Supports at most one ``LoadImage`` (or optional bypassed ``LoadImage``), or the first
    and last picture of a video (``end_image``),
    at most one ``LoadVideo``, and at most one ``LoadAudio``. A 3D workflow that loads
    each side of a character takes one picture that shows them all (``_use_views``).
    """
    try:
        return _media_loader_specs(template_id)
    except Exception:  # ComfyUI not loaded or a node missing: not runnable here.
        _could_not_tell()
        return None


@_kept
def media_inputs(template_id):
    """(kind, images, optional image) for a video, audio or 3D template Create can
    run, else None."""
    specs = media_loader_specs(template_id)
    if specs is None:
        return None
    return specs["kind"], specs["images"], specs["optional_image"]


@_kept
def edit_inputs(template_id):
    """What a workflow run as shipped takes and makes, for the Editor: the kind it
    makes and how many images, videos, audio clips and 3D models it loads; None when
    it loads more than one video, audio clip or 3D model (RF passes one of each)."""
    try:
        loaders = _input_loaders(template_id)
        kind = template_kind(template_id)
    except Exception:  # ComfyUI not loaded or a node missing: not runnable here.
        _could_not_tell()
        return None
    counts = {
        "images": loaders.count("LoadImage"),
        "videos": loaders.count("LoadVideo"),
        "audios": loaders.count("LoadAudio"),
        "models": sum(loaders.count(loader) for loader in MODEL_3D_LOADERS),
    }
    if counts["videos"] > 1 or counts["audios"] > 1 or counts["models"] > 1:
        return None
    return {"kind": kind, **counts}


@_kept
def runs_here(template_id):
    """Whether a page of RF can run the workflow. Not one that needs several references for
    a video or two recordings: its files would be downloaded for nothing."""
    from ruinedfooocus.backends.comfy import template_classes

    if safe_template_kind(template_id) in (None, "image"):
        return True  # The Editor takes several pictures.
    if template_classes.load().get(template_id) and media_inputs(template_id) is not None:
        return True
    edit = edit_inputs(template_id)
    sources = [name for name in ("videos", "audios", "models") if edit and edit[name]]
    return len(sources) == 1 and edit["images"] <= 1


def from_prompt(template_id):
    """Whether Create runs the template from a prompt alone (text to image, video or audio)."""
    if text_to_image(template_id):
        return True
    specs = media_loader_specs(template_id)
    return (
        specs is not None and specs["images"] == 0 and specs["videos"] == 0 and specs["audios"] == 0
    )


@remembered("files")
def _files_of(template_id):
    try:
        flow = workflow(template_id)
    except wt.TemplateError:
        return None
    prompt = wt.prune(flow.prompt, flow.outputs)
    return sorted(
        {
            value
            for node in prompt.values()
            for value in node["inputs"].values()
            if isinstance(value, str) and value.endswith(MODEL_FILE_SUFFIXES)
        }
    )


def _loaded_files(template_id):
    """Model files the converted graph loads; optional branches that are off don't count."""
    try:
        files = _files_of(template_id)
        return None if files is None else set(files)
    except Exception:  # ComfyUI not loaded here: the caller counts the listed files.
        _could_not_tell()
        return None


def _rank_template_models(include):
    index = template_index()
    ranked = {}
    for template_id in index:
        if not include(template_id):
            continue
        try:
            loaded, listed = _listed_models(template_id)
        except (OSError, ValueError):
            continue
        files = _loaded_files(template_id) or listed
        # A model starts with one picture; the end picture is an extra.
        rank = (
            takes_end_image(template_id),
            len(files),
            -int(index[template_id].get("usage") or 0),
            template_id,
        )
        for name in loaded:
            if name not in ranked or rank < ranked[name]:
                ranked[name] = rank
    return {name: rank[-1] for name, rank in ranked.items()}


@remembered("listed models")
def _listed_models(template_id):
    """The model files a template names: (those of its main loaders, all of them)."""
    loaded, listed = {}, {}
    for node in _doc_nodes(template_document(template_id)):
        for model in node.get("properties", {}).get("models") or []:
            listed[model.get("name")] = True
            if node.get("type") in MODEL_LOADERS:
                loaded[model.get("name")] = True
    return [list(loaded), list(listed)]


@_kept
def _file_kinds():
    """{model file name: what the most used workflow that ships it makes}."""
    index, best = template_index(), {}
    for template_id, entry in index.items():
        try:
            item = _main_file(template_id)
            kind = template_kind(template_id)
        except Exception:
            _could_not_tell()
            continue
        usage = int(entry.get("usage") or 0)
        if item and usage > best.get(item, (-1, ""))[0]:
            best[item] = (usage, kind)
    return {name: kind for name, (_usage, kind) in best.items()}


@remembered("main file")
def _main_file(template_id):
    """The name of a workflow's main model file, or None."""
    from ruinedfooocus.backends.comfy.template_classes import model_file

    return (model_file(template_document(template_id)) or {}).get("name")


@_kept
def _defaults(kind=None):
    """{model file name: template id} for the default models of templates that run
    from a prompt (text to image, text to video).

    When several templates ship the same file, the plainest one wins (fewest model
    files, so no extra LoRA or ControlNet is downloaded), then the most used.
    """
    return _rank_template_models(
        lambda template_id: (
            from_prompt(template_id) and (kind is None or template_kind(template_id) == kind)
        )
    )


@_kept
def _media_defaults(kind=None):
    """{model file name: template id} for runnable non-image templates that need input media."""
    return _rank_template_models(
        lambda template_id: (
            media_inputs(template_id) is not None
            and template_kind(template_id) != "image"
            and kind in (None, template_kind(template_id))
        )
    )


def _resolve(model):
    """A selected model as a local path: a path, or a checkpoint name RF knows."""
    if not model:
        return None
    path = Path(str(model))
    if path.is_file():
        return path
    try:
        import ruinedfooocus.app.state as shared

        found = shared.models.get_file("checkpoints", str(model))
    except Exception:  # No model list yet (tests, early startup): nothing to resolve.
        return None
    return Path(found) if found else None


@lru_cache(maxsize=256)
@remembered("class")
def _class_of(path, mtime_ns, size):
    from ruinedfooocus.features.models.model_architecture import inspect_tensor_model

    if path.lower().endswith(".gguf"):
        from ruinedfooocus.features.models.gguf_metadata import read_gguf_header

        header, _ = read_gguf_header(path)
    else:
        from ruinedfooocus.features.models.model_identity import cached_safetensors_header

        header = cached_safetensors_header(path)
    return (inspect_tensor_model(header, include_config=True) or {}).get("native_class")


def native_class(model):
    """ComfyUI's supported-model class of a local file, from its header only."""
    path = _resolve(model)
    if path is None:
        return None
    try:
        stat = path.stat()
        return _class_of(str(path), stat.st_mtime_ns, stat.st_size)
    except Exception:  # Unreadable header or ComfyUI not initialised: no class.
        return None


# Words in a model file name that say how it is stored, not which variant it is.
_STORAGE_WORDS = frozenset(
    "safetensors gguf fp8 fp16 bf16 fp32 int8 int4 nf4 mixed scaled convrot e4m3fn e5m2 "
    "fp8mixed fp8scaled q4 q5 q6 q8 k m s 0 1 v1 v2".split()
)
_SIZE = re.compile(r"^\d+(?:\.\d+)?b$")


def _variant_words(name) -> set[str]:
    stem = Path(str(name)).name.lower().removesuffix(".safetensors").removesuffix(".gguf")
    parts = [part for part in re.split(r"[^a-z0-9.]+", stem) if part]
    # "flux-2" and "flux2" name the same family.
    words = set(parts) | {
        a + b for a, b in zip(parts, parts[1:], strict=False) if b.isdigit() and not a.isdigit()
    }
    return {word for word in words if word not in _STORAGE_WORDS}


_VERSION = re.compile(r"([a-z]+)[-_ ]?(\d+\.\d+)")


def _other_version(name, other) -> bool:
    """Whether two files name the same model in different versions (LTX 2.3 and 2.5)."""
    mine, theirs = (dict(_VERSION.findall(Path(str(item)).name.lower())) for item in (name, other))
    return any(theirs.get(family, version) != version for family, version in mine.items())


def closest_variant(candidates, model_name):
    """The templates whose own model file is the same variant as ``model_name``.

    One ComfyUI class can cover several models (Flux 2 dev with Mistral 24B, Klein
    4B and 9B with Qwen3 4B or 8B): their templates differ in text encoder. A
    different size ("4b" against "9b") rules a template out; then the most words
    shared with the file name win (klein, base, dev ...). Without a clear winner all
    candidates stay, for the usual most-used choice."""
    from ruinedfooocus.backends.comfy import template_classes

    candidates = list(candidates)
    if len(candidates) < 2 or not model_name:
        return candidates
    mine = _variant_words(model_name)
    my_sizes = {word for word in mine if _SIZE.match(word)}
    files = template_classes.load()
    scored = []
    for template_id in candidates:
        own = (files.get(template_id) or {}).get("file") or ""
        if _other_version(model_name, own):
            continue
        theirs = _variant_words(own)
        sizes = {word for word in theirs if _SIZE.match(word)}
        if my_sizes and sizes and not my_sizes & sizes:
            continue
        scored.append((len(mine & theirs), template_id))
    if not scored:
        return candidates
    best = max(score for score, _ in scored)
    found = [template_id for score, template_id in scored if score == best]
    if not best:  # The name says nothing.
        return found
    # Many steps for a base model, few for its quick sibling: "base" is said in the name.
    alike = [
        template_id
        for template_id in found
        if ("base" in _variant_words((files.get(template_id) or {}).get("file") or ""))
        == ("base" in mine)
    ]
    return alike or found


def _by_usage(candidates):
    return min(
        candidates,
        key=lambda template_id: (
            -int(template_index().get(template_id, {}).get("usage") or 0),
            template_id,
        ),
    )


@lru_cache(maxsize=1)
def basic_template():
    """The official plain checkpoint graph, from the class map."""
    from ruinedfooocus.backends.comfy import template_classes

    candidates = [
        template_id
        for template_id in template_classes.templates_for(BASIC_GRAPH_CLASS)
        if text_to_image(template_id) and _loader(template_id) == "CheckpointLoaderSimple"
    ]
    return _by_usage(candidates) if candidates else None


@cache
def _loader(template_id):
    from ruinedfooocus.backends.comfy.template_classes import model_file

    try:
        document = template_document(template_id)
    except (OSError, ValueError):
        return None
    return (model_file(document) or {}).get("loader")


def template_for(model):
    """The official template for a model file, chosen by ComfyUI's class of it.

    The template that ships this exact file comes first, then the most used Text to
    Image template of the same ComfyUI class, then, for a single-file checkpoint, the
    plain checkpoint graph.
    """
    from ruinedfooocus.backends.comfy import template_classes

    path = _resolve(model)
    if path is None:
        return None
    match = _defaults().get(path.name)
    kind = _file_kinds().get(path.name) if match else None
    if kind and safe_template_kind(match) not in (None, kind):
        # A video model a picture workflow also uses (MiniMax H3) is a video model.
        match = _defaults(kind).get(path.name) or _media_defaults(kind).get(path.name) or match
    # A file made to start from a picture (Hunyuan Video's i2v) shares its class with models
    # that draw: it ran a text to image workflow.
    video = _VIDEO_TASK.search(path.name)
    if not match and video:
        match = _media_defaults().get(path.name)
    if match:
        return match
    model_class = native_class(path)
    if model_class:
        candidates = [
            template_id
            for template_id in template_classes.templates_for(model_class)
            if text_to_image(template_id) and not video
        ] or [
            template_id
            for template_id in template_classes.templates_for(model_class)
            if from_prompt(template_id) and not (video and text_to_image(template_id))
        ]
        if candidates:
            return _by_usage(closest_variant(candidates, path.name))
    media_match = _media_defaults().get(path.name)
    if media_match:
        return media_match
    if model_class:
        media_candidates = [
            template_id
            for template_id in template_classes.templates_for(model_class)
            if media_inputs(template_id) is not None
        ]
        plain = [item for item in media_candidates if not takes_end_image(item)]
        media_candidates = plain or media_candidates
        if media_candidates:
            return _by_usage(closest_variant(media_candidates, path.name))
    if model_class and _relative(path, "checkpoints") is not None:
        return basic_template()
    return None


def model_kind(model):
    """What Create makes with the model: image, video, audio or 3d."""
    from ruinedfooocus.backends.comfy import template_classes

    try:
        template = template_for(model)
        if name_variant(model):
            # ChronoEdit edits pictures with a Wan video class: its own template says so.
            template = template_classes.template_for_file(Path(str(model)).name) or template
        return template_kind(template) if template else "image"
    except Exception:  # No template data or ComfyUI not initialised.
        return "image"


def media_template_for(model, with_image, with_video=False, with_audio=False, with_end=False):
    """The model's most used media template matching the requested input media.
    ``with_end``: the image is the first picture of the video and there is a last one."""
    from ruinedfooocus.backends.comfy import template_classes

    task = _VIDEO_TASK.search(Path(str(model)).name)
    task = task[0].lower() if task else ""
    if (task == "t2v" and (with_image or with_video)) or (task == "i2v" and not with_image):
        return None  # One class covers both, but the weights do only what their name says.
    default = template_for(model)
    model_class = native_class(model)
    candidates = []

    def brings_another(template_id):
        # A picture given to a text-only model ran the workflow of its picture model, and
        # downloaded that one (16 GB for Hunyuan Video) without a word.
        own = own_model(template_id, model) if template_id != default else None
        return bool(own) and _resolve(own) is None

    for template_id in template_classes.templates_for(model_class) if model_class else (default,):
        found = media_inputs(template_id)
        if found is None:
            continue
        specs = media_loader_specs(template_id)
        has_videos = bool(specs["videos"]) if specs else False
        has_audios = bool(specs["audios"]) if specs else False
        if has_videos != bool(with_video) or has_audios != bool(with_audio):
            continue
        if bool(specs and specs.get("end_image")) != bool(with_end):
            continue
        if with_end and _other_version(
            model, (template_classes.load().get(template_id) or {}).get("file") or ""
        ):
            continue  # An extra input: better none than the workflow of another model.
        fits = (found[1] == 1 or found[2]) if with_image else found[1] == 0
        if fits and not brings_another(template_id):
            candidates.append(template_id)
    if default in candidates:
        return default
    if not candidates:
        return None
    path = _resolve(model)
    return _by_usage(closest_variant(candidates, path.name if path is not None else model))


def media_ways(model) -> list[list[str]]:
    """Every combination of input media ("image", "video", "audio") one of the
    model's runnable templates takes; [] is a prompt alone. A model whose templates
    take an image or a video, but not both, lists them as separate ways."""
    ways = []
    for image in (False, True):
        for video in (False, True):
            for audio in (False, True):
                if media_template_for(model, image, with_video=video, with_audio=audio):
                    ways.append(
                        [
                            name
                            for name, used in (("image", image), ("video", video), ("audio", audio))
                            if used
                        ]
                    )
    if ["image"] not in ways and media_template_for(model, True, with_end=True):
        ways.append(["image"])  # Made for a first and a last picture only.
    return ways


def _requirements(combinations):
    ways = [set(way) for way in combinations]
    if not ways:
        return [], []
    return sorted(set.intersection(*ways)), sorted(set.union(*ways))


def describe_ways(ways) -> str:
    """ "a prompt alone; an image; a video + audio" for messages."""
    return "; ".join(" + ".join(way) if way else "a prompt alone" for way in ways)


@remembered("media fields")
def media_fields(template):
    """Controls of the actual workflow, independent of the model's other routes."""
    flow = workflow(template)
    found = roles(flow)

    def field(role):
        control = found.get(role)
        if control is None or isinstance(control.default, list):
            return None
        _kind, options = wt.widget_schema(
            _node_class(flow.prompt[control.node]["class_type"]), control.widget
        )
        row = {"default": control.default}
        row.update({key: options[key] for key in ("min", "max", "step") if key in options})
        return row

    kind = template_kind(template)
    inputs = set(found)
    if any(n["class_type"] in SEEDED_NODES for n in flow.prompt.values()):
        inputs.add("seed")  # Every stage takes it (_use_seed).
    return {
        "kind": kind,
        "template": template,
        "length": field("length"),
        # A 3D template's frame rate only sets its turntable preview video.
        "frame_rate": field("frame_rate") if kind != "3d" else None,
        "duration": field("duration"),
        # The Create inputs the template takes (positive, negative, width, steps,
        # cfg...): Create hides the rest, such as size for audio and 3D.
        "inputs": sorted(inputs),
    }


def media_settings(model, picked=""):
    """An explicit workflow accepts only its own inputs. Automatic keeps all routes."""
    try:
        if model_kind(model) == "image":
            return None
        fields = media_fields(picked or template_for(model))
    except Exception:  # No template data or ComfyUI not initialised.
        return None
    if picked:
        specs = media_loader_specs(picked)
        if specs is None:
            return None
        needs = [name for name in ("image", "video", "audio") if specs[name + "s"]]
        ways = [needs]
        if specs["optional_image"]:
            ways.append(["image", *needs])
    else:
        ways = media_ways(model)
    needs, accepts = _requirements(ways)
    if picked:
        end_image = needs_end = bool(specs.get("end_image"))
    else:
        end_image = bool(media_template_for(model, True, with_end=True))
        needs_end = end_image and "image" in needs and not media_template_for(model, True)
    return {
        **fields,
        # A second picture the video ends on; whether the model runs only with it.
        "end_image": end_image,
        "needs_end_image": needs_end,
        "from_image": "image" in accepts,
        "from_prompt": [] in ways,
        "from_video": "video" in accepts,
        "from_audio": "audio" in accepts,
        "needs": needs,
        "accepts": accepts,
        "ways": ways,
        # A 3D model built from several sides fails on a picture that shows one.
        "needs_views": takes_views(picked or fields.get("template")),
        # 3D: coloured, detailed models (Pixal3D, TRELLIS.2) before bare shapes.
        "detailed": fields.get("kind") == "3d" and _shape(fields["template"])["detailed"],
        "about": mesh_about(picked or fields["template"]) if fields.get("kind") == "3d" else [],
    }


def template_canvas(template_id):
    """(width, height, frames) of the template's latent canvas; frames is None for an
    image. None when the template has no single canvas or cannot be read."""
    try:
        canvas = _shape(template_id)["canvas"]
    except Exception:
        return None
    return tuple(canvas) if canvas else None


@remembered("shape")
def _shape(template_id):
    """What the pages ask of a converted workflow; none of it needs ComfyUI's nodes again."""
    try:
        flow = workflow(template_id)
    except wt.TemplateError:
        return {"views": False, "detailed": False, "canvas": None}
    classes = {node["class_type"] for node in flow.prompt.values()}
    return {
        "views": not classes.isdisjoint(MULTI_VIEW_NODES),
        "detailed": _makes_detailed_mesh(flow),
        "canvas": _single_canvas(flow),
    }


def _single_canvas(flow):
    sizes = set()
    for node in flow.prompt.values():
        if not _latent(node):
            continue
        width = node["inputs"].get("width")
        height = node["inputs"].get("height")
        if type(width) is not int or type(height) is not int:
            continue
        length = node["inputs"].get("length")
        sizes.add((width, height, length if type(length) is int else None))
    if len(sizes) != 1:
        return None
    return sizes.pop()


def safe_template_kind(template_id):
    try:
        return template_kind(template_id)
    except Exception:
        _could_not_tell()
        return "image"


def mesh_about(template_id):
    """What a 3D workflow gives and needs, in plain words: sentences the pages translate."""
    from ruinedfooocus.features.generation import mesh_head

    try:
        if template_kind(template_id) != "3d":
            return []
        classes = {node["class_type"] for node in workflow(template_id).prompt.values()}
        views = _shape(template_id)["views"]
    except Exception:
        return []
    if any("Splat" in name for name in classes):
        about = [GIVES_DOTS]
    elif mesh_head.applies(template_id):
        about = [GIVES_FACE]
    elif "BakeTextureFromVoxel" in classes:
        about = [GIVES_PAINTED]
    elif "VAEDecodeHunyuan3D" in classes:
        about = [GIVES_SHAPE]
    else:
        return []
    return [*about, NEEDS_VIEWS] if views else about


GIVES_FACE = "A 3D model with colours and a real face, for games, Blender and printing."
GIVES_PAINTED = "A 3D model with colours and fine detail, for games, Blender and printing."
GIVES_SHAPE = "Only the shape, without colours. Good for printing."
GIVES_DOTS = "Made of coloured dots: lifelike from all sides, but not for games or printing."
NEEDS_VIEWS = "Needs one picture that shows several sides."
VIEWS_KEY = "_comfy_character_views"
MULTI_VIEW_NODES = ("Pixal3DMultiViewConditioning", "Hunyuan3Dv2ConditioningMultiView")


def takes_views(template_id):
    """Whether a 3D workflow builds the model from several sides of one character."""
    try:
        return _shape(template_id)["views"]
    except Exception:
        _could_not_tell()
        return False


def _use_views(prompt, name, files):
    """Give a multi-view 3D workflow the four sides RF found in one picture.

    Pixal3D cuts them from a sheet of four equal cells; Hunyuan3D loads a file per side,
    which its sample files name."""
    cells = [node for node in prompt.values() if node["class_type"] == "ImageCropV2"]
    if len(cells) == len(files):
        cells.sort(key=lambda node: node["inputs"]["crop_region"]["x"])
        for index, node in enumerate(cells):
            node["inputs"]["crop_region"] = dict(
                x=turnaround.CELL * index, y=0, width=turnaround.CELL, height=turnaround.CELL
            )
    for node in prompt.values():
        if node["class_type"] == "LoadImage":
            sample = str(node["inputs"].get("image"))
            side = next((view for view in files if f"_{view}_image" in sample), None)
            node["inputs"]["image"] = files[side] if side else name


# The last picture of a video (an image), beside the first in ``input_image``.
END_IMAGE_KEY = "end_image"


def end_image_problem(settings, with_image, with_end):
    """Why a job's first and last picture cannot run with these ``media_settings``."""
    if with_end and not (settings or {}).get("end_image"):
        return "This model or workflow cannot end a video on a chosen image. Remove the end image."
    if with_end and not with_image:
        return "Add a start image: a video cannot be made from its end image alone."
    if with_image and not with_end and (settings or {}).get("needs_end_image"):
        return "This model makes a video between two images: add an end image too."
    return None


def media_image(data):
    """The still image a video starts from (Create's input image), or None."""
    from PIL import Image

    image = data.get("input_image")
    return image if isinstance(image, Image.Image) else None


EDIT_KEY = "_comfy_edit_images"


@_kept
def image_loaders(template_id):
    """The template's active LoadImage nodes in graph order (source first)."""
    try:
        return tuple(_image_loaders(template_id))
    except Exception:  # A template the converter cannot run has no usable inputs.
        _could_not_tell()
        return ()


@remembered("image loaders")
def _image_loaders(template_id):
    try:
        flow = workflow(template_id)
    except wt.TemplateError:
        return ()

    def order(key):
        return tuple(int(part) if part.isdigit() else 0 for part in str(key).split(":"))

    return tuple(
        sorted(
            (key for key, node in flow.prompt.items() if node["class_type"] == "LoadImage"),
            key=order,
        )
    )


def edit_request(data):
    """A plain native image edit Create can hand to an edit template."""
    from ruinedfooocus.features.image_editing import controlnet, guide_handoffs

    kind = str(controlnet.get_settings(data).get("type") or "").strip()
    return (
        kind == "edit"
        and data.get("input_image") is not None
        and not data.get("inpaint_toggle")
        and guide_handoffs.KEY not in data
    )


SOURCE_KEY = "_comfy_source"
# An instruction edit limited to a painted area, or mixed with the original by strength.
LIMITED_EDIT_KEY = "_comfy_limited_edit"
CANVAS_STEP = 16
SEAM_BLUR = 16


def image_request(data):
    """The source an inpaint, outpaint or image-to-image request feeds a template.

    None when ``data`` generates from an empty canvas.
    """
    from ruinedfooocus.features.image_editing import controlnet, guide_handoffs

    if guide_handoffs.KEY in data:
        return None
    if data.get("inpaint_toggle"):
        from ruinedfooocus.features.image_editing.inpaint_utils import (
            load_source,
            outpaint_margins,
            source_and_mask,
        )

        margins = outpaint_margins(data)
        if any(margins):
            image, mask = load_source(data.get("main_view")), None
        else:
            image, mask = source_and_mask(data.get("main_view"), data.get("inpaint_view"))
        return {
            "image": image,
            "mask": mask,
            "denoise": float(data.get("inpaint_denoise", 1.0)),
            "grow": int(data.get("inpaint_mask_grow", 20)),
            "margins": margins,
            "feather": int(data.get("outpaint_feather") or 0),
        }
    settings = controlnet.get_settings(data)
    if settings.get("type") == "img2img" and data.get("input_image") is not None:
        mode = data.get("image_resize_mode", _settings().get("image_resize_mode", "preserve"))
        size = (data.get("width"), data.get("height"))
        return {
            "image": data["input_image"],
            "mask": None,
            "denoise": float(settings.get("denoise", settings.get("strength", 1))),
            "grow": 0,
            "margins": (0, 0, 0, 0),
            "feather": 0,
            "resize": (mode, *size) if mode in ("pad", "crop") and all(size) else None,
        }
    return None


def _aligned(size, margins):
    """The source size and margins rounded so the canvas is a whole number of latents."""
    width, height = (max(CANVAS_STEP, round(v / CANVAS_STEP) * CANVAS_STEP) for v in size)
    left, top, right, bottom = margins
    right += -(width + left + right) % CANVAS_STEP
    bottom += -(height + top + bottom) % CANVAS_STEP
    return (width, height), (left, top, right, bottom)


def _masked(source):
    return source.get("mask") is not None or any(source["margins"])


def _source_nodes(source, load="rf:source"):
    """Nodes giving (pixels, mask) for the staged source; mask is None when unmasked."""
    nodes = {}
    if load == "rf:source":
        nodes[load] = {"class_type": "LoadImage", "inputs": {"image": source["image"]}}
    pixels, mask = [load, 0], None
    if source.get("mask"):
        nodes["rf:mask"] = {
            "class_type": "LoadImageMask",
            "inputs": {"image": source["mask"], "channel": "red"},
        }
        mask = ["rf:mask", 0]
        if source["grow"]:
            nodes["rf:grow"] = {
                "class_type": "GrowMask",
                "inputs": {"mask": mask, "expand": source["grow"], "tapered_corners": True},
            }
            mask = ["rf:grow", 0]
    return nodes, pixels, mask


def _restore_unpainted(prompt, nodes, pixels, mask, whole=None, extended=None):
    """Copy the source back outside the painted area, with a softened seam. ``whole``: the
    picture an enlarged crop came from; the result goes back into it at its own size. ``extended``:
    an outpaint's margins, whose new sides take the picture's tone first."""
    if whole is not None:
        left, top, right, bottom = whole["box"]
        nodes["rf:whole"] = {"class_type": "LoadImage", "inputs": {"image": whole["image"]}}
        nodes["rf:whole-mask"] = {
            "class_type": "LoadImageMask",
            "inputs": {"image": whole["mask"], "channel": "red"},
        }
        for key, node in list(prompt.items()):
            if node["class_type"] in ("SaveImage", "PreviewImage"):
                nodes[f"rf:whole-size:{key}"] = {
                    "class_type": "ImageScale",
                    "inputs": {
                        "image": node["inputs"]["images"],
                        "upscale_method": "lanczos",
                        "width": right - left,
                        "height": bottom - top,
                        "crop": "disabled",
                    },
                }
                if whole.get("strength") is not None:
                    nodes[f"rf:tone:{key}"] = {
                        "class_type": "RFKeepDetail",
                        "inputs": {
                            "image": [f"rf:whole-size:{key}", 0],
                            "original": ["rf:whole", 0],
                            "left": left,
                            "top": top,
                            "strength": whole["strength"],
                            "areas": bool(whole.get("areas")),
                            **({"painted": ["rf:whole-mask", 0]} if whole.get("painted") else {}),
                        },
                    }
                if extended:
                    nodes[f"rf:tone:{key}"] = {
                        "class_type": "RFMatchSides",
                        "inputs": {
                            "image": [f"rf:whole-size:{key}", 0],
                            "original": ["rf:whole", 0],
                            "seam": ["rf:whole-mask", 0],
                            **dict(zip(("left", "top", "right", "bottom"), extended, strict=True)),
                        },
                    }
                nodes[f"rf:composite:{key}"] = {
                    "class_type": "ImageCompositeMasked",
                    "inputs": {
                        "destination": ["rf:whole", 0],
                        "source": [
                            f"rf:tone:{key}"
                            if f"rf:tone:{key}" in nodes
                            else f"rf:whole-size:{key}",
                            0,
                        ],
                        "x": left,
                        "y": top,
                        "resize_source": False,
                        "mask": [f"rf:tone:{key}", 1]
                        if whole.get("painted")
                        else ["rf:whole-mask", 0],
                    },
                }
                node["inputs"]["images"] = [f"rf:composite:{key}", 0]
        return
    nodes["rf:soft-mask"] = {
        "class_type": "ImageBlur",
        "inputs": {"image": mask, "blur_radius": SEAM_BLUR, "sigma": SEAM_BLUR / 2},
    }
    for key, node in list(prompt.items()):
        if node["class_type"] in ("SaveImage", "PreviewImage"):
            nodes[f"rf:composite:{key}"] = {
                "class_type": "ImageCompositeMasked",
                "inputs": {
                    "destination": pixels,
                    "source": node["inputs"]["images"],
                    "x": 0,
                    "y": 0,
                    "resize_source": False,
                    "mask": ["rf:soft-mask", 0],
                },
            }
            node["inputs"]["images"] = [f"rf:composite:{key}", 0]


def _relink(prompt, old, new):
    for node in prompt.values():
        for name, value in node["inputs"].items():
            if value == old:
                node["inputs"][name] = new


def _use_prompt_schedule(prompt, steps=None):
    """``[cat:dog:0.5]`` in a prompt: the text nodes are copied for each part, each part's
    conditioning gets its share of the steps, and the sampler receives them combined.
    Words that never reach a text encoder directly (a prompt an LLM rewrites) are sent as
    they are at the end of the schedule."""
    from ruinedfooocus.features.prompting import prompt_schedule

    # With a second pass the graph has several step counts: the first pass counts.
    steps = sampling_used(prompt).get("steps") or steps or 20
    for key, node in list(prompt.items()):
        for widget, text in list(node["inputs"].items()):
            if not prompt_schedule.scheduled(text):
                continue
            parts = prompt_schedule.segments(text, steps)
            node["inputs"][widget] = parts[-1][2]
            if len(parts) > 1:
                _schedule_from(prompt, key, widget, parts)


# What a language model needs to understand a picture. MiniMax H3's edit gave its prompt
# writer the 16 megapixels meant for the image model: minutes before the first word.
WRITER_MEGAPIXELS = 1.0


def _use_small_writer_pictures(prompt):
    """The nodes that write a prompt from a picture get it at WRITER_MEGAPIXELS."""
    for key, node in list(prompt.items()):
        if not node["class_type"].startswith("TextGenerate"):
            continue
        for name, value in node["inputs"].items():
            if "image" not in name or not isinstance(value, list):
                continue
            scaled = f"rf:writer:{key}:{name}"
            prompt[scaled] = {
                "class_type": "ImageScaleToTotalPixels",
                "inputs": {
                    "image": value,
                    "upscale_method": "area",
                    "megapixels": WRITER_MEGAPIXELS,
                    "resolution_steps": 1,
                },
            }
            node["inputs"][name] = [scaled, 0]


def _drop_spare_references(prompt, loaders):
    """Take the reference pictures of unused inputs out of the graph.

    FLUX.2 Klein's workflow takes two; with one picture the second input got the same one
    again, which doubled the picture cache (2 GB more working memory) for nothing."""
    loaders = set(loaders)
    for key, node in list(prompt.items()):
        if node["class_type"] != "ReferenceLatent" or not isinstance(
            node["inputs"].get("latent"), list
        ):
            continue
        source = str(node["inputs"]["latent"][0])
        pictures = {
            up
            for up in (source, *_upstream(prompt, source))
            if prompt[up]["class_type"] == "LoadImage"
        }
        if pictures and pictures <= loaders:
            _relink(prompt, [key, 0], node["inputs"]["conditioning"])
            prompt.pop(key)


def workload(prompt):
    """What makes a run's steps slow or quick, seeds aside: its numbers and its clips. A longer
    video or a larger batch has slower steps without having slipped into system RAM."""
    return tuple(
        sorted(
            (str(key), name, str(value))
            for key, node in prompt.items()
            for name, value in node["inputs"].items()
            if "seed" not in name
            and (
                isinstance(value, (int, float))
                or (isinstance(value, str) and node["class_type"] in ("LoadVideo", "LoadAudio"))
            )
        )
    )


class StepPace:
    """Notices a run that slipped into system RAM: its steps take many times longer than the
    same steps did before, and the whole PC stutters. ``best`` is kept for the session."""

    best = {}
    # The first step also loads the models: 23 s were too few, and a good run started again.
    SLOWER, AT_LEAST, START = 6, 8.0, 60.0

    def __init__(self, key, clock=time.monotonic):
        self.key, self.clock, self.stage = key, clock, 0
        self.last, self.value, self.slipped = None, 0, False
        self.shared = False

    def begin(self, stage):
        self.stage, self.last, self.value = stage, self.clock(), 0

    def go_on(self):
        """The next step begins now: a paused job waits between two of them, and its pause
        taken for a slow step started the picture again."""
        if self.last is not None:
            self.last = self.clock()

    def step(self, value, total, shared=False):
        """After step ``value`` of ``total``; True once the run has slipped. ``shared``: a
        game has the card too. Such steps are slow by themselves and tell nothing."""
        now, last, first = self.clock(), self.last, value <= 1
        if value <= self.value:
            return self.slipped
        self.last, self.value = now, value
        shared, self.shared = shared or self.shared, shared
        if last is None or shared:
            return self.slipped
        key, took = (*self.key, self.stage, total), now - last
        best = self.best.get(key)
        limit = max(self.AT_LEAST, self.SLOWER * best) + first * self.START if best else None
        if limit is not None and took > limit:
            self.slipped = True
        elif not first:
            self.best[key] = min(took, best or took)
        return self.slipped


def _use_less_memory(prompt):
    """Trade speed for working memory after a run did not fit; False when nothing is left.

    FLUX.2 Klein keeps what it computed for its reference pictures; without that cache each
    step computes it again."""
    caches = [key for key, node in prompt.items() if node["class_type"] == "FluxKVCache"]
    for key in caches:
        _relink(prompt, [key, 0], prompt[key]["inputs"]["model"])
        prompt.pop(key)
    return bool(caches)


# ComfyUI falls back to tiles of 256 pixels, for which AMD's convolutions want 1.7 GB at once:
# more than a 3 GB card has left.
SMALL_TILES = (192, 128)


def _decode_in_small_tiles(prompt, node_type):
    """Smaller tiles after a decode did not fit; False when it was another step or they are
    the smallest. The finished steps stay in ComfyUI's cache: only the decode runs again."""
    if node_type not in ("VAEDecode", "VAEDecodeTiled"):
        return False
    changed = False
    for node in prompt.values():
        if node["class_type"] not in ("VAEDecode", "VAEDecodeTiled"):
            continue
        inputs = node["inputs"]
        now = inputs.get("tile_size", 256) if node["class_type"] == "VAEDecodeTiled" else 256
        size = next((s for s in SMALL_TILES if isinstance(now, int) and s < now), None)
        if size is None:
            continue
        node["class_type"] = "VAEDecodeTiled"
        inputs.update(tile_size=size, overlap=size // 4)
        inputs.setdefault("temporal_size", 64)
        inputs.setdefault("temporal_overlap", 8)
        changed = True
    return changed


def _memory_advice():
    from ruinedfooocus.backends.comfy import vram_budget
    from ruinedfooocus.core.translation_manager import localize

    free = vram_budget.working_memory()
    advice = localize(
        "This needs more graphics memory than is free. Choose a smaller size or a smaller model, "
        "or close programs that use the graphics card."
    )
    if not free:
        return advice
    room = localize("Free for it now: {amount} GB.", None, amount=f"{free / 1024**3:.1f}")
    return f"{advice}\n{room}"


def _schedule_from(prompt, key, widget, parts):
    """Copies the way from a text widget to each text encoder it feeds."""
    paths, encoders = [[key]], []
    while paths:
        path = paths.pop()
        kind = prompt[path[-1]]["class_type"]
        if "TextEncode" in kind:
            encoders.append(path)
        elif "TextGenerate" not in kind and len(path) < 8:
            paths += [
                [*path, other]
                for other, node in prompt.items()
                if other not in path
                and any(
                    isinstance(value, list) and value and value[0] == path[-1]
                    for value in node["inputs"].values()
                )
            ]
    for path in encoders:
        encoder, combined = path[-1], None
        for number, (start, end, words) in enumerate(parts):
            names = {old: f"{old}_rf_part{number}_{encoder}" for old in path}
            for old in path:
                copied = json.loads(json.dumps(prompt[old]))
                for name, value in copied["inputs"].items():
                    if isinstance(value, list) and value and value[0] in names:
                        copied["inputs"][name] = [names[value[0]], *value[1:]]
                prompt[names[old]] = copied
            prompt[names[key]]["inputs"][widget] = words
            ranged = f"_rf_range{number}_{encoder}"
            prompt[ranged] = {
                "class_type": "ConditioningSetTimestepRange",
                "inputs": {"conditioning": [names[encoder], 0], "start": start, "end": end},
            }
            if combined is None:
                combined = [ranged, 0]
                continue
            joined = f"_rf_combined{number}_{encoder}"
            prompt[joined] = {
                "class_type": "ConditioningCombine",
                "inputs": {"conditioning_1": combined, "conditioning_2": [ranged, 0]},
            }
            combined = [joined, 0]
        for other, node in prompt.items():
            if not other.startswith("_rf_range"):
                for name, value in node["inputs"].items():
                    if value == [encoder, 0]:
                        node["inputs"][name] = combined


# Classes without an official inpaint template that inpaint with ComfyUI's standard
# graph inside their own checkpoint template (InpaintModelConditioning, which also
# serves nine-channel inpaint checkpoints).
ENCODED_INPAINT_CLASSES = ("SDXL", "SDXLRefiner")
# Such a checkpoint does not know what lies beside an outpaint's new sides: drawn from pure
# noise they got their own hue and loose strands. This much keeps the extended colours.
PLAIN_OUTPAINT = 0.65
SCENE_OUTPAINT = 0.85  # a mirrored scene has to become a new one


def _use_encoded_inpaint(prompt, source):
    """ComfyUI's standard masked edit in a plain checkpoint template.

    InpaintModelConditioning encodes the source with a noise mask (and gives a
    nine-channel inpaint checkpoint its source/mask concat); differential diffusion
    softens the transition; the source is copied back outside the painted area with
    a softened seam. On SDXL base this drew the requested content where RF's earlier
    grey-fill encode (VAEEncodeForInpaint) did not.
    """
    empty = [key for key, node in prompt.items() if _latent(node)]
    decode = [k for k, n in prompt.items() if n["class_type"] in ("VAEDecode", "VAEDecodeTiled")]
    targets = [
        node
        for node in prompt.values()
        if node["class_type"] in CONDITIONED
        and isinstance(node["inputs"].get("positive"), list)
        and isinstance(node["inputs"].get("negative"), list)
    ]
    if len(empty) != 1 or not decode or not targets:
        raise ValueError("the template has no single empty canvas and conditioning to inpaint")
    vae = prompt[decode[0]]["inputs"]["vae"]
    nodes, pixels, mask = _source_nodes(source)
    nodes["rf:inpaint-condition"] = {
        "class_type": "InpaintModelConditioning",
        "inputs": {
            "positive": targets[0]["inputs"]["positive"],
            "negative": targets[0]["inputs"]["negative"],
            "vae": vae,
            "pixels": pixels,
            "mask": mask,
            "noise_mask": True,
        },
    }
    for node in targets:
        node["inputs"]["positive"] = ["rf:inpaint-condition", 0]
        node["inputs"]["negative"] = ["rf:inpaint-condition", 1]
    _relink(prompt, [empty[0], 0], ["rf:inpaint-condition", 2])
    most = 1.0
    if source.get("extended"):
        most = SCENE_OUTPAINT if source.get("scene") else PLAIN_OUTPAINT
    for node in prompt.values():
        if not isinstance(node["inputs"].get("denoise", []), list):
            node["inputs"]["denoise"] = min(float(source["denoise"]), most)
    _restore_unpainted(prompt, nodes, pixels, mask, source.get("whole"), source.get("extended"))
    prompt.update(nodes)
    _use_guidance(prompt, {"differential_diffusion": True}, None)


def _zoomed(source, image, mask, stage):
    """The staged source of a small painted area: its enlarged crop, and what puts it back."""
    from PIL import Image

    from ruinedfooocus.features.image_editing import inpaint_zoom

    if mask is None or any(source["margins"]):
        return None
    mask = mask.convert("L").resize(image.size)
    box = inpaint_zoom.region(mask, source["grow"], source["denoise"])
    if box is None:
        return None
    size = inpaint_zoom.work_size(box)
    scale = size[0] / (box[2] - box[0])
    return {
        **source,
        "image": stage(image.crop(box).resize(size, Image.Resampling.LANCZOS)),
        "mask": stage(mask.crop(box).resize(size)),
        "grow": round(source["grow"] * scale),
        "size": size,
        "whole": {
            "image": stage(image),
            "mask": stage(inpaint_zoom.seam(mask, box, source["grow"], SEAM_BLUR // 2)),
            "box": box,
        },
    }


def _extended(source, image, margins, stage):
    """The staged source of an outpaint: the picture on its larger canvas, the new sides
    filled with its own blurred edge colours, and a mask that overlaps the picture.

    ComfyUI's padding fills them with gray, which SDXL kept as gray bars; and a seam exactly
    on the old edge stayed visible as a line. The overlap is drawn anew and fades into the
    picture instead."""
    from ruinedfooocus.features.image_editing import inpaint_zoom

    canvas, mask, seam = inpaint_zoom.extend(image, margins, source["feather"])
    return {
        **source,
        "image": stage(canvas),
        "mask": stage(mask),
        "grow": 0,
        "margins": (0, 0, 0, 0),
        "extended": margins,
        "scene": inpaint_zoom.detailed(image, margins),
        "size": canvas.size,
        "whole": {"image": stage(canvas), "mask": stage(seam), "box": (0, 0, *canvas.size)},
    }


def _set_denoise(prompt, nodes, denoise):
    """How much of its input a graph redraws: the samplers' own input, or, for custom
    samplers, the low-noise end of their schedule."""
    if not 0 < denoise <= 1:
        raise ValueError("denoise must be greater than 0 and at most 1")
    settable = [
        node for node in prompt.values() if not isinstance(node["inputs"].get("denoise", []), list)
    ]
    for node in settable:
        node["inputs"]["denoise"] = denoise
    if denoise == 1 or settable:
        return
    split = [
        node
        for node in prompt.values()
        if node["class_type"] in ("SamplerCustom", "SamplerCustomAdvanced")
        and isinstance(node["inputs"].get("sigmas"), list)
    ]
    if not split:
        raise ValueError("the template has no denoise input")
    for index, node in enumerate(split):
        nodes[f"rf:denoise:{index}"] = {
            "class_type": "SplitSigmasDenoise",
            "inputs": {"sigmas": node["inputs"]["sigmas"], "denoise": denoise},
        }
        node["inputs"]["sigmas"] = [f"rf:denoise:{index}", 1]


def _use_inpaint(prompt, source):
    """Bind a masked source into an official inpaint template.

    The template's LoadImage takes the source; its mask (LoadImage alpha or the
    Painter node it draws on) becomes RF's painted mask. A partial repaint starts from
    the picture instead of the template's empty canvas.
    """
    loads = [key for key, node in prompt.items() if node["class_type"] == "LoadImage"]
    if len(loads) != 1:
        raise ValueError("the inpaint template does not take exactly one image")
    load = loads[0]
    prompt[load]["inputs"]["image"] = source["image"]
    nodes, pixels, mask = _source_nodes(source, load)
    painters = [key for key, node in prompt.items() if node["class_type"] == "Painter"]
    for key in painters:
        _relink(prompt, [key, 0], pixels)
        _relink(prompt, [key, 1], mask)
    _relink(prompt, [load, 1], mask)
    for key in painters:
        prompt.pop(key)
    denoise = float(source["denoise"])
    if denoise != 1:
        empty = [key for key, node in prompt.items() if _latent(node)]
        decode = [
            node
            for node in prompt.values()
            if node["class_type"] in ("VAEDecode", "VAEDecodeTiled")
        ]
        if len(empty) == 1 and decode:
            nodes["rf:encode"] = {
                "class_type": "VAEEncode",
                "inputs": {"pixels": pixels, "vae": decode[0]["inputs"]["vae"]},
            }
            nodes["rf:noise-mask"] = {
                "class_type": "SetLatentNoiseMask",
                "inputs": {"samples": ["rf:encode", 0], "mask": mask},
            }
            _relink(prompt, [empty[0], 0], ["rf:noise-mask", 0])
        _set_denoise(prompt, nodes, denoise)
    _restore_unpainted(prompt, nodes, pixels, mask, source.get("whole"), source.get("extended"))
    prompt.update(nodes)


def _use_source(prompt, source):
    """Start the template's sampling from a staged source instead of its empty canvas.

    The generic ComfyUI image-to-image graph: the source is VAE-encoded with the
    template's own VAE and sampled with partial denoise. Masked edits need an
    official inpaint template instead (see ``_use_inpaint``): models not trained
    for inpainting ignore the surrounding image when repainting a masked area.
    """
    if _masked(source):
        raise ValueError("masked edits need the model's official inpaint template")
    empty = [key for key, node in prompt.items() if _latent(node)]
    if len(empty) != 1:
        raise ValueError("the template has no single empty canvas to start from")
    decode = [k for k, n in prompt.items() if n["class_type"] in ("VAEDecode", "VAEDecodeTiled")]
    if not decode:
        raise ValueError("the template has no VAE decode")
    nodes, pixels, _ = _source_nodes(source)
    if source.get("resize"):
        # The requested size, filled and center-cropped or fitted and padded.
        mode, width, height = source["resize"]
        nodes["rf:resize"] = (
            {
                "class_type": "ImageScale",
                "inputs": {
                    "image": pixels,
                    "upscale_method": "lanczos",
                    "width": int(width),
                    "height": int(height),
                    "crop": "center",
                },
            }
            if mode == "crop"
            else {
                "class_type": "ResizeAndPadImage",
                "inputs": {
                    "image": pixels,
                    "target_width": int(width),
                    "target_height": int(height),
                    "padding_color": "black",
                    "interpolation": "lanczos",
                },
            }
        )
        pixels = ["rf:resize", 0]
    nodes["rf:encode"] = {
        "class_type": "VAEEncode",
        "inputs": {"pixels": pixels, "vae": prompt[decode[0]]["inputs"]["vae"]},
    }
    _relink(prompt, [empty[0], 0], ["rf:encode", 0])
    _set_denoise(prompt, nodes, float(source["denoise"]))
    prompt.update(nodes)


SAMPLERS = ("KSampler", "SamplerCustom", "SamplerCustomAdvanced")


# Pixels a model draws in one go before squares and wobbly lines appear: Nova Anime is
# clean at 2048x1536 and broken at 3072x2304. The second pass works in tiles above it.
WHOLE_MEGAPIXELS = 3.3
HIRES_TILE = {"tile": 1152, "overlap": 128, "whole_up_to": WHOLE_MEGAPIXELS}
# Steps a large refinement takes with the workflow's speed LoRA, which needs no CFG: a
# light pass over 4096x3072 is 12 tiles x 4 passes instead of 12 x 2 x 20.
SPEED_STEPS = 4
CODER_TILE = {"tile_size": 1024, "overlap": 128, "temporal_size": 64, "temporal_overlap": 8}


# The most noise such a pass may add to a picture larger than the model draws whole. With
# more, a few-step model paints over the lines: soft, blotchy hair and broken outlines.
LIGHT_NOISE = 0.3


def light_denoise(model_class, denoise):
    """A strength for that pass that adds at most LIGHT_NOISE.

    Flow models shift their schedule towards noise (Anima: 3), so a strength of 0.35 is 62%
    noise there; the limit is set on the noise itself."""
    try:
        import comfy.supported_models
    except ImportError:  # Without ComfyUI nothing is drawn; only the graph is built.
        return min(denoise, LIGHT_NOISE)
    settings = getattr(
        getattr(comfy.supported_models, model_class or "", None), "sampling_settings", {}
    )
    shift = float(settings.get("shift") or 1)
    return min(denoise, LIGHT_NOISE / (shift - (shift - 1) * LIGHT_NOISE))


def speed_lora(template_id):
    """The installed Turbo or Lightning LoRA a workflow brings, or None."""
    import folder_paths

    try:
        nodes = workflow(template_id).prompt.values()
        installed = set(folder_paths.get_filename_list("loras"))
    except Exception as error:  # Only a speed-up: the picture is made without it.
        print(f"No speed LoRA for refining: {error}")
        return None
    names = (node["inputs"].get("lora_name") for node in nodes)
    return next(
        (n for n in names if isinstance(n, str) and FEW_STEPS.search(n) and n in installed), None
    )


def _use_hires(prompt, guidance, seed, size=None, fast=None, model_class=None):
    """Add a second, upscaled sampling pass after the template's final sampler.

    The ComfyUI two-pass graph: the first result is upscaled (in latent space,
    or decoded, run through an upscale model and re-encoded), then a copy of the
    final sampler refines it with the Hires steps, denoise and seed.
    """
    from ruinedfooocus.features.generation import hires_fix

    decodes = [k for k, n in prompt.items() if n["class_type"] in ("VAEDecode", "VAEDecodeTiled")]
    if len(decodes) != 1:
        raise ValueError("the template does not decode exactly one result")
    decode = prompt[decodes[0]]["inputs"]
    final = decode["samples"]
    sampler = prompt.get(str(final[0]))
    if sampler is None or sampler["class_type"] not in SAMPLERS:
        raise ValueError("the template's result does not come straight from a sampler")
    upscaler, _ = hires_fix.resolve_hires_upscaler(guidance.get("hires_upscaler"))
    scale = float(guidance["hires_scale"])
    steps = int(guidance["hires_steps"])
    denoise = float(guidance["hires_denoise"])
    second_seed = hires_fix.resolve_hires_seed(seed, guidance.get("hires_seed"))
    nodes = {}
    large = bool(size) and size[0] * size[1] * scale**2 > WHOLE_MEGAPIXELS * 1024 * 1024
    guiding = prompt.get(str((sampler["inputs"].get("guider") or [None])[0])) or sampler
    few_steps = sampler["class_type"] == "KSampler" and guiding["inputs"].get("cfg") in (0, 1)
    speed = large and fast and sampler["class_type"] == "KSampler"
    if upscaler is None and (few_steps or speed):
        # Those passes redraw too little to mend an enlarged latent: its steps stay visible
        # on every edge. The enlarged picture has none.
        nodes["rf:hires-decode"] = {"class_type": "VAEDecode", "inputs": {**decode}}
        nodes["rf:hires-fit"] = {
            "class_type": "ImageScaleBy",
            "inputs": {
                "image": ["rf:hires-decode", 0],
                "upscale_method": "lanczos",
                "scale_by": scale,
            },
        }
        nodes["rf:hires-scale"] = {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["rf:hires-fit", 0], "vae": decode["vae"]},
        }
    elif upscaler is None:
        nodes["rf:hires-scale"] = {
            "class_type": "LatentUpscaleBy",
            "inputs": {
                "samples": final,
                "upscale_method": guidance["hires_upscale_method"],
                "scale_by": scale,
            },
        }
    else:
        nodes.update(
            {
                "rf:hires-decode": {"class_type": "VAEDecode", "inputs": {**decode}},
                "rf:hires-loader": {
                    "class_type": "UpscaleModelLoader",
                    "inputs": {"model_name": upscaler},
                },
                "rf:hires-model": {
                    "class_type": "ImageUpscaleWithModel",
                    "inputs": {
                        "upscale_model": ["rf:hires-loader", 0],
                        "image": ["rf:hires-decode", 0],
                    },
                },
                "rf:hires-fit": {
                    "class_type": "ImageScaleBy",
                    "inputs": {
                        "image": ["rf:hires-decode", 0],
                        "upscale_method": "lanczos",
                        "scale_by": scale,
                    },
                },
                "rf:hires-size": {
                    "class_type": "ImageScale",
                    "inputs": {
                        "image": ["rf:hires-model", 0],
                        "upscale_method": "lanczos",
                        "width": ["rf:hires-fit-size", 0],
                        "height": ["rf:hires-fit-size", 1],
                        "crop": "disabled",
                    },
                },
                "rf:hires-fit-size": {
                    "class_type": "GetImageSize",
                    "inputs": {"image": ["rf:hires-fit", 0]},
                },
                "rf:hires-scale": {
                    "class_type": "VAEEncode",
                    "inputs": {"pixels": ["rf:hires-size", 0], "vae": decode["vae"]},
                },
            }
        )
    second = json.loads(json.dumps(sampler))
    second["inputs"]["latent_image"] = ["rf:hires-scale", 0]
    if sampler["class_type"] == "KSampler":
        second["inputs"].update(seed=second_seed, steps=steps, denoise=denoise)
    else:
        sigmas = second["inputs"].get("sigmas")
        if not isinstance(sigmas, list):
            raise ValueError("the template's sampler has no schedule to refine with")
        nodes["rf:hires-sigmas"] = {
            "class_type": "SplitSigmasDenoise",
            "inputs": {"sigmas": sigmas, "denoise": denoise},
        }
        second["inputs"]["sigmas"] = ["rf:hires-sigmas", 1]
        noise = second["inputs"].get("noise")
        if isinstance(noise, list):
            nodes["rf:hires-noise"] = {
                "class_type": "RandomNoise",
                "inputs": {"noise_seed": second_seed},
            }
            second["inputs"]["noise"] = ["rf:hires-noise", 0]
        else:
            second["inputs"]["noise_seed"] = second_seed
    # Beyond what the model draws in one go, the second pass works in tiles.
    owner = second["inputs"]
    guider = prompt.get(str((owner.get("guider") or [None])[0]))
    if guider is not None:
        guider = json.loads(json.dumps(guider))
        nodes["rf:hires-guider"], owner["guider"] = guider, ["rf:hires-guider", 0]
        owner = guider["inputs"]
    if speed and isinstance(owner["model"], list):
        nodes["rf:hires-speed"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": owner["model"], "lora_name": fast, "strength_model": 1.0},
        }
        owner.update(model=["rf:hires-speed", 0], cfg=1.0, steps=min(steps, SPEED_STEPS))
        owner["denoise"] = light_denoise(model_class, denoise)
    elif few_steps:
        # Without CFG it is a few-step model already (Krea 2 Turbo).
        owner["steps"] = min(steps, SPEED_STEPS)
        owner["denoise"] = light_denoise(model_class, denoise)
    if isinstance(owner.get("model"), list):
        nodes["rf:hires-tiles"] = {
            "class_type": "RFTiledModel",
            "inputs": {"model": owner["model"], **HIRES_TILE},
        }
        owner["model"] = ["rf:hires-tiles", 0]
    nodes["rf:hires-sample"] = second
    decode["samples"] = ["rf:hires-sample", 0]
    if large:
        # Whole, the decoder alone needs more memory than most cards have.
        coders = [(prompt[decodes[0]], "VAEDecode"), (nodes["rf:hires-scale"], "VAEEncode")]
        for node, kind in coders:
            if node["class_type"] == kind:
                node["class_type"] = f"{kind}Tiled"
                node["inputs"].update(CODER_TILE)
    prompt.update(nodes)


FACE_KEY = "face_detail"
# No words about the eyes: in a whole prompt "detailed eyes" can make them glow like lamps, and
# this light redraw gives the same clean eyes without.
FACE_WORDS = ", close-up of the face, clean lines"


# Nodes that tie a prompt to the whole picture: a control image, a masked source.
PICTURE_CONDITIONS = (
    "ControlNetApplyAdvanced",
    "ControlNetInpaintingAliMamaApply",
    "InpaintModelConditioning",
)


def _without_picture(prompt, link):
    """The conditioning before such nodes. On a face alone they would squeeze the whole
    picture's pose or edges into it."""
    while isinstance(link, list) and link[1] in (0, 1):
        node = prompt.get(str(link[0])) or {}
        if node.get("class_type") not in PICTURE_CONDITIONS:
            break
        link = node["inputs"].get(("positive", "negative")[link[1]])
    return link


def _use_face_detail(prompt, data, model_class=None):
    """Draw the faces of the decoded result again, one by one (rf_nodes.RFFaceDetail)."""
    decodes = [k for k, n in prompt.items() if n["class_type"] in ("VAEDecode", "VAEDecodeTiled")]
    decodes = [key for key in decodes if not key.startswith("rf:")]
    if len(decodes) != 1:
        raise ValueError("the template does not decode exactly one result")
    decode = prompt[decodes[0]]["inputs"]
    sampler = prompt.get(str(decode["samples"][0]))
    if sampler is None or sampler["class_type"] not in SAMPLERS:
        raise ValueError("the template's result does not come straight from a sampler")
    source = sampler["inputs"]
    guider = prompt.get(str((source.get("guider") or [None])[0]))
    if guider is not None:
        source = guider["inputs"]
    positive = _without_picture(prompt, source.get("positive") or source.get("conditioning"))
    if not isinstance(source.get("model"), list) or not isinstance(positive, list):
        raise ValueError("the template's sampler has no prompt to refine faces with")
    nodes = {}
    negative = _without_picture(prompt, source.get("negative")) or positive
    encoder = prompt.get(str(positive[0])) or {"inputs": {}}
    if isinstance(encoder["inputs"].get("text"), str):
        nodes["rf:face-prompt"] = json.loads(json.dumps(encoder))
        nodes["rf:face-prompt"]["inputs"]["text"] += FACE_WORDS
        positive = ["rf:face-prompt", positive[1]]
    nodes["rf:faces"] = {
        "class_type": "RFFaceDetail",
        "inputs": {
            "image": [decodes[0], 0],
            "model": source["model"],
            "positive": positive,
            "negative": negative,
            "vae": decode["vae"],
            "seed": int(data.get("seed") or 0),
            "cfg": source.get("cfg") or 1.0,
            "sampler_name": sampler["inputs"].get("sampler_name")
            or data.get("sampler_name")
            or "euler",
            "scheduler": sampler["inputs"].get("scheduler") or data.get("scheduler") or "simple",
            # A model without CFG redraws far more at the same strength.
            "denoise": light_denoise(model_class, 0.3) if source.get("cfg") in (0, 1) else 0.3,
        },
    }
    for node in prompt.values():
        for name, value in node["inputs"].items():
            if value == [decodes[0], 0]:
                node["inputs"][name] = ["rf:faces", 0]
    prompt.update(nodes)


SEAMLESS_KEY = "seamless"
# Which edges meet: {choice: (left and right, top and bottom)}.
SEAMLESS = {"both": (True, True), "x": (True, False), "y": (False, True)}
# ComfyUI's model classes whose attention can wrap around the edges (nodes_seamless.py).
SEAMLESS_CLASSES = frozenset(
    {
        *("Flux", "FluxSchnell", "Flux2", "Flux3", "Krea2", "QwenImage", "QwenImage21"),
        *("ZImage", "Ideogram4", "Ideogram46", "MOSSImage", "MiniMaxH3Image"),
    }
)


def _use_seamless(prompt, choice, model_class):
    """Let the picture's edges meet, for textures and wallpapers: the model and the VAE both
    work as if the picture went on at its other side. Faces drawn again stay out of it: they
    are pictures of their own."""
    if model_class not in SEAMLESS_CLASSES:
        raise ValueError("This model cannot make repeating patterns.")
    tile_x, tile_y = SEAMLESS[choice]
    kinds = (
        ("model", "SeamlessTiling", ("KSampler", "KSamplerAdvanced", "SamplerCustom")),
        ("model", "SeamlessTiling", ("BasicGuider", "CFGGuider", "DualCFGGuider")),
        ("vae", "SeamlessTilingVAE", ("VAEDecode", "VAEDecodeTiled", "VAEEncode")),
    )
    nodes = {}
    for name, wrapper, classes in kinds:
        for key, node in prompt.items():
            link = node["inputs"].get(name)
            if node["class_type"] not in classes or key.startswith("rf:face"):
                continue
            if not isinstance(link, list):
                continue
            wrapped = f"rf:seamless-{name}:{link[0]}:{link[1]}"
            nodes[wrapped] = {
                "class_type": wrapper,
                "inputs": {name: link, "tile_x": tile_x, "tile_y": tile_y},
            }
            node["inputs"][name] = [wrapped, 0]
    prompt.update(nodes)


def _use_automatic_upscale(prompt, selection):
    """Upscale every saved result with an upscale model after decoding."""
    from ruinedfooocus.features.generation import automatic_upscale

    name, _scale = automatic_upscale.resolve(selection)
    if name is None:
        return
    import ruinedfooocus.app.state as shared

    # A registered model downloads on first use.
    if shared.path_manager.get_file_path(f"upscalers/{name}") is None:
        raise ValueError(f"The upscale model {name} is not installed.")
    nodes = {}
    for key, node in list(prompt.items()):
        if node["class_type"] != "SaveImage":
            continue
        image = node["inputs"]["images"]
        nodes["rf:upscale-loader"] = {
            "class_type": "UpscaleModelLoader",
            "inputs": {"model_name": name},
        }
        nodes[f"rf:upscale:{key}"] = {
            "class_type": "ImageUpscaleWithModel",
            "inputs": {"upscale_model": ["rf:upscale-loader", 0], "image": image},
        }
        node["inputs"]["images"] = [f"rf:upscale:{key}", 0]
    prompt.update(nodes)


CONTROL_KEY = "_comfy_control"
# The Image tools a ControlNet graph handles: the model's own control template, else the
# generic graph (depth through ComfyUI's Depth Anything 3 nodes).
CONTROL_KINDS = ("canny", "sketch", "recolour", "control", "depth")
CONDITIONED = ("KSampler", "KSamplerAdvanced", "SamplerCustom", "CFGGuider", "DualCFGGuider")


def control_request(data):
    """The ControlNet settings a template can apply, or None."""
    from ruinedfooocus.features.image_editing import controlnet, guide_handoffs

    settings = controlnet.get_settings(data)
    if (
        settings.get("type") in CONTROL_KINDS
        and data.get("input_image") is not None
        and not data.get("inpaint_toggle")
        and guide_handoffs.KEY not in data
    ):
        return settings
    return None


@remembered("control nodes")
def _control_nodes(template_id):
    nodes = workflow(template_id).prompt.values()
    return {
        "canny": any(node["class_type"] == "Canny" for node in nodes),
        "canvas": any(_latent(node) for node in nodes),
    }


@remembered("hires steps")
def uses_ksampler(template_id):
    return any(node["class_type"] == "KSampler" for node in workflow(template_id).prompt.values())


def control_template_for(model, kind):
    """The model class's own ControlNet template for an Image tools control kind.

    Depth uses a depth-control template (it estimates depth itself); the other kinds
    a template tagged ControlNet that edge-detects its input with ComfyUI's Canny
    node, which RF keeps for Canny and skips for sketches and other guides.
    """
    from ruinedfooocus.backends.comfy import template_classes

    path = _resolve(model)
    model_class = native_class(path) if path is not None else None
    if not model_class:
        return None
    candidates = []
    for template_id in template_classes.templates_for(model_class):
        entry = template_index().get(template_id, {})
        tags = entry.get("tags") or []
        name = template_id.lower()
        if kind == "depth":
            # Depth-control templates are not always tagged Depth; their names say it.
            wanted = "depth" in name and "control" in name
        else:
            wanted = "ControlNet" in tags
        if not wanted or "Video" in tags or len(image_loaders(template_id)) != 1:
            continue
        try:
            facts = _control_nodes(template_id)
        except Exception:
            continue
        if kind != "depth" and not facts["canny"]:
            continue
        if not facts["canvas"]:
            continue
        candidates.append((-int(entry.get("usage") or 0), template_id))
    return min(candidates)[1] if candidates else None


def _use_control_template(prompt, control):
    """Bind the guide image into the model's own ControlNet template."""
    loads = [key for key, node in prompt.items() if node["class_type"] == "LoadImage"]
    if len(loads) != 1:
        raise ValueError("the control template does not take exactly one image")
    load = loads[0]
    prompt[load]["inputs"]["image"] = control["image"]
    for key, node in list(prompt.items()):
        if node["class_type"] != "Canny":
            continue
        if control["kind"] == "canny":
            node["inputs"].update(low_threshold=control["low"], high_threshold=control["high"])
            continue
        # A sketch or other guide is used as drawn: skip edge detection, and the
        # inversion some templates apply to its result.
        source = node["inputs"]["image"]
        inverted = [
            k
            for k, n in prompt.items()
            if n["class_type"] == "ImageInvert" and n["inputs"].get("image") == [key, 0]
        ]
        for old in [[key, 0], *([[k, 0] for k in inverted])]:
            _relink(prompt, old, source)


def _use_control(prompt, control):
    """Apply a ControlNet to the template's positive and negative conditioning."""
    if control.get("model") is None:
        raise ValueError(f"ControlNet weights are unavailable: {control['kind']}")
    targets = [
        node
        for node in prompt.values()
        if node["class_type"] in CONDITIONED
        and isinstance(node["inputs"].get("positive"), list)
        and isinstance(node["inputs"].get("negative"), list)
    ]
    if not targets:
        raise ValueError("the template has no positive and negative conditioning to control")
    decode = [k for k, n in prompt.items() if n["class_type"] in ("VAEDecode", "VAEDecodeTiled")]
    nodes = {
        "rf:control-image": {"class_type": "LoadImage", "inputs": {"image": control["image"]}},
        "rf:control-net": {
            "class_type": "ControlNetLoader",
            "inputs": {"control_net_name": control["model"]},
        },
    }
    image = ["rf:control-image", 0]
    control_net = ["rf:control-net", 0]
    if control.get("union_type"):
        # Union ControlNets take the guide's kind as ComfyUI's control type.
        nodes["rf:control-union"] = {
            "class_type": "SetUnionControlNetType",
            "inputs": {"control_net": control_net, "type": control["union_type"]},
        }
        control_net = ["rf:control-union", 0]
    if control["kind"] == "depth" and control.get("depth_error"):
        raise ValueError(control["depth_error"])
    depth = control.get("depth")
    if control["kind"] == "depth" and depth is not None and depth.get("kind") == "lotus":
        # The official Lotus depth graph: one denoising step from sigma 999, inverted.
        nodes.update(
            {
                "rf:lotus-model": {
                    "class_type": "UNETLoader",
                    "inputs": {"unet_name": depth["model"], "weight_dtype": "default"},
                },
                "rf:lotus-vae": {"class_type": "VAELoader", "inputs": {"vae_name": depth["vae"]}},
                "rf:lotus-condition": {"class_type": "LotusConditioning", "inputs": {}},
                "rf:lotus-guider": {
                    "class_type": "BasicGuider",
                    "inputs": {
                        "model": ["rf:lotus-model", 0],
                        "conditioning": ["rf:lotus-condition", 0],
                    },
                },
                "rf:lotus-schedule": {
                    "class_type": "BasicScheduler",
                    "inputs": {
                        "model": ["rf:lotus-model", 0],
                        "scheduler": "normal",
                        "steps": 1,
                        "denoise": 1.0,
                    },
                },
                "rf:lotus-sigmas": {
                    "class_type": "SetFirstSigma",
                    "inputs": {"sigmas": ["rf:lotus-schedule", 0], "sigma": 999.0},
                },
                "rf:lotus-noise": {"class_type": "DisableNoise", "inputs": {}},
                "rf:lotus-sampler": {
                    "class_type": "KSamplerSelect",
                    "inputs": {"sampler_name": "euler"},
                },
                "rf:lotus-encode": {
                    "class_type": "VAEEncode",
                    "inputs": {"pixels": image, "vae": ["rf:lotus-vae", 0]},
                },
                "rf:lotus-sample": {
                    "class_type": "SamplerCustomAdvanced",
                    "inputs": {
                        "noise": ["rf:lotus-noise", 0],
                        "guider": ["rf:lotus-guider", 0],
                        "sampler": ["rf:lotus-sampler", 0],
                        "sigmas": ["rf:lotus-sigmas", 0],
                        "latent_image": ["rf:lotus-encode", 0],
                    },
                },
                "rf:lotus-decode": {
                    "class_type": "VAEDecode",
                    "inputs": {"samples": ["rf:lotus-sample", 0], "vae": ["rf:lotus-vae", 0]},
                },
                "rf:depth-map": {
                    "class_type": "ImageInvert",
                    "inputs": {"image": ["rf:lotus-decode", 0]},
                },
            }
        )
        image = ["rf:depth-map", 0]
    elif control["kind"] == "depth" and depth is not None:
        nodes.update(
            {
                "rf:depth-model": {
                    "class_type": "LoadDA3Model",
                    "inputs": {"model_name": depth["model"], "weight_dtype": depth["dtype"]},
                },
                "rf:depth": {
                    "class_type": "DA3Inference",
                    "inputs": {
                        "da3_model": ["rf:depth-model", 0],
                        "image": image,
                        "resolution": depth["resolution"],
                        "resize_method": depth["resize_method"],
                        "mode": "mono",
                    },
                },
                "rf:depth-map": {
                    "class_type": "DA3Render",
                    "inputs": {
                        "da3_geometry": ["rf:depth", 0],
                        "output": "depth",
                        "output.normalization": depth["normalization"],
                        "output.apply_sky_clip": False,
                    },
                },
            }
        )
        image = ["rf:depth-map", 0]
    if control["kind"] == "canny":
        nodes["rf:canny"] = {
            "class_type": "Canny",
            "inputs": {
                "image": image,
                "low_threshold": control["low"],
                "high_threshold": control["high"],
            },
        }
        image = ["rf:canny", 0]
    applied = {}
    for node in targets:
        pair = (tuple(node["inputs"]["positive"]), tuple(node["inputs"]["negative"]))
        key = applied.get(pair)
        if key is None:
            key = applied[pair] = f"rf:control:{len(applied)}"
            nodes[key] = {
                "class_type": "ControlNetApplyAdvanced",
                "inputs": {
                    "positive": node["inputs"]["positive"],
                    "negative": node["inputs"]["negative"],
                    "control_net": control_net,
                    "image": image,
                    "strength": control["strength"],
                    "start_percent": control["start"],
                    "end_percent": control["stop"],
                    **({"vae": prompt[decode[0]]["inputs"]["vae"]} if decode else {}),
                },
            }
        node["inputs"]["positive"] = [key, 0]
        node["inputs"]["negative"] = [key, 1]
    prompt.update(nodes)


# ComfyUI template tags that name what a model can do; the rest describe style or size.
MODE_TAGS = (
    "Text to Image",
    "Image Edit",
    "Inpainting",
    "Outpainting",
    "ControlNet",
    "Depth",
    "Style Reference",
    "Image Upscale",
    "Remove Background",
    "Layer Decompose",
    "Relight",
    "Style Transfer",
    "Character Replacement",
    "Layout",
    "Text to Video",
    "Image to Video",
    "Video to Video",
    "Video Edit",
    "Lip Sync",
    "Frame Interpolation",
    "Text to Music",
    "Text to Speech",
    "Text to Audio",
    "Audio",
    "Image to 3D",
    "3D",
)
MAX_TEMPLATE_IMAGES = 16


# Weights published for one job, named so by every publisher: "qwen_image_edit_2511",
# "flux1-dev-kontext", "hidream_e1_1", "qwen_image_layered". "Edition" is not one.
_LAYERS_NAME = re.compile(r"(?<![a-z])layered(?![a-z])", re.I)
_EDIT_NAME = re.compile(
    r"(?<![a-z])(?:edit|kontext|hidream[-_. ]?e1|instruct[-_ ]?pix2pix)(?![a-z])", re.I
)
# A merge that says it does both ("...-T2I-Edit") is not edit-only.
_BOTH_NAME = re.compile(r"(?<![a-z])(?:t2i|txt2img|text[-_ ]?(?:to|2)[-_ ]?image)(?![a-z])", re.I)


def name_variant(name) -> str:
    """ "edit", "layers" or "" (makes pictures from text) for a model file's name."""
    stem = Path(str(name or "").replace("\\", "/")).stem
    if _BOTH_NAME.search(stem):
        return ""
    if _LAYERS_NAME.search(stem):
        return "layers"
    return "edit" if _EDIT_NAME.search(stem) else ""


def model_variant(model) -> str:
    """:func:`name_variant` for an installed file; Qwen Image Edit 2511 also marks its
    weights, so a renamed one is still known."""
    found = name_variant(model)
    path = _resolve(model)
    if found or path is None or Path(path).suffix.lower() != ".safetensors":
        return found
    try:
        from ruinedfooocus.features.models.model_identity import cached_safetensors_header

        if any(key.endswith("__index_timestep_zero__") for key in cached_safetensors_header(path)):
            return "edit"
    except Exception:
        pass
    return ""


def _makes_pictures(model_class) -> bool:
    """Whether ComfyUI has a text-to-image template for a model class."""
    from ruinedfooocus.backends.comfy import template_classes

    return any(
        "Text to Image" in (template_index().get(template_id, {}).get("tags") or ())
        or from_prompt(template_id)
        for template_id in template_classes.templates_for(model_class)
    )


def edit_only(model) -> bool:
    """Whether an image model only changes a given picture. ComfyUI's class can't say:
    Qwen Image and Qwen Image Edit share one, so the file decides, then a class whose
    templates all need a picture (Flux Fill, JoyImage Edit)."""
    from ruinedfooocus.backends.comfy import template_classes

    if model_variant(model):
        return True
    path = _resolve(model)
    model_class = native_class(path) if path is not None else None
    return bool(
        model_class
        and template_classes.templates_for(model_class)
        and not _makes_pictures(model_class)
    )


def _of_variant(template_ids, variant):
    """The templates made for an edit or layers model. The class's text-to-image ones
    would load its weights and draw badly; all stay when none is left."""
    from ruinedfooocus.backends.comfy import template_classes

    template_ids = list(template_ids)
    if not variant:
        return template_ids
    files = template_classes.load()
    return [
        template_id
        for template_id in template_ids
        if name_variant((files.get(template_id) or {}).get("file")) == variant
    ] or template_ids


def modes(model):
    """The modes ComfyUI's templates offer for the model, in MODE_TAGS order."""
    from ruinedfooocus.backends.comfy import template_classes

    path = _resolve(model)
    model_class = native_class(path) if path is not None else None
    if not model_class:
        return []
    templates = template_classes.templates_for(model_class)
    if model_kind(path) != "image":
        # A video model lists only what Create runs: from a prompt, from an image.
        templates = [template_id for template_id in templates if media_inputs(template_id)]
    else:
        # SDXL also draws the first frame of an SVD video template, and FLUX.2 textures
        # 3D models: that is not what the model makes.
        templates = [
            template_id
            for template_id in _of_variant(templates, model_variant(path))
            if safe_template_kind(template_id) == "image"
        ]
    tags = {
        tag
        for template_id in templates
        for tag in template_index().get(template_id, {}).get("tags") or ()
    }
    if edit_only(path):
        tags.discard("Text to Image")
    return [tag for tag in MODE_TAGS if tag in tags]


def mode_templates(model):
    """[(mode, template id)] for the modes RF runs through a template for this model."""
    if not model:
        return []
    kind = model_kind(model)
    if kind != "image":
        label = {
            "video": "Text to Video",
            "audio": "Text to Music",
            "3d": "Image to 3D",
        }.get(kind, "Text to Video")
        return [(label, template_for(model))]
    found = [
        ("Text to Image", template_for(model)),
        ("Image Edit", edit_template_for(model, MAX_TEMPLATE_IMAGES)),
        ("Inpainting", inpaint_template_for(model)),
    ]
    if edit_only(model):
        found = found[1:]
    return [(mode, template) for mode, template in found if template]


WORKFLOW_KEY = "comfy_workflow"


@_kept
def _class_workflows(model_class, kind="image"):
    from ruinedfooocus.backends.comfy import template_classes

    found = []
    for template_id in template_classes.templates_for(model_class):
        try:
            if template_kind(template_id) != kind:
                continue  # A video workflow is not offered for an image, nor back.
            if kind != "image" and media_inputs(template_id) is None:
                continue  # Needs a video or audio input RF does not fill yet.
        except Exception:  # Not runnable here (missing node, no result output).
            _could_not_tell()
            continue
        entry = template_index().get(template_id, {})
        found.append(
            (
                -int(entry.get("usage") or 0),
                template_id,
                entry.get("title") or template_id,
                # One picture shows every side a multi-view 3D workflow loads.
                # An end picture is an input of its own.
                1
                if takes_views(template_id) or takes_end_image(template_id)
                else len(image_loaders(template_id)),
            )
        )
    return tuple((template_id, title, images) for _, template_id, title, images in sorted(found))


# Precision and quantisation parts of a file name, not what the model is.
_FORMAT_TOKEN = re.compile(
    r"^(fp\d+|bf16|e\dm\d(fn)?|int\d+|convrot|fp8mixed|scaled|q\d+|[a-z]|\d)$"
)


def _model_tokens(name) -> frozenset:
    stem = re.sub(r"\.(safetensors|gguf|ckpt|pt|pth)$", "", Path(str(name)).name.lower())
    return frozenset(
        token for token in re.split(r"[^a-z0-9]+", stem) if token and not _FORMAT_TOKEN.match(token)
    )


_VIDEO_TASK = re.compile(r"(?<![a-z])(?:ti2v|t2v|i2v|s2v|vace)(?![a-z])", re.I)


def own_model(template_id, model_path) -> str | None:
    """The template's own model file when the selected model cannot stand in for it.

    A template that loads its class's base model (the file the class's text-to-image
    templates load) runs the selected model instead, fine-tunes included. A template
    that loads a dedicated variant (Qwen Image Edit, Flux Fill) keeps that variant,
    unless the selected file is the same variant in another format (a GGUF of it).
    """
    from ruinedfooocus.backends.comfy import template_classes

    rows = template_classes.load()
    row = rows.get(template_id) or {}
    own, model_class = row.get("file"), row.get("class")
    if not own or not model_path:
        return None
    index = template_index()
    base_files = {
        other["file"]
        for key, other in rows.items()
        if other.get("class") == model_class
        and (
            "Text to Image" in ((index.get(key) or {}).get("tags") or [])
            or (safe_template_kind(key) not in (None, "image") and from_prompt(key))
        )
        and not name_variant(other["file"])
    }
    if own in base_files or _model_tokens(own) == _model_tokens(model_path):
        return None
    # The same model in another format or its quick version: Klein 4B's edit workflow names
    # the fp8 file, which was downloaded beside every other Klein 4B.
    if any(_model_tokens(own) - {"base"} == _model_tokens(name) - {"base"} for name in base_files):
        return None
    # A video tune says what it does like the file it was made from ("...i2v_high_noise").
    task = _VIDEO_TASK.search(own)
    if task and task[0].lower() in Path(str(model_path)).name.lower():
        return None
    return own


@_kept
def class_samples_without_cfg(model_class) -> bool:
    """True when the class's ComfyUI text-to-image template samples through
    BasicGuider (no CFG), e.g. Flux 2 and Krea 2."""
    from ruinedfooocus.backends.comfy import template_classes

    index = template_index()
    for template_id in template_classes.templates_for(str(model_class)):
        if "Text to Image" not in ((index.get(template_id) or {}).get("tags") or []):
            continue
        try:
            facts = _run_facts(template_id)
        except Exception:  # Not runnable here; try the class's next template.
            _could_not_tell()
            continue
        if facts:
            return facts["without_cfg"]
    return False


_CLIP_NODE_TYPES = frozenset(
    (
        "CLIPLoader",
        "DualCLIPLoader",
        "TripleCLIPLoader",
        "QuadrupleCLIPLoader",
        "CheckpointLoaderSimple",
        "CLIPTextEncode",
        "TextEncodeQwenImageEdit",
        "TextEncodeQwenImageEditPlus",
        "TextEncodeQwenImage21",
        "TextEncodeMOSSImageEdit",
    )
)
_EDIT_TEMPLATE_TAGS = frozenset(("Image Edit", "Style Reference", "Character Reference"))
_MULTI_REF_NODES = frozenset(
    (
        "ReferenceLatent",
        "ReferenceMultiLatent",
        "TextEncodeQwenImageEditPlus",
        "TextEncodeQwenImageEdit",
        "TextEncodeMOSSImageEdit",
        "HiDreamO1ReferenceImages",
    )
)
_PIXEL_SPACE_NODES = frozenset(("EmptyHiDreamO1LatentImage", "HiDreamO1PatchSeamSmoothing"))


def _doc_nodes(document) -> list[dict]:
    nodes = list(document.get("nodes", []))
    for subgraph in document.get("definitions", {}).get("subgraphs", []):
        nodes.extend(subgraph.get("nodes", []))
    return nodes


@lru_cache(maxsize=128)
def _class_template_docs(model_class) -> tuple[tuple[str, dict], ...]:
    from ruinedfooocus.backends.comfy import template_classes

    if not model_class:
        return ()
    docs = []
    for template_id in template_classes.templates_for(str(model_class)):
        try:
            document = template_document(template_id)
        except (OSError, ValueError):
            continue
        docs.append((template_id, document))
    return tuple(docs)


def class_has_templates(model_class) -> bool:
    from ruinedfooocus.backends.comfy import template_classes

    return bool(model_class) and bool(template_classes.templates_for(str(model_class)))


@lru_cache(maxsize=128)
def class_node_types(model_class) -> frozenset[str]:
    return frozenset(
        str(node.get("type"))
        for _tid, doc in _class_template_docs(model_class)
        for node in _doc_nodes(doc)
        if node.get("type")
    )


def class_has_clip(model_class) -> bool:
    return bool(class_node_types(model_class) & _CLIP_NODE_TYPES)


def _loaded_supported_model(model_class):
    """ComfyUI's own supported_models class of this name; ImportError without ComfyUI."""
    sm = sys.modules.get("comfy.supported_models")
    if sm is None:
        try:
            import comfy.supported_models as sm
        except Exception as error:
            raise ImportError("ComfyUI's models are not loaded") from error
    target = str(model_class)
    for cls in getattr(sm, "models", ()) or ():
        if getattr(cls, "__name__", None) == target:
            return cls
    return None


def _map_state():
    """Part of what is remembered about a class: right after a ComfyUI update the class map is
    an earlier one, which knows no templates of a new class."""
    from ruinedfooocus.backends.comfy import template_classes

    return template_classes.freshness()


def forget_classes():
    """The class map was built again: work out anew what was read from the earlier one."""
    for known in (
        *(basic_template, runs_here, _class_workflows, class_samples_without_cfg),
        *(_class_template_docs, class_node_types, class_template_components),
        _text_edit_workflows,
    ):
        known.cache_clear()


def class_is_pixel_space(model_class) -> bool:
    try:
        return _is_pixel_space(str(model_class or ""), _map_state())
    except ImportError:  # No ComfyUI: may be different once it is there.
        return False


@remembered("pixel space")
def _is_pixel_space(model_class, _map):
    for _tid, doc in _class_template_docs(model_class):
        for node in _doc_nodes(doc):
            if (
                node.get("type") == "VAELoader"
                and (node.get("widgets_values") or [None])[0] == "pixel_space"
            ):
                return True
    if class_node_types(model_class) & _PIXEL_SPACE_NODES:
        return True
    cls = _loaded_supported_model(model_class)
    if cls is not None:
        ratio = getattr(getattr(cls, "latent_format", None), "spacial_downscale_ratio", None)
        if ratio == 1:
            return True
    return False


def class_shift_node(model_class) -> str | None:
    try:
        return _shift_node(str(model_class or ""), _map_state())
    except ImportError:
        return None


@remembered("shift node")
def _shift_node(model_class, _map):
    nodes = class_node_types(model_class)
    if "ModelSamplingAuraFlow" in nodes:
        return "ModelSamplingAuraFlow"
    if "ModelSamplingSD3" in nodes:
        return "ModelSamplingSD3"
    # Otherwise ComfyUI's own sampling settings: flow models with a 1.0 multiplier take
    # ModelSamplingAuraFlow, the rest ModelSamplingSD3's 1000-step multiplier.
    cls = _loaded_supported_model(model_class)
    settings = getattr(cls, "sampling_settings", None) or {}
    if "shift" not in settings:
        return None
    return "ModelSamplingAuraFlow" if settings.get("multiplier") == 1.0 else "ModelSamplingSD3"


def class_supports_native_edit(model_class) -> bool:
    index = template_index()
    for template_id, doc in _class_template_docs(model_class):
        nodes = _doc_nodes(doc)
        if not any(node.get("type") == "LoadImage" for node in nodes):
            continue
        tags = set((index.get(template_id) or {}).get("tags") or ())
        node_types = {str(node.get("type")) for node in nodes}
        if (tags & _EDIT_TEMPLATE_TAGS) or (node_types & _MULTI_REF_NODES):
            return True
    return False


_CLIP_LOADER_TYPES = frozenset(
    ("CLIPLoader", "DualCLIPLoader", "TripleCLIPLoader", "QuadrupleCLIPLoader")
)


@_kept
def class_template_components(model_class, template_id=None) -> dict | None:
    """Text encoders and VAE declared by ``template_id`` (the model's own template),
    else by the primary ComfyUI template for `model_class`."""
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.features.models import comfy_template_catalogue

    if not model_class:
        return None
    tids = template_classes.templates_for(str(model_class))
    if not tids:
        return None
    t2i = [tid for tid in tids if text_to_image(tid)]
    chosen = template_id if template_id in tids else (_by_usage(t2i) if t2i else _by_usage(tids))
    try:
        document = template_document(chosen)
    except (OSError, ValueError):
        return None
    req_files = comfy_template_catalogue.required_files(chosen) or ()
    req_by_name = {item["name"]: dict(item) for item in req_files if item.get("name")}
    loaded = _loaded_files(chosen)
    nodes = _doc_nodes(document)
    checkpoint_embedded = any(node.get("type") == "CheckpointLoaderSimple" for node in nodes)
    pixel_space = class_is_pixel_space(model_class)
    clips: list[dict] = []
    vaes: list[dict] = []
    seen_clips: set[str] = set()
    seen_vaes: set[str] = set()

    for node in nodes:
        node_type = node.get("type")
        for model in node.get("properties", {}).get("models") or ():
            if not isinstance(model, dict):
                continue
            name = model.get("name")
            directory = model.get("directory")
            url = model.get("url")
            if not isinstance(name, str) or not isinstance(directory, str):
                continue
            if loaded is not None and name not in loaded:
                continue
            raw_url = url.split("?", 1)[0] if isinstance(url, str) else ""
            if node_type in _CLIP_LOADER_TYPES and directory in ("text_encoders", "clip"):
                if name not in seen_clips:
                    seen_clips.add(name)
                    item = dict(
                        req_by_name.get(name)
                        or {"name": name, "url": raw_url, "directory": directory, "folder": "clip"}
                    )
                    clips.append(item)
            elif node_type == "VAELoader" and not pixel_space and directory == "vae":
                if name not in seen_vaes:
                    seen_vaes.add(name)
                    item = dict(
                        req_by_name.get(name)
                        or {"name": name, "url": raw_url, "directory": "vae", "folder": "vae"}
                    )
                    vaes.append(item)

    return {
        "template": chosen,
        "pixel_space": pixel_space,
        "checkpoint_embedded": checkpoint_embedded and not vaes,
        "clips": tuple(clips),
        "vaes": tuple(vaes),
    }


def model_workflows(model):
    """[(template id, title, input image count)] for every official template RF can run
    for the model's ComfyUI class, most used first. New ComfyUI templates appear here
    without RF changes."""
    path = _resolve(model) if model else None
    model_class = native_class(path) if path is not None else None
    if not model_class:
        return []
    rows = _class_workflows(model_class, model_kind(path))
    kept = set(_of_variant((row[0] for row in rows), model_variant(path)))
    if edit_only(path):
        # "Text to Material" draws with another model and only finishes with this one.
        return [row for row in rows if row[0] in kept and not text_to_image(row[0])]
    return [row for row in rows if row[0] in kept] + _drawn_with(Path(path).name)


@lru_cache(maxsize=64)
def _text_edit_workflows():
    """Workflows that start from text although their class's model only edits: another
    model draws the picture first (Comfy Tatami: MiniMax H3, then Qwen Image Edit)."""
    from ruinedfooocus.backends.comfy import template_classes

    return tuple(
        (template_id, row["class"])
        for template_id, row in template_classes.load().items()
        if row.get("class") and name_variant(row.get("file")) and text_to_image(template_id)
    )


def _drawn_with(file_name):
    """Those workflows, listed with the model that draws the picture."""
    from ruinedfooocus.features.models import comfy_template_catalogue

    found = []
    for template_id, model_class in _text_edit_workflows():
        files = {
            item["name"].lower() for item in comfy_template_catalogue.required_files(template_id)
        }
        if file_name.lower() in files:
            rows = _class_workflows(model_class, "image")
            found += [row for row in rows if row[0] == template_id]
    return found


def chosen_workflow(data, model_path):
    """The template the user picked under Model options -> Workflow, or None for Automatic."""
    chosen = str(data.get(WORKFLOW_KEY) or "")
    if not chosen:
        return None
    workflows = {template_id: images for template_id, _, images in model_workflows(model_path)}
    if chosen not in workflows:
        raise ValueError(f"The workflow {chosen} is not a ComfyUI template for this model.")
    images = len(edit_sources(data))
    if images < workflows[chosen]:
        raise ValueError(
            f"The workflow {chosen} needs {workflows[chosen]} input image(s); "
            f"{images} given. Add them under Image tools."
        )
    return chosen


HOOK_COMBINERS = {2: ("CombineHooks2", 2), 4: ("CombineHooks4", 4), 8: ("CombineHooks8", 8)}
TEXT_ENCODERS_WITH_CLIP = (
    "CLIPTextEncode",
    "TextEncodeQwenImageEdit",
    "TextEncodeQwenImageEditPlus",
)


def _hook_nodes(plan):
    """ComfyUI hook nodes for RF's scheduled LoRA plan: (nodes, hooks link, any CLIP)."""
    nodes, groups, clip = {}, [], False
    for index, source in enumerate(plan.sources or (plan,)):
        values = source.settings()
        kind = getattr(getattr(source, "spec", None), "kind", "lora")
        model_strength = values["lora_hook_model_strength"]
        clip_strength = values["lora_hook_clip_strength"]
        clip = clip or bool(clip_strength)
        name = source.artifact.name
        if kind == "checkpoint":
            loader, file_input = "CreateHookModelAsLora", "ckpt_name"
        else:
            loader, file_input = "CreateHookLora", "lora_name"
        inputs = {file_input: name, "strength_model": model_strength}
        if clip_strength:
            inputs["strength_clip"] = clip_strength
        else:
            loader += "ModelOnly"
        prefix = f"rf:hook:{index}"
        nodes[prefix] = {"class_type": loader, "inputs": inputs}
        mode = values["lora_hook_mode"]
        if mode == "keyframes":
            previous = None
            for frame, (start, strength) in enumerate(source.keyframes):
                key = f"{prefix}:frame:{frame}"
                nodes[key] = {
                    "class_type": "CreateHookKeyframe",
                    "inputs": {
                        "strength_mult": strength,
                        "start_percent": start,
                        **({"prev_hook_kf": [previous, 0]} if previous else {}),
                    },
                }
                previous = key
            frames = previous
        elif mode == "interpolated":
            frames = f"{prefix}:frames"
            nodes[frames] = {
                "class_type": "CreateHookKeyframesInterpolated",
                "inputs": {
                    "strength_start": values["lora_hook_strength_start"],
                    "strength_end": values["lora_hook_strength_end"],
                    "interpolation": values["lora_hook_interpolation"],
                    "start_percent": values["lora_hook_start"],
                    "end_percent": values["lora_hook_end"],
                    "keyframes_count": values["lora_hook_keyframe_count"],
                    "print_keyframes": False,
                },
            }
        else:
            frames = f"{prefix}:frames"
            nodes[frames] = {
                "class_type": "CreateHookKeyframesFromFloats",
                "inputs": {
                    "floats_strength": json.loads(values["lora_hook_strengths"]),
                    "start_percent": values["lora_hook_start"],
                    "end_percent": values["lora_hook_end"],
                    "print_keyframes": False,
                },
            }
        nodes[f"{prefix}:scheduled"] = {
            "class_type": "SetHookKeyframes",
            "inputs": {"hooks": [prefix, 0], "hook_kf": [frames, 0]},
        }
        groups.append([f"{prefix}:scheduled", 0])
    if len(groups) == 1:
        return nodes, groups[0], clip
    if len(groups) > max(HOOK_COMBINERS):
        raise ValueError("at most eight scheduled sources can be combined")
    size = min(size for size in HOOK_COMBINERS if size >= len(groups))
    kind, count = HOOK_COMBINERS[size]
    letters = "ABCDEFGH"[:count]
    nodes["rf:hooks"] = {
        "class_type": kind,
        "inputs": {
            f"hooks_{letter}": group for letter, group in zip(letters, groups, strict=False)
        },
    }
    return nodes, ["rf:hooks", 0], clip


def _use_lora_hooks(prompt, plan):
    """Schedule RF's LoRA hook plan with ComfyUI's hook nodes inside the template.

    Model-only schedules attach the hooks to the sampler's conditioning; schedules
    with a CLIP strength set them on the CLIP feeding the text encoders, which
    attaches them to the conditioning it produces.
    """
    nodes, hooks, clip = _hook_nodes(plan)
    if clip:
        schedule = any(
            source.settings().get("lora_hook_schedule_clip") for source in plan.sources or (plan,)
        )
        links = {
            tuple(node["inputs"]["clip"])
            for node in prompt.values()
            if node["class_type"] in TEXT_ENCODERS_WITH_CLIP
            and isinstance(node["inputs"].get("clip"), list)
        }
        if not links:
            raise ValueError("the template has no CLIP text encoder to schedule")
        for index, link in enumerate(sorted(links)):
            key = f"rf:clip-hooks:{index}"
            nodes[key] = {
                "class_type": "SetClipHooks",
                "inputs": {
                    "clip": list(link),
                    "apply_to_conds": True,
                    "schedule_clip": schedule,
                    "hooks": hooks,
                },
            }
            for node in prompt.values():
                if node["class_type"] in TEXT_ENCODERS_WITH_CLIP and node["inputs"].get(
                    "clip"
                ) == list(link):
                    node["inputs"]["clip"] = [key, 0]
        prompt.update(nodes)
        return
    attached = {}
    for node in list(prompt.values()):
        if node["class_type"] not in CONDITIONED + ("BasicGuider",):
            continue
        for name in ("positive", "negative", "conditioning"):
            link = node["inputs"].get(name)
            if not isinstance(link, list):
                continue
            key = attached.get(tuple(link))
            if key is None:
                key = attached[tuple(link)] = f"rf:cond-hooks:{len(attached)}"
                nodes[key] = {
                    "class_type": "ConditioningSetProperties",
                    "inputs": {
                        "cond_NEW": link,
                        "strength": 1.0,
                        "set_cond_area": "default",
                        "hooks": hooks,
                    },
                }
            node["inputs"][name] = [key, 0]
    if not attached:
        raise ValueError("the template has no conditioning to attach scheduled LoRAs to")
    prompt.update(nodes)


def _use_refiner(prompt, plan, cfg):
    """SDXL base → refiner handoff, as in ComfyUI's official refiner example.

    The template's sampler becomes the base pass (steps up to the switch step,
    returning leftover noise); a refiner pass with the refiner checkpoint and its
    own text encoding finishes the schedule.
    """
    samplers = [k for k, n in prompt.items() if n["class_type"] == "KSampler"]
    if len(samplers) != 1:
        raise ValueError("the SDXL refiner needs a template with one KSampler")
    base = prompt[samplers[0]]
    inputs = base["inputs"]
    texts = {}
    for role in ("positive", "negative"):
        node = prompt.get(str(inputs[role][0]))
        if node is None or node["class_type"] != "CLIPTextEncode":
            raise ValueError("the SDXL refiner needs the template's prompts as CLIP text")
        texts[role] = node["inputs"]["text"]
    common = {
        "noise_seed": inputs["seed"],
        "steps": plan.steps,
        "sampler_name": inputs["sampler_name"],
        "scheduler": inputs["scheduler"],
    }
    prompt[samplers[0]] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            **common,
            "add_noise": "enable",
            "cfg": inputs["cfg"],
            "start_at_step": 0,
            "end_at_step": plan.switch_step,
            "return_with_leftover_noise": "enable",
            "model": inputs["model"],
            "positive": inputs["positive"],
            "negative": inputs["negative"],
            "latent_image": inputs["latent_image"],
        },
    }
    nodes = {
        "rf:refiner": {
            "class_type": "CheckpointLoaderSimple",
            "inputs": {"ckpt_name": plan.model_name},
        }
    }
    clip = ["rf:refiner", 1]
    if plan.clip_name:
        nodes["rf:refiner-clip"] = {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": plan.clip_name, "type": "stable_diffusion"},
        }
        clip = ["rf:refiner-clip", 0]
    for role, text in texts.items():
        nodes[f"rf:refiner-{role}"] = {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": text, "clip": clip},
        }
    nodes["rf:refiner-sample"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            **common,
            "add_noise": "disable",
            "cfg": inputs["cfg"] if cfg is None else cfg,
            "start_at_step": plan.switch_step,
            "end_at_step": 10000,
            "return_with_leftover_noise": "disable",
            "model": ["rf:refiner", 0],
            "positive": ["rf:refiner-positive", 0],
            "negative": ["rf:refiner-negative", 0],
            "latent_image": [samplers[0], 0],
        },
    }
    for node in prompt.values():
        if node["class_type"] in ("VAEDecode", "VAEDecodeTiled") and node["inputs"].get(
            "samples"
        ) == [samplers[0], 0]:
            node["inputs"]["samples"] = ["rf:refiner-sample", 0]
    prompt.update(nodes)


MODEL_USERS = (
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "CFGGuider",
    "BasicGuider",
    "DualCFGGuider",
)


def _use_krea_style(prompt, plan):
    """RF's Krea style LoRA and strength on the style template's own LoRA loader."""
    from ruinedfooocus.features.image_editing.krea_style import DEFAULT_LORA

    loaders = [
        node
        for node in prompt.values()
        if node["class_type"] == "LoraLoaderModelOnly"
        and node["inputs"].get("lora_name") == DEFAULT_LORA
    ]
    if not loaders:
        raise ValueError("the template has no Krea style LoRA loader")
    for node in loaders:
        node["inputs"].update(lora_name=plan.name, strength_model=plan.strength)


def _use_hypernetwork(prompt, plan):
    """Patch the sampled model with ComfyUI's HypernetworkLoader."""
    wrapped = {}
    for node in list(prompt.values()):
        link = node["inputs"].get("model")
        if node["class_type"] not in MODEL_USERS or not isinstance(link, list):
            continue
        key = wrapped.get(tuple(link))
        if key is None:
            key = wrapped[tuple(link)] = f"rf:hypernetwork:{len(wrapped)}"
            prompt[key] = {
                "class_type": "HypernetworkLoader",
                "inputs": {
                    "model": link,
                    "hypernetwork_name": plan.asset.name,
                    "strength": plan.strength,
                },
            }
        node["inputs"]["model"] = [key, 0]
    if not wrapped:
        raise ValueError("the template has no sampled model to apply the hypernetwork to")


def _use_gligen(prompt, plan):
    """Place GLIGEN's ordered text boxes on the positive conditioning."""
    targets = [
        node
        for node in prompt.values()
        if node["class_type"] in CONDITIONED and isinstance(node["inputs"].get("positive"), list)
    ]
    encoders = {
        tuple(node["inputs"]["positive"]): prompt.get(str(node["inputs"]["positive"][0]))
        for node in targets
    }
    if not encoders or any(
        e is None or e["class_type"] != "CLIPTextEncode" for e in encoders.values()
    ):
        raise ValueError("GLIGEN needs the template's positive prompt as CLIP text")
    prompt["rf:gligen"] = {"class_type": "GLIGENLoader", "inputs": {"gligen_name": plan.asset.name}}
    boxed = {}
    for index, (link, encoder) in enumerate(encoders.items()):
        current = list(link)
        for number, box in enumerate(plan.boxes):
            key = f"rf:gligen:{index}:{number}"
            prompt[key] = {
                "class_type": "GLIGENTextBoxApply",
                "inputs": {
                    "conditioning_to": current,
                    "clip": encoder["inputs"]["clip"],
                    "gligen_textbox_model": ["rf:gligen", 0],
                    "text": box.text,
                    "width": box.width,
                    "height": box.height,
                    "x": box.x,
                    "y": box.y,
                },
            }
            current = [key, 0]
        boxed[link] = current
    for node in targets:
        node["inputs"]["positive"] = boxed[tuple(node["inputs"]["positive"])]


def _use_yaml_recipe(prompt, captured):
    """A local YAML recipe's overrides: v-prediction and the CLIP layer."""
    nodes = {}
    if captured.overrides.prediction == "v_prediction":
        wrapped = {}
        for node in list(prompt.values()):
            link = node["inputs"].get("model")
            if node["class_type"] not in MODEL_USERS or not isinstance(link, list):
                continue
            key = wrapped.get(tuple(link))
            if key is None:
                key = wrapped[tuple(link)] = f"rf:v-prediction:{len(wrapped)}"
                nodes[key] = {
                    "class_type": "ModelSamplingDiscrete",
                    "inputs": {"model": link, "sampling": "v_prediction", "zsnr": False},
                }
            node["inputs"]["model"] = [key, 0]
    layer = captured.recipe_clip_layer
    if layer is not None:
        if not -24 <= layer <= -1:
            raise ValueError("ComfyUI sets CLIP layers -24 through -1")
        clips = {}
        for node in prompt.values():
            link = node["inputs"].get("clip")
            if node["class_type"] not in TEXT_ENCODERS_WITH_CLIP or not isinstance(link, list):
                continue
            key = clips.get(tuple(link))
            if key is None:
                key = clips[tuple(link)] = f"rf:clip-layer:{len(clips)}"
                nodes[key] = {
                    "class_type": "CLIPSetLastLayer",
                    "inputs": {"clip": link, "stop_at_clip_layer": layer},
                }
            node["inputs"]["clip"] = [key, 0]
    prompt.update(nodes)


LAYERED_KEY = "_comfy_layered_source"


def layered_template_for(model):
    """The model class's layer-decompose template that takes one source image."""
    from ruinedfooocus.backends.comfy import template_classes

    path = _resolve(model)
    model_class = native_class(path) if path is not None else None
    if not model_class:
        return None
    candidates = [
        (-int(template_index().get(t, {}).get("usage") or 0), t)
        for t in template_classes.templates_for(model_class)
        if "Layer Decompose" in (template_index().get(t, {}).get("tags") or [])
        and len(image_loaders(t)) == 1
    ]
    return min(candidates)[1] if candidates else None


def _use_layers(prompt, source, layers, source_size=None):
    """Bind a layered request's source image and layer count. The layers keep the
    template's own size: the source's aspect, longest side capped where the template
    scales its source (ImageScaleToMaxDimension), not RF's Create size."""
    loads = [key for key, node in prompt.items() if node["class_type"] == "LoadImage"]
    counts = [node for node in prompt.values() if "layers" in node["inputs"]]
    if len(loads) != 1 or not counts:
        raise ValueError("the layer template needs one source image and a layer count")
    prompt[loads[0]]["inputs"]["image"] = source
    for node in counts:
        node["inputs"]["layers"] = layers
    caps = [
        node["inputs"].get("largest_size")
        for node in prompt.values()
        if node["class_type"] == "ImageScaleToMaxDimension"
    ]
    if not source_size or not caps or not isinstance(caps[0], int):
        return
    scale = caps[0] / max(source_size)
    width, height = (max(16, round(side * scale / 16) * 16) for side in source_size)
    for node in counts:
        if isinstance(node["inputs"].get("width"), int):
            node["inputs"]["width"] = width
        if isinstance(node["inputs"].get("height"), int):
            node["inputs"]["height"] = height


def inpaint_template_for(model):
    """The model's official inpaint template, by ComfyUI class, or None."""
    from ruinedfooocus.backends.comfy import template_classes

    path = _resolve(model)
    model_class = native_class(path) if path is not None else None
    if not model_class:
        return None
    candidates = [
        (-int(template_index().get(t, {}).get("usage") or 0), t)
        for t in template_classes.templates_for(model_class)
        if "Inpainting" in (template_index().get(t, {}).get("tags") or [])
        and len(image_loaders(t)) == 1
    ]
    return min(candidates)[1] if candidates else None


def edit_sources(data):
    """The source image, then any reference images, as PIL images."""
    from PIL import Image

    # A masked request carries its source as main_view.
    source = data.get("input_image")
    if source is None:
        source = data.get("main_view")
    images = [source, *(data.get("reference_images") or [])]
    return [image for image in images if isinstance(image, Image.Image)]


@lru_cache(maxsize=4096)
def _names_file(template_id, wanted):
    """Whether a workflow names a file (in lower case) anywhere. One edit asks several times,
    and reading all of a class's workflows takes up to 40 ms."""
    try:
        return wanted in json.dumps(template_document(template_id)).lower()
    except (OSError, ValueError):
        return False


def edit_template_for(model, count=1):
    """The model's official edit template, by ComfyUI class, for ``count`` images.

    Among the class's templates tagged Image Edit (else Style Reference) that
    take between one and ``count`` images, the one using the most, then the most used.
    """
    from ruinedfooocus.backends.comfy import template_classes

    path = _resolve(model)
    model_class = native_class(path) if path is not None else None
    if not model_class:
        return None
    # An Image Edit template first; a model without one (Krea 2) edits through
    # its Style Reference template, which redraws the prompt in the source's style.
    # A template that names this very file comes first: FLUX.2 has edit templates for
    # Dev and Klein that need different text encoders, and the class alone picked
    # Dev's for a Klein model (its 17 GB encoder downloaded for nothing).
    wanted = Path(path).name.lower()
    for tag in ("Image Edit", "Style Reference"):
        candidates = []
        for template_id in template_classes.templates_for(model_class):
            entry = template_index().get(template_id, {})
            if tag not in (entry.get("tags") or []):
                continue
            loaders = len(image_loaders(template_id))
            own = _names_file(template_id, wanted)
            # The file's own template may take more images than given (Klein KV's
            # takes two references): the spare inputs repeat the last image.
            if 1 <= loaders and (loaders <= count or own):
                candidates.append(
                    (
                        not own,
                        # The one for this many images: a plain edit of one picture got
                        # MiniMax's character swap, which takes two.
                        loaders > count,
                        abs(loaders - count),
                        -int(entry.get("usage") or 0),
                        template_id,
                    )
                )
        if candidates and all(row[0] for row in candidates):
            # A copy under another name (Klein 4B in INT8) is the same model as the file a
            # workflow names: by the class alone it got FLUX.2 Dev's text encoder.
            near = closest_variant([row[-1] for row in candidates], wanted)
            candidates = [row for row in candidates if row[-1] in near]
        if candidates:
            return min(candidates)[-1]
    return None


def instruction_edit_template_for(model):
    """The template of a model that edits a picture by instruction (FLUX.2 Klein, Qwen Image
    Edit, MiniMax H3), or None: one that only borrows a picture's style redraws it all."""
    template = edit_template_for(model) if model else None
    tags = template_index().get(template, {}).get("tags") or []
    return template if "Image Edit" in tags else None


# A smaller picture has no detail worth keeping: the model's larger, sharper one is the result.
DETAILED_SOURCE = 1024
# "Remove something" in the Editor, and the same in words.
REMOVAL = re.compile(r"\s*(remove|erase|delete)\b", re.I)


def limited_edit(data, source=None):
    """What an instruction edit may change: a painted area and how strongly, as {"mask",
    "grow", "strength"}; None when it may change everything.

    These models often change more than was asked: "slightly brighter sky" bleached a whole
    banner, text included."""
    if data.get(WORKFLOW_KEY):
        return None
    from ruinedfooocus.features.models.effective_image_plan import get_effective_image_plan

    if data.get("inpaint_toggle"):
        if source is None or (source["mask"] is None and not any(source["margins"])):
            return None
        model = _model_path(data, get_effective_image_plan(data))
        if inpaint_template_for(model) or native_class(model) in ENCODED_INPAINT_CLASSES:
            return None
        if not instruction_edit_template_for(model):
            return None
        if any(source["margins"]):
            return {"margins": source["margins"], "feather": source["feather"]}
        strength = source["denoise"]
        return {
            "mask": source["mask"],
            "grow": source["grow"],
            "strength": strength,
            "keep": True,
            "painted": strength == 1,
            "removal": strength == 1 and _is_removal(data),
        }
    strength, keep = float(data.get("edit_strength") or 1), bool(data.get("edit_keep"))
    if not edit_request(data) or (strength == 1 and not keep):
        return None
    sources = edit_sources(data)
    if strength == 1 and sources and max(sources[0].size) < DETAILED_SOURCE:
        return None
    model = _model_path(data, get_effective_image_plan(data))
    if not instruction_edit_template_for(model):
        return None
    areas = strength == 1 and bool(data.get("edit_areas"))
    return {"mask": None, "grow": 0, "strength": strength, "keep": True, "areas": areas}


# An outpaint by instruction: the new sides are marked, and the model is told to fill them.
# Gray was often taken for a wall or a sky and left as it was.
BLANK_SIDES = (255, 0, 255)


def _is_removal(data):
    """A painted "Remove ...": the place is emptied before the model looks. It clings to what it
    sees, and told to remove a bicycle it took away one wheel."""
    return bool(REMOVAL.match(str(data.get("prompt") or data.get("positive_prompt") or "")))


REMOVAL_INSTRUCTION = (
    "Replace the solid magenta area with a natural continuation of what is around it: the same "
    "background, surfaces, light, perspective and style go on without a visible border. Nothing "
    "stands there: no object, person, shadow or text. No magenta remains. Keep the rest of the "
    "picture exactly as it is."
)


# What a painted request names when it isn't a sentence: "a camera icon", "the logo".
NAMED_THING = re.compile(
    r"\s*(?:an?|the|one|two|three|small|new)\b[^.!?\n]{2,80}[.!?]?\s*\Z", re.IGNORECASE
)
SMALL_SIGN = re.compile(r"\b(?:icon|symbol|pictogram|button|badge|emblem|sign)s?\b", re.IGNORECASE)


def _painted_instruction(prompt, mask):
    """A painted request that only names a thing, as an instruction: the model sees the
    picture, not the paint, and drew one large lens over a row of small icons for "a camera
    icon". ``mask``: the painted place within the picture the model gets."""
    prompt = str(prompt or "")
    box = mask.convert("L").point(lambda value: 255 if value > 127 else 0).getbbox()
    if box is None or not NAMED_THING.match(prompt):
        return prompt
    across = (box[0] + box[2]) / 2 / mask.width
    down = (box[1] + box[3]) / 2 / mask.height
    side = "left" if across < 0.36 else "right" if across > 0.64 else ""
    height = "top" if down < 0.36 else "bottom" if down > 0.64 else ""
    place = f"{height} {side}".strip() or "middle"
    share = max(1, round(100 * (box[2] - box[0]) / mask.width))
    thing = prompt.strip().rstrip(".!?")
    words = (
        f"Replace what is at the {place} of the picture, about {share}% of its width, with "
        f"{thing}. It fits completely into that place, with nothing cut off."
    )
    if SMALL_SIGN.search(thing):
        words += (
            " Draw it as simply and as small as the other icons beside it: the same size, "
            "color, line thickness and background."
        )
    return words + " Everything else stays exactly as it is."


def _outpaint_instruction(margins, prompt):
    sides = [
        name for name, size in zip(("left", "top", "right", "bottom"), margins, strict=True) if size
    ]
    where = " and ".join([", ".join(sides[:-1]), sides[-1]]) if len(sides) > 1 else sides[0]
    text = (
        f"Replace the solid magenta area on the {where} with a natural continuation of the "
        "picture: the same scene, background, objects, light, perspective and style go on "
        "without a visible border, and whatever is cut off at the old edge is completed. "
        "No magenta remains. Add no new text, letters, signs or logos. Keep the existing "
        "picture exactly as it is."
    )
    prompt = str(prompt or "").strip()
    return f"{text} The scene: {prompt}" if prompt else text


def _staged_limited_edit(image, limit, stage):
    """(the picture to edit, what puts it back): the surroundings of a small painted area,
    which the model then sees at its full working size, or the whole picture."""
    from PIL import Image

    from ruinedfooocus.features.image_editing import inpaint_zoom

    image = image.convert("RGB")
    if limit.get("margins"):
        canvas, _, seam = inpaint_zoom.extend(image, limit["margins"], limit["feather"])
        back = {
            "image": stage(canvas),
            "mask": stage(seam),
            "box": (0, 0, *canvas.size),
        }
        blank = Image.new("RGB", canvas.size, BLANK_SIDES)
        blank.paste(image, limit["margins"][:2])
        return blank, back
    box = (0, 0, *image.size)
    if limit["mask"] is None:
        seam = Image.new("L", image.size, 255)
    else:
        mask = limit["mask"].convert("L").resize(image.size)
        # With only "22" of a date painted the model saw "22 DEC" and squeezed all of
        # "24 DEC 2026" into it: a small place needs the line it stands in.
        least = max(640, round(0.3 * max(image.size)))
        box = inpaint_zoom.region(mask, limit["grow"], least=least) or box
        seam = inpaint_zoom.seam(mask, box, limit["grow"], SEAM_BLUR // 2)
    back = {"image": stage(image), "mask": stage(seam), "box": box}
    if limit["keep"]:
        back["strength"] = limit["strength"]
        back["areas"] = limit.get("areas", False)
        back["painted"] = limit.get("painted", False)
    part = image.crop(box)
    if limit.get("removal") and limit["mask"] is not None:
        clean = inpaint_zoom.without_strokes(part, mask.crop(box))
        back["emptied"] = clean is part
        if clean is part:
            clean = inpaint_zoom.blanked(part, mask.crop(box), limit["grow"], BLANK_SIDES)
        part = clean
    return part, back


def template_size(model_name, picked=""):
    """(template id, (width, height), size step) of the model's Text to Image (or
    Text to Video) template, or of the workflow ``picked`` for it.

    None when the model has no such template.

    The template's default canvas is ComfyUI's own size for that model; resolution
    choices put it first and derive the other orientations from its pixel budget.
    """
    try:
        template = picked or template_for(model_name)
        if template is None:
            return None
        if template == basic_template() and native_class(model_name) != BASIC_GRAPH_CLASS:
            # The plain graph's canvas belongs to its own class; keep the model's sizes.
            return None
        found = _workflow_size(template)
    except Exception:  # No template data or ComfyUI not initialised: use RF's own sizes.
        return None
    return (template, tuple(found[0]), found[1]) if found else None


@remembered("size")
def _workflow_size(template):
    """[(width, height), size step] of a workflow's own canvas, or None."""
    try:
        flow = workflow(template)
    except wt.TemplateError:
        return None
    defaults = {control.name: control.default for control in flow.controls}
    candidates = [(defaults.get("width"), defaults.get("height"))]
    bound = roles(flow)
    if "width" in bound and "height" in bound:
        candidates.insert(0, (bound["width"].default, bound["height"].default))
    step = None
    candidates += [
        (node["inputs"].get("width"), node["inputs"].get("height"))
        for node in flow.prompt.values()
        if _latent(node)
    ]
    for node in flow.prompt.values():
        # Most templates size the canvas with ComfyUI's own ResolutionSelector.
        if node["class_type"] == "ResolutionSelector":
            inputs = node["inputs"]
            try:
                from comfy_extras.nodes_resolution import ResolutionSelector

                step = inputs["multiple"] if type(inputs.get("multiple")) is int else step
                candidates.append(
                    tuple(
                        ResolutionSelector.execute(
                            inputs["aspect_ratio"], inputs["megapixels"], inputs["multiple"]
                        ).result
                    )
                )
            except (ImportError, KeyError, TypeError, ValueError):
                continue
    for size in candidates:
        if all(type(value) is int and 256 <= value <= 4096 for value in size):
            return [list(size), step]
    return None


@lru_cache(maxsize=1024)  # Every template, with and without its picture.
def _converted(template_id, with_image=False):
    workflow_runner.ensure_builtin_nodes()
    path = wt.template_file(template_id)
    if path is None:
        raise FileNotFoundError(f"no template {template_id}")
    flow = wt.load(
        path,
        enable=("LoadImage",) if with_image else (),
    )
    from ruinedfooocus.backends.comfy import song_nodes

    song_nodes.adapt(flow.prompt)
    return _with_own_defaults(flow, OWN_DEFAULTS.get(template_id) or {})


# Where RF starts with another value than the workflow's author: {template: {input: value}}.
OWN_DEFAULTS = {
    # The author's example words would be sung, or danced, when the field is left alone.
    "audio_minimax_music_3": {"lyrics": ""},
    "audio_yue2_music_cover": {"value_1": ""},
    "video_wan_animate2": {"text_2": ""},
    # "Improve my prompt first" needs a language model of its own here (9B or 27B): it is
    # downloaded when the user turns it on.
    # MOSS-Image has it in its own text encoder; it stays off like the others.
    "image_moss_image_t2i": {"switch": False},
    "image_flux3_klein_t2i": {"switch": False},
    "image_flux3_klein_distilled_t2i": {"switch": False},
    "image_minimax_h3_image_t2i": {"switch": False},
    "image_ming_image_01_design_t2i": {"switch": False},
}


def _with_own_defaults(flow, values):
    for place, control in enumerate(flow.controls):
        if control.name in values:
            value = values[control.name]
            for node, widget in ((control.node, control.widget), *control.also):
                flow.prompt[node]["inputs"][widget] = value
            flow.controls[place] = replace(control, default=value)
    return flow


def workflow(template_id, with_image=False):
    """The template converted for ComfyUI's executor. ``with_image`` runs its optional
    input image, which the template ships bypassed. Converted once; its file menus are
    read again, so a model installed meanwhile is offered."""
    flow = _converted(template_id, with_image)
    for control in flow.controls:
        if control.kind == "COMBO" and control.node in flow.prompt:
            node_class = _node_class(flow.prompt[control.node]["class_type"])
            _, options = wt.widget_schema(node_class, control.widget)
            if options.get("choices") and options["choices"] != control.options.get("choices"):
                control.options["choices"] = options["choices"]
    return flow


workflow.cache_clear = _converted.cache_clear


def loaded_names(template_id) -> set:
    """File names the workflow loads with its default settings (bypassed nodes and
    switched-off branches, e.g. an unused Lightning LoRA, are left out)."""
    flow = workflow(template_id)
    prompt = wt.prune(copy.deepcopy(flow.prompt), result_outputs(flow.prompt, flow.outputs))
    return {
        value
        for node in prompt.values()
        for value in node["inputs"].values()
        if isinstance(value, str)
    }


LATENT_NODES = ("EmptyLatentImage",)
# Nodes that take the prompt and the picture's size together. MiniMax H3's workflow sizes
# its node with a selector set to a square: a wide banner came out 4096x4096.
SIZED_PROMPT_NODES = ("MiniMaxH3ImageConditioning", "PH3ImageConditioning")


def _latent(node):
    """An empty latent canvas, or a video latent sized by width, height and length
    (Wan22ImageToVideoLatent, WanImageToVideo...)."""
    kind = node["class_type"]
    return (kind.startswith("Empty") and "Latent" in kind) or {
        "width",
        "height",
        "length",
    } <= set(node["inputs"])


# Inputs that set a video's frame rate (CreateVideo's fps, LTXV's frame_rate).
FRAME_RATE_WIDGETS = ("fps", "frame_rate")


def frame_rate_controls(prompt):
    """[(node, widget)] of every literal frame rate in the graph: a template that
    sets it on several nodes (conditioning and the video writer) keeps them equal."""
    return [
        (key, widget)
        for key, node in prompt.items()
        for widget in FRAME_RATE_WIDGETS
        if isinstance(node["inputs"].get(widget), (int, float))
        and not isinstance(node["inputs"].get(widget), bool)
    ]


def audio_duration_controls(prompt):
    """[(node, widget)] of literal audio duration inputs (seconds / duration)."""
    return [
        (key, widget)
        for key, node in prompt.items()
        for widget in ("seconds", "duration")
        if (widget == "seconds" and _latent(node))
        or (widget == "duration" and "audio" in str(node.get("class_type", "")).lower())
        if isinstance(node["inputs"].get(widget), (int, float))
        and not isinstance(node["inputs"].get(widget), bool)
    ]


def _linked_size(flow, consumers, node, widget):
    """The control behind a width or height that comes over a link: where the template sets
    it, so everything that shares it (a scheduler, the first of two stages at half the size)
    follows. None when it is measured from a picture or video."""
    prompt = flow.prompt
    link = prompt[node]["inputs"][widget]
    for _ in range(4):
        source = prompt.get(str(link[0])) or {}
        kind = str(source.get("class_type"))
        if kind == "ComfyMathExpression":  # Half the size for the first stage.
            links = [value for value in source["inputs"].values() if isinstance(value, list)]
            if len(links) != 1:
                return None
            link = links[0]
        elif kind.startswith("PrimitiveInt"):
            value = source["inputs"].get("value")
            if isinstance(value, list):
                value = _selected_size(prompt, value)
                if value is None:
                    return None
            own = next(
                (c for c in flow.controls if (c.node, c.widget) == (str(link[0]), "value")), None
            )
            return own or wt.Control(f"_rf_{widget}", str(link[0]), "value", value, label=widget)
        elif (value := _selected_size(prompt, link)) is not None:
            users = [
                (key, name)
                for key, name in consumers.get(str(link[0]), [])
                if prompt[key]["inputs"][name][1] == link[1]
            ]
            (key, name), *rest = users
            return wt.Control(f"_rf_{widget}", key, name, value, label=widget, also=tuple(rest))
        else:
            return None
    return None


def _size_sources(prompt, link, depth=0):
    """The selectors and number boxes a size over a link is worked out from."""
    source = prompt.get(str(link[0])) or {}
    kind = str(source.get("class_type"))
    if kind == "ResolutionSelector":
        return {str(link[0])}
    value = source.get("inputs", {}).get("value")
    if kind.startswith("PrimitiveInt") and not isinstance(value, list):
        return {str(link[0])}
    if depth > 6 or not (kind.startswith("PrimitiveInt") or kind == "ComfyMathExpression"):
        return set()
    links = [item for item in source["inputs"].values() if isinstance(item, list)]
    return set().union(*(_size_sources(prompt, item, depth + 1) for item in links))


def _shared_size(flow, consumers, nodes):
    """The one control behind the size of several canvases (a second pass that enlarges, the
    next stretch of a video), or None when they do not share it."""
    links = {spot: flow.prompt[spot[0]]["inputs"][spot[1]] for spot in nodes}
    if not all(isinstance(link, list) for link in links.values()):
        return None
    sources = {spot: _size_sources(flow.prompt, link) for spot, link in links.items()}
    shared = set.intersection(*sources.values()) if sources else set()
    for (key, widget), found in sources.items():
        if len(shared) == 1 and found == shared:
            return _linked_size(flow, consumers, key, widget)
    return None


def _selected_size(prompt, link):
    """The width (slot 0) or height (slot 1) a ResolutionSelector gives, else None."""
    node = prompt.get(str(link[0])) or {}
    if node.get("class_type") != "ResolutionSelector":
        return None
    try:
        from comfy_extras.nodes_resolution import ResolutionSelector

        inputs = node["inputs"]
        size = ResolutionSelector.execute(
            inputs["aspect_ratio"], inputs["megapixels"], inputs["multiple"]
        ).result
        return int(size[link[1]])
    except (ImportError, KeyError, TypeError, ValueError, IndexError):
        return None


# Nodes whose seed changes the result. A prompt writer keeps its own.
SEEDED_NODES = (
    "KSampler",
    "KSamplerAdvanced",
    "SamplerCustom",
    "RandomNoise",
    "SeedNode",
    "TextEncodeAceStepAudio1.5",
    "RFTextEncodeAceStepAudio",
    "VAEDecodeTripoSplat",
)


def _job_seed(data, values, found):
    """The seed this run uses: the one bound to the template's seed input, else the job's."""
    seed = values.get(found["seed"].name) if "seed" in found else None
    if seed is None:
        try:
            seed = int(data.get("seed"))
        except (TypeError, ValueError):
            seed = -1
    return seed


def _set_by_hand(flow, chosen):
    """The chosen options' inputs as "node.widget", also of those the template's author named
    (PiD's second sampler: "seed")."""
    named = {f"{c.node}.{c.widget}" for c in flow.controls if c.name in chosen}
    return {*chosen, *named}


def _use_seed(prompt, seed, chosen=()):
    """Every stage starts from the job's seed. Templates with several samplers kept their
    own, so generating again gave the same result again. ``chosen``: "node.widget" names
    the user set."""
    if not isinstance(seed, int) or seed < 0:
        return
    for key, node in prompt.items():
        if node["class_type"] in SEEDED_NODES:
            for widget in ("seed", "noise_seed"):
                if type(node["inputs"].get(widget)) is int and f"{key}.{widget}" not in chosen:
                    node["inputs"][widget] = seed


def roles(flow):
    """{role: control} for the controls RF fills in."""
    consumers = {}
    for key, node in flow.prompt.items():
        for name, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2:
                consumers.setdefault(str(value[0]), []).append((key, name))

    def polarity(start):
        """Where a text goes. One that reaches both is the prompt: an edit's instruction
        also makes the picture-only half of its guidance (HiDream E1)."""
        other, seen, stack = None, set(), [start]
        while stack:
            key = stack.pop()
            if key in seen:
                continue
            seen.add(key)
            for target, name in consumers.get(key, []):
                if (
                    "system" in name
                    or "track" in name
                    or (name == "string" and flow.prompt[target]["class_type"] == "StringReplace")
                ):
                    # A prompt enhancer's instructions (TextGenerate's system_prompt, or
                    # the template the user's text is substituted into), not the prompt.
                    continue
                if name in ("negative", "neg"):
                    other = "negative"
                    continue
                if name in ("positive", "pos"):
                    return "positive"
                if name == "conditioning":  # On its way (Flux guidance), or a plain guider's.
                    other = other or "positive"
                stack.append(target)
        return other

    def feeds(start, names):
        """Whether the node's value reaches a sampler input called one of ``names``."""
        seen, stack = set(), [start]
        while stack:
            key = stack.pop()
            if key in seen:
                continue
            seen.add(key)
            for target, name in consumers.get(key, []):
                if name in names and "Sampler" in flow.prompt[target]["class_type"]:
                    return True
                stack.append(target)
        return False

    found = {}
    for control in flow.controls:
        widget, kind = control.widget, flow.prompt[control.node]["class_type"]
        if widget == "negative_prompt":
            role = "negative"
        elif widget in TEXT_WIDGETS:
            role = polarity(control.node) or "positive"
        elif control.name in PROMPT_INPUTS and polarity(control.node) != "negative":
            # A promoted prompt input, e.g. Qwen Image 2.1's prompt on the
            # refine-prompt switch (used as is unless the switch is on).
            role = "positive"
        elif (kind.startswith("PrimitiveString") and widget == "value") or (
            kind == "StringConcatenate" and widget in ("string_a", "string_b")
        ):
            # A string primitive, or the promoted part of a joined prompt (a subject
            # the template adds its own style words to), is the prompt only when it
            # reaches a text conditioning.
            role = polarity(control.node)
            if role is None:
                continue
            earlier = found.get(role)
            joined = [key for key, _name in consumers.get(control.node, [])]
            if (
                earlier is not None
                and any(key in joined for key, _name in consumers.get(earlier.node, []))
                and any(flow.prompt[key]["class_type"] == "StringConcatenate" for key in joined)
                and len(str(control.default or "")) > len(str(earlier.default or ""))
            ):
                # Of two texts that are joined, the longer is the scene; the other is a
                # LoRA's trigger word, which stays.
                del found[role]
        elif widget in ("seed", "noise_seed"):
            role = "seed"
        elif (
            kind.startswith("PrimitiveInt")
            and widget == "value"
            and feeds(control.node, ("seed", "noise_seed"))
        ):
            # A promoted seed box that the samplers' seeds are computed from
            # (SenseNova adds each pass's index to it).
            role = "seed"
        elif widget in ("width", "height", "steps", "cfg", "sampler_name", "scheduler", "denoise"):
            role = widget
        elif (widget == "tags" and "audio" in str(kind).lower()) or (
            # Music models name their description so, beside the lyrics (MiniMax Music 3,
            # YuE2): it is the prompt, the lyrics stay an option.
            widget in ("caption", "style") and "lyrics" in flow.prompt[control.node]["inputs"]
        ):
            role = polarity(control.node) or "positive"
        elif widget == "length" and _latent(flow.prompt[control.node]):
            role = "length"
        elif widget == "seconds" and _latent(flow.prompt[control.node]):
            role = "duration"
        elif widget in ("unet_name", "ckpt_name") and kind in MODEL_LOADERS:
            role = "model"
        else:
            continue
        found.setdefault(role, control)
    # Inputs the template does not promote are still set on its one node of the right
    # kind (a sampler, latent, noise or loader node). A linked size or seed (a
    # ResolutionSelector, a primitive) is replaced by RF's literal value. With two such
    # nodes (multi-stage templates) the template keeps its own value.
    unpromoted = {
        "steps": (SAMPLING_SOURCES["steps"][0], "steps"),
        "cfg": (SAMPLING_SOURCES["cfg"][0], "cfg"),
        "sampler_name": (SAMPLING_SOURCES["sampler_name"][0], "sampler_name"),
        "scheduler": (SAMPLING_SOURCES["scheduler"][0], "scheduler"),
        # SamplerCustom holds its own noise_seed (SDXL Turbo's official template).
        "seed": (
            ("KSampler", "RandomNoise", "KSamplerAdvanced", "SamplerCustom"),
            ("seed", "noise_seed"),
        ),
        "width": ((*LATENT_NODES, *SIZED_PROMPT_NODES), "width"),
        "height": ((*LATENT_NODES, *SIZED_PROMPT_NODES), "height"),
        "length": (LATENT_NODES, "length"),
        "duration": (LATENT_NODES, "seconds"),
        "model": (tuple(MODEL_LOADERS), ("unet_name", "ckpt_name")),
    }
    running = wt.prune(flow.prompt, flow.outputs)
    linked_defaults = sampling_used(running)
    for role, (classes, widgets) in unpromoted.items():
        if role in found:
            continue
        widgets = (widgets,) if isinstance(widgets, str) else widgets
        sampling = role in ("steps", "cfg", "sampler_name", "scheduler")
        nodes = [
            (key, widget)
            # Sampling is read from the nodes that run: a template's other branch
            # (a second sampler behind a switch) does not hide it.
            for key, node in (running if sampling else flow.prompt).items()
            if (
                sampling_node(role, node["class_type"])
                if sampling
                else node["class_type"] in classes
            )
            or (classes[: len(LATENT_NODES)] == LATENT_NODES and _latent(node))
            for widget in widgets
            if widget in node["inputs"]
            and (
                role in ("seed", "width", "height", "length")
                or (role in ("steps", "cfg") and role in linked_defaults)
                or not isinstance(node["inputs"][widget], list)
            )
        ]
        if len(nodes) > 1 and role in ("width", "height"):
            bound = _shared_size(flow, consumers, nodes)
            if bound is not None:
                found[role] = bound
        if len(nodes) == 1:
            key, widget = nodes[0]
            if role in ("width", "height") and isinstance(flow.prompt[key]["inputs"][widget], list):
                bound = _linked_size(flow, consumers, key, widget)
                if bound is not None:
                    found[role] = bound
                    continue
                if any(
                    n["class_type"] in ("CreateVideo", "SaveVideo") for n in flow.prompt.values()
                ):
                    continue  # The picture or video it works from sets the size.
            found[role] = wt.Control(
                f"_rf_{role}",
                key,
                widget,
                linked_defaults.get(role, flow.prompt[key]["inputs"][widget]),
                label=role,
            )
    rates = frame_rate_controls(flow.prompt)
    if rates and "frame_rate" not in found:
        key, widget = rates[0]
        found["frame_rate"] = wt.Control(
            "_rf_frame_rate", key, widget, flow.prompt[key]["inputs"][widget], label="frame_rate"
        )
    if "positive" not in found or "negative" not in found:
        texts = {"positive": [], "negative": []}
        for key, node in flow.prompt.items():
            value = node["inputs"].get("text")
            if node["class_type"] == "CLIPTextEncode" and isinstance(value, str):
                texts[polarity(key) or "positive"].append(key)
        for role, keys in texts.items():
            said = {flow.prompt[key]["inputs"]["text"] for key in keys}
            # The same words in several encoders (SDXL's base and refiner) are one prompt.
            if role not in found and len(said) == 1:
                found[role] = wt.Control(
                    f"_rf_{role}",
                    keys[0],
                    "text",
                    said.pop(),
                    also=tuple((key, "text") for key in keys[1:]),
                )
    for role in ("positive", "negative"):
        # FLUX.1's and SD3's encoder takes the prompt once per text model.
        parts = [
            (key, name)
            for key, node in flow.prompt.items()
            if node["class_type"].startswith("CLIPTextEncode")
            for name in ("t5xxl", "clip_l", "clip_g", "text_g", "text_l")
            if isinstance(node["inputs"].get(name), str) and (polarity(key) or "positive") == role
        ]
        if role not in found and parts and len({key for key, _name in parts}) == 1:
            (key, name), *rest = parts
            found[role] = wt.Control(
                f"_rf_{role}", key, name, flow.prompt[key]["inputs"][name], also=tuple(rest)
            )
    for role in ("positive", "negative"):
        if role in found:
            continue
        # One literal prompt field on another node that reaches this conditioning
        # (Flux 3's layout prompt).
        fields = [
            (key, name)
            for key, node in flow.prompt.items()
            if node["class_type"] != "CLIPTextEncode"
            for name in ("prompt", "text", "tags")
            if isinstance(node["inputs"].get(name), str) and polarity(key) == role
        ]
        if len(fields) == 1:
            key, name = fields[0]
            found[role] = wt.Control(f"_rf_{role}", key, name, flow.prompt[key]["inputs"][name])
    for role in ("positive", "negative"):
        control = found.get(role)
        text = control and flow.prompt[control.node]["inputs"].get(control.widget)
        if not isinstance(text, str) or not text.strip():
            continue
        # A second part of the workflow with the same words (the next stretch of a video).
        twins = [
            (key, control.widget)
            for key, node in flow.prompt.items()
            if node["class_type"] == flow.prompt[control.node]["class_type"]
            and node["inputs"].get(control.widget) == text
            and (key, control.widget) not in ((control.node, control.widget), *control.also)
            and polarity(key) == role
        ]
        if twins:
            found[role] = replace(control, also=(*control.also, *twins))
    return found


def template_roles(model, picked=""):
    """The inputs RF fills when Create runs this model's template, or None (native).

    None when the model has no template that can run. Otherwise a set such as {"positive", "negative", "seed",
    "width", "steps", "cfg"}: Create shows only the controls the template takes.
    """
    try:
        template = picked or template_for(model)
        facts = _run_facts(template) if template else None
        return frozenset(facts["roles"]) if facts else None
    except Exception:  # No template data or ComfyUI not initialised: every control stays.
        return None


@remembered("run facts")
def _run_facts(template_id):
    """The inputs a workflow takes and what it samples with; None for one that cannot run."""
    try:
        flow = workflow(template_id)
    except wt.TemplateError:
        return None
    try:
        # A switch's default branch decides linked values (a Turbo/Lightning toggle that
        # picks steps and CFG), as ComfyUI runs the template.
        sampling = sampling_used(wt.prune(flow.prompt, flow.outputs))
    except wt.TemplateError:
        sampling = {}
    return {
        "roles": sorted(roles(flow)),
        "sampling": sampling,
        "without_cfg": any(n["class_type"] == "BasicGuider" for n in flow.prompt.values()),
    }


def distilled_sampling(model, template_id) -> dict:
    """Steps and CFG for a distilled model running the base model's template, else {}.

    ComfyUI has a text-to-image template for FLUX.2 Klein 9B *base* only (20 steps, CFG
    5). The distilled files (9B, 9B KV) are made for 4 steps without guidance: with the
    base values they took five times as long and came out harsh. Their numbers are in the
    distilled sibling's edit template."""
    from ruinedfooocus.backends.comfy import template_classes

    rows = template_classes.load()
    row = rows.get(template_id) or {}
    base = _variant_words(row.get("file") or "")
    mine = _variant_words(Path(str(model or "")).name)
    if "base" not in base or "base" in mine or not (base - {"base"}) <= mine:
        return {}
    for sibling, other in rows.items():
        if other.get("class") == row.get("class") and (
            _variant_words(other.get("file") or "") == base - {"base"}
        ):
            found = template_sampling("", sibling)
            values = {key: found[key] for key in ("steps", "custom_steps", "cfg") if key in found}
            if values:
                return values
    return {}


FEW_STEPS = re.compile(r"turbo|lightning|few.?step|distill|hyper|lcm", re.I)


# How strongly, and for which part of a Turbo run, the negative prompt counts. With 2 the
# colours turned harsh, with 3 burnt.
EARLY_CFG = 1.5
EARLY_PART = 0.3


def few_step_mode(template_id, chosen=None) -> bool:
    """Whether a workflow's Turbo or Lightning switch is on: it brings its own steps."""
    try:
        found = options(template_id)
        # By name or label, as ``_chosen_options`` applies them.
        values = {}
        values.update(_chosen_options(template_id, chosen or {}, values))
        return any(
            option["kind"] == "BOOLEAN"
            and FEW_STEPS.search(str(option["label"]))
            and bool(values.get(option["name"], option["default"]))
            for option in found
        )
    except Exception:
        return False


def maker_sampling(model) -> dict:
    """What a custom model's maker recommends (Civitai, Hugging Face), from the cache.

    {} for a file ComfyUI has a workflow for: that workflow is made for it. The order is
    ComfyUI's workflow for the file, the maker, the family's workflow."""
    from ruinedfooocus.backends.comfy import template_classes

    name = Path(str(model or "")).name
    if not name or template_classes.template_for_file(name):
        return {}
    settings = getattr(sys.modules.get("ruinedfooocus.app.state"), "performance_settings", None)
    if settings is None:
        return {}
    try:
        samplers, schedulers = settings.sampling_choices()
        found = settings.model_recommendations.details(name, samplers, schedulers)["recommended"]
    except Exception:  # Unreadable cache: the workflow's own values.
        return {}
    values = {key: found[key] for key in ("cfg", "sampler_name", "scheduler") if key in found}
    if "custom_steps" in found:
        values["steps"] = values["custom_steps"] = found["custom_steps"]
    if values.get("sampler_name", "").startswith("euler") and "scheduler" not in values:
        # SDXL cards write "Euler a" for the plain schedule and "... Karras" for the
        # other, which the family's workflow uses.
        if str(native_class(_resolve(model))).startswith("SDXL"):
            values["scheduler"] = "normal"
    return values


def own_sampling(model, template_id, chosen=None) -> dict:
    """The values this file runs with instead of the template's, or {}."""
    found = distilled_sampling(model, template_id)
    if found or few_step_mode(template_id, chosen):
        return found
    return maker_sampling(model)


def template_sampling(model, picked=""):
    """The steps, CFG, sampler and scheduler the model's template runs with by default.

    Empty when the model has no template or the template has several samplers (its
    values are then per sampler and RF leaves them alone).
    """
    try:
        template = picked or template_for(model)
        if not template:
            return {}
        found = dict((_run_facts(template) or {}).get("sampling") or {})
        if not model:
            return found
        # Only settings the workflow has: no CFG for one that samples without guidance.
        own = own_sampling(model, template)
        return {**found, **{key: value for key, value in own.items() if key in found}}
    except Exception:  # No template data or ComfyUI not initialised.
        return {}


OPTIONS_KEY = "comfy_template_options"
OPTION_KINDS = (
    "BOOLEAN",
    "INT",
    "FLOAT",
    "STRING",
    "COMBO",
    "COLOR",
    "BOX",
    "BOXES",
    "CURVE",
    "COLORS",
)
# ComfyUI's structured widgets, as the kind of option RF shows an editor for: a
# crop region, bounding boxes with their text, a tone curve, a colour palette.
STRUCTURED_KINDS = {
    "BOUNDING_BOX": "BOX",
    "BOUNDING_BOXES": "BOXES",
    "CURVE": "CURVE",
    "COLORS": "COLORS",
}
STRUCTURED_LABELS = {"BOXES": "Layout boxes", "COLORS": "Color palette"}
# Widget state a node's own editor keeps, with no effect of its own on the result
# (the bounding-box canvas's last upstream value, a camera preview's view), and
# inputs RF fills itself.
INTERNAL_WIDGETS = frozenset(
    {
        ("CreateBoundingBoxes", "last_incoming"),
        ("CameraAngle", "view"),
        ("Load3DAdvanced", "viewport_state"),
        ("Load3D", "viewport_state"),
        # The 3D model to work on: RF puts the source model there.
        ("Load3DAdvanced", "model_file"),
        ("Load3D", "model_file"),
        # The score comes from its own node, and "Mode" sets both nodes.
        ("YuE2GenerateABC", "mode"),
        ("TextEncodeAceMusicFlash", "use_abc"),
        *(
            ("TextEncodeAceMusicFlash", f"abc_{part}")
            for part in ("temperature", "top_k", "top_p", "repetition_penalty", "penalty_window")
        ),
    }
)
# Nodes whose widgets are implementation, not settings: a GLSL pass's shader
# source and output sizing (the adjustment's own values reach it as inputs).
INTERNAL_NODES = frozenset({"GLSLShader"})
MODEL_FILE_SUFFIXES = (".safetensors", ".gguf", ".ckpt", ".pt", ".pth", ".bin", ".sft")


# Template authors title primitive boxes after their type: "Int (Steps)", "Boolean(Enable PE)".
TYPED_TITLE = re.compile(r"^(?:Int|Float|Boolean|Bool|Text|String)\s*\((.+)\)$", re.IGNORECASE)


# Misspellings in shipped templates' labels; only the label shown changes.
LABEL_TYPOS = {"Setps": "Steps", "Lantent": "Latent", "Fram": "Frame"}
# Labels only their author understands, and one name for the same switch everywhere.
PLAIN_LABELS = {
    **dict.fromkeys(
        (
            "enable pe",
            "enable pe?",
            "prompt enhance",
            "prompt enhancement",
            "enable prompt enhancement",
            "enable prompt enhancer",
            "enable prompt upsampler",
            "enable prompt upsampling",
            "enable prompt refine?",
            "refine prompt",
            "use reprompt",
            "auto prompt",
        ),
        "Improve my prompt first",
    ),
    **dict.fromkeys(
        (
            "enable turbo mode",
            "turbo mode?",
            "enable turbo lora",
            "enable lightning lora",
        ),
        "Turbo mode",
    ),
    "abc planning": "Plan the melody first",
    "audio start": "Start at (seconds)",
    "auto resize input": "Resize the picture to fit",
    "batch sizes": "Clips at once",
    "bypass first frame": "Ignore the first frame",
    "chunk length": "Frames per part",
    "enable context window": "Longer videos in parts",
    "fps": "Frame rate",
    "frame counts": "Frame count",
    "full": "Steps",
    "ignore first frame?": "Ignore the first frame",
    "ignore first frame？": "Ignore the first frame",
    "length": "Frame count",
    "lightning lora": "Steps",
    "llm thinking mode": "Think before improving",
    "mask expand": "Grow the mask",
    "multiline - character prompt": "Describe the character",
    "num gaussians": "Number of points",
    "primitiveint": "Person number",
    "query": "What to find",
    "ref max size": "Largest reference size",
    "sam3 image object": "Who in the picture",
    "sam3 mask object": "What to replace",
    "sam3 object mask prompt": "What to remove",
    "sam3 video object": "Who in the video",
    "slg": "Cleaner structure",
    "stick width": "Line width",
    "strength model": "LoRA strength",
    "switch to image edit": "Change a picture",
    "trajectory json": "Motion path (JSON)",
}
# What a node does, for its settings' group: "Noise schedule: shift", not "Model
# Sampling SD3: shift".
PLAIN_NODES = {
    "BakeAmbientOcclusion": "Baked shadows",
    "BakeNormalMapFromMesh": "Fine surface detail",
    "CFGNorm": "Even out guidance",
    "CFGOverride": "Guidance for part of the steps",
    "CLIPVisionEncode": "Picture reading",
    "ControlNetInpaintingAliMamaApply": "Inpainting control",
    "CreateCameraInfo": "Camera of the preview",
    "DecimateMesh": "Fewer triangles",
    "ImageCompositeMasked": "Put back into the picture",
    "Ideogram4Scheduler": "Noise schedule",
    "ImageCropToMask": "Cut out the figure",
    "ImageCropV2": "Cut out a side",
    "MeshSmoothNormals": "Smooth shading",
    **dict.fromkeys(
        (
            "MiniMaxMusic3TextEncode",
            "RFYuE2Music",
            "YuE2GenerateMusic",
            "TextEncodeAceMusicFlash",
            "RFTextEncodeAceStepAudio",
        ),
        "Song writing",
    ),
    **dict.fromkeys(("YuE2GenerateABC", "AceMusicFlashGenerateABC"), "Melody plan"),
    "MoGeInference": "Camera and depth",
    "MoGeGeometryToFOV": "Camera angle",
    "MOSSImageControl": "Color and depth control",
    "Pixal3DMultiViewConditioning": "Camera angle",
    "RemeshMesh": "Rebuild the surface",
    "RenderSplat": "Preview video",
    "RescaleCFG": "Soften guidance",
    "SkipLayerGuidanceDiTSimple": "Cleaner structure",
    "SplatToMesh": "Surface from the points",
    "TemporalScoreRescaling": "Detail balance",
    "GrowMask": "Mask edge",
    "ImageBlur": "Mask edge",
    "TextGenerate": "Prompt writer",
    "TextGenerateV2": "Prompt writer",
    "Trellis2TextureGuide": "Colours from the picture",
    "Trellis2UpsampleStage": "Fine shape",
    "UnwrapMesh": "Texture layout",
    "VaeDecodeStructureTrellis2": "Rough shape",
    "VoxelToMesh": "Build the surface",
}
# What only matters to someone who tunes a workflow: under Advanced.
TECHNICAL_LABELS = re.compile(
    r"^(?:(?:model )?attention(?: backend)?|(?:cache |weight )?dtype|cache device|"
    r"max length|llm max token|system prompt.*|prompt enhancer seed|latent format|"
    r"sigmas?|output (?:bit depth|color space|chroma subsampling|normalization)|enable preview|"
    r"tiled decode|split latent.*|inference batch size|normalization|prediction|sampling|"
    r"model sampling|scale method|resize method|cleaner structure|clips at once|"
    r"pan2 rewriter policy|enable classifier|degrade sigma|previous frame count.*|"
    r"frames per part|fragment length|segment index)(?: \(.*\))?$",
    re.I,
)


def _control_label(control):
    label = str(control.label or control.name).replace("_", " ").strip()
    match = TYPED_TITLE.match(label)
    if match:
        label = match.group(1).strip()
    for wrong, right in LABEL_TYPOS.items():
        label = re.sub(rf"\b{wrong}\b", right, label)
    plain = PLAIN_LABELS.get(label.lower())
    if plain is not None:
        return plain
    return label[:1].upper() + label[1:].lower() if label else label


def option_names(template_id):
    """What a list of workflows shows of ``options``: their names, not their choices, which
    include the installed files."""
    try:
        return _option_names(template_id)
    except wt.MissingNode:
        return []


@remembered("option names")
def _option_names(template_id):
    try:
        workflow(template_id)
    except wt.TemplateError:
        return []
    return [
        {key: option.get(key) for key in ("name", "label", "kind")}
        for option in options(template_id)
    ]


def options(template_id):
    """The template's own feature inputs (turbo mode, prompt enhancement, ...).

    Every input the template author promoted, except the ones RF fills in itself
    (prompts, seed, size, sampling values) and model-file choices, which RF selects
    and downloads. Each is a dict with name, label, kind, default and ComfyUI's
    range or choices for that widget.
    """
    try:
        kept = _kept_options(template_id)
        found = copy.deepcopy(kept) if kept is not None else _options(template_id)
        from ruinedfooocus.features.generation import mesh_picture, song_text

        found = song_text.plain_options(found, template_id)
        return mesh_picture.with_installed(found)  # Read live: models come and go.
    except Exception:  # No template data or ComfyUI not initialised: no options.
        return []


@remembered("options")
def _kept_options(template_id):
    """``options``, or None where a choice names this PC's processors: those are read live.

    Create waits for them before Generate can be clicked; the nodes take 7 seconds more."""
    try:
        found = _options(template_id)
    except wt.TemplateError:
        return []
    for option in found:
        choices = [str(choice) for choice in option.get("choices") or []]
        # A plain "gpu" is the node's own word; a PC's list names each card ("gpu:0").
        if "gpu" not in choices and any(re.match(r"(cpu|gpu|cuda|xpu)\b", c) for c in choices):
            return None
    return found


def _options(template_id):
    flow = workflow(template_id)
    mapped = {control.name for control in roles(flow).values()}
    # A value that only matters on one side of a switch (turbo vs normal steps) is
    # labelled with the promoted switch and the state it applies to.
    by_node = {control.node: control for control in flow.controls}
    branch = {}
    for node in flow.prompt.values():
        if "Switch" not in node["class_type"]:
            continue
        switch = node["inputs"].get("switch")
        toggle = by_node.get(str(switch[0])) if isinstance(switch, list) else None
        if toggle is None or toggle.kind != "BOOLEAN":
            continue
        name = _control_label(toggle).rstrip("?").strip()
        # A node both sides use (Anima's control node, under the turbo LoRA and
        # without it) applies either way: it gets no "(Turbo mode off)".
        try:
            outputs = result_outputs(flow.prompt, flow.outputs)
            target = (toggle.node, toggle.widget)
            reach = {state: _reachable(flow, outputs, {target: state}) for state in (True, False)}
        except Exception:  # A graph prune cannot read: label by the side alone.
            reach = None
        for side, state in (("on_true", "on"), ("on_false", "off")):
            source = node["inputs"].get(side)
            if not isinstance(source, list):
                continue
            key = str(source[0])
            if reach is not None and key in reach[state == "off"]:
                continue
            branch.setdefault(key, f"{name} {state}")
    result = []
    hidden_switches = _model_switch_nodes(flow.prompt)
    promoted_names = {(control.node, control.widget): control.name for control in flow.controls}
    for control in flow.controls:
        if control.name in mapped or control.kind not in OPTION_KINDS:
            continue
        if str(control.node) in hidden_switches:
            continue
        if control.kind == "COMBO" and (
            control.widget.endswith("_name")
            or not control.options.get("choices")
            or str(control.default).lower().endswith(MODEL_FILE_SUFFIXES)
        ):
            continue
        result.append(
            dict(
                name=control.name,
                label=_control_label(control)
                + (f" ({branch[control.node]})" if control.node in branch else ""),
                kind=control.kind,
                default=control.default,
                **{k: v for k, v in control.options.items() if k not in SCHEMA_ONLY},
                info=control.options.get("tooltip", ""),
                node=control.node,
                widget=control.widget,
                **_choice_condition(flow, control.node, control.widget, promoted_names),
            )
        )
    # Inputs RF fills together with one of its own fields (Qwen Image 2.1's prompt writer
    # takes the image's seed): a value set here would be overwritten.
    filled = {f"{node}.{widget}" for role in roles(flow).values() for node, widget in role.also}
    result += [option for option in _advanced_options(flow) if option["name"] not in filled]
    result = _described(
        _number_repeats(
            _box_extent(_acronyms(_short_labels(_known_conditions(_gate(flow, result)))))
        )
    )
    for option in result:
        if TECHNICAL_LABELS.match(option["label"]):
            option["advanced"] = True
    if not _makes_detailed_mesh(flow):
        return result
    from ruinedfooocus.features.generation import mesh_head, mesh_picture

    around = (
        mesh_picture.options(takes_views(template_id), mesh_head.applies(template_id))
        if mesh_picture.applies(template_id)
        else ()
    )
    for option in result:
        if _option_key(option["label"]) == "texture resolution":
            option["advanced"] = True  # Set by the 3D quality; its own default is Standard's.
    return [dict(option) for option in (MESH_QUALITY_OPTION, *around)] + result


# The workflows compute a fine shape, then rebuild it at 768 with 20 rounds of smoothing:
# hair, lace and buckles melt. These levels keep what was computed. The values belong to
# (node class, input); the texture size is an input the template author promoted. High
# leaves fine relief to the normal map: half a million triangles look the same as two
# million and open anywhere.
MESH_OWN = "rf.mesh_"  # RF's own 3D options: not inputs of a node.
MESH_QUALITY = MESH_OWN + "quality"
MESH_VIEWS = MESH_OWN + "views"  # The sides the shape is built from; for tests, not shown.
_FINE = {
    ("RemeshMesh", "resolution"): 1536,
    ("RemeshMesh", "smooth_iters"): 6,
    ("UnwrapMesh", "resolution"): 4096,
    # Between the islands of an 8K texture 6 pixels, not 2: seen from afar a model showed
    # its neighbours' colours as dots along the seams.
    ("UnwrapMesh", "padding"): 3,
    ("BakeNormalMapFromMesh", "resolution"): 4096,
    ("BakeAmbientOcclusion", "resolution"): 2048,
}
MESH_QUALITIES = {
    "Standard": {},
    "High": {**_FINE, ("DecimateMesh", "target_face_count"): 500_000, "texture": 8192},
    "Best": {
        **_FINE,
        ("Trellis2UpsampleStage", "target_resolution"): 2048,
        ("RemeshMesh", "resolution"): 2048,
        ("RemeshMesh", "smooth_iters"): 5,
        ("DecimateMesh", "target_face_count"): 3_000_000,
        "texture": 8192,
    },
}
MESH_QUALITY_OPTION = {
    "name": MESH_QUALITY,
    "label": "3D quality",
    "kind": "COMBO",
    "default": "High",
    "choices": list(MESH_QUALITIES),
    # Each choice says itself what it is for: no text below to match with the names.
    "choice_labels": {
        "Standard": "Standard · small file, fewer details",
        "High": "High · games and viewing, 40 MB",
        "Best": "Best · printing, 200 MB, slower",
    },
    "info": "",
    "advanced": False,
}


def _makes_detailed_mesh(flow):
    classes = {node["class_type"] for node in flow.prompt.values()}
    return {"RemeshMesh", "DecimateMesh", "Trellis2UpsampleStage"} <= classes


def mesh_quality_values(template_id, level, card_bytes=None):
    """{option name: value} a quality level sets in this template.

    The finest shape needs a large card: below 16 GB it is computed at the usual size."""
    wanted = dict(MESH_QUALITIES.get(str(level)) or {})
    if card_bytes and card_bytes < 15 * 1024**3:
        wanted.pop(("Trellis2UpsampleStage", "target_resolution"), None)
    if not wanted:
        return {}
    prompt = workflow(template_id).prompt
    # The surface is never rebuilt on a finer grid than the shape has: that gave ribs in the
    # hair, and blocks and black patches where no colour was computed.
    computed = wanted.get(("Trellis2UpsampleStage", "target_resolution")) or max(
        (
            node["inputs"]["target_resolution"]
            for node in prompt.values()
            if node["class_type"] == "Trellis2UpsampleStage"
            and isinstance(node["inputs"].get("target_resolution"), int)
        ),
        default=None,
    )
    rebuilt = wanted.get(("RemeshMesh", "resolution"))
    if computed and rebuilt:
        wanted["RemeshMesh", "resolution"] = min(rebuilt, computed)
    found = {}
    for option in options(template_id):
        if option["name"].startswith(MESH_OWN):
            continue
        kind = (prompt.get(str(_option_node(option))) or {}).get("class_type")
        own = option["name"].split(".", 1)[1] if option.get("node_input") else option["widget"]
        value = wanted.get((kind, own))
        if value is None and _option_key(option["label"]) == "texture resolution":
            value = wanted.get("texture")
        if value is not None:
            found[option["name"]] = value
    return found


def _with_mesh_quality(template_id, chosen):
    """``chosen`` with the values of its 3D quality level; those set by hand win. The level
    shown as the default is used when none was chosen."""
    rest = {name: value for name, value in chosen.items() if not name.startswith(MESH_OWN)}
    level = chosen.get(MESH_QUALITY)
    if level is None and _makes_detailed_mesh(workflow(template_id)):
        level = MESH_QUALITY_OPTION["default"]
    if level is None:
        return rest
    from ruinedfooocus.app import resource_monitor

    card = (resource_monitor.sample().get("vram") or {}).get("total")
    return {**mesh_quality_values(template_id, level, card), **rest}


def _with_rf_values(template_id, chosen):
    """``chosen`` with what RF sets itself: a 3D quality's values, a song's length and words."""
    from ruinedfooocus.features.generation import song_text

    return song_text.with_song(options(template_id), _with_mesh_quality(template_id, chosen))


# What a template option does, for the many the template author gave no tooltip.
# Keyed by the label without its node prefix ("Create Video: bit depth" -> "bit depth").
# The UI translates each text by its English wording: a new one needs an entry in
# every catalogue (tests/test_option_help_translations.py checks).
OPTION_HELP = {
    "style guidance": "How strongly the music follows your description. Too high sounds forced.",
    "lyrics guidance": "How strongly the singing follows the lyrics. Higher gives clearer words and less free music.",
    "shortest song": "Seconds before the song may end.",
    "improve my prompt first": "A language model thinks your words through and adds detail before drawing. Takes up to a few minutes longer.",
    "turbo mode": "Uses the workflow's speed LoRA: a few steps instead of the usual ~30, much faster with a little less detail.",
    "enable turbo mode": "Uses the workflow's speed LoRA: a few steps instead of the usual ~30, much faster with a little less detail.",
    "width": "Output width in pixels.",
    "height": "Output height in pixels.",
    "shift": "Moves sampling toward composition (higher) or fine detail (lower); the model's default suits most images.",
    "bit depth": "Bits per colour channel in the saved video: 8 is standard, 10 keeps smoother gradients.",
    "color space": "The colour space written into the video file.",
    "scale method": "How the image is resized: lanczos is sharp, bilinear soft, nearest keeps hard pixels.",
    "resize method": "How the input is fitted to the model's size.",
    "upscale method": "How the image is resized: lanczos is sharp, bilinear soft, nearest keeps hard pixels.",
    "control strength": "How strongly the control image steers the result; 0 turns it off.",
    "strength": "How strongly this input steers the result; 0 turns it off.",
    "start percent": "When the control starts during sampling: 0 is the first step.",
    "end percent": "When the control stops during sampling: 1 is the last step.",
    "image strength": "How much of the input image is kept: higher stays closer to it.",
    "denoise": "How much is redrawn: 1 makes it new, lower keeps more of the input.",
    "frame count": "How many frames the clip has.",
    "length": "How many frames the clip has.",
    "fps": "Frames per second of the clip.",
    "frame rate": "Frames per second of the clip.",
    "duration": "Length in seconds.",
    "batch size": "How many are processed at once: faster, but uses more VRAM.",
    "score threshold": "Minimum confidence (0 to 1) to keep a detection: higher keeps fewer, surer ones.",
    "detect threshold": "Minimum confidence (0 to 1) to keep a detection: higher keeps fewer, surer ones.",
    "threshold": "Values below this are dropped: higher keeps less.",
    "mask expand": "Grows the mask by this many pixels so the edit blends into its surroundings.",
    "layers": "How many layers the image is split into.",
    "segment index": "Which detected segment to use; 0 is the first.",
    "auto resize input": "Resizes the input to a size the model works with.",
    "color correction method": "How the result's colours are matched to the source.",
    "cache device": "Where intermediate results are kept: GPU is faster, CPU saves VRAM.",
    "stick width": "Line thickness of the drawn pose skeleton.",
    "face point size": "Size of the drawn face points.",
    "draw body": "Draws the body keypoints on the pose image.",
    "draw hands": "Draws the hand keypoints on the pose image.",
    "draw face": "Draws the face keypoints on the pose image.",
    "draw feet": "Draws the foot keypoints on the pose image.",
    "draw head": "Draws the head keypoints on the pose image.",
    "crop": "How the picture is cropped before the vision encoder reads it.",
    "weight dtype": "Number precision the model loads in: lower uses less VRAM.",
    "output normalization": "How the output values are scaled into an image.",
    "sigmas": "The noise schedule the sampler follows.",
    "cfg": "How closely the result follows the prompt: higher is stricter, too high looks harsh.",
    "steps": "Sampling steps: more refine detail but take longer.",
    "seed": "Repeats a result: the same seed and settings give the same output.",
}


# The same texts under the names PLAIN_LABELS shows ("mask expand" -> "Grow the mask").
_RENAMED_HELP = {
    PLAIN_LABELS[key].lower(): text for key, text in OPTION_HELP.items() if key in PLAIN_LABELS
}


def _described(result):
    """Each option without its template's tooltip gets RF's description of it."""
    for option in result:
        if option.get("info"):
            continue
        label = str(option.get("label") or option.get("name") or "")
        key = label.split(":")[-1].strip().lower()
        key = re.sub(r"\s+\d+/\d+$", "", key)  # "Strength 1/2" -> "strength"
        key = re.sub(r"\s*\(.*\)$", "", key)  # "Steps (Turbo mode on)" -> "steps"
        help_text = OPTION_HELP.get(key) or _RENAMED_HELP.get(key)
        if help_text:
            option["info"] = help_text
    return result


def _box_extent(result):
    """Crop regions of one template cut one source (Pixal3D's four views of a
    sheet): each is drawn in the area they span together ("extent", shown, not a
    limit; the real source size is known only when it runs)."""
    boxes = [o["default"] for o in result if o["kind"] == "BOX" and isinstance(o["default"], dict)]
    if len(boxes) > 1:
        extent = {
            "width": max(b["x"] + b["width"] for b in boxes),
            "height": max(b["y"] + b["height"] for b in boxes),
        }
        for option in result:
            if option["kind"] == "BOX":
                option["extent"] = extent
    return result


ACRONYMS = {"llm": "LLM", "cfg": "CFG", "lora": "LoRA", "loras": "LoRAs", "vae": "VAE", "pe": "PE"}
ACRONYM_WORD = re.compile(r"\b(" + "|".join(ACRONYMS) + r")\b", re.IGNORECASE)


def _acronyms(result):
    """Labels spell LLM, CFG, LoRA and VAE one way ("Llm max token" reads "LLM max
    token"), whatever case the template author used."""
    for option in result:
        option["label"] = ACRONYM_WORD.sub(lambda m: ACRONYMS[m.group(1).lower()], option["label"])
    return result


LONG_LABEL = 48


def _short_labels(result):
    """A template author's sentence used as a label ("Resolution the model runs at
    (longest side, multiple of 14)...") becomes the info text; the label is the
    input's own name."""
    for option in result:
        if len(option["label"]) <= LONG_LABEL:
            continue
        widget = option.get("widget") or option["name"].split(".", 1)[-1]
        short = widget.split(".")[-1].replace("_", " ").strip()
        if not short:
            continue
        option["info"] = option.get("info") or option["label"]
        option["label"] = short[:1].upper() + short[1:]
    return result


def _known_conditions(result):
    """Drop conditions on controls the user does not see (a size RF sets itself):
    the page could never meet them, so the option shows."""
    names = {option["name"] for option in result}
    for option in result:
        for key in ("requires", "requires_all"):
            if key in option:
                kept = [gate for gate in option[key] if gate["key"] in names]
                if kept:
                    option[key] = kept
                else:
                    del option[key]
    return result


def _choice_condition(flow, node, widget, promoted_names):
    """{"requires": [...]} for an input one dynamic choice brings ("output.colored"
    only with Output: sky mask), naming the choice's control; {} otherwise."""
    if "." not in widget:
        return {}
    node_class = _node_mappings()[0].get(flow.prompt[node]["class_type"])
    _, schema = wt.widget_schema(node_class, widget)
    if "parent_choice" not in schema:
        return {}
    return _chain_condition(node, schema, promoted_names)


def _variants(node, schema, promoted_names):
    """{"variants": [...]}: an input several choices bring with their own limits
    and defaults, each with the choice that brings it ("when")."""
    found = []
    for variant in schema.get("variants") or ():
        path, choice = variant["chain"][-1]
        found.append(
            {
                "when": [
                    {"key": promoted_names.get((node, path), f"{node}.{path}"), "value": choice}
                ],
                **{
                    k: variant[k]
                    for k in ("min", "max", "step", "default", "choices")
                    if k in variant
                },
            }
        )
    return {"variants": found} if found else {}


def variant_for(option, read):
    """``option`` with the limits and default of the choice now picked (``read``:
    an option name to its value), for an input several choices bring."""
    for variant in option.get("variants") or ():
        if all(str(read(gate["key"])) == str(gate["value"]) for gate in variant["when"]):
            return {**option, **{k: v for k, v in variant.items() if k != "when"}}
    return option


def _chain_condition(node, schema, promoted_names):
    """The choices a dynamic input needs. A choice above it (a nested choice's
    parent) that every path shares must hold (``requires_all``); the choice that
    brings it is one of those that do (``choice_any``: "openpose" and "scail"
    both bring a stick radius)."""
    chains = schema.get("choice_chains") or []
    if not chains:
        return {}

    def gate(path, choice):
        return {"key": promoted_names.get((node, path), f"{node}.{path}"), "value": choice}

    found = {}
    depth = min(len(chain) for chain in chains)
    shared = []
    for level in range(depth - 1):
        states = {chain[level] for chain in chains}
        if len(states) == 1:
            shared.append(gate(*chains[0][level]))
    parents = []
    for chain in chains:
        state = gate(*chain[-1])
        if state not in parents:
            parents.append(state)
    if len(parents) == 1:
        shared.append(parents[0])
    else:
        found["choice_any"] = parents
    if shared:
        found["requires_all"] = shared
    return found


def _option_node(option):
    """The node an option writes to."""
    return option["name"].split(".", 1)[0] if option.get("node_input") else option["node"]


def _reachable(flow, outputs, changes):
    """Nodes an output reaches with ``changes`` ({(node, widget): value}) applied."""
    prompt = json.loads(json.dumps(flow.prompt))
    for (node, widget), value in changes.items():
        prompt[node]["inputs"][widget] = value
    return set(wt.prune(prompt, outputs))


def _switch_inputs(prompt, outputs):
    """Switches an output depends on and the nodes that choose their branch (pruning
    resolves switches away, so their toggles would look unused)."""
    seen, stack, found = set(), [str(key) for key in outputs], set()
    while stack:
        key = stack.pop()
        if key in seen or key not in prompt:
            continue
        seen.add(key)
        node = prompt[key]
        if node["class_type"] in wt.SWITCHES:
            found.add(key)  # Its own switch widget may be the promoted toggle.
        for name, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2:
                stack.append(str(value[0]))
                # The toggle that picks the branch, a value the user sets; a node
                # that computes it (SenseNova's Review Image pass) only runs when
                # its own branch is on, so it is no toggle.
                source = prompt.get(str(value[0]), {}).get("class_type", "")
                if (
                    name == "switch"
                    and node["class_type"] in wt.SWITCHES
                    and (source.startswith("Primitive") or source in wt.SWITCHES)
                ):
                    found.add(str(value[0]))
    return found


def _gate(flow, result):
    """Name the switch states each option needs, read from the graph.

    ``requires`` lists states of which one must hold (a node only some switch turns
    on); ``requires_all`` lists states that must all hold (a node a switch turns off
    when flipped, a pair of switches, a dynamic choice's own input). Options on nodes
    no switch or pair of switches reaches are dropped.
    """
    try:
        outputs = result_outputs(flow.prompt, flow.outputs)
        toggles_seen = _switch_inputs(flow.prompt, outputs)
        active = _reachable(flow, outputs, {}) | toggles_seen
    except Exception:  # A graph prune cannot read: keep every option as it was.
        return result
    toggles = []
    for option in result:
        if option["kind"] == "BOOLEAN":
            node = _option_node(option)
            widget = (
                option["name"].split(".", 1)[1] if option.get("node_input") else option["widget"]
            )
            toggles.append((option["name"], (node, widget), bool(option["default"])))
    turned_on, kept_only_if = {}, {}
    flipped_sets = {}
    for name, target, default in toggles:
        flipped = _reachable(flow, outputs, {target: not default}) | toggles_seen
        flipped_sets[name] = flipped
        for key in flipped - active:
            turned_on.setdefault(key, []).append({"key": name, "value": not default})
        for key in active - flipped:
            kept_only_if.setdefault(key, []).append({"key": name, "value": default})
    # A node only a pair of switches reaches (both flipped).
    pair_on = {}
    if 1 < len(toggles) <= 6:
        for i, (name_a, target_a, default_a) in enumerate(toggles):
            for name_b, target_b, default_b in toggles[i + 1 :]:
                both = _reachable(flow, outputs, {target_a: not default_a, target_b: not default_b})
                for key in both - active - flipped_sets[name_a] - flipped_sets[name_b]:
                    pair_on.setdefault(
                        key,
                        [
                            {"key": name_a, "value": not default_a},
                            {"key": name_b, "value": not default_b},
                        ],
                    )
    kept = []
    for option in result:
        node = _option_node(option)
        # A dynamic choice's own input keeps its conditions on the choices: all of
        # the choices above it, and one of those that bring it.
        nested = list(option.pop("requires_all", None) or [])
        choice_any = list(option.pop("choice_any", None) or [])
        own = option["name"]
        entry = None
        if node in active:
            needs_all = nested + [g for g in kept_only_if.get(node, []) if g["key"] != own]
            entry = {**option, **({"requires_all": needs_all} if needs_all else {})}
        elif node in turned_on:
            any_of = [g for g in turned_on[node] if g["key"] != own]
            entry = {**option, **({"requires": any_of} if any_of else {})}
            if nested:
                entry["requires_all"] = nested
        elif node in pair_on:
            entry = {**option, "requires_all": nested + pair_on[node]}
        if entry is not None:
            # Only one any-of list exists: a switch's wins (showing more, not less).
            if choice_any and "requires" not in entry:
                entry["requires"] = choice_any
            kept.append(entry)
    return kept


def _number_repeats(result):
    """Two inputs with the same label (a video's two guide frames, a high- and a
    low-noise model's shift) are separate settings: number them in graph order."""
    counts = {}
    for option in result:
        counts[option["label"]] = counts.get(option["label"], 0) + 1
    seen = {}
    for option in result:
        total = counts[option["label"]]
        if total > 1:
            seen[option["label"]] = seen.get(option["label"], 0) + 1
            option["label"] = f"{option['label']} {seen[option['label']]}/{total}"
    return result


# Generic graph plumbing; the settings of every other node in a template are the
# model's own features (Ideogram 4.6's Snapback and magic prompt sampling, its
# scheduler's mu/std/alpha, ...) and are offered as advanced options.
PLUMBING = re.compile(
    r"Loader|^KSampler|^Sampler|Select$|^CLIPTextEncode|^VAE(En|De)code|^Load(Image|Video|Audio)"
    r"|^SaveImage"
    r"|Preview|^Primitive|^Empty.*Latent|Switch|GetImageSize|Resize|^ImageScale|^RandomNoise"
    r"|Guider$|^Conditioning|^Reference(Multi)?Latent|^LatentCut|^Canny$|Invert|^Note|^Markdown"
    r"|^ResolutionSelector|Concatenate|^String"
    # Routing: expressions, text extraction and list/batch picks that wire the graph.
    r"|^ComfyMathExpression$|^Regex(Replace|Extract)$|^JsonExtract|^GetItemFromList$"
    r"|^ImageFromBatch$|^SolidMask$|^EmptyImage$|^RebatchImages$|^(Start|End)Loop$"
    r"|^ImageToMask$"
    # RF saves every result itself, in the formats its own settings choose.
    r"|^Save"
)
ROLE_WIDGETS = {
    "seed",
    "noise_seed",
    "steps",
    "width",
    "height",
    "batch_size",
    "denoise",
    "prompt",
    "text",
    "filename_prefix",  # RF saves every result itself.
}


def _node_mappings():
    """ComfyUI's (class, display name) registries, empty when ComfyUI is not loaded."""
    try:
        import nodes
    except ImportError:
        return {}, {}
    return nodes.NODE_CLASS_MAPPINGS, nodes.NODE_DISPLAY_NAME_MAPPINGS


def _display_name(class_type):
    return _node_mappings()[1].get(class_type) or re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", class_type)


SWITCH_NODE = re.compile(r"Switch|^PrimitiveBoolean$")
SWITCH_TITLE = re.compile(r"^(?:If/Else Switch|Switch|Boolean)\s*[:(]\s*(.+?)\)?\s*$", re.I)


def _node_name(flow, key, kind_name):
    """A node as the template author named it: its title, the named group it
    sits in, else ComfyUI's display name for its class."""
    groups = getattr(flow, "groups", {}) or {}
    # One group is the workflow itself ("Text to Image (Krea-2 Turbo)"): it names
    # nothing. Several (Glow, Film Grain, ...) each name their settings.
    group = groups.get(key) if len(set(groups.values())) > 1 else None
    title = (getattr(flow, "titles", {}) or {}).get(key)
    # Each family has its own node for the same setting (SD3's, Flux's, AuraFlow's).
    plain = (
        "Noise schedule" if kind_name.startswith("ModelSampling") else PLAIN_NODES.get(kind_name)
    )
    return title or group or plain or _display_name(kind_name)


def _switch_label(flow, key):
    """(label, info) for a switch node's switch: the author's title without its
    "Switch:" or "Boolean (...)" wrapping; untitled, what each side uses."""
    title = (getattr(flow, "titles", {}) or {}).get(key, "").strip()
    if title:
        found = SWITCH_TITLE.match(title)
        return (found.group(1).strip() if found else title), None
    inputs = flow.prompt[key]["inputs"]

    def side(name):
        link = inputs.get(name)
        if not isinstance(link, list) or link[0] not in flow.prompt:
            return None
        source = str(link[0])
        return flow.titles.get(source) or _display_name(flow.prompt[source]["class_type"])

    on, off = side("on_true"), side("on_false")
    if on and off:
        return "Switch", f"On: {on}. Off: {off}."
    return None, None


def _advanced_options(flow):
    """Settings of the template's model-specific nodes, as advanced options."""
    classes = _node_mappings()[0]
    promoted = {(control.node, control.widget): control.name for control in flow.controls}
    # Inputs a main Create control already sets: the prompt (ACE Step's tags), a
    # video's length and every frame rate.
    assigned = roles(flow)
    bound = {(control.node, control.widget) for control in assigned.values()}
    bound.update(frame_rate_controls(flow.prompt))
    if "duration" in assigned:
        # ACE-Step's text encoder and latent must use the same duration.
        bound.update(audio_duration_controls(flow.prompt))
    result = []
    for key, node in flow.prompt.items():
        kind_name = node["class_type"]
        # A switch node is routing, but its switch is a setting (prompt enhance
        # on or off, a speed LoRA on or off): listed under the author's title.
        switch_node = bool(SWITCH_NODE.search(kind_name))
        if (PLUMBING.search(kind_name) and not switch_node) or kind_name in INTERNAL_NODES:
            continue
        node_class = classes.get(kind_name)
        inputs = dict(node["inputs"])
        # A dynamic choice's other choices bring inputs the saved graph lacks.
        for widget in node["inputs"]:
            for choice in wt.dynamic_choices(node_class, widget):
                defaults = wt.dynamic_defaults(node_class, widget, choice.get("key"))
                for name, default in defaults.items():
                    inputs.setdefault(name, default)
        for widget, value in inputs.items():
            if (
                isinstance(value, list)
                or (switch_node and not isinstance(value, bool))
                # A latent's batch size is RF's image count; another node's (a
                # detector's frames per pass) is the model's own setting.
                or (widget in ROLE_WIDGETS and (widget != "batch_size" or _latent(node)))
                or (key, widget) in promoted
                or (key, widget) in bound
            ):
                continue
            if (kind_name, widget) in INTERNAL_WIDGETS:
                continue
            if "AceMusicFlash" in kind_name and widget.startswith("plan_mode"):
                continue  # RF's own node writes the plan.
            kind, schema = wt.widget_schema(node_class, widget)
            structured = kind in STRUCTURED_KINDS
            if structured:
                kind = STRUCTURED_KINDS[kind]
                value = _unwrapped(value)
                schema = {**schema, **_canvas(node["inputs"])}
            if kind == "COMBO" and not schema.get("choices"):
                # A Custom Combo's options are in the template; none known: not a setting.
                if not flow.choices.get(key):
                    continue
                schema = {**schema, "choices": list(flow.choices[key])}
            if kind not in OPTION_KINDS or (
                kind == "COMBO" and str(value).lower().endswith(MODEL_FILE_SUFFIXES)
            ):
                continue
            # Free text a text encoder takes besides the prompt (ACE Step's lyrics)
            # is shown with the main options, under the input's own name.
            main_text = kind == "STRING" and schema.get("multiline") and "TextEncode" in kind_name
            parent = widget.rsplit(".", 1)[0] if "parent_choice" in schema else None
            shown = widget.rsplit(".", 1)[1] if parent else widget
            input_name = str(schema.get("display_name") or shown).replace("_", " ")
            switch_label, switch_info = _switch_label(flow, key) if switch_node else (None, None)
            result.append(
                dict(
                    name=f"{key}.{widget}",
                    label=(
                        switch_label
                        if switch_label
                        # A curve or crop is named by its node ("Red", "RGB Master").
                        else flow.titles.get(key)
                        or STRUCTURED_LABELS.get(kind)
                        or f"{_display_name(kind_name)}: {input_name}"
                        if structured
                        else input_name.capitalize()
                        if main_text
                        # Named by the author's title or the group it sits in
                        # ("Film Grain: choice"), else by the node's own name.
                        else f"{_node_name(flow, key, kind_name)}: {input_name}"
                    ),
                    kind=kind,
                    default=value,
                    advanced=not (main_text or structured),
                    node_input=True,
                    **{k: v for k, v in schema.items() if k not in SCHEMA_ONLY},
                    info=switch_info or schema.get("tooltip", ""),
                    **_variants(key, schema, promoted),
                    # An input of one dynamic choice: shown while that choice (and
                    # any choice above it) is picked; the choice may be a promoted
                    # control of its own.
                    **(_chain_condition(key, schema, promoted) if parent else {}),
                )
            )
    return result


SCHEMA_ONLY = frozenset(
    {"tooltip", "display_name", "parent_choice", "choice_chains", "variants", "socketless"}
)


def _unwrapped(value):
    """A list widget value as the graph wraps it (``{"__value__": [...]}``), bare."""
    if isinstance(value, dict) and set(value) == {"__value__"}:
        return value["__value__"]
    return value


def _canvas(inputs):
    """{"canvas": {width, height}} for a box editor whose node sets its pixel grid."""
    width, height = inputs.get("width"), inputs.get("height")
    if isinstance(width, int) and isinstance(height, int) and width > 0 and height > 0:
        return {"canvas": {"width": width, "height": height}}
    return {}


def _model_switches(prompt):
    """(switch node, id of its on_true loader, id of its on_false loader) for each switch
    between two model loaders. One that puts a Turbo LoRA before a loader is none of them:
    it is the user's."""
    for node in prompt.values():
        if node.get("class_type") != "ComfySwitchNode":
            continue
        sides = [
            str(link[0]) if isinstance(link, list) and link else ""
            for link in (node["inputs"].get("on_true"), node["inputs"].get("on_false"))
        ]
        if all((prompt.get(side) or {}).get("class_type") in MODEL_LOADERS for side in sides):
            yield node, *sides


def _model_switch_nodes(prompt):
    """Node IDs of PrimitiveBoolean controls that only switch between two model loaders
    (handled automatically by _select_switched_model from the selected model)."""
    links = [node["inputs"].get("switch") for node, *_sides in _model_switches(prompt)]
    return {
        str(link[0])
        for link in links
        if isinstance(link, list)
        and link
        and (prompt.get(str(link[0])) or {}).get("class_type") == "PrimitiveBoolean"
    }


def _select_switched_model(prompt, model_node):
    """When a template switches between two model loaders (e.g. Pixal3D vs TRELLIS.2),
    flip its ComfySwitchNode / PrimitiveBoolean so picking the model in the dropdown
    actually runs that model without requiring a hidden advanced toggle."""
    for node, on_true, on_false in _model_switches(prompt):
        if str(model_node) not in (on_true, on_false):
            continue
        switch = node["inputs"].get("switch")
        if isinstance(switch, list) and switch:
            source = prompt.get(str(switch[0])) or {}
            if source.get("class_type") == "PrimitiveBoolean":
                source["inputs"]["value"] = str(model_node) == on_true
        else:
            node["inputs"]["switch"] = str(model_node) == on_true


def _apply_values(prompt, flow, found, values, advanced):
    """Write the run's values: other nodes' settings (``advanced``, "node.widget"),
    then promoted controls and RF's roles (``values``, by control name), then the
    inputs each dynamic choice brings, so a choice picked through a promoted control
    gets its own inputs too."""
    before = {key: dict(node["inputs"]) for key, node in prompt.items()}
    explicit = set()
    for name, value in advanced.items():
        node, widget = name.split(".", 1)  # node ids have no dots; widgets can
        # A list value is sent wrapped as ComfyUI's frontend sends it: a bare
        # list is a link.
        prompt[node]["inputs"][widget] = {"__value__": value} if isinstance(value, list) else value
        explicit.add((node, widget))
    by_name = {control.name: control for control in (*flow.controls, *found.values())}
    for control_name, value in values.items():
        control = by_name[control_name]
        for node, widget in ((control.node, control.widget), *control.also):
            prompt[node]["inputs"][widget] = value
            explicit.add((node, widget))
    _fill_dynamic_inputs(prompt, before, explicit)


def _fill_dynamic_inputs(prompt, before=None, explicit=()):
    """Make each dynamic choice carry exactly the inputs it brings: the picked
    choice's inputs keep a value the user set and get their defaults otherwise, and
    inputs of the other choices are removed ("Output: sky mask" drops the depth
    settings and adds "colored"). When this run picks another choice than the
    graph had (``before``), an input both choices bring takes the new choice's
    default unless the run set it (``explicit``): SCAIL's stick radius default,
    not OpenPose's value."""
    classes = _node_mappings()[0]
    for key, node in prompt.items():
        node_class = classes.get(node["class_type"])
        for widget, value in list(node["inputs"].items()):
            if isinstance(value, list) or "." in widget:
                continue
            if not wt.dynamic_choices(node_class, widget):
                continue
            # The whole chosen path, nested choices included ("format: glb" keeps
            # "format.mesh_style" and the inputs its own choice brings).
            keep, defaults = wt.dynamic_tree(node_class, widget, node["inputs"])
            for name in [k for k in node["inputs"] if k.startswith(f"{widget}.")]:
                if name not in keep and not isinstance(node["inputs"][name], list):
                    del node["inputs"][name]
            old = (before or {}).get(key, node["inputs"])
            for name, default in defaults.items():
                if (key, name) not in explicit and _picked_path_changed(name, old, node["inputs"]):
                    node["inputs"][name] = default
                else:
                    node["inputs"].setdefault(name, default)


def _picked_path_changed(name, old, new):
    """Whether a choice on the path to dotted input ``name`` differs between the
    graph's inputs ``old`` and this run's ``new``."""
    parts = name.split(".")
    return any(
        old.get(".".join(parts[:depth])) != new.get(".".join(parts[:depth]))
        for depth in range(1, len(parts))
    )


# Request and metadata fields from before Ideogram 4.6 ran through its template,
# as the template options that replace them.
LEGACY_OPTIONS = {
    "ideogram_magic_prompt": "magic prompt",
    "ideogram_snapback_threshold": "Ideogram 4.6 Snapback: change threshold",
    "ideogram_snapback_blur": "Ideogram 4.6 Snapback: blur",
    "ideogram_snapback_feather": "Ideogram 4.6 Snapback: feather",
    "ideogram_snapback_shade_match": "Ideogram 4.6 Snapback: shade match",
}


def legacy_options(data):
    """Template option choices for the legacy Ideogram 4.6 fields in ``data``."""
    result = {
        label: data[key] for key, label in LEGACY_OPTIONS.items() if data.get(key) is not None
    }
    if data.get("ideogram_snapback_enabled") is False:
        # Snapback restores pixels that changed less than the threshold; 0 restores none.
        result["Ideogram 4.6 Snapback: change threshold"] = 0
    return result


# Set by Chat's image tools: a template's own speed switch is turned on (Qwen Image
# Edit's 4-step Lightning LoRA: 201 s -> about 45 s on an RX 7900 XTX) unless the
# user chose that option themselves.
FAST_OPTIONS_KEY = "_fast_template_options"
_FAST_SWITCH = re.compile(r"(?i)\b(\d+\s*-?\s*steps?|lightning|turbo|hyper|lcm|fast)\b")


def fast_options(template_id, chosen=None):
    """{option name: True} for the template's on/off speed switches (a few-step
    LoRA or turbo mode) the user has not set."""
    chosen = {_option_key(key) for key in (chosen or {})}
    found = {}
    for option in options(template_id):
        if option.get("kind") != "BOOLEAN" or option.get("default") is True:
            continue
        label = f"{option.get('name', '')} {option.get('label', '')}"
        if not _FAST_SWITCH.search(label):
            continue
        if (
            _option_key(option.get("name", "")) in chosen
            or _option_key(option.get("label", "")) in chosen
        ):
            continue
        found[option["name"]] = True
    return found


def _option_key(text):
    """Option names or labels as API clients write them: case and parentheses ignored."""
    return re.sub(r"\s*\(.*?\)", "", str(text)).strip().lower()


def _chosen_options(template_id, chosen, values):
    """Apply ``chosen`` ({option name or label: value}) to the template's options.

    Promoted controls go into ``values``; inputs of other nodes are returned as
    {"node.widget": value}. A label (as API clients write it) only matches when no
    option has that exact name and no other option shares the label.
    """
    advanced = {}
    if not chosen:
        return advanced
    found = options(template_id)
    names = {option["name"] for option in found}
    keyed = {_option_key(key): value for key, value in chosen.items() if key not in names}
    label_count = {}
    for option in found:
        label_count[_option_key(option["label"])] = (
            label_count.get(_option_key(option["label"]), 0) + 1
        )
    by_name = {option["name"]: option for option in found}

    def read(name):
        # A parent's value as this run sets it, else its default.
        if name in chosen:
            return chosen[name]
        return by_name[name]["default"] if name in by_name else None

    for option in found:
        if option["name"] in chosen:
            value = chosen[option["name"]]
        else:
            label = _option_key(option["label"])
            if label_count[label] > 1 or label not in keyed:
                continue
            value = keyed[label]
        target = advanced if option.get("node_input") else values
        # Bounded by the limits of the choice this run picks (SCAIL's, not
        # OpenPose's, stick radius).
        target[option["name"]] = option_value(variant_for(option, read), value)
    return advanced


HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}")


def _box(value):
    """A box in image pixels ({x, y, width, height}, whole numbers, at least 1 px)."""
    if not isinstance(value, dict):
        return None
    try:
        box = {key: round(float(value[key])) for key in ("x", "y", "width", "height")}
    except (KeyError, TypeError, ValueError):
        return None
    if box["x"] < 0 or box["y"] < 0 or box["width"] < 1 or box["height"] < 1:
        return None
    return box


def _structured_value(kind, value):
    """A crop region, boxes, curve or palette checked for shape, or None."""
    if kind == "BOX":
        return _box(value)
    if kind == "COLORS":
        if not isinstance(value, list) or len(value) > 16:
            return None
        colors = [str(c) for c in value]
        return colors if all(HEX_COLOR.fullmatch(c) for c in colors) else None
    if kind == "CURVE":
        if not isinstance(value, dict) or not isinstance(value.get("points"), list):
            return None
        try:
            points = sorted(
                [min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0)]
                for x, y in value["points"]
            )
        except (TypeError, ValueError):
            return None
        if len(points) < 2:
            return None
        return {**value, "points": points}
    if kind == "BOXES":
        if not isinstance(value, list):
            return None
        boxes = []
        for item in value:
            box = _box(item)
            if box is None:
                return None
            meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            palette = meta.get("palette") or []
            if not isinstance(palette, list) or not all(
                HEX_COLOR.fullmatch(str(c)) for c in palette
            ):
                return None
            boxes.append({**box, "metadata": {**meta, "palette": [str(c) for c in palette]}})
        return boxes
    return None


def option_value(option, value):
    """``value`` coerced and bounded to one option's ComfyUI schema, or the default."""
    kind = option["kind"]
    try:
        if kind == "BOOLEAN":
            if isinstance(value, str):  # API clients may send words.
                return value.strip().lower() not in ("", "0", "false", "no", "off")
            return bool(value)
        if kind in ("INT", "FLOAT"):
            if kind == "FLOAT":
                number = float(value)
            else:  # "12.0" is a whole number too; a seed is too large to go through a float.
                number = int(float(value)) if "." in str(value) else int(value)
            low, high = option.get("min"), option.get("max")
            if low is not None:
                number = max(low, number)
            if high is not None:
                number = min(high, number)
            return number
        if kind == "COLOR":
            text = str(value)
            return text if re.fullmatch(r"#[0-9a-fA-F]{6}", text) else option["default"]
        if kind in ("BOX", "BOXES", "CURVE", "COLORS"):
            found = _structured_value(kind, value)
            return option["default"] if found is None else found
        if kind == "COMBO":
            # Choices can mix text and numbers ("auto", 8, 10); the page sends text.
            return next(
                (c for c in option.get("choices", ()) if str(c) == str(value)), option["default"]
            )
        return str(value)
    except (TypeError, ValueError, OverflowError):
        return option["default"]


def _relative(path, folder):
    """``path`` as ComfyUI lists it in ``folder``, or None when it is not there."""
    import folder_paths

    path = Path(path)
    for name in folder_paths.get_filename_list(folder):
        full = folder_paths.get_full_path(folder, name)
        if full and Path(full).resolve() == path.resolve():
            return name
    return None


def _valid_choice(node, widget, value):
    import nodes

    spec = nodes.NODE_CLASS_MAPPINGS[node["class_type"]].INPUT_TYPES()
    for group in ("required", "optional"):
        entry = (spec.get(group) or {}).get(widget)
        if entry is not None:
            kind = entry[0] if isinstance(entry, (list, tuple)) else entry
            return not isinstance(kind, list) or value in kind
    return False


# Key prefixes of a LoRA's text-encoder half (kohya te/te1/te2, diffusers, PEFT).
_TEXT_ENCODER_LORA_PREFIXES = ("lora_te", "text_encoder", "te_")


def _clip_source(prompt):
    """The one CLIP link the graph's text encoders read, else None. The SDXL refiner has an
    encoder of its own, which no LoRA of the main model fits."""
    sources = {
        tuple(node["inputs"]["clip"])
        for key, node in prompt.items()
        if not key.startswith("rf:refiner")
        and node.get("class_type", "").startswith("CLIPTextEncode")
        and isinstance(node.get("inputs", {}).get("clip"), list)
    }
    return list(sources.pop()) if len(sources) == 1 else None


def _trains_text_encoder(name):
    """True when the LoRA file has text-encoder weights (read from its header)."""
    import folder_paths
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    try:
        path = folder_paths.get_full_path("loras", name)
        if not path or not str(path).lower().endswith(".safetensors"):
            return False
        return any(
            key.startswith(_TEXT_ENCODER_LORA_PREFIXES)
            for key in cached_safetensors_header(Path(path))
        )
    except Exception:  # Unreadable here: apply it to the model, as before.
        return False


def _block_map(source, target):
    from ruinedfooocus.features.image_editing.lora_blocks import block_map

    return block_map(source, target)


def _loaded_model_blocks(node):
    """Transformer blocks of the diffusion model a loader node loads (0: unknown)."""
    import folder_paths
    from ruinedfooocus.features.image_editing.lora_blocks import model_blocks
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    inputs = node.get("inputs", {})
    for folder, widget in (("diffusion_models", "unet_name"), ("checkpoints", "ckpt_name")):
        name = inputs.get(widget)
        if not isinstance(name, str):
            continue
        try:
            path = folder_paths.get_full_path(folder, name)
            if path and str(path).lower().endswith(".safetensors"):
                return model_blocks(cached_safetensors_header(Path(path)))
        except Exception:
            return 0
    return 0


def _map_control_patches(prompt, model_key):
    """An Anima control or inpaint patch is made for the 28-block model. On the 40-block ones
    its blocks moved, like a LoRA's: unmoved, the painted area came out blank."""
    patches = [node for node in prompt.values() if node["class_type"] == "AnimaLLLiteApply"]
    if not patches:
        return
    import folder_paths
    from ruinedfooocus.features.image_editing.lora_blocks import patch_blocks
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    for node in patches:
        link = node["inputs"].get("model_patch")
        name = prompt[link[0]]["inputs"].get("name") if isinstance(link, list) else None
        path = folder_paths.get_full_path("model_patches", name) if name else None
        source = patch_blocks(cached_safetensors_header(Path(path))) if path else 0
        target = _loaded_model_blocks(prompt.get(model_key, {}))
        if _block_map(source, target):
            node["class_type"] = "RFBlockMappedPatch"
            node["inputs"].update(source_blocks=source, target_blocks=target)


def _lora_block_count(name):
    import folder_paths
    from ruinedfooocus.features.image_editing.lora_blocks import lora_blocks
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    try:
        path = folder_paths.get_full_path("loras", name)
        if path and str(path).lower().endswith(".safetensors"):
            return lora_blocks(cached_safetensors_header(Path(path)))
    except Exception:
        pass
    return 0


PLACES = ("left", "middle", "right")
# How far neighbouring parts blend, as a share of the width: people touch and overlap.
PLACE_BLUR = 1 / 8
COUNT_TAG = re.compile(r"(?i)\b(solo|\d\+?(?:girls?|boys?|others?)|multiple (?:girls|boys))\b,?\s*")


def _placed_loras(loras, places):
    """The LoRAs with a part of the picture, from left to right."""
    return sorted(
        (lora for lora in loras or () if lora.get("name") in (places or {})),
        key=lambda lora: PLACES.index(places[lora["name"]]["place"]),
    )


def _own_text(place):
    return ", ".join(part for part in (place.get("words"), place.get("prompt")) if part)


def placed_prompt(text, loras, places):
    """The prompt with every placed character described in it, so they know of each other;
    and one text per character, for a model that reads each side on its own."""
    placed = _placed_loras(loras, places)
    if not placed:
        return text, []
    count = len(placed)
    alone = COUNT_TAG.sub("", text).strip(" ,.")
    people = re.search(r"(?i)\b\d\+?(girl|boy)s?\b", text)
    one = people[1].lower() if people else "girl"
    names = [places[lora["name"]]["place"] for lora in placed]
    scene = text
    if count > 1:
        names = ["left", "right"] if count == 2 else [*PLACES, *["far right"] * count][:count]
        scene = f"{count}{one}s, {alone}, one continuous scene"
    own = [_own_text(places[lora["name"]]) for lora in placed]
    cast = " ".join(
        f"The {one} on the {name}: {words}."
        for name, words in zip(names, own, strict=True)
        if words
    )
    return f"{scene}. {cast}".strip(), [f"{words}, {scene}" for words in own]


def _use_places(prompt, model_key, loras, places, texts=()):
    """Give each placed LoRA its own part of the picture; returns the others.

    Two character LoRAs on the whole picture mix hair, eyes and clothes. Here each LoRA acts
    only where its character is, while the text (placed_prompt) describes everybody. A graph
    that cannot do this keeps the LoRAs on the whole picture.
    """
    import folder_paths

    placed = _placed_loras(loras, places)
    rest = [lora for lora in loras if lora not in placed]
    if not placed:
        return rest
    samplers = [n for n in prompt.values() if {"positive", "latent_image"} <= n["inputs"].keys()]
    links = {tuple(n["inputs"]["positive"]) for n in samplers}
    scene = prompt.get(next(iter(links))[0]) if len(links) == 1 else None
    if scene is None or not isinstance(scene["inputs"].get("clip"), list):
        print("These LoRAs act on the whole picture: this workflow has no parts for them.")
        return loras

    available = {
        name.replace("\\", "/").casefold(): name for name in folder_paths.get_filename_list("loras")
    }
    blocks = _loaded_model_blocks(prompt.get(model_key, {}))
    count = len(placed)
    spec = []
    for index, lora in enumerate(placed):
        name = available.get(str(lora["name"]).replace("\\", "/").casefold())
        if name is None:
            raise ValueError(f"LoRA {lora['name']} is not installed")
        first = PLACES.index(places[lora["name"]]["place"])
        slot, parts = (index, count) if count > 1 else (first, 3)
        source = _lora_block_count(name) if blocks else 0
        spec.append(
            {
                "name": name,
                "strength": float(lora.get("weight", 1.0)),
                "left": slot / parts,
                "right": (slot + 1) / parts,
                "blur": PLACE_BLUR,
                "text": texts[index] if index < len(texts) else "",
                **({"blocks": [source, blocks]} if _block_map(source, blocks) else {}),
            }
        )
    link = [model_key, 0]
    for node in prompt.values():
        for name, value in node["inputs"].items():
            if value == link:
                node["inputs"][name] = ["rf:placed", 0]
    prompt["rf:placed"] = {
        "class_type": "RFPlacedLoras",
        "inputs": {
            "model": link,
            "clip": list(scene["inputs"]["clip"]),
            "loras": json.dumps(spec),
        },
    }
    scene["inputs"]["clip"] = ["rf:placed", 1]
    return rest


def _file_key(name):
    return str(name or "").replace("\\", "/").rsplit("/", 1)[-1].casefold()


def turbo_by_lora(template_id, loras, data):
    """Switch the workflow's Turbo mode on when its speed LoRA was chosen by hand. With the
    usual 30 steps and CFG 4 that LoRA burns the picture and the prompt is lost. A low CFG
    of the user's own says that they know, and leaves everything as it is."""
    if not loras or float(data.get("cfg") or 9) <= 1.5:
        return
    chosen = (data.get(OPTIONS_KEY) or {}).get(template_id) or {}
    if few_step_mode(template_id, chosen):
        return
    fast = speed_lora(template_id)
    if fast is None or not any(_file_key(lora.get("name")) == _file_key(fast) for lora in loras):
        return
    switches = {
        option["name"]: True
        for option in options(template_id)
        if option["kind"] == "BOOLEAN" and FEW_STEPS.search(str(option["label"]))
    }
    if switches:
        print(f"{fast} is this workflow's speed LoRA: Turbo mode is on, with its steps and CFG.")
        data[OPTIONS_KEY] = {
            **(data.get(OPTIONS_KEY) or {}),
            template_id: {**chosen, **switches},
        }


def tell_unfitting_loras(model_path, loras, data):
    """ComfyUI loads a LoRA of another model family without a word and it changes nothing."""
    if not loras:
        return
    import folder_paths

    from ruinedfooocus.core.translation_manager import localize
    from ruinedfooocus.features.models import lora_compat

    names = []
    for lora in loras:
        path = folder_paths.get_full_path("loras", str(lora.get("name") or ""))
        if path and lora_compat.fit(model_path, path) == lora_compat.NO:
            names.append(Path(path).stem)
    if names and data.get("task_id") is not None:
        text = localize("Made for another kind of model, so it changes nothing here:")
        import ruinedfooocus.app.async_worker as worker

        print(f"[LoRA] {', '.join(names)}: made for another kind of model")
        worker.add_result(data["task_id"], "notice", f"{text} {', '.join(names)}")


def _without_loaded(prompt, loras):
    """The chosen LoRAs without the one the workflow's Turbo mode already loads: picked
    by hand as well, it would apply twice and overcook the picture. Its strength counts."""
    key = _file_key
    for lora in loras or ():
        for node in prompt.values():
            name = str(node["inputs"].get("lora_name") or "")
            if (
                FEW_STEPS.search(name)
                and key(name) == key(lora.get("name"))
                and isinstance(node["inputs"].get("strength_model"), (int, float))
            ):
                node["inputs"]["strength_model"] = float(lora.get("weight", 1.0))
    loaded = {
        key(node["inputs"].get("lora_name"))
        for node in prompt.values()
        if FEW_STEPS.search(str(node["inputs"].get("lora_name") or ""))
    }
    return [lora for lora in loras or () if key(lora.get("name")) not in loaded]


def add_loras(prompt, model_key, loras):
    """Insert one LoRA loader per LoRA after the model loader. A LoRA that also
    trained the text encoder patches the graph's CLIP too (LoraLoader); with the
    model-only loader its text-encoder half was dropped ("lora key not loaded")."""
    import folder_paths

    available = {
        name.replace("\\", "/").casefold(): name for name in folder_paths.get_filename_list("loras")
    }
    clip_source = _clip_source(prompt)
    target_blocks = _loaded_model_blocks(prompt.get(model_key, {}))
    previous, previous_clip = model_key, clip_source
    for index, lora in enumerate(loras):
        name = available.get(str(lora.get("name", "")).replace("\\", "/").casefold())
        if name is None:
            raise ValueError(f"LoRA {lora.get('name')} is not installed")
        key = f"rf-lora-{index}"
        strength = float(lora.get("weight", 1.0))
        source_blocks = _lora_block_count(name) if target_blocks else 0
        if _block_map(source_blocks, target_blocks):
            # A LoRA for a model with fewer blocks (Anima 28 -> 40/52): moved first.
            text = previous_clip is not None and _trains_text_encoder(name)
            prompt[key] = {
                "class_type": "RFBlockMappedLora",
                "inputs": {
                    "model": [previous, 0],
                    **({"clip": list(previous_clip)} if text else {}),
                    "lora_name": name,
                    "strength_model": strength,
                    "strength_clip": strength if text else 0.0,
                    "source_blocks": source_blocks,
                    "target_blocks": target_blocks,
                },
            }
            if text:
                previous_clip = [key, 1]
        elif previous_clip is not None and _trains_text_encoder(name):
            prompt[key] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": [previous, 0],
                    "clip": list(previous_clip),
                    "lora_name": name,
                    "strength_model": strength,
                    "strength_clip": strength,
                },
            }
            previous_clip = [key, 1]
        else:
            prompt[key] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": [previous, 0], "lora_name": name, "strength_model": strength},
            }
        previous = key
    for key, node in prompt.items():
        if key.startswith("rf-lora-"):
            continue
        for name, value in node["inputs"].items():
            if previous != model_key and value == [model_key, 0]:
                node["inputs"][name] = [previous, 0]
            elif previous_clip != clip_source and value == clip_source:
                node["inputs"][name] = list(previous_clip)
    return prompt


COMPONENT_LOADERS = {
    "clip": ("CLIPLoader", "clip_name", "text_encoders", 1),
    "vae": ("VAELoader", "vae_name", "vae", 2),
}


def component_folder_for(category):
    return COMPONENT_LOADERS[category][2]


# ComfyUI-GGUF's loader for a .gguf component, with the folder it lists them from.
GGUF_COMPONENT_LOADERS = {
    "clip": ("CLIPLoaderGGUF", "clip_gguf"),
    "vae": ("VAELoaderGGUF", "vae_gguf"),
}


def _components(plan):
    """{category: (embedded, path)} for the plan's active text encoder and VAE.
    RF's automatic choice is marked: the template's own file is used when installed. What
    the user chose comes before an automatic part, and each file keeps its slot: FLUX.1's
    T5 goes to the loader's T5, not to its CLIP-L."""
    result, own = {}, {}
    for item in getattr(plan, "components", ()) or ():
        if item.category not in COMPONENT_LOADERS or not item.active:
            continue
        explicit = bool(getattr(item, "explicit", True))
        if explicit and not item.embedded and getattr(item, "key", None):
            part = (item.key, item.path, getattr(item, "template_file", ""))
            own.setdefault(item.category, []).append(part)
        if item.category not in result:
            result[item.category] = ComponentChoice(bool(item.embedded), item.path, explicit)
    for category, parts in own.items():
        result[category] = ComponentChoice(False, parts[0][1], True, parts)
    return result


class ComponentChoice(tuple):
    """(embedded, path) with whether the user chose it, and for each file they chose
    (slot, path, the workflow's file it stands in for)."""

    def __new__(cls, embedded, path, explicit=True, parts=()):
        choice = super().__new__(cls, (embedded, path))
        choice.explicit = explicit
        choice.parts = tuple(parts)
        return choice


def _use_own_components(prompt, category, parts):
    """Put each chosen file into the loader input of its slot. Returns the parts the graph
    loads nowhere: a checkpoint graph takes its encoders and VAE from the checkpoint."""
    from ruinedfooocus.features.models.component_slots import fills

    _, _, folder, _ = COMPONENT_LOADERS[category]
    gguf_folder = GGUF_COMPONENT_LOADERS[category][1]
    inputs = [
        (key, widget, str(value))
        for key, node in prompt.items()
        if node["class_type"] in _component_loader_classes(category)
        for widget, value in node["inputs"].items()
        if widget.startswith(("clip_name", "vae_name"))
    ]
    left = []
    for slot, path, template_file in parts:
        gguf = str(path).lower().endswith(".gguf")
        file = _relative(path, gguf_folder if gguf else folder)
        if file is None:
            raise ValueError(f"{Path(str(path)).name} is not in ComfyUI's {folder} folder")
        places = [place for place in inputs if fills(slot, place[2], template_file)]
        if not places and len(inputs) == 1 and len(parts) == 1:
            places = inputs  # The graph's only one, under a name RF does not know.
        if not places:
            left.append((slot, file, gguf))
        for key, widget, _ in places:
            node = prompt[key]
            node["inputs"][widget] = file
            if gguf and not node["class_type"].endswith("GGUF"):
                node["class_type"] += "GGUF"
    return left


# How ComfyUI loads the encoders of a model whose workflow takes them from the checkpoint:
# {slots: (loader, type)}. The order is the loader's.
_CHECKPOINT_ENCODERS = {
    ("clip_l", "clip_g"): ("DualCLIPLoader", "sdxl"),
    ("clip_g",): ("CLIPLoader", "stable_diffusion"),
    ("clip_l", "clip_g", "clip_t5"): ("TripleCLIPLoader", None),
}


def _replace_checkpoint_part(prompt, model_key, category, parts):
    """A file the user chose instead of the checkpoint's own encoders or VAE: a loader for it,
    read by everything that read the checkpoint's output (decoding, inpainting, prompts)."""
    slots = ", ".join(slot for slot, _, _ in parts)
    source = [model_key, COMPONENT_LOADERS[category][3]]
    if prompt[model_key]["class_type"] != "CheckpointLoaderSimple" or not any(
        value == source for node in prompt.values() for value in node["inputs"].values()
    ):
        raise ValueError(
            f"this workflow does not load the part you chose a file for ({slots}). Set it to "
            "Automatic, or choose another workflow"
        )
    files = {slot: file for slot, file, _ in parts}
    if category == "vae":
        loader, inputs = "VAELoader", {"vae_name": parts[0][1]}
    else:
        order = next((keys for keys in _CHECKPOINT_ENCODERS if set(keys) == set(files)), None)
        if order is None:
            raise ValueError(
                f"ComfyUI cannot load {slots} apart from this checkpoint. Set it to Automatic"
            )
        loader, kind = _CHECKPOINT_ENCODERS[order]
        names = ["clip_name"] if len(order) == 1 else [f"clip_name{i + 1}" for i in range(3)]
        inputs = {name: files[slot] for name, slot in zip(names, order, strict=False)}
        if kind:
            inputs["type"] = kind
    if any(gguf for _, _, gguf in parts):
        loader += "GGUF"
    key = f"rf:own-{category}"
    for node in prompt.values():
        for name, value in node["inputs"].items():
            if value == source:
                node["inputs"][name] = [key, 0]
    prompt[key] = {"class_type": loader, "inputs": inputs}


def _fetchable(template_id, name):
    """True when the template publishes a download for this file and RF is online."""
    try:
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

        if getattr(getattr(shared, "models", None), "offline", True):
            return False
        return any(
            item.get("name") == name and item.get("url")
            for item in catalogue.required_files(template_id) or []
        )
    except Exception:  # No catalogue data: keep RF's choice.
        return False


def _installed(folder, name):
    import folder_paths

    try:
        return bool(name) and folder_paths.get_full_path(folder, name) is not None
    except Exception:  # An unknown folder: nothing is installed there.
        return False


# Parts of an encoder's file name that say how it is stored, not which encoder it is.
_ENCODER_FORMAT = re.compile(
    r"^(?:(?:nv)?fp\d+\w*|bf16|int\d+|e\dm\d\w*|w\d+a\d+|q\d+|convrot|awq|gptq|scaled|mixed)$"
)


def _encoder_name(name):
    """The encoder a file name means: "qwen_3_4b" and "Qwen3-4B-INT8" are the same."""
    stem = Path(str(name).replace("\\", "/")).name.lower().removesuffix(".safetensors")
    return "".join(part for part in re.split(r"[_.\-]+", stem) if not _ENCODER_FORMAT.match(part))


def same_encoder(wanted, names):
    """The installed files that hold the encoder ``wanted`` in another precision."""
    return [
        name
        for name in names
        if str(name).endswith(".safetensors") and _encoder_name(name) == _encoder_name(wanted)
    ]


def _use_installed_encoder(prompt):
    """A text encoder that is not installed, but is in another precision, is not downloaded
    again: MiniMax H3's in int8 stands in for the 16 GB nvfp4 file of the video workflow."""
    try:
        import folder_paths

        names = folder_paths.get_filename_list("text_encoders")
    except (ImportError, KeyError, AttributeError):
        return

    def size(name):
        return Path(folder_paths.get_full_path("text_encoders", name)).stat().st_size

    for node in prompt.values():
        if node["class_type"] not in _CLIP_LOADER_TYPES:
            continue
        for widget, wanted in list(node["inputs"].items()):
            if not widget.startswith("clip_name") or not str(wanted).endswith(".safetensors"):
                continue
            if wanted in names:
                continue
            same = same_encoder(wanted, names)
            if same:
                node["inputs"][widget] = min(same, key=size) if len(same) > 1 else same[0]


def _use_checkpoint(prompt, model_key, checkpoint, components):
    """Load the model with CheckpointLoaderSimple; embedded parts come from it."""
    prompt[model_key] = {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {"ckpt_name": checkpoint},
    }
    for category, (embedded, _) in components.items():
        if not embedded:
            continue
        slot = COMPONENT_LOADERS[category][3]
        loaders = _component_loader_classes(category)  # FLUX.1 loads two encoders at once.
        replaced = {key for key, node in prompt.items() if node["class_type"] in loaders}
        for node in prompt.values():
            for name, value in node["inputs"].items():
                if isinstance(value, list) and len(value) == 2 and str(value[0]) in replaced:
                    node["inputs"][name] = [model_key, slot]


def _draw_at_the_reference_size(prompt):
    """The first Qwen Image Edit sees its picture at 1 megapixel (TextEncodeQwenImageEdit),
    but its workflow draws at the picture's own size: from a smaller one the result came out
    zoomed in with its edges cut off, and a large photo was drawn at all its megapixels."""
    seen = [
        node["inputs"].get("image")
        for node in prompt.values()
        if node["class_type"] == "TextEncodeQwenImageEdit"
    ]
    for key, node in list(prompt.items()):
        pixels = node["inputs"].get("pixels")
        if node["class_type"] == "VAEEncode" and pixels in seen:
            scaled = f"rf:reference-size:{key}"
            prompt[scaled] = {
                "class_type": "ImageScaleToTotalPixels",
                "inputs": {
                    "image": pixels,
                    "upscale_method": "lanczos",
                    "megapixels": 1.0,
                    "resolution_steps": 8,
                },
            }
            node["inputs"]["pixels"] = [scaled, 0]


def build(template_id, model_path, data, loras=(), components=None):
    """The executable prompt for one image; raises ValueError when it cannot run."""
    prompt, outputs = compose(template_id, model_path, data, loras, components)
    wt.complete(prompt, _node_mappings()[0], optional=True)
    problems = workflow_runner.validation_errors(prompt, outputs)
    if problems:
        raise ValueError("; ".join(problems[:3]))
    return prompt, outputs


def _noise_expert(flow, model_path):
    """Wan 2.2 samples with a high noise and a low noise model: the one a file whose name
    says so replaces. None for other templates and files."""
    wanted = re.search(r"high|low", Path(str(model_path)).name.lower())
    loaders = {
        key: node["inputs"].get("unet_name")
        for key, node in flow.prompt.items()
        if node["class_type"] == "UNETLoader"
    }
    experts = {
        word: key
        for key, name in loaders.items()
        for word in ("high", "low")
        if f"{word}_noise" in str(name).lower()
    }
    if not wanted or len(experts) != 2:
        return None
    key = experts[wanted[0]]
    return wt.Control("_rf_model", key, "unet_name", loaders[key], label="model")


# What a workflow's example picture was not to show: SDXL's was a drawing without colours
# ("color, colored"), LongCat's a photo ("cartoon, illustration, anime").
_EXAMPLE_ONLY = {"color", "colored", "colour", "coloured", "cartoon", "illustration", "anime"}
_LETTERING = {"text", "logo", "letters", "lettering", "words", "title", "signature"}
_WANTS_LETTERING = re.compile(
    r"[\"“”„«»]|\b(text|logo|letter\w*|words?|titled?|sign(?:board|s)?|label|caption|poster|says|"
    r"reads|written|writing|speech bubble)\b",
    re.I,
)


def example_negative(example, prompt):
    """The negative prompt a workflow ships, for a user who wrote none: its words about
    quality stay, the ones that only fitted its example picture, or that name what the
    prompt asks for, go. A whole sentence is left as it is."""
    if not isinstance(example, str) or "," not in example:
        return example
    prompt = str(prompt or "")
    asked = {word.casefold() for word in re.findall(r"\w{4,}", prompt)}
    lettering = bool(_WANTS_LETTERING.search(prompt))

    def fits(item):
        words = re.findall(r"\w+", item.casefold())
        if len(words) != 1:
            return True
        word = words[0]
        return not (word in _EXAMPLE_ONLY or word in asked or (lettering and word in _LETTERING))

    items = [item.strip() for item in example.split(",")]
    kept = [item for item in items if fits(item)]
    return example if kept == items else ", ".join(kept)


def compose(template_id, model_path, data, loras=(), components=None):
    """The bound prompt before ComfyUI validates it (files may still be missing)."""
    place_texts = []
    if data.get("lora_places"):
        text, place_texts = placed_prompt(
            str(data.get("positive_prompt") or ""), loras, data["lora_places"]
        )
        data = {**data, "positive_prompt": text}
    media = template_kind(template_id) != "image"
    media_image_name = data.get(MEDIA_IMAGE_KEY) if media else None
    media_video_name = data.get(MEDIA_VIDEO_KEY) if media else None
    media_audio_name = data.get(MEDIA_AUDIO_KEY) if media else None
    if media:
        specs = media_loader_specs(template_id)
        if specs is None:
            raise ValueError("RuinedFooocus cannot fill this workflow's inputs yet")
        if specs["images"] and not media_image_name:
            raise ValueError("this workflow starts from an image: add one")
        if specs.get("end_image") and not data.get(MEDIA_END_IMAGE_KEY):
            raise ValueError("this workflow ends on a second picture: add an end picture")
        if specs["videos"] and not media_video_name:
            raise ValueError("this workflow needs an input video: add one")
        if specs["audios"] and not media_audio_name:
            raise ValueError("this workflow needs an input audio file: add one")
        # All four sides are there, also those the workflow ships switched off.
        with_image = bool(media_image_name) and (
            specs["optional_image"] or bool(data.get(VIEWS_KEY))
        )
        flow = workflow(template_id, with_image)
    else:
        flow = workflow(template_id)
    found = roles(flow)
    model = _noise_expert(flow, model_path) or found.get("model")
    if model is not None:
        found["model"] = model
    if model is None:
        # Several model loaders (Pixal3D's workflow loads Pixal3D and TRELLIS.2): the
        # chosen file goes to the loader that already names it.
        chosen = Path(str(model_path)).name
        for key, node in flow.prompt.items():
            if node["class_type"] not in MODEL_LOADERS:
                continue
            for widget in ("unet_name", "ckpt_name"):
                if node["inputs"].get(widget) == chosen:
                    model = found["model"] = wt.Control(
                        "_rf_model", key, widget, chosen, label="model"
                    )
    if model is None:
        if edit_only(model_path):
            # An edit-only file (Qwen Image Edit) has no text-to-image workflow.
            raise ValueError(
                f"{Path(str(model_path)).name} edits pictures: give it one (Editor, Chat "
                "or an image prompt), or pick another model for text to image"
            )
        raise ValueError("the template has no model input")
    components = components or {}
    folder = MODEL_LOADERS[flow.prompt[model.node]["class_type"]]
    gguf = str(model_path).lower().endswith(".gguf") and folder == "diffusion_models"
    if gguf:
        folder = "unet_gguf"  # ComfyUI-GGUF's listing of .gguf files in diffusion_models
    if own_model(template_id, model_path):
        # The workflow needs its own model variant (an edit model); it keeps it.
        gguf, name, checkpoint = False, None, None
    else:
        name = _relative(model_path, folder)
        checkpoint = None if name is not None else _relative(model_path, "checkpoints")
        if name is None and checkpoint is None:
            raise ValueError(f"the model is not in ComfyUI's {folder} or checkpoints folder")
    values = {model.name: name} if name is not None else {}
    edit_images = data.get(EDIT_KEY)
    from ruinedfooocus.backends.comfy import template_classes, text_weights
    from ruinedfooocus.features.prompting.prompt_weights import strip_weights

    # An encoder that reads "(text:1.5)" as literal characters (Qwen-Image, Z-Image,
    # Krea 2, Flux 2/3, Ideogram, ...) gets the words without the weight syntax.
    native_class = (template_classes.load().get(template_id) or {}).get("class")
    literal_text = text_weights.honours_weights(native_class) is False
    chosen = data.get(OPTIONS_KEY) or {}
    if any(isinstance(value, dict) for value in chosen.values()):
        # Choices are kept per template, so each mode applies its own.
        chosen = chosen.get(template_id) or {}
    chosen = {**legacy_options(data), **chosen}
    if data.get(FAST_OPTIONS_KEY):
        chosen = {**fast_options(template_id, chosen), **chosen}
    own_values = own_sampling(model_path, template_id, chosen)
    for role, key in (
        ("positive", "positive_prompt"),
        ("negative", "negative_prompt"),
        ("seed", "seed"),
        ("width", "width"),
        ("height", "height"),
        ("steps", "steps"),
        ("cfg", "cfg"),
        ("sampler_name", "sampler_name"),
        ("scheduler", "scheduler"),
        ("length", LENGTH_KEY),
        ("duration", AUDIO_DURATION_KEY),
    ):
        control = found.get(role)
        value = data.get(key)
        if role == "negative" and control is not None and not str(value or "").strip():
            example = flow.prompt[control.node]["inputs"].get(control.widget, control.default)
            kept = example_negative(example, data.get("positive_prompt"))
            if isinstance(example, str) and kept != example:
                values[control.name] = kept
            continue
        if control is None or value in (None, ""):
            continue
        if role in ("steps", "cfg", "sampler_name", "scheduler") and str(
            data.get("performance_selection") or ""
        ).casefold() in ("model defaults", "model settings"):
            # "Model defaults": the workflow's own sampling, unless this file has better
            # (a distilled version, or its maker's recommendation).
            value = own_values.get(role)
            if value is None or (
                role in ("sampler_name", "scheduler")
                and not _valid_choice(flow.prompt[control.node], control.widget, value)
            ):
                continue
            values[control.name] = value
            continue
        if edit_images is not None and role in ("width", "height"):
            # An edit keeps the template's source-derived size.
            continue
        if flow.prompt[control.node]["class_type"] in SIZED_PROMPT_NODES and role in (
            "width",
            "height",
        ):
            value = max(256, round(int(value) / 32) * 32)  # The node's own step.
        if role in ("sampler_name", "scheduler") and not _valid_choice(
            flow.prompt[control.node], control.widget, value
        ):
            continue
        if role in ("positive", "negative") and literal_text:
            stripped = strip_weights(value)
            if stripped != value:
                print(
                    f"[Prompt] {native_class} reads (text:1.5) as plain text; "
                    f"sending the {role} prompt without weights."
                )
            value = stripped
        if role == "seed":
            # RF's -1 (and any negative seed) means random; ComfyUI seeds are 0..2**64-1.
            try:
                value = int(value)
            except (TypeError, ValueError):
                value = -1
            if value < 0:
                import random

                value = random.randint(0, 2**32)
        values[control.name] = value
    if "positive" not in found and not (
        media_image_name or media_video_name or media_audio_name or edit_images
    ):
        # A picture-only workflow (Marigold depth, normals) runs on its picture alone.
        raise ValueError("the template has no prompt input")
    advanced = _chosen_options(template_id, _with_rf_values(template_id, chosen), values)
    prompt = json.loads(json.dumps(flow.prompt))
    _limit_node_batches(prompt, advanced)
    if gguf:
        # The same diffusion model, through ComfyUI-GGUF's loader.
        prompt[model.node] = {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": name}}
    _apply_values(prompt, flow, found, values, advanced)
    _select_switched_model(prompt, model.node)
    _use_seed(prompt, _job_seed(data, values, found), _set_by_hand(flow, {**values, **advanced}))
    loaders = image_loaders(template_id)
    images = list(edit_images or ())
    unused = loaders[len(images) :] if images else ()
    if images and len(images) < len(loaders):
        # A template for more images than given (the model file's own edit template):
        # spare inputs get the last image, not the template's sample file.
        images += [images[-1]] * (len(loaders) - len(images))
    for key, image in zip(loaders, images, strict=False):
        prompt[key]["inputs"]["image"] = image
    _drop_spare_references(prompt, unused)
    _draw_at_the_reference_size(prompt)
    if len(set(images)) > 1:
        # Two pictures kept in the cache left too little of a 24 GB card for the steps:
        # 23 s each instead of 2, and a PC that hardly answered.
        _use_less_memory(prompt)
    if data.get(VIEWS_KEY):
        _use_views(prompt, media_image_name, data[VIEWS_KEY])
    elif media_image_name and data.get(MEDIA_END_IMAGE_KEY) and frame_loaders(template_id):
        first, last = frame_loaders(template_id)
        prompt[first]["inputs"]["image"] = media_image_name
        prompt[last]["inputs"]["image"] = data[MEDIA_END_IMAGE_KEY]
    elif media_image_name:
        for node in prompt.values():
            if node["class_type"] == "LoadImage":
                node["inputs"]["image"] = media_image_name
    if media_video_name:
        for node in prompt.values():
            if node["class_type"] == "LoadVideo":
                node["inputs"]["file"] = media_video_name
    if media_audio_name:
        for node in prompt.values():
            if node["class_type"] == "LoadAudio":
                node["inputs"]["audio"] = media_audio_name
    rate = data.get(FRAME_RATE_KEY)
    if media and rate not in (None, ""):
        for key, widget in frame_rate_controls(prompt):
            current = prompt[key]["inputs"][widget]
            prompt[key]["inputs"][widget] = type(current)(rate)
    audio_secs = data.get(AUDIO_DURATION_KEY)
    if media and audio_secs not in (None, ""):
        for node in prompt.values():
            if "song_seconds" in node["inputs"]:
                node["inputs"]["song_seconds"] = audio_secs
        for key, widget in audio_duration_controls(prompt):
            current = prompt[key]["inputs"][widget]
            prompt[key]["inputs"][widget] = type(current)(audio_secs)
    _use_painted_mask(prompt, data)
    _frame_mesh_without_viewport(prompt)
    _unwrap_mesh_without_uvs(prompt, data)
    # A model picked from the list runs this builder too: cut its subject out.
    _cut_out_3d_subject(prompt)
    from ruinedfooocus.features.generation import mesh_head

    mesh_head.use_camera(prompt, data)
    from ruinedfooocus.backends.comfy import song_plan, yue2_music

    song_plan.check_plans(prompt)
    yue2_music.adapt(prompt)
    _use_installed_encoder(prompt)
    # RF's chosen external text encoder / VAE replace the template defaults.
    unplaced = {}
    for category, (embedded, path) in components.items():
        if parts := getattr(components[category], "parts", ()):
            unplaced[category] = _use_own_components(prompt, category, parts)
            continue
        loader, widget, component_folder, _ = COMPONENT_LOADERS[category]
        gguf_loader, gguf_folder = GGUF_COMPONENT_LOADERS[category]
        component_gguf = bool(path) and str(path).lower().endswith(".gguf")
        if component_gguf:
            component_folder = gguf_folder
        file = None if embedded else _relative(path, component_folder) if path else None
        if file and not getattr(components[category], "explicit", True):
            # RF's automatic choice only stands in for a template file that is missing
            # and cannot be fetched: online, the template's own file is downloaded
            # (Flux 2 Klein 9B needs Qwen3 8B, not Flux 2 dev's Mistral that RF's
            # family table would pick).
            own = [
                node["inputs"].get(widget)
                for node in prompt.values()
                if node["class_type"] == loader
            ]
            if own and all(
                _installed(component_folder_for(category), name) or _fetchable(template_id, name)
                for name in own
            ):
                continue
        if file:
            for node in prompt.values():
                if node["class_type"] == loader:
                    node["inputs"][widget] = file
                    if component_gguf:
                        node["class_type"] = gguf_loader
    if checkpoint is not None:
        _use_checkpoint(prompt, model.node, checkpoint, components)
    for category, parts in unplaced.items():
        if parts:
            _replace_checkpoint_part(prompt, model.node, category, parts)
    from ruinedfooocus.features.generation import layered, sdxl_refiner
    from ruinedfooocus.features.image_editing import lora_hooks

    if data.get(LAYERED_KEY) is not None:
        plan = data[layered.KEY]
        _use_layers(prompt, data[LAYERED_KEY], plan.layers, plan.source_size)

    if data.get(sdxl_refiner.KEY) is not None:
        plan = data[sdxl_refiner.KEY]
        _use_refiner(prompt, plan, plan.cfg)
    if data.get(lora_hooks.KEY) is not None:
        _use_lora_hooks(prompt, data[lora_hooks.KEY])
    if data.get(ADAPTER_KEY) is not None:
        _use_reference_adapter(prompt, data[ADAPTER_KEY])
    from ruinedfooocus.features.image_editing import krea_style

    if data.get(krea_style.KEY) is not None:
        _use_krea_style(prompt, data[krea_style.KEY])
    from ruinedfooocus.features.image_editing import gligen_layout, native_hypernetwork
    from ruinedfooocus.features.models import yaml_recipes

    if data.get(yaml_recipes.KEY) is not None:
        _use_yaml_recipe(prompt, data[yaml_recipes.KEY])

    if data.get(gligen_layout.KEY) is not None:
        plan = data[gligen_layout.KEY]
        _use_gligen(prompt, plan)
        data["gligen_guidance"] = dict(
            recipe="comfy-gligen-layout-v1",
            source=plan.asset.metadata(),
            width=data.get("width"),
            height=data.get("height"),
            boxes=[box.metadata() for box in plan.boxes],
        )
    if data.get(native_hypernetwork.KEY) is not None:
        _use_hypernetwork(prompt, data[native_hypernetwork.KEY])
    if data.get(CONTROL_KEY) is not None:
        if image_loaders(template_id):
            _use_control_template(prompt, data[CONTROL_KEY])
        else:
            _use_control(prompt, data[CONTROL_KEY])
    if data.get(ALIMAMA_KEY) is not None:
        _use_alimama(prompt, data[ALIMAMA_KEY])
    guidance = _guidance(data)
    _use_guidance(prompt, guidance, _family(data))
    source = data.get(SOURCE_KEY)
    if source is not None and _masked(source) and not image_loaders(template_id):
        _use_encoded_inpaint(prompt, source)
    elif source is not None:
        (_use_inpaint if _masked(source) else _use_source)(prompt, source)
    if data.get(LIMITED_EDIT_KEY):
        nodes = {}
        back = data[LIMITED_EDIT_KEY]
        _restore_unpainted(prompt, nodes, None, None, back, back.get("extended"))
        prompt.update(nodes)
    few_steps = few_step_mode(template_id, chosen)
    if not media:
        _settle_sampling(prompt)
    if not media and data.get("hires_enabled", _settings().get("hires_enabled")):
        size = [int(data.get(side) or 0) for side in ("width", "height")]
        # A workflow that already runs its speed LoRA keeps its own steps.
        fast = None if few_steps else speed_lora(template_id)
        _use_hires(prompt, guidance, int(data.get("seed") or 0), size, fast, native_class)
    if not media and data.get(FACE_KEY):
        _use_face_detail(prompt, data, native_class)
    if not media and few_steps:
        _use_early_negative(prompt)
    if str(data.get("sampler_name") or "") == "lcm":
        _use_lcm_noise(prompt, guidance)
    if media and template_kind(template_id) == "video":
        _use_video_decode(prompt)
    elif guidance.get("vae_tiled"):
        _use_tiled_decode(prompt, guidance)
    if (
        not media
        and data.get("automatic_upscale") not in (None, "", "Off")
        and (data.get("automatic_upscale_target") != "Input image only")
    ):
        _use_automatic_upscale(prompt, data["automatic_upscale"])
    if not media and data.get(SEAMLESS_KEY):
        _use_seamless(prompt, data[SEAMLESS_KEY], native_class)
    _use_small_writer_pictures(prompt)
    _use_prompt_schedule(prompt, data.get("steps"))
    # Previews of intermediate images (a Canny map, a depth map) are not results.
    outputs = result_outputs(flow.prompt, flow.outputs)
    prompt = wt.prune(prompt, outputs)
    _map_control_patches(prompt, model.node)
    if few_steps:
        loras = _without_loaded(prompt, loras)
    if loras and data.get("lora_places"):
        loras = _use_places(prompt, model.node, loras, data["lora_places"], place_texts)
    if loras:
        add_loras(prompt, model.node, loras)
    if template_kind(template_id) == "3d":
        from ruinedfooocus.backends.comfy import mesh_nodes

        mesh_nodes.keep_figure(prompt)
        mesh_nodes.shape_views(prompt, chosen.get(MESH_VIEWS))
    return prompt, outputs


def editor_result(prompt, outputs, changed) -> list:
    """The one result an Editor run keeps when a workflow saves several (a showcase
    of colour adjustments saves one image per adjustment): the output built from a
    node whose settings were changed, else the first. Only that branch runs."""
    nodes = {name.rsplit(".", 1)[0] for name in changed or {}}
    picked = [key for key in outputs if nodes & (_upstream(prompt, key) | {key})]
    return [(picked or outputs)[0]]


PREVIEW_NODES = ("PreviewImage", "MaskPreview")


def _upstream(prompt, key) -> set:
    """Every node whose output feeds `key`."""
    seen, stack = set(), [key]
    while stack:
        node = prompt.get(stack.pop()) or {}
        for value in node.get("inputs", {}).values():
            if isinstance(value, list) and len(value) == 2 and value[0] in prompt:
                if value[0] not in seen:
                    seen.add(value[0])
                    stack.append(value[0])
    return seen


def result_outputs(prompt, outputs) -> list:
    """The workflow's results: previews of intermediate images (a Canny map, a mask)
    are left out, and so is a saved image that another saved image is built from
    (an inpaint workflow saves the raw sample and its composite)."""
    kept = [
        key
        for key in outputs
        if prompt[key]["class_type"] not in PREVIEW_NODES
        and not prompt[key]["class_type"].startswith("Preview")
    ]
    kept = kept or list(outputs)
    sources = {key: _upstream(prompt, key) for key in kept}
    final = [
        key
        for key in kept
        if not any(
            other != key and sources[key] and sources[key] < sources[other] for other in kept
        )
    ]
    return final or kept


def _family(data):
    from ruinedfooocus.features.models.effective_image_plan import get_effective_image_plan

    try:
        return getattr(get_effective_image_plan(data), "family", None)
    except Exception:
        return None


def _guidance(data):
    from ruinedfooocus.features.image_editing.image_guidance import resolve_guidance

    return resolve_guidance(data, _settings(), _family(data))


SHIFT_NODES = {"AuraFlow": "ModelSamplingAuraFlow", "SD3": "ModelSamplingSD3"}
CFG_MODE_NODES = {
    "CFG-Zero*": ("CFGZeroStar", {}),
    "TCFG": ("TCFG", {}),
    "Mahiro": ("Mahiro", {}),
    "APG": ("APG", {"eta": 1.0, "norm_threshold": 5.0, "momentum": 0.0}),
    "FreSca": ("FreSca", {"scale_low": 1.0, "scale_high": 1.25, "freq_cutoff": 20}),
    "RescaleCFG": ("RescaleCFG", {"multiplier": 0.7}),
}
FREEU_FAMILIES = ("SDXL", "SDXLRefiner")


def _guidance_patches(prompt, values, family):
    """ComfyUI model-patch nodes for Power-ups -> Image guidance, in RF's order."""
    from ruinedfooocus.features.image_editing.image_guidance import ALIASES, shift_node_for

    family = ALIASES.get(family, family)
    patches = []
    if family == "HiDreamO1" or bool(class_node_types(family) & _PIXEL_SPACE_NODES):
        noise = values.get("hidream_o1_noise_scale")
        existing = [n for n in prompt.values() if n["class_type"] == "ModelNoiseScale"]
        if noise is not None:
            for node in existing:
                node["inputs"]["noise_scale"] = noise
            if not existing:
                patches.append(("ModelNoiseScale", {"noise_scale": noise}))
        if values.get("hidream_o1_seam_smoothing"):
            patches.append(
                (
                    "HiDreamO1PatchSeamSmoothing",
                    {
                        arg: values["hidream_o1_seam_" + field]
                        for arg, field in (
                            ("start_percent", "start"),
                            ("end_percent", "end"),
                            ("pattern", "pattern"),
                            ("passes", "passes"),
                            ("blend", "blend"),
                            ("strength", "strength"),
                        )
                    },
                )
            )
    shift = values.get("sampling_shift")
    shift_node = shift_node_for(family)
    if shift is not None and shift_node:
        # The template's own sampling node keeps its place; only its shift changes.
        existing = [n for n in prompt.values() if n["class_type"] in SHIFT_NODES.values()]
        for node in existing:
            node["inputs"]["shift"] = shift
        if not existing:
            patches.append((shift_node, {"shift": shift}))
    if values.get("moss_image_slg"):
        patches.append(
            (
                "SkipLayerGuidanceDiTSimple",
                {
                    "double_layers": values["moss_image_slg_double_layers"],
                    "single_layers": values["moss_image_slg_single_layers"],
                    "start_percent": values["moss_image_slg_start"],
                    "end_percent": values["moss_image_slg_end"],
                },
            )
        )
    if values.get("cfg_norm_strength") is not None:
        patches.append(
            (
                "CFGNorm",
                {
                    "strength": values["cfg_norm_strength"],
                    "pre_cfg": bool(values.get("cfg_norm_pre_cfg")),
                },
            )
        )
    mode = CFG_MODE_NODES.get(values.get("cfg_guidance_mode") or "Off")
    if mode:
        patches.append(mode)
    pag = values.get("pag_scale")
    if pag is not None and pag > 0:
        patches.append(("PerturbedAttentionGuidance", {"scale": pag}))
    if values.get("differential_diffusion") and not any(
        n["class_type"] == "DifferentialDiffusion" for n in prompt.values()
    ):
        patches.append(("DifferentialDiffusion", {"strength": 1.0}))
    if values.get("freeu_v2") and family in FREEU_FAMILIES:
        patches.append(("FreeU_V2", {"b1": 1.3, "b2": 1.4, "s1": 0.9, "s2": 0.2}))
    return patches


def _use_guidance(prompt, values, family):
    """Chain the guidance patches between each sampled model and everything using it."""
    patches = _guidance_patches(prompt, values, family)
    if not patches:
        return
    sources = {
        tuple(node["inputs"]["model"])
        for node in prompt.values()
        if node["class_type"] in MODEL_USERS and isinstance(node["inputs"].get("model"), list)
    }
    users = [
        node
        for node in prompt.values()
        if isinstance(node["inputs"].get("model"), list)
        and tuple(node["inputs"]["model"]) in sources
    ]
    for index, source in enumerate(sorted(sources)):
        link = list(source)
        for step, (class_type, inputs) in enumerate(patches):
            key = f"rf:guidance:{index}:{step}"
            prompt[key] = {"class_type": class_type, "inputs": {"model": link, **inputs}}
            link = [key, 0]
        for node in users:
            if tuple(node["inputs"]["model"]) == source:
                node["inputs"]["model"] = link


def _settle_sampling(prompt):
    """Put CFG and steps that a Turbo switch chooses into the samplers as numbers, so the
    steps RF adds see what really runs."""
    for node in prompt.values():
        if node["class_type"] not in ("KSampler", "KSamplerAdvanced", "CFGGuider"):
            continue
        for name in ("cfg", "steps"):
            value = node["inputs"].get(name)
            while isinstance(value, list) and str(value[0]) in prompt:
                source = prompt[str(value[0])]
                if source["class_type"] in wt.SWITCHES:
                    known, on = wt.literal(prompt, source["inputs"].get("switch"))
                    if not known:
                        break
                    value = source["inputs"].get("on_true" if on else "on_false")
                elif source["class_type"] in ("PrimitiveInt", "PrimitiveFloat"):
                    value = source["inputs"].get("value")
                else:
                    break
            if type(value) in (int, float):
                node["inputs"][name] = value


def _use_early_negative(prompt):
    """Let a Turbo run follow its negative prompt: it runs without CFG, which ignores that
    text. CFG in the first steps, where the layout and the hands are drawn, is enough; in
    all of them it makes a Turbo picture harsh."""
    for key, node in list(prompt.items()):
        inputs = node["inputs"]
        if key.startswith("rf:") or node["class_type"] != "KSampler" or inputs.get("cfg") != 1:
            continue
        link = inputs.get("negative")
        words = prompt.get(str(link[0])) if isinstance(link, list) else None
        text = (words or {"inputs": {}})["inputs"].get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        prompt[f"rf:early-cfg:{key}"] = {
            "class_type": "CFGOverride",
            "inputs": {
                "model": inputs["model"],
                "cfg": EARLY_CFG,
                "start_percent": 0.0,
                "end_percent": EARLY_PART,
            },
        }
        inputs["model"] = [f"rf:early-cfg:{key}", 0]


def _use_lcm_noise(prompt, values):
    """LCM's noise settings through ComfyUI's SamplerLCM."""
    from ruinedfooocus.features.generation.image_sampling import lcm_options

    options = lcm_options(values)
    if options == {"s_noise": 1.0, "s_noise_end": 1.0, "noise_clip_std": 0.0}:
        return
    for key, node in list(prompt.items()):
        inputs = node["inputs"]
        if node["class_type"] == "KSamplerSelect" and inputs.get("sampler_name") == "lcm":
            prompt[key] = {"class_type": "SamplerLCM", "inputs": dict(options)}
        elif node["class_type"] == "KSampler" and inputs.get("sampler_name") == "lcm":
            prompt[f"{key}:sampler"] = {"class_type": "SamplerLCM", "inputs": dict(options)}
            prompt[f"{key}:sigmas"] = {
                "class_type": "BasicScheduler",
                "inputs": {
                    "model": inputs["model"],
                    "scheduler": inputs["scheduler"],
                    "steps": inputs["steps"],
                    "denoise": inputs.get("denoise", 1.0),
                },
            }
            prompt[key] = {
                "class_type": "SamplerCustom",
                "inputs": {
                    "model": inputs["model"],
                    "add_noise": True,
                    "noise_seed": inputs["seed"],
                    "cfg": inputs["cfg"],
                    "positive": inputs["positive"],
                    "negative": inputs["negative"],
                    "sampler": [f"{key}:sampler", 0],
                    "sigmas": [f"{key}:sigmas", 0],
                    "latent_image": inputs["latent_image"],
                },
            }


def _use_tiled_decode(prompt, values):
    """Tiled VAE decoding through ComfyUI's VAEDecodeTiled."""
    for node in prompt.values():
        if node["class_type"] == "VAEDecode":
            node["class_type"] = "VAEDecodeTiled"
            node["inputs"].update(
                tile_size=int(values.get("vae_tile_size") or 512),
                overlap=int(64 if values.get("vae_overlap") is None else values["vae_overlap"]),
                temporal_size=64,
                temporal_overlap=8,
            )


# A video decoded in one piece needs more memory than most GPUs have (ComfyUI
# estimates ~14 GB for 25 frames at 1280x704 with the Wan 2.2 VAE). ComfyUI tiles only
# after an out-of-memory error, and the Windows driver pages into system RAM instead of
# raising one. RFVideoDecode therefore looks at the free memory first: the whole clip or
# large tiles when they fit, else these.
VIDEO_DECODE_TILES = {"tile_size": 512, "overlap": 64, "temporal_size": 16, "temporal_overlap": 4}


def free_before(prompt, kind):
    """Video decode nodes: before each, the runner frees the finished diffusion model.

    Under ComfyUI's dynamic VRAM the model otherwise stays loaded and the VAE's
    weights stream in for every tile: measured with Wan 2.2 5B at 1280x704, 25 frames,
    decoding took ~80 s with ~2.6 GB paged to system RAM, and ~14 s with nothing paged
    once the model was freed (the next run's sampling started no slower)."""
    if kind != "video":
        return ()
    return tuple(
        key
        for key, node in prompt.items()
        if node["class_type"] in ("VAEDecode", "VAEDecodeTiled", "RFVideoDecode")
    )


VIDEO_CODERS = {"VAEDecode": "RFVideoDecode", "VAEEncode": "VAEEncodeTiled"}


def _use_video_decode(prompt):
    """Video VAE passes that stay in GPU memory: decoding in the largest pieces that fit
    (RFVideoDecode), encoding in tiles (ComfyUI's VAEEncodeTiled). SeedVR2's decoder
    needs far more than its estimate, so it keeps the small tiles."""
    coders = dict(VIDEO_CODERS)
    if any(node["class_type"] == "SeedVR2Conditioning" for node in prompt.values()):
        coders["VAEDecode"] = "VAEDecodeTiled"
    for node in prompt.values():
        if node["class_type"] in coders:
            node["class_type"] = coders[node["class_type"]]
            node["inputs"].update(VIDEO_DECODE_TILES)


ALIMAMA_KEY = "_comfy_alimama"


def _alimama(data):
    """The captured AliMama inpaint/outpaint recipe, or None."""
    from ruinedfooocus.features.image_editing import native_control_recipes

    captured = data.get(native_control_recipes.KEY)
    return captured if getattr(captured, "recipe", None) == "alimama-inpaint" else None


def _staged_alimama(data, stage):
    """AliMama's own source (and mask) at whole latents, plus its ControlNet file."""
    from PIL import Image

    from ruinedfooocus.features.image_editing import controlnet, native_control_recipes
    from ruinedfooocus.features.image_editing.inpaint_utils import outpaint_margins

    image, mask, mode = native_control_recipes._source(data)
    margins = (0, 0, 0, 0)
    if mode == "outpaint":
        margins = outpaint_margins(
            {
                key.removeprefix("control_"): data.get(key, 32 if key.endswith("feather") else 0)
                for key in native_control_recipes.OUTPAINT_FIELDS
            }
        )
    size, margins = _aligned(image.size, margins)
    with controlnet.model_asset("control", data) as filename:
        model = _relative(str(filename), "controlnet") if filename else None
    if model is None:
        raise ValueError("Select the AliMama inpaint ControlNet in Image tools.")
    options = data.get("controlnet") or {}
    return {
        "mode": mode,
        "image": stage(image.convert("RGB").resize(size, Image.Resampling.LANCZOS)),
        "mask": stage(mask.convert("L").resize(size)) if mask is not None else None,
        "margins": margins,
        "feather": int(data.get("control_outpaint_feather", 32) or 0),
        "denoise": float(data.get("control_inpaint_denoise", 1.0)),
        "model": model,
        "strength": float(options.get("strength", 1.0)),
        "start": float(options.get("start", 0.0)),
        "stop": float(options.get("stop", 1.0)),
        "size": (size[0] + margins[0] + margins[2], size[1] + margins[1] + margins[3]),
    }


def _use_alimama(prompt, source):
    """Qwen Image's AliMama inpaint ControlNet, as ComfyUI's own inpaint example does."""
    empty = [key for key, node in prompt.items() if _latent(node)]
    decode = [k for k, n in prompt.items() if n["class_type"] in ("VAEDecode", "VAEDecodeTiled")]
    targets = [
        node
        for node in prompt.values()
        if node["class_type"] in CONDITIONED
        and isinstance(node["inputs"].get("positive"), list)
        and isinstance(node["inputs"].get("negative"), list)
    ]
    if len(empty) != 1 or not decode or not targets:
        raise ValueError("the template cannot take an AliMama source")
    vae = prompt[decode[0]]["inputs"]["vae"]
    nodes = {"rf:alimama-source": {"class_type": "LoadImage", "inputs": {"image": source["image"]}}}
    if source["mode"] == "outpaint":
        left, top, right, bottom = source["margins"]
        nodes["rf:alimama-pad"] = {
            "class_type": "ImagePadForOutpaint",
            "inputs": {
                "image": ["rf:alimama-source", 0],
                "left": left,
                "top": top,
                "right": right,
                "bottom": bottom,
                "feathering": source["feather"],
            },
        }
        pixels, mask = ["rf:alimama-pad", 0], ["rf:alimama-pad", 1]
    else:
        nodes["rf:alimama-mask"] = {
            "class_type": "LoadImageMask",
            "inputs": {"image": source["mask"], "channel": "red"},
        }
        pixels, mask = ["rf:alimama-source", 0], ["rf:alimama-mask", 0]
    nodes["rf:alimama-encode"] = {
        "class_type": "VAEEncode",
        "inputs": {"pixels": pixels, "vae": vae},
    }
    latent = ["rf:alimama-encode", 0]
    if source["mode"] == "mask":
        # The masked edit keeps the unmasked latent; an outpaint encodes the whole canvas.
        nodes["rf:alimama-noise"] = {
            "class_type": "SetLatentNoiseMask",
            "inputs": {"samples": latent, "mask": mask},
        }
        latent = ["rf:alimama-noise", 0]
    _relink(prompt, [empty[0], 0], latent)
    for node in prompt.values():
        if not isinstance(node["inputs"].get("denoise", []), list):
            node["inputs"]["denoise"] = source["denoise"]
    nodes["rf:alimama-net"] = {
        "class_type": "ControlNetLoader",
        "inputs": {"control_net_name": source["model"]},
    }
    applied = {}
    for node in targets:
        pair = (tuple(node["inputs"]["positive"]), tuple(node["inputs"]["negative"]))
        key = applied.get(pair)
        if key is None:
            key = applied[pair] = f"rf:alimama:{len(applied)}"
            nodes[key] = {
                "class_type": "ControlNetInpaintingAliMamaApply",
                "inputs": {
                    "positive": node["inputs"]["positive"],
                    "negative": node["inputs"]["negative"],
                    "control_net": ["rf:alimama-net", 0],
                    "vae": vae,
                    "image": pixels,
                    "mask": mask,
                    "strength": source["strength"],
                    "start_percent": source["start"],
                    "end_percent": source["stop"],
                },
            }
        node["inputs"]["positive"] = [key, 0]
        node["inputs"]["negative"] = [key, 1]
    if source["mode"] == "outpaint":
        # The source pixels stay exactly as they were; only the new canvas is generated.
        nodes["rf:alimama-finish"] = {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": pixels,
                "source": [decode[0], 0],
                "x": 0,
                "y": 0,
                "resize_source": False,
                "mask": mask,
            },
        }
        _relink(prompt, [decode[0], 0], ["rf:alimama-finish", 0])
    prompt.update(nodes)


def eligible(data):
    """Why no template can run ``data``, or None when one may."""
    from ruinedfooocus.features.image_editing import controlnet

    kind = str(controlnet.get_settings(data).get("type") or "").strip()
    if (
        kind
        and not data.get(WORKFLOW_KEY)
        and kind != "img2img"
        and not edit_request(data)
        and not data.get("inpaint_toggle")
        and control_request(data) is None
        and _alimama(data) is None
    ):
        return "an image tool is selected"
    return None


_last_route = [None]


def _route(message):
    if message != _last_route[0]:
        _last_route[0] = message
        print(f"Create engine: {message}", flush=True)


def _model_path(data, plan):
    path = getattr(plan, "checkpoint_path", None)
    if path:
        return path
    import ruinedfooocus.app.state as shared

    name = data.get("base_model_name")
    try:
        file = shared.models.get_file("checkpoints", name) if name else None
        return shared.models.get_models_by_path("checkpoints", file) if file else None
    except Exception:
        return None


def _settings():
    import ruinedfooocus.app.state as shared

    return getattr(getattr(shared, "settings", None), "default_settings", {}) or {}


def _layered_plan(data):
    from ruinedfooocus.features.generation import layered

    plan = data.get(layered.KEY)
    return plan if isinstance(plan, layered.LayeredPlan) else None


def _candidate(data, values=None):
    """(template, model path, components) when a template would run ``data``.

    Otherwise a string saying why no template can run it.
    """
    values = _settings() if values is None else values
    from ruinedfooocus.features.models.effective_image_plan import get_effective_image_plan

    plan = get_effective_image_plan(data)
    model_path = _model_path(data, plan)
    family = getattr(plan, "family", None)
    if model_path and model_kind(model_path) != "image":
        with_image = media_image(data) is not None
        with_video = bool(data.get("media_video_path"))
        with_audio = bool(data.get("media_audio_path"))
        with_end = data.get(END_IMAGE_KEY) is not None
        chosen = chosen_workflow(data, model_path)
        if problem := end_image_problem(
            media_settings(model_path, chosen or ""), with_image, with_end
        ):
            return problem
        template = chosen or media_template_for(
            model_path,
            with_image,
            with_video=with_video,
            with_audio=with_audio,
            with_end=with_end,
        )
        if template and data.get(WORKFLOW_KEY):
            settings = media_settings(model_path, template)
            given = [
                name
                for name, used in (
                    ("image", with_image),
                    ("video", with_video),
                    ("audio", with_audio),
                )
                if used
            ]
            if settings and given not in settings["ways"]:
                return f"The selected workflow runs from: {describe_ways(settings['ways'])}"
        if template is None:
            wanted = (
                "the selected input media"
                if (with_image or with_video or with_audio)
                else "a prompt alone"
            )
            ways = media_ways(model_path)
            runs = f"; it runs from: {describe_ways(ways)}" if ways else ""
            return f"no official ComfyUI workflow for {family or 'this model'} from {wanted}{runs}"
        return template, model_path, _components(plan)
    reason = eligible(data)
    if reason is not None:
        return reason
    if model_path and (explicit := chosen_workflow(data, model_path)):
        return explicit, model_path, _components(plan)
    if edit_request(data):
        template = edit_template_for(model_path, len(edit_sources(data))) if model_path else None
        if template is None:
            return f"no official ComfyUI edit template for {family or 'this model'}"
    elif data.get("inpaint_toggle"):
        template = inpaint_template_for(model_path) if model_path else None
        if template is None and model_path and native_class(model_path) in ENCODED_INPAINT_CLASSES:
            template = template_for(model_path)
        if template is None and limited_edit(data, image_request(data)):
            template = instruction_edit_template_for(model_path)
        if template is None:
            return f"no official ComfyUI inpaint template for {family or 'this model'}"
    elif (layer_plan := _layered_plan(data)) is not None:
        template = layered_template_for(model_path) if model_path else None
        if template is None:
            return f"no official ComfyUI layer template for {family or 'this model'}"
        if layer_plan.source() is None:
            return "this layer model splits an existing image: add the image to split into layers"
    elif _alimama(data) is not None:
        template = template_for(model_path) if model_path else None
    elif (control := control_request(data)) is not None:
        kind = control["type"]
        from ruinedfooocus.features.image_editing import native_control_recipes

        named = getattr(data.get(native_control_recipes.KEY), "recipe", None)
        # Union mode applies the user's own Union ControlNet to the generic graph.
        template = (
            control_template_for(model_path, kind) if model_path and named != "union" else None
        )
        if template is None:
            template = template_for(model_path) if model_path else None
    else:
        template = template_for(model_path) if model_path else None
    if template is None:
        return f"no ComfyUI template for {family or 'this model'}"
    return template, model_path, _components(plan)


def _with_media_names(template_id, data):
    """``data`` with a name for each input file the workflow loads. They are written only when
    the job runs; without a name the graph, and with it its missing models, stays unknown."""
    specs = media_loader_specs(template_id) or {}
    needed = {
        MEDIA_IMAGE_KEY: specs.get("images") or media_image(data) is not None,
        MEDIA_END_IMAGE_KEY: specs.get("end_image"),
        MEDIA_VIDEO_KEY: specs.get("videos"),
        MEDIA_AUDIO_KEY: specs.get("audios"),
    }
    return {**{key: "rf-input" for key, wanted in needed.items() if wanted}, **data}


def missing_downloads(data, values=None, manager=None):
    """Files the request's template loads that are not installed, with their sources.

    Each comes from the template's own `models` list (name, Hugging Face URL,
    folder); files RF replaces with the selected model or components are not
    fetched.
    """
    try:
        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

        chosen = str(data.get(WORKFLOW_KEY) or "")
        if chosen and data.get(AS_IS_KEY):
            # A tool workflow run as ComfyUI ships it loads all of its own files.
            template = chosen
            files = catalogue.required_files(template) or []
            if not files:
                return []
            prompt, _ = compose_as_is(template, data, check=False)
        else:
            route = _candidate(data, values)
            if isinstance(route, str):
                return []
            template, model_path, components = route
            files = catalogue.required_files(template) or []
            if not files:
                return []
            named = _with_media_names(template, data)
            prompt, _ = compose(template, model_path, named, components=components)
        used = {
            value
            for node in prompt.values()
            for value in node["inputs"].values()
            if isinstance(value, str)
        }
        if manager is None:
            import ruinedfooocus.app.state as shared

            manager = shared.path_manager
        return [
            item
            for item in files
            if item["name"] in used and catalogue.installed_file(item, manager) is None
        ]
    except Exception as error:  # Never block a job here: building its graph says what is wrong.
        logging.info("The workflow's missing files are unknown: %s", error)
        return []


def bundled_categories(path):
    """The parts ("clip", "vae") a safetensors checkpoint carries inside, by the
    tensor prefixes the component inventory reads."""
    path = Path(path)
    # Only a full checkpoint can carry its parts; a diffusion model never does.
    in_checkpoints = "checkpoints" in (part.lower() for part in path.parts)
    if path.suffix.lower() != ".safetensors" or not in_checkpoints:
        return set()
    from ruinedfooocus.features.models.model_identity import cached_safetensors_header

    try:
        names = list(cached_safetensors_header(path) or {})
    except (OSError, ValueError, TypeError):
        return set()
    found = set()
    if any(
        n.startswith(("cond_stage_model.", "conditioner.embedders.", "text_encoders."))
        for n in names
    ):
        found.add("clip")
    if any(n.startswith(("first_stage_model.", "vae.")) for n in names):
        found.add("vae")
    return found


def _component_loader_classes(category):
    """The loader node classes that read one component category's files."""
    classes = {COMPONENT_LOADERS[category][0], GGUF_COMPONENT_LOADERS[category][0]}
    if category == "clip":
        classes |= {"DualCLIPLoader", "TripleCLIPLoader", "QuadrupleCLIPLoader"}
    return classes


def companion_files(model, manager=None):
    """Files a just-downloaded model's own workflow loads and that are not installed:
    the text encoder, VAE and other parts of the template a Generate with it runs.
    Queued with the model's download so it is ready to use; empty when the model needs
    nothing else, has no template, or the graph cannot be built here."""
    from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

    try:
        path = _resolve(model)
        template = template_for(path) if path is not None else None
        if template is None:
            return []
        files = catalogue.required_files(template) or []
        if not files:
            return []
        if manager is None:
            import ruinedfooocus.app.state as shared

            manager = shared.path_manager
        try:
            # The graph as a prompt-only run builds it, with this model in it.
            prompt, _ = compose(template, path, {})
            # An all-in-one checkpoint (Flux fp8 with T5, CLIP and VAE inside) does not
            # need the template's separate encoder or VAE files.
            bundled = bundled_categories(path)
            skipped = {cls for category in bundled for cls in _component_loader_classes(category)}
            used = {
                value
                for node in prompt.values()
                if node["class_type"] not in skipped
                for value in node["inputs"].values()
                if isinstance(value, str)
            }
        except Exception:
            # Media templates need input files to compose: take the files the graph
            # loads, without the template's own main model (this file replaces it).
            from ruinedfooocus.backends.comfy import template_classes

            used = set(_loaded_files(template) or (item["name"] for item in files))
            used.discard(str(template_classes.load().get(template, {}).get("file") or ""))
        used.discard(path.name)
        return [
            item
            for item in files
            if item["name"] in used and catalogue.installed_file(item, manager) is None
        ]
    except Exception:  # Never fail a finished download over its companions.
        return []


def download_missing(data, *, check_cancelled, progress=None, values=None, manager=None):
    """Fetch the template files ``data`` needs (preparation queue, before the GPU)."""
    from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

    if manager is None:
        import ruinedfooocus.app.state as shared

        manager = shared.path_manager
    from ruinedfooocus.features.models.component_status import started_offline

    missing = list(missing_downloads(data, values, manager))
    if missing and started_offline():
        names = ", ".join(item["name"] for item in missing)
        raise ValueError(f"Offline mode: this needs files that are not installed: {names}.")
    for item in missing:
        check_cancelled()
        print(f"Create engine: downloading {item['name']} for the ComfyUI template", flush=True)
        current = getattr(progress, "current_file", None)
        if current is not None:  # This job's own holder: the Downloads list's name.
            current["name"] = item["name"]
        _, subscription = catalogue.start_download(item, manager, progress=progress)
        try:
            while subscription is not None:
                check_cancelled()
                try:
                    subscription.result(timeout=0.3)
                    subscription = None
                except TimeoutError:
                    if subscription.done():
                        subscription.result()
        finally:
            if subscription is not None:
                subscription.cancel()
    return data


def select(data, values):
    """The ComfyUI template pipeline for ``data``; ValueError says why none can run it."""
    chosen = str(data.get(WORKFLOW_KEY) or "")
    if chosen and data.get(AS_IS_KEY):
        _route(f"ComfyUI template {chosen} (as shipped)")
        return pipeline_as_is(chosen)
    route = _candidate(data, values)
    if isinstance(route, str):
        _route(f"no ComfyUI workflow ({route})")
        raise ValueError(f"No ComfyUI workflow can run this request: {route}.")
    template, model_path, components = route
    kind = template_kind(template)
    if kind != "image":
        data[MEDIA_KEY] = kind  # Saved with the result; Reuse opens the same mode.
    else:
        data.pop(MEDIA_KEY, None)
    try:
        with staged_sources(data, check=True) as staged:
            build(template, model_path, staged, components=components)
    except (wt.TemplateError, KeyError) as error:
        import traceback

        traceback.print_exc()  # Where in the template graph it failed.
        _route(f"template {template} cannot run this request: {error}")
        raise ValueError(f"ComfyUI workflow {template} cannot run this request: {error}") from error
    _route(f"ComfyUI template {template}")
    return pipeline(template, components)


def _staged_control(data, control, stage):
    from ruinedfooocus.features.image_editing import controlnet
    from ruinedfooocus.features.image_editing.canny_utils import sanitize_canny_thresholds

    kind = control["type"]
    # A model's own control template brings its own control weights.
    try:
        with controlnet.model_asset(kind, data) as filename:
            model = _relative(str(filename), "controlnet") if filename else None
    except ValueError:
        model = None
    depth = depth_error = None
    if kind == "depth":
        # A model's own depth template estimates depth itself and needs none of this.
        try:
            depth = _staged_depth(data, control)
        except (ValueError, RuntimeError, KeyError) as error:
            depth_error = str(error) or "the depth estimator is unavailable"
    low, high = sanitize_canny_thresholds(
        float(control.get("edge_low", 0.0)), float(control.get("edge_high", 1.0))
    )
    start, stop = float(control.get("start", 0)), float(control.get("stop", 1))
    if not 0 <= start < stop <= 1:
        raise ValueError("ControlNet requires 0 <= Start < Stop <= 1.")
    from ruinedfooocus.features.image_editing import native_control_recipes

    recipe = data.get(native_control_recipes.KEY)
    union = recipe.union_type if getattr(recipe, "recipe", None) == "union" else None
    return {
        "kind": kind,
        "image": stage(data["input_image"].convert("RGB")),
        "model": model,
        "union_type": union,
        "strength": float(control.get("strength", 1)),
        "start": start,
        "stop": stop,
        "low": low,
        "high": high,
        "depth": depth,
        "depth_error": depth_error,
    }


def _staged_depth(data, control):
    """The Depth Anything 3 settings for a depth guide, or None to use it as given.

    Raises ValueError when the request needs a depth estimator the template route
    cannot provide (Lotus depth, or a model RF did not capture).
    """
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation.image_preparation import KEY, ImageAssets
    from ruinedfooocus.features.generation.image_preparation import prepared_asset
    from ruinedfooocus.features.image_editing.depth_control import (
        depth_model_name,
        depth_settings,
    )

    options = depth_settings(control)
    if options["depth_preprocess"] == "none":
        return None
    if options["depth_model"] == "lotus":
        files = {}
        for role, name, category, folder in (
            ("lotus-depth", options["depth_lotus_model"], "checkpoints", "diffusion_models"),
            ("lotus-vae", options["depth_lotus_vae"], "vae", "vae"),
        ):
            with prepared_asset(data, role, name, shared.path_manager, category) as path:
                files[folder] = _relative(str(path), folder)
                if files[folder] is None and folder == "diffusion_models":
                    # RF keeps Lotus with the depth estimators; let ComfyUI's
                    # diffusion-model loader read that folder too.
                    import folder_paths

                    folder_paths.add_model_folder_path(folder, str(Path(path).parent))
                    files[folder] = _relative(str(path), folder)
            if files[folder] is None:
                raise ValueError(f"Lotus depth needs its file in ComfyUI's {folder} folder")
        return {"kind": "lotus", "model": files["diffusion_models"], "vae": files["vae"]}
    captured = data.get(KEY)
    name = (
        captured.depth_name
        if isinstance(captured, ImageAssets) and captured.depth_name
        else depth_model_name(options["depth_model"])
    )
    with prepared_asset(
        data, "depth-preprocessor", name, shared.path_manager, "geometry_estimation"
    ) as path:
        model = _relative(str(path), "geometry_estimation")
    if model is None:
        raise ValueError("the depth model is not in ComfyUI's geometry_estimation folder")
    return {
        "model": model,
        "dtype": options["depth_dtype"],
        "resolution": options["depth_resolution"],
        "resize_method": options["depth_resize_method"],
        "normalization": options["depth_normalization"],
    }


ADAPTER_KEY = "_comfy_reference_adapter"
ADAPTER_FOLDERS = {
    "reference_vision": "clip_vision",
    "photomaker": "photomaker",
    "style": "style_models",
    "redux": "style_models",
}


def _staged_adapter(data, captured, stage):
    """The captured image prompt adapter as ComfyUI file names and a staged image."""
    import ruinedfooocus.app.state as shared
    from PIL import ImageOps
    from ruinedfooocus.features.generation.image_preparation import prepared_asset

    files = {}
    for item in captured.artifacts:
        role = "vision" if item.role == "reference_vision" else "model"
        folder = ADAPTER_FOLDERS["reference_vision" if role == "vision" else captured.mode]
        with prepared_asset(data, item.role, item.name, shared.path_manager, folder) as path:
            files[role] = _relative(str(path), folder)
        if files[role] is None:
            raise ValueError(f"the adapter file is not in ComfyUI's {folder} folder")
    image = ImageOps.exif_transpose(data["reference_adapter_image"]).convert("RGB")
    return {
        "mode": captured.mode,
        "model": files["model"],
        "vision": files.get("vision"),
        "strength": captured.strength,
        "image": stage(image),
    }


def _use_reference_adapter(prompt, adapter):
    """Style/Redux (StyleModelApply on CLIP vision features) or PhotoMaker
    (PhotoMakerEncode in place of the positive text encoding)."""
    nodes = {"rf:adapter-image": {"class_type": "LoadImage", "inputs": {"image": adapter["image"]}}}
    if adapter["mode"] == "photomaker":
        positives = {
            tuple(node["inputs"]["positive"])
            for node in prompt.values()
            if node["class_type"] in CONDITIONED
            and isinstance(node["inputs"].get("positive"), list)
        }
        encoders = [prompt.get(str(link[0])) for link in positives]
        if not encoders or any(e is None or e["class_type"] != "CLIPTextEncode" for e in encoders):
            raise ValueError("PhotoMaker needs the template's positive prompt as CLIP text")
        nodes["rf:photomaker"] = {
            "class_type": "PhotoMakerLoader",
            "inputs": {"photomaker_model_name": adapter["model"]},
        }
        for encoder in encoders:
            words = encoder["inputs"]["text"].split(" ")
            if words.count("photomaker") != 1 or words.index("photomaker") == 0:
                raise ValueError(
                    "PhotoMaker needs one standalone photomaker token after the subject word, "
                    "such as person photomaker."
                )
            encoder["class_type"] = "PhotoMakerEncode"
            encoder["inputs"] = {
                "photomaker": ["rf:photomaker", 0],
                "image": ["rf:adapter-image", 0],
                "clip": encoder["inputs"]["clip"],
                "text": encoder["inputs"]["text"],
            }
        prompt.update(nodes)
        return
    nodes.update(
        {
            "rf:adapter-vision": {
                "class_type": "CLIPVisionLoader",
                "inputs": {"clip_name": adapter["vision"]},
            },
            "rf:adapter-encode": {
                "class_type": "CLIPVisionEncode",
                "inputs": {
                    "clip_vision": ["rf:adapter-vision", 0],
                    "image": ["rf:adapter-image", 0],
                    "crop": "center",
                },
            },
            "rf:adapter-model": {
                "class_type": "StyleModelLoader",
                "inputs": {"style_model_name": adapter["model"]},
            },
        }
    )
    applied = {}
    for node in list(prompt.values()):
        if node["class_type"] not in CONDITIONED + ("BasicGuider",):
            continue
        name = "positive" if "positive" in node["inputs"] else "conditioning"
        link = node["inputs"].get(name)
        if not isinstance(link, list):
            continue
        key = applied.get(tuple(link))
        if key is None:
            key = applied[tuple(link)] = f"rf:adapter-apply:{len(applied)}"
            nodes[key] = {
                "class_type": "StyleModelApply",
                "inputs": {
                    "conditioning": link,
                    "style_model": ["rf:adapter-model", 0],
                    "clip_vision_output": ["rf:adapter-encode", 0],
                    "strength": adapter["strength"],
                    "strength_type": "multiply",
                },
            }
        node["inputs"][name] = [key, 0]
    if not applied:
        raise ValueError("the template has no positive conditioning for the reference")
    prompt.update(nodes)


def stage_image(image, folder, prefix="rf-edit", *, check=False):
    """Write a picture into ComfyUI's input folder; returns its path. It is named by its
    content, so the next picture of a batch finds everything made from it (its latent, what
    the text encoder saw) in ComfyUI's cache. ``check``: an empty file, for validation only."""
    import hashlib
    import uuid

    if check:
        path = Path(folder) / f"{prefix}-check-{uuid.uuid4().hex}.png"
        path.touch()
        return path
    content = hashlib.blake2b(image.tobytes(), digest_size=16)
    content.update(f"{image.mode} {image.size}".encode())
    path = Path(folder) / f"{prefix}-{content.hexdigest()}.png"
    image.save(path, compress_level=1)  # Read once and deleted: writing fast matters.
    return path


def stage_file(source, folder, suffix, *, check=False):
    """The same for a video, recording or 3D model: a second name of the file where the drive
    allows it, else a copy."""
    import hashlib
    import os
    import shutil

    source = Path(source)
    stat = source.stat()
    known = f"{source.resolve()} {stat.st_size} {stat.st_mtime_ns} {check}"
    name = hashlib.blake2b(known.encode(), digest_size=16).hexdigest()
    path = Path(folder) / f"rf-media-{name}{source.suffix or suffix}"
    path.unlink(missing_ok=True)
    if check:
        path.touch()
        return path
    try:
        os.link(source, path)
    except OSError:
        shutil.copy2(source, path)
    return path


@contextmanager
def staged_sources(data, *, check=False):
    """Write an edit's images into ComfyUI's input folder for its LoadImage nodes. ``check``:
    only so that ComfyUI finds the files when it validates the graph."""
    from ruinedfooocus.features.image_editing import reference_adapters

    if str(data.get(MEDIA_KEY) or "image") != "image" or any(
        data.get(key) for key in MEDIA_PATH_KEYS
    ):
        from ruinedfooocus.features.generation import mesh_head, mesh_picture

        # Media templates (and tool workflows run on a video, audio clip or 3D model)
        # can take an optional/required image, video, audio and/or 3D model input.
        image = media_image(data)
        video_path = data.get("media_video_path")
        audio_path = data.get("media_audio_path")
        model_path = data.get("media_model_path")
        if image is None and not video_path and not audio_path and not model_path:
            yield data
            return
        import folder_paths

        folder = Path(folder_paths.get_input_directory())
        folder.mkdir(parents=True, exist_ok=True)
        staged = dict(data)
        temp_files = []
        try:
            template = str(
                data.get(WORKFLOW_KEY) or template_for(data.get("base_model_name") or "") or ""
            )
            chosen = (data.get(OPTIONS_KEY) or {}).get(template) or {}
            if (
                image is not None
                and takes_views(template)
                # Crop areas set by hand are kept as they are.
                and not any(key.endswith("crop_region") for key in chosen)
            ):
                views = data.get(mesh_picture.VIEWS) or turnaround.split_views(image)
                image = turnaround.compose_sheet(views)
                staged[VIEWS_KEY] = {}
                for index, view in enumerate(turnaround.VIEWS):
                    cell = turnaround.CELL
                    side = image.crop((cell * index, 0, cell * (index + 1), cell))
                    dest = stage_image(side, folder, "rf-media", check=check)
                    temp_files.append(dest)
                    staged[VIEWS_KEY][view] = dest.name
            if image is not None:
                # A figure RF cut out keeps its transparency: without it the black around it
                # counted as the figure, and the model's far side was painted black.
                mode = "RGBA" if data.get(mesh_head.CAMERA) else "RGB"
                dest = stage_image(image.convert(mode), folder, "rf-media", check=check)
                temp_files.append(dest)
                staged[MEDIA_IMAGE_KEY] = dest.name
            if data.get(END_IMAGE_KEY) is not None:
                last = data[END_IMAGE_KEY].convert("RGB")
                dest = stage_image(last, folder, "rf-media", check=check)
                temp_files.append(dest)
                staged[MEDIA_END_IMAGE_KEY] = dest.name
            if video_path:
                dest = stage_file(video_path, folder, ".mp4", check=check)
                temp_files.append(dest)
                staged[MEDIA_VIDEO_KEY] = dest.name
            if audio_path:
                dest = stage_file(audio_path, folder, ".wav", check=check)
                temp_files.append(dest)
                staged[MEDIA_AUDIO_KEY] = dest.name
            if model_path:
                # Load3D lists files under ComfyUI's input/3d folder by relative path.
                (folder / "3d").mkdir(exist_ok=True)
                # Always the file itself: the graph depends on what the mesh holds.
                dest = stage_file(model_path, folder / "3d", ".glb")
                temp_files.append(dest)
                staged[MEDIA_MODEL_KEY] = f"3d/{dest.name}"
            yield staged
        finally:
            for temp in temp_files:
                temp.unlink(missing_ok=True)
        return
    explicit = str(data.get(WORKFLOW_KEY) or "")
    if explicit and image_loaders(explicit):
        # A chosen workflow takes the source and references in its LoadImage order.
        import folder_paths

        folder = Path(folder_paths.get_input_directory())
        folder.mkdir(parents=True, exist_ok=True)
        names = []
        extra = {}
        mask = painted_mask(data)
        reads = mask_inputs(explicit) if mask is not None else {}
        try:
            for index, image in enumerate(edit_sources(data)[: len(image_loaders(explicit))]):
                if index == 0 and reads.get("loader"):
                    # ComfyUI's LoadImage masks where the image is transparent.
                    from PIL import ImageOps

                    image = image.convert("RGBA")
                    image.putalpha(ImageOps.invert(mask.resize(image.size)))
                names.append(stage_image(image, folder, check=check).name)
            if reads.get("painter"):
                # The Painter node's mask is the transparency of an image file.
                from PIL import Image

                painter = Image.new("RGBA", mask.size, (255, 255, 255, 0))
                painter.putalpha(mask)
                names.append(stage_image(painter, folder, "rf-mask", check=check).name)
                extra[MASK_FILE_KEY] = names[-1]
            yield {**data, EDIT_KEY: list(names[: len(edit_sources(data))]), **extra}
        finally:
            for name in names:
                (folder / name).unlink(missing_ok=True)
        return
    source = None if edit_request(data) else image_request(data)
    control = control_request(data)
    adapter = data.get(reference_adapters.KEY)
    layer_plan = _layered_plan(data)
    alimama = _alimama(data)
    if (
        not edit_request(data)
        and source is None
        and control is None
        and adapter is None
        and layer_plan is None
        and alimama is None
    ):
        yield data
        return
    import folder_paths
    from PIL import Image

    folder = Path(folder_paths.get_input_directory())
    folder.mkdir(parents=True, exist_ok=True)
    names = []

    def stage(image):
        names.append(stage_image(image, folder, check=check).name)
        return names[-1]

    try:
        if adapter is not None:
            data = {**data, ADAPTER_KEY: _staged_adapter(data, adapter, stage)}
        if layer_plan is not None and layer_plan.source() is not None:
            data = {**data, LAYERED_KEY: stage(layer_plan.source())}
        if alimama is not None:
            staged = _staged_alimama(data, stage)
            width, height = staged["size"]
            yield {**data, ALIMAMA_KEY: staged, "width": width, "height": height}
            return
        if control is not None:
            yield {**data, CONTROL_KEY: _staged_control(data, control, stage)}
            return
        if limit := limited_edit(data, source):
            original, *others = edit_sources(data) or [source["image"]]
            part, back = _staged_limited_edit(
                source["image"] if data.get("inpaint_toggle") else original, limit, stage
            )
            if limit.get("margins"):
                words = _outpaint_instruction(limit["margins"], data.get("positive_prompt"))
                data = {**data, "positive_prompt": words}
            elif back.pop("emptied", False):
                data = {**data, "positive_prompt": REMOVAL_INSTRUCTION}
            elif limit["mask"] is not None and not limit.get("removal"):
                painted = limit["mask"].resize(original.size).crop(back["box"])
                words = _painted_instruction(data.get("positive_prompt"), painted)
                data = {**data, "positive_prompt": words}
            yield {
                **data,
                EDIT_KEY: [stage(part), *(stage(image) for image in others)],
                LIMITED_EDIT_KEY: back,
                "width": part.width,
                "height": part.height,
            }
            return
        if edit_request(data):
            yield {**data, EDIT_KEY: [stage(image) for image in edit_sources(data)]}
            return
        if source is None:
            yield data
            return
        size, margins = _aligned(source["image"].size, source["margins"])
        image = source["image"].convert("RGB").resize(size, Image.Resampling.LANCZOS)
        mask = source["mask"]
        if zoomed := _zoomed(source, image, mask, stage):
            size = zoomed["size"]
            yield {**data, SOURCE_KEY: zoomed, "width": size[0], "height": size[1]}
            return
        if any(margins):
            staged = _extended(source, image, margins, stage)
            size = staged["size"]
        else:
            staged = {
                **source,
                "image": stage(image),
                "mask": stage(mask.convert("L").resize(size)) if mask is not None else None,
                "margins": margins,
            }
        yield {**data, SOURCE_KEY: staged, "width": size[0], "height": size[1]}
    finally:
        for name in names:
            (folder / name).unlink(missing_ok=True)


# Where each sampling value lives in ComfyUI's sampler nodes.
SAMPLING_SOURCES = {
    "steps": (("KSampler", "KSamplerAdvanced", "BasicScheduler"), "steps"),
    "cfg": (("KSampler", "KSamplerAdvanced", "CFGGuider", "SamplerCustom"), "cfg"),
    "sampler_name": (("KSampler", "KSamplerAdvanced", "KSamplerSelect"), "sampler_name"),
    "scheduler": (("KSampler", "KSamplerAdvanced", "BasicScheduler"), "scheduler"),
}


def sampling_node(role, class_type):
    """True for a node whose ``role`` input (steps, cfg, ...) sets the sampling: the
    samplers RF knows, any model's own scheduler for steps (Flux2Scheduler,
    LTXVScheduler, Ideogram4Scheduler...) and any guider for CFG."""
    classes, _ = SAMPLING_SOURCES[role]
    class_type = str(class_type or "")
    return (
        class_type in classes
        or (role == "steps" and class_type.endswith("Scheduler"))
        or (role == "cfg" and class_type.endswith("Guider"))
    )


# Nodes that pass one number through unchanged (a primitive feeding a scheduler).
_PASS_THROUGH = ("ComfyNumberConvert",)


def sampling_used(prompt):
    """Steps, CFG, sampler and scheduler of a graph with one sampler, as plain values."""

    def literal(value, depth=0):
        # A widget fed by a primitive node (the template's own setting), directly or
        # through a number converter, holds that node's value.
        if isinstance(value, list) and len(value) == 2 and depth < 8:
            source = prompt.get(str(value[0]), {})
            inputs = source.get("inputs", {})
            kind = str(source.get("class_type", ""))
            if (kind.startswith("Primitive") or kind in _PASS_THROUGH) and "value" in inputs:
                return literal(inputs["value"], depth + 1)
        return value

    found = {}
    for key, (_classes, field) in SAMPLING_SOURCES.items():
        values = [
            literal(node["inputs"][field])
            for node in prompt.values()
            if field in node.get("inputs", {}) and sampling_node(key, node.get("class_type"))
        ]
        if len(values) == 1 and not isinstance(values[0], list):
            found[key] = values[0]
    if "steps" in found:
        found["custom_steps"] = found["steps"]
    return found


SAVES_AUDIO = ("SaveAudio", "SaveAudioMP3", "SaveAudioOpus", "SaveAudioAdvanced", "PreviewAudio")


def _finished_pixels(prompt, outputs, data):
    """The graph with its picture outputs handed to RF as they are (RFSaveImage), and its
    sound saved without loss (RFSaveAudio)."""
    from ruinedfooocus.features.image_processing.native_image_formats import advanced_output

    changed = {
        key: {
            "class_type": "RFSaveImage",
            "inputs": {
                "images": prompt[key]["inputs"]["images"],
                "filename_prefix": "ComfyUI",
                "precise": advanced_output(data),
            },
        }
        for key in outputs
        if prompt.get(key, {}).get("class_type") in ("SaveImage", "PreviewImage")
    }
    for key in outputs:
        node = prompt.get(key, {})
        if node.get("class_type") in SAVES_AUDIO and "audio" in node["inputs"]:
            changed[key] = {
                "class_type": "RFSaveAudio",
                "inputs": {"audio": node["inputs"]["audio"], "filename_prefix": "audio/ComfyUI"},
            }
    return {**prompt, **changed}


def _read_pixels(path):
    """A finished picture as RF saves it: RGB, or RGBA with real transparency."""
    from ruinedfooocus.backends.comfy.rf_nodes import PIXELS

    if str(path).endswith(PIXELS):
        pixels = np.load(path, allow_pickle=False)
        return np.repeat(pixels, 3, axis=-1) if pixels.shape[-1] == 1 else pixels
    from PIL import Image

    with Image.open(path) as image:
        return np.asarray(image.convert("RGBA" if "A" in image.getbands() else "RGB")).copy()


# {setting: (what the request asked for, what the last picture ran with)}
ASKED_KEY = "_asked_sampling"


def _ask_again(gen_data):
    """The worker makes every picture of a batch from one request, which names what the last
    picture ran with: the next one starts from what the user asked for. A value somebody else
    changed since stays."""
    for key, (asked, ran) in (gen_data.pop(ASKED_KEY, None) or {}).items():
        if gen_data.get(key) == ran:
            gen_data[key] = asked


# The language model that writes Ideogram's caption now and then ends it early. Its node
# asks for another seed, which only this node needs: the picture keeps its own.
MAGIC_PROMPT_FAILED = "magic prompt returned no valid JSON"
MAGIC_PROMPT_TRIES = 3


def caption_by_shape(prompt):
    """Ideogram's caption depends on the picture's shape alone, but a new size made ComfyUI
    write it again: 26 s, and another picture than the small one just tried. Its node gets
    the smallest size of the same shape; the picture keeps its own."""

    def number(value):
        if isinstance(value, list) and len(value) == 2:
            node = prompt.get(str(value[0])) or {}
            value = node.get("inputs", {}).get("value") if value[1] == 0 else None
        return value if type(value) is int and value > 0 else None

    for node in prompt.values():
        if "MagicPrompt" not in str(node.get("class_type")):
            continue
        width, height = (number(node["inputs"].get(side)) for side in ("width", "height"))
        if width and height:
            # 16 is the node's smallest step.
            unit = math.gcd(width, height)
            smallest = {"width": width // unit * 16, "height": height // unit * 16}
            if max(smallest.values()) <= 16384:
                node["inputs"].update(smallest)


def reseed_magic_prompt(prompt):
    """Give the workflow's magic prompt nodes another seed. False when it has none."""
    nodes = [n for n in prompt.values() if "MagicPrompt" in str(n.get("class_type"))]
    for node in nodes:
        seed = node["inputs"].get("seed")
        # A linked seed is the picture's: the node gets its own instead.
        node["inputs"]["seed"] = (seed + 1) % 2**64 if isinstance(seed, int) else 1
    return bool(nodes)


class pipeline:
    """Generation through one official template; the worker drives it like any pipeline."""

    pipeline_type = ["sdxl", "comfy_template"]

    def __init__(self, template_id, components=None):
        self.template_id = template_id
        self.components = components or {}
        self.model_path = None
        self.loras = []

    def load_base_model(self, name, hash=None, component_overrides=None, **_):
        self.model_path = name

    def load_loras(self, loras, **_):
        self.loras = [lora for lora in loras if lora.get("name") not in (None, "", "None")]

    def process(self, gen_data=None, callback=None):
        kind = template_kind(self.template_id)
        if kind != "image":
            # The worker's request, not select's copy: staging, binding and the saved
            # settings all read it.
            gen_data[MEDIA_KEY] = kind
        else:
            turbo_by_lora(self.template_id, self.loras, gen_data)
            tell_unfitting_loras(self.model_path, self.loras, gen_data)
        if kind == "3d":
            from ruinedfooocus.features.generation import mesh_picture

            results = mesh_picture.around(
                self.template_id,
                gen_data,
                callback,
                lambda *given: self._make(gen_data, callback, *given),
            )
            chosen = (gen_data.get(OPTIONS_KEY) or {}).get(self.template_id) or {}
            if chosen.get(MESH_QUALITY) != "Best":
                _compact_meshes(results)
            return results
        return self._make(gen_data, callback)

    def _make(self, gen_data, callback, picture=None, views=None, other=None):
        """Runs the template; ``picture`` stands in for the source, which the result names,
        and ``views`` for the sides found in it. ``other``: (name, path) of the multi-view
        model that builds from them, when the job's own takes one picture."""
        from ruinedfooocus.features.generation import mesh_picture

        _ask_again(gen_data)
        given = {"input_image": picture, mesh_picture.VIEWS: views} if picture else {}
        template, model = self.template_id, self.model_path
        if other:
            chosen = (gen_data.get(OPTIONS_KEY) or {}).get(template) or {}
            template, model = mesh_picture.MULTI_VIEW, other[1]
            given |= {
                WORKFLOW_KEY: template,
                "base_model_name": other[0],
                OPTIONS_KEY: {template: chosen},
            }
        with staged_sources({**gen_data, **given} if given else gen_data) as data:
            prompt, outputs = build(template, model, data, self.loras, self.components)
            # Saved settings name what the workflow ran, so Reuse reproduces it. The passes
            # RF adds (Hires Fix, the refiner, a depth map) have settings of their own.
            used = sampling_used({k: n for k, n in prompt.items() if not k.startswith("rf:")})
            # A value the workflow does not have was not used; keep RF's default out.
            used = {key: used.get(key) for key in SAMPLING_SOURCES} | used
            gen_data[ASKED_KEY] = {key: (gen_data.get(key), value) for key, value in used.items()}
            gen_data.update(used)
            return self._run(gen_data, callback, prompt, outputs)

    def _run(self, gen_data, callback, prompt, outputs):
        from ruinedfooocus.app import game_watch
        from ruinedfooocus.features.generation import layered

        layered_plan = gen_data.get(layered.KEY)
        prompt = _finished_pixels(prompt, outputs, gen_data)
        caption_by_shape(prompt)
        steps = int(gen_data.get("steps") or 1)
        stopped = []
        size = tuple(int(gen_data.get(side) or 0) // 256 for side in ("width", "height"))
        pace = StepPace(
            (str(getattr(self, "model_path", "")), self.template_id, size, workload(prompt))
        )
        name_stage = getattr(callback, "stage", None)

        def stage(kind, number, count):
            if name_stage is not None:
                name_stage(kind, number, count)
            if number:
                pace.begin(number)

        status = getattr(callback, "status", None)

        def progress(value, total, preview, text=False):
            # RF's callback raises to cancel; keep that exception for RF's worker.
            if callback is None or stopped:
                return
            try:
                if text:
                    # A language model writing the prompt counts tokens against a
                    # length limit it rarely nears; that is no share of the image.
                    if status is not None:
                        status(value)
                    return
                if retries:
                    pace.step(value, total or steps, shared=game_watch.running() is not None)
                callback(value, 0, 0, total or steps, preview)
                pace.go_on()
            except BaseException as error:
                stopped.append(error)

        retries = 1  # A run that slipped into system RAM is started again once.
        attempt = 0
        while True:
            attempt += 1
            try:
                files = workflow_runner.run(
                    prompt,
                    outputs,
                    progress=progress,
                    check_cancelled=lambda: bool(stopped) or pace.slipped,
                    free_before=free_before(
                        prompt, gen_data.get(MEDIA_KEY) or safe_template_kind(self.template_id)
                    ),
                    # What each node does, for the progress bar's text (the worker's).
                    stage=stage,
                )
                break
            except workflow_runner.WorkflowError as error:
                if stopped:
                    raise stopped[0] from None
                if pace.slipped and retries:
                    retries, pace.slipped = 0, False
                    attempt -= 1  # It says nothing about the magic prompt.
                    print("The card ran out of room and slowed down: starting again.", flush=True)
                    _use_less_memory(prompt)
                    workflow_runner.release()
                    if name_stage is not None:
                        name_stage("Too little graphics memory: starting again with less", 0, 0)
                    continue
                if "out of memory" in str(error).lower():
                    if _decode_in_small_tiles(prompt, error.node_type):
                        attempt -= 1  # It says nothing about the magic prompt.
                        print("Too little free GPU memory: decoding in smaller tiles.", flush=True)
                        continue
                    if attempt < MAGIC_PROMPT_TRIES and _use_less_memory(prompt):
                        print("Too little free GPU memory: again without the cache.", flush=True)
                        continue
                    raise workflow_runner.WorkflowError(_memory_advice()) from error
                again = attempt < MAGIC_PROMPT_TRIES and MAGIC_PROMPT_FAILED in str(error)
                if not again or not reseed_magic_prompt(prompt):
                    raise
                print("The magic prompt was not usable; writing it again.", flush=True)
        from ruinedfooocus.core import media_files

        images = []
        for path in files:
            kind = media_files.kind(path)
            if kind != "image":
                # A video (audio, 3D) file moves into the outputs as ComfyUI wrote it.
                info = (
                    media_files.video_info(path)
                    if kind == "video"
                    else media_files.audio_info(path)
                    if kind == "audio"
                    else media_files.mesh_info(path)
                    if kind == "3d"
                    else {}
                )
                images.append(media_files.MediaResult(Path(path), kind, info))
                continue
            images.append(_read_pixels(path))
            Path(path).unlink(missing_ok=True)
        gen_data["image_engine"] = "comfy-template"
        if layered_plan is not None:
            from ruinedfooocus.features.generation import layered

            return layered.outputs(gen_data, images)
        gen_data["comfy_template"] = self.template_id
        return images


AS_IS_KEY = "comfy_as_is"


# Frames a detector-style node (SDPose's keypoint extractor) processes per pass,
# unless the user sets its batch size: ComfyUI reserves memory for the model's latent
# but not for such a node's per-frame features, and SDPose's default of 16 frames at
# 768x1024 spills ~2-3 GB into system RAM on a 24 GB card (4 frames: none).
NODE_BATCH_LIMIT = 4


def _limit_node_batches(prompt, chosen):
    for key, node in prompt.items():
        if node["class_type"] == "RebatchImages":
            continue  # Its batches are the clips themselves, not memory.
        size = node["inputs"].get("batch_size")
        if (
            type(size) is int
            and size > NODE_BATCH_LIMIT
            and not _latent(node)
            and f"{key}.batch_size" not in chosen
        ):
            node["inputs"]["batch_size"] = NODE_BATCH_LIMIT


def compose_as_is(template_id, data, *, check=True):
    """The template's own graph with the image(s), prompt, seed and chosen options.
    ``check=False`` skips validation, to list the files a first run must fetch."""
    flow = workflow(template_id)
    found = roles(flow)
    values = {}
    for role, key in (("positive", "positive_prompt"), ("negative", "negative_prompt")):
        if role in found and data.get(key):
            values[found[role].name] = data[key]
    seed = _job_seed(data, {}, {})
    if seed < 0:
        import random

        seed = random.randint(0, 2**32)
    if "seed" in found:
        values[found["seed"].name] = seed
    chosen = data.get(OPTIONS_KEY) or {}
    if any(isinstance(value, dict) for value in chosen.values()):
        chosen = chosen.get(template_id) or {}
    advanced = _chosen_options(template_id, _with_rf_values(template_id, chosen), values)
    prompt = json.loads(json.dumps(flow.prompt))
    _limit_node_batches(prompt, advanced)
    _apply_values(prompt, flow, found, values, advanced)
    _use_seed(prompt, seed, _set_by_hand(flow, {**values, **advanced}))
    if safe_template_kind(template_id) == "video":
        _use_video_decode(prompt)
    _use_small_writer_pictures(prompt)
    images = data.get(EDIT_KEY) or ([data[MEDIA_IMAGE_KEY]] if data.get(MEDIA_IMAGE_KEY) else ())
    for key, image in zip(image_loaders(template_id), images, strict=False):
        prompt[key]["inputs"]["image"] = image
    # A tool workflow run on the user's video, audio clip or 3D model (Editor).
    for loader, widget, staged in (
        ("LoadVideo", "file", MEDIA_VIDEO_KEY),
        ("LoadAudio", "audio", MEDIA_AUDIO_KEY),
        *((name, "model_file", MEDIA_MODEL_KEY) for name in MODEL_3D_LOADERS),
    ):
        if data.get(staged):
            for node in prompt.values():
                if node["class_type"] == loader:
                    node["inputs"][widget] = data[staged]
    _use_painted_mask(prompt, data)
    _frame_mesh_without_viewport(prompt)
    _unwrap_mesh_without_uvs(prompt, data)
    _cut_out_3d_subject(prompt)
    outputs = result_outputs(flow.prompt, flow.outputs)
    if data.get(EDIT_KEY) and len(outputs) > 1:
        outputs = editor_result(flow.prompt, outputs, advanced)
    prompt = wt.complete(wt.prune(prompt, outputs), _node_mappings()[0], optional=True)
    problems = workflow_runner.validation_errors(prompt, outputs) if check else None
    if problems:
        raise ValueError("; ".join(problems[:3]))
    return prompt, outputs


def _frame_mesh_without_viewport(prompt):
    """A Load 3D node's camera comes from ComfyUI's 3D viewport, which a headless run
    does not have: it is empty. Where the camera feeds an input that also takes a
    mesh (UltraTex's Create Camera Orbit: "a mesh starts from a front camera that
    frames it"), the loaded model's mesh goes there instead."""
    if not any(node["class_type"] in MODEL_3D_LOADERS for node in prompt.values()):
        return
    import nodes

    for node in list(prompt.values()):
        node_class = nodes.NODE_CLASS_MAPPINGS.get(node["class_type"])
        if node_class is None:
            continue
        try:
            spec = node_class.INPUT_TYPES()
        except Exception:
            continue
        accepted = {**(spec.get("required") or {}), **(spec.get("optional") or {})}
        for name, value in node["inputs"].items():
            if not isinstance(value, list) or len(value) != 2:
                continue
            source = prompt.get(str(value[0]))
            if source is None or source["class_type"] not in MODEL_3D_LOADERS:
                continue
            loader = nodes.NODE_CLASS_MAPPINGS.get(source["class_type"])
            names = list(getattr(loader, "RETURN_NAMES", None) or ())
            if value[1] >= len(names) or names[value[1]] != "camera_info":
                continue
            if (
                isinstance(source["inputs"].get("viewport_state"), dict)
                or "camera_info" in source["inputs"]
            ):
                continue  # A camera was given: keep it.
            kinds = str((accepted.get(name) or ("",))[0]).split(",")
            if "MESH" not in kinds:
                continue
            node["inputs"][name] = [_mesh_of(prompt, str(value[0])), 0]


BACKGROUND_MODEL = "birefnet.safetensors"


def _cut_out_3d_subject(prompt):
    """Hunyuan3D's templates give the picture straight to the model, which then
    builds the background too (a wall behind the character). Its own pipeline cuts
    the subject out first; RF does the same with ComfyUI's Remove Background
    (BiRefNet) and Image Crop To Mask on white, as the Pixal3D template does. Only
    when the template has no background removal of its own. BiRefNet is listed
    with the template's files (comfy_template_catalogue), so it downloads with them."""
    if not any("Hunyuan3D" in node["class_type"] for node in prompt.values()):
        return
    if any(node["class_type"] == "RemoveBackground" for node in prompt.values()):
        return
    model = "rf-bg-model"
    for key, node in list(prompt.items()):
        if node["class_type"] != "CLIPVisionEncode":
            continue
        image = node["inputs"].get("image")
        source = prompt.get(str(image[0])) if isinstance(image, list) else None
        if source is None or source["class_type"] != "LoadImage":
            continue
        prompt.setdefault(
            model,
            {
                "class_type": "LoadBackgroundRemovalModel",
                "inputs": {"bg_removal_name": BACKGROUND_MODEL},
            },
        )
        mask, crop = f"rf-bg-mask-{key}", f"rf-bg-crop-{key}"
        prompt[mask] = {
            "class_type": "RemoveBackground",
            "inputs": {"bg_removal_model": [model, 0], "image": image},
        }
        prompt[crop] = {
            "class_type": "ImageCropToMask",
            "inputs": {
                "images": image,
                "masks": [mask, 0],
                "width": 1024,
                "height": 1024,
                "pad_factor": 1.1,
                "grow_mask": 0,
                "background": "#ffffff",
            },
        }
        node["inputs"]["image"] = [crop, 0]


# Nodes that paint into a mesh's UV layout, so the mesh needs one.
NEEDS_UVS = ("BakeTextureFromViews", "ApplyTextureToMesh")


def _mesh_has_uvs(path) -> bool:
    """Whether a 3D file carries texture coordinates: a glTF primitive with
    TEXCOORD_0, an OBJ with "vt" lines. STL and point clouds never do."""
    import struct

    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".glb":
            with path.open("rb") as f:
                f.seek(12)
                length = struct.unpack("<I", f.read(8)[:4])[0]
                document = json.loads(f.read(length))
        elif suffix == ".gltf":
            document = json.loads(path.read_text(encoding="utf-8"))
        elif suffix == ".obj":
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                return any(line.startswith("vt ") for line in f)
        else:
            return False
    except (OSError, ValueError, struct.error):
        return True  # Unreadable here: leave the graph as the template has it.
    return any(
        "TEXCOORD_0" in primitive.get("attributes", {})
        for mesh in document.get("meshes", [])
        for primitive in mesh.get("primitives", [])
    )


def _unwrap_mesh_without_uvs(prompt, data):
    """A texturing workflow (UltraTex) paints into the input mesh's UVs. A mesh made
    without them (Hunyuan3D's untextured output) gets ComfyUI's Unwrap Mesh first,
    the same node the Pixal3D template uses."""
    staged = data.get(MEDIA_MODEL_KEY)
    if not staged or not any(n["class_type"] in NEEDS_UVS for n in prompt.values()):
        return
    import folder_paths

    if _mesh_has_uvs(Path(folder_paths.get_input_directory()) / staged):
        return
    for key, node in list(prompt.items()):
        if node["class_type"] != "Get3DComponents":
            continue
        source = prompt.get(str((node["inputs"].get("model_3d") or [None])[0]))
        if source is None or source["class_type"] not in MODEL_3D_LOADERS:
            continue
        unwrap = f"rf-unwrap-{key}"
        for other in prompt.values():
            for name, value in other["inputs"].items():
                if value == [key, 0]:
                    other["inputs"][name] = [unwrap, 0]
        prompt[unwrap] = {
            "class_type": "UnwrapMesh",
            "inputs": {
                "mesh": [key, 0],
                "segmenter": "pec",
                "resolution": 2048,
                "padding": 1,
                "weld_distance": 0.0002,
            },
        }


def _mesh_of(prompt, loader_key):
    """The node that turns a Load 3D node's model into a mesh, added when missing."""
    for key, node in prompt.items():
        if node["class_type"] == "Get3DComponents" and node["inputs"].get("model_3d") == [
            loader_key,
            0,
        ]:
            return key
    key = f"rf-mesh-{loader_key}"
    prompt[key] = {"class_type": "Get3DComponents", "inputs": {"model_3d": [loader_key, 0]}}
    return key


def _compact_meshes(results):
    """Smaller texture pictures in finished GLB files."""
    from ruinedfooocus.features.generation import mesh_tools_pipeline

    for one in results:
        path = Path(getattr(one, "path", ""))
        if getattr(one, "kind", None) == "3d" and path.suffix.lower() == ".glb":
            mesh_tools_pipeline.pack(path)
            if "file_size" in one.info:
                one.info["file_size"] = path.stat().st_size


class pipeline_as_is(pipeline):
    """A tool workflow (no main model) run as ComfyUI ships it on the source image."""

    def process(self, gen_data=None, callback=None):
        with staged_sources(gen_data) as data:
            prompt, outputs = compose_as_is(self.template_id, data)
            return self._run(gen_data, callback, prompt, outputs)


def mask_inputs(template_id):
    """How a workflow reads a painted mask: ("painter", node ids) for ComfyUI's Painter
    node, ("loader", True) when it uses the mask its source LoadImage takes from
    transparency. Empty when it takes no mask."""
    try:
        return dict(_mask_inputs(template_id))
    except Exception:
        return {}


@remembered("mask inputs")
def _mask_inputs(template_id):
    try:
        flow = workflow(template_id)
    except wt.TemplateError:
        return {}
    painters = [key for key, node in flow.prompt.items() if node["class_type"] == "Painter"]
    loaders = image_loaders(template_id)
    source = loaders[0] if loaders else None
    # Putting the source's transparency back on the result (an upscaler's
    # JoinImageWithAlpha) is not a painted mask.
    loader_mask = source is not None and any(
        value == [source, 1] and name != "alpha"
        for node in flow.prompt.values()
        for name, value in node["inputs"].items()
    )
    result = {}
    if painters:
        result["painter"] = painters
    if loader_mask:
        result["loader"] = True
    return result


MASK_FILE_KEY = "_comfy_mask_file"


def painted_mask(data):
    """The Editor's painted area as an L image (white = repaint), or None."""
    view = data.get("inpaint_view") or {}
    layers = view.get("layers") or []
    if not layers:
        return None
    return layers[0].getchannel("A")


def _use_painted_mask(prompt, data):
    """Point the workflow's Painter nodes at the staged mask file."""
    name = data.get(MASK_FILE_KEY)
    for node in prompt.values():
        if node["class_type"] == "Painter":
            # The converter does not carry the colour widget; ComfyUI's default.
            node["inputs"].setdefault("bg_color", "#000000")
            if name:
                node["inputs"]["mask"] = name
    _keep_unpainted(prompt, data)


def _keep_unpainted(prompt, data):
    """A masked edit returns the source image at its own size, changed only where
    painted. Workflows that do not composite the source back themselves (Anima's LLLite
    inpaint redraws the whole frame) get it blended in with a softened seam; workflows
    that do (Qwen's InstantX inpaint works at 1536 px) are scaled back to the source size."""
    sources = data.get(EDIT_KEY) or []
    if not sources or painted_mask(data) is None or data.get(LIMITED_EDIT_KEY):
        return
    saves = [k for k, n in prompt.items() if n["class_type"] == "SaveImage"]
    pending = [
        key
        for key in saves
        if not any(
            prompt[up]["class_type"] == "ImageCompositeMasked" for up in _upstream(prompt, key)
        )
    ]
    nodes = {"rf:keep-source": {"class_type": "LoadImage", "inputs": {"image": sources[0]}}}
    nodes["rf:keep-size"] = {
        "class_type": "GetImageSize",
        "inputs": {"image": ["rf:keep-source", 0]},
    }
    for key in saves:
        if key in pending:
            continue
        nodes[f"rf:keep-scale:{key}"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": prompt[key]["inputs"]["images"],
                "upscale_method": "lanczos",
                "width": ["rf:keep-size", 0],
                "height": ["rf:keep-size", 1],
                "crop": "disabled",
            },
        }
        prompt[key]["inputs"]["images"] = [f"rf:keep-scale:{key}", 0]
    if not pending:
        prompt.update(nodes)
        return
    if data.get(MASK_FILE_KEY):
        # The staged Painter mask is opaque where painted; LoadImage masks transparency.
        nodes["rf:keep-mask-file"] = {
            "class_type": "LoadImage",
            "inputs": {"image": data[MASK_FILE_KEY]},
        }
        nodes["rf:keep-mask"] = {
            "class_type": "InvertMask",
            "inputs": {"mask": ["rf:keep-mask-file", 1]},
        }
        mask = ["rf:keep-mask", 0]
    else:
        mask = ["rf:keep-source", 1]  # The staged source is transparent where painted.
    nodes["rf:keep-mask-image"] = {"class_type": "MaskToImage", "inputs": {"mask": mask}}
    nodes["rf:keep-mask-blur"] = {
        "class_type": "ImageBlur",
        "inputs": {
            "image": ["rf:keep-mask-image", 0],
            "blur_radius": SEAM_BLUR,
            "sigma": SEAM_BLUR / 2,
        },
    }
    nodes["rf:keep-soft-mask"] = {
        "class_type": "ImageToMask",
        "inputs": {"image": ["rf:keep-mask-blur", 0], "channel": "red"},
    }
    for key in pending:
        nodes[f"rf:keep-scale:{key}"] = {
            "class_type": "ImageScale",
            "inputs": {
                "image": prompt[key]["inputs"]["images"],
                "upscale_method": "lanczos",
                "width": ["rf:keep-size", 0],
                "height": ["rf:keep-size", 1],
                "crop": "disabled",
            },
        }
        # A whole-frame redraw drifts in tone (a paler sky), which showed as a box
        # around the painted area. Both frames match outside it, so matching the
        # redraw's colour statistics to the source removes the drift, not the edit.
        nodes[f"rf:keep-color:{key}"] = {
            "class_type": "ColorTransfer",
            "inputs": {
                "image_target": [f"rf:keep-scale:{key}", 0],
                "image_ref": ["rf:keep-source", 0],
                "method": "reinhard_lab",
                "source_stats": "per_frame",
                "strength": 1.0,
            },
        }
        nodes[f"rf:keep:{key}"] = {
            "class_type": "ImageCompositeMasked",
            "inputs": {
                "destination": ["rf:keep-source", 0],
                "source": [f"rf:keep-color:{key}", 0],
                "x": 0,
                "y": 0,
                "resize_source": False,
                "mask": ["rf:keep-soft-mask", 0],
            },
        }
        prompt[key]["inputs"]["images"] = [f"rf:keep:{key}", 0]
    prompt.update(nodes)
