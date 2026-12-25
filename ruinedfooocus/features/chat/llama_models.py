"""Chat model choices and local-first model resolution."""

from pathlib import Path
import re
import threading
from ruinedfooocus.app.state import path_manager, settings
from ruinedfooocus.core.remembered import remembered
from ruinedfooocus.features.chat import gguf_split
from ruinedfooocus.features.chat.draft_models import is_drafter_name
from ruinedfooocus.features.chat.gguf_metadata import is_projector

DEFAULT_MODEL = "LFM3-1.7B-Uncensored-AD-Q4_K_M.gguf"
_catalogue_revision = 0
_catalogue_lock = threading.Lock()


def invalidate_model_catalogue():
    """Known file writes invalidate browsing snapshots, never model verification."""
    global _catalogue_revision
    with _catalogue_lock:
        _catalogue_revision += 1


def local_models():
    folders = path_manager.paths["path_llm"]
    if isinstance(folders, str):
        folders = [folders]
    roots = [path_manager.get_abspath(folder) for folder in folders]
    files = {}
    hidden = set(settings.default_settings.get("llama_hidden_models", []))
    for root in roots:
        for path in sorted(root.rglob("*.gguf")):
            if path.is_file() and not is_projector(path) and _whole_model(path):
                filename = str(path.resolve())
                if filename not in hidden:
                    files.setdefault(filename, path.name)
    # Imported vision-language GGUF variants belong here too, not just catalogue names.
    vision_folders = path_manager.paths.get("path_vision", [])
    if isinstance(vision_folders, str):
        vision_folders = [vision_folders]
    for folder in vision_folders:
        root = path_manager.get_abspath(folder)
        for path in sorted(root.rglob("*.gguf")):
            filename = str(path.resolve())
            if (
                path.is_file()
                and filename not in hidden
                and not is_projector(path)
                and _whole_model(path)
            ):
                files.setdefault(filename, path.name)
    configured = settings.default_settings.get("llama_localfile")
    if configured:
        path = Path(configured).expanduser()
        filename = str(path.resolve())
        if (
            path.is_absolute()
            and path.is_file()
            and path.suffix.lower() == ".gguf"
            and not is_projector(path)
            and filename not in hidden
        ):
            files.setdefault(filename, path.name)
    counts = {}
    for name in files.values():
        counts[name.casefold()] = counts.get(name.casefold(), 0) + 1
    return {
        name if counts[name.casefold()] == 1 else filename: filename
        for filename, name in files.items()
    }


def _whole_model(path):
    """A model file llama.cpp can load on its own: not a later split part, every part
    there, not a speculative-decoding drafter (it runs beside its model) and not a document
    search model (it answers with numbers)."""
    from ruinedfooocus.features.chat.draft_models import drafter_architecture
    from ruinedfooocus.features.chat.embedding_models import is_embedding_file

    return (
        not gguf_split.is_later_part(path)
        and not gguf_split.missing_parts(path)
        and not drafter_architecture(path)
        and not is_embedding_file(path)
    )


def _format_size(size):
    """Like the UI's formatSize: 3.9 GB, 424 MB."""
    if size >= 1024**3:
        return f"{size / 1024**3:.1f} GB"
    return f"{max(1, round(size / 1024**2))} MB"


def catalogue_bytes(key):
    """A catalogue model's download size with all its split parts, else None."""
    entry = path_manager.DOWNLOADABLE_FILES.get(key) or {}
    sizes = [entry.get("size")] + [
        (path_manager.DOWNLOADABLE_FILES.get(part) or {}).get("size")
        for part in entry.get("parts") or ()
    ]
    if not all(isinstance(size, int) and size > 0 for size in sizes):
        return None
    return sum(sizes)


def _vram_hint(name, value, installed, registry=None, known=None):
    """Return concise approximate VRAM label for a Chat/Vision GGUF without opening weights.
    ``known`` is the registry's language models by file name (see _by_file_name)."""
    entry = None
    if registry is not None:
        base = Path(name).name
        for key in (f"llm/{base}", f"vision/{base}"):
            entry = (
                registry.by_catalogue_key(key) if hasattr(registry, "by_catalogue_key") else None
            )
            if entry is not None:
                break
        if entry is None:
            entry = (known or {}).get(base)
    if entry is not None:
        from collections.abc import Mapping

        for estimate in entry.get("hardware", {}).get("planning_profiles", ()):
            span = (
                estimate.get("estimated_full_offload_vram_range_gib")
                if isinstance(estimate, Mapping)
                else None
            )
            if span and str(span).lower() != "unknown":
                if isinstance(span, (list, tuple)) and len(span) == 2:
                    text = f"{span[0]}–{span[1]}"
                else:
                    text = str(span).replace("-", "–")
                return f"~{text} GiB VRAM"
        size = (entry.get("artifact") or {}).get("bytes")
        if isinstance(size, (int, float)) and size > 0:
            est = max(0.5, round((size / (1024**3)) * 1.2 + 0.5, 1))
            return f"~{est:g} GiB VRAM"
    if installed:
        try:
            from ruinedfooocus.features.chat.draft_models import lookup_table_arguments

            folder = Path(value).parent
            parts = gguf_split.part_names(value)
            if len(parts) > 1 and lookup_table_arguments(folder / parts[0]):
                # Qwen4's later part holds only its n-gram lookup table, which
                # loads into system RAM (-ot per_layer_token_embd=CPU), not VRAM.
                parts = parts[:1]
            size = sum((folder / part).stat().st_size for part in parts)
            if size > 1024**2:
                est = max(0.5, round((size / (1024**3)) * 1.2 + 0.5, 1))
                return f"~{est:g} GiB VRAM"
        except OSError:
            pass
    size = catalogue_bytes(f"llm/{Path(name).name}")
    if size:
        est = max(0.5, round((size / (1024**3)) * 1.2 + 0.5, 1))
        return f"~{est:g} GiB VRAM"
    return ""


def _by_file_name(entries):
    """{file name: registry entry}, the first one of a name. The registry checks every
    entry each time it is asked: once for the whole list, not for each of its models."""
    found = {}
    for entry in entries:
        found.setdefault(Path(entry.get("catalogue_key", "")).name, entry)
    return found


def model_catalogue(source=None):
    local = local_models()
    downloadable = path_manager.get_folder_list("llm")
    from ruinedfooocus.features.models.model_registry import load_registry, RegistryError

    registry, known = None, {}
    try:
        registry = load_registry()
        languages = registry.entries(role="language_model")
        known = _by_file_name(languages)
        downloadable = list(downloadable) + [
            row["catalogue_key"].removeprefix("vision/")
            for row in languages
            if row["chat_weight"]
            and row["catalogue_key"].startswith("vision/")
            and row["catalogue_key"] in path_manager.DOWNLOADABLE_FILES
        ]
    except RegistryError:
        pass
    from ruinedfooocus.features.chat.model_browser import catalogue_local_file

    roots = {}
    for kind in ("path_llm", "path_vision"):
        folders = path_manager.paths.get(kind, [])
        folders = [folders] if isinstance(folders, str) else folders
        roots[kind] = [path_manager.get_abspath(folder) for folder in folders]
    records = [(name, value, True) for name, value in local.items()]
    records += [
        (name, name, False)
        for name in dict.fromkeys(downloadable)
        if catalogue_local_file(name, path_manager.DOWNLOADABLE_FILES, roots) is None
    ]
    catalogue = {}
    # Sizes the catalogue does not state, looked up once in the background (cached).
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.image_processing import tool_downloads

    cache_dir = configured_cache_root(path_manager) / "popular"
    sizes, unsized = tool_downloads.known_sizes(cache_dir), []
    hidden_names = {
        Path(item).name for item in settings.default_settings.get("llama_hidden_models", [])
    }
    for name, value, installed in records:
        if (
            Path(name).name.lower().startswith("mmproj")
            or gguf_split.is_later_part(name)
            or is_drafter_name(name)  # A drafter runs beside its model, not on its own.
        ):
            continue
        if name in hidden_names and not installed:
            continue
        if source == "Local models" and not installed:
            continue
        if source == "Downloadable" and installed:
            continue
        split = gguf_split.part(name)
        match = re.fullmatch(
            r"(.+?)[.-]((?:(?:UD-)?I?Q\d|MXFP\d|BF16|F16|F32)[A-Za-z0-9_]*)",
            split[0] if split else Path(name).stem,
            flags=re.IGNORECASE,
        )
        model, quant = match.groups() if match else (Path(name).stem, "Original")
        status = "Local" if installed else "Download"
        if not installed:
            # What the download takes (with a vision model's projector it is a little more).
            size = _download_size(name, registry, sizes, unsized)
            if size:
                status += f" ({_format_size(size)})"
        if installed and name != Path(name).name:
            status += " · " + str(Path(value).parent)
        vram = _vram_hint(name, value, installed, registry, known)
        parts = [quant.upper(), vram, status] if vram else [quant.upper(), status]
        # What the model can do, as LM Studio marks it: tools, pictures, reasoning.
        parts += _capability_tags(name, value, installed)
        catalogue.setdefault(model, []).append((" · ".join(parts), value))
    if unsized and not _offline():
        tool_downloads._fill_sizes(sorted(set(unsized)), cache_dir)
    return catalogue


def _offline():
    try:
        from ruinedfooocus.app.state import models

        return bool(models.offline)
    except Exception:
        return True


def _download_size(name, registry, sizes, unsized):
    """A downloadable chat model's size: the catalogue's, the registry's, or a looked-up
    one; an unknown one's address is added to unsized."""
    base = Path(name).name
    for key in (f"llm/{base}", f"vision/{base}"):
        size = catalogue_bytes(key)
        if size:
            return size
    if registry is not None and hasattr(registry, "by_catalogue_key"):
        for key in (f"llm/{base}", f"vision/{base}"):
            entry = registry.by_catalogue_key(key)
            size = ((entry or {}).get("artifact") or {}).get("bytes")
            if isinstance(size, int) and size > 0:
                return size
    for key in (f"llm/{base}", f"vision/{base}"):
        url = (path_manager.DOWNLOADABLE_FILES.get(key) or {}).get("url")
        if url:
            if sizes.get(url):
                return sizes[url]
            unsized.append(url)
            break
    return None


def model_label(name):
    if name == "LFM2.5-1.2B-Instruct":
        return "LFM2.5 1.2B Instruct (candidate)"
    if name == "LFM3-1.7B":
        return "LFM3 1.7B (LiquidAI)"
    if name == "LFM3-1.7B-Uncensored-AD":
        return "AtomicChat LFM3 1.7B Uncensored (Default)"
    if name == "Qwen2.5-7B-Instruct-abliterated-v2":
        return "Qwen 2.5 7B Instruct — abliterated v2"
    if name == "gpt-oss-20b":
        return "GPT-OSS 20B"
    return name.replace("-", " ").replace("_", " ")


def resolve_model(name, progress=None):
    path = Path(name).expanduser()
    if path.is_absolute():
        if path.is_file():
            return path
        raise ValueError("The selected local Chat file is missing.")
    for kind in ("llm", "vision"):
        key = kind + "/" + str(name)
        if key in path_manager.DOWNLOADABLE_FILES:
            return path_manager.get_folder_file_path(kind, name, progress=progress)
    if path.is_file():
        return path
    candidates = [
        filename
        for filename in local_models().values()
        if Path(filename).name.casefold() == str(name).casefold()
    ]
    if len(candidates) > 1:
        raise ValueError(
            "Multiple local models have this filename. Select its full path in Chat models."
        )
    if candidates:
        return Path(candidates[0])
    raise ValueError("The selected Chat model is not installed or in the download catalogue.")


def _capability_tags(name, value, installed):
    """["Tools", "Vision", "Reasoning"] that apply: an installed model's own chat
    template says tools and reasoning; a projector means it reads pictures."""
    tags = []
    try:
        from ruinedfooocus.features.chat.llama_vision import model_has_vision

        vision = model_has_vision(value if installed else name)
    except Exception:
        vision = False
    if installed:
        capabilities = _local_capabilities(str(value))
        if capabilities.get("tools"):
            tags.append("Tools")
        if vision:
            tags.append("Vision")
        if capabilities.get("reasoning"):
            tags.append("Reasoning")
    elif vision:
        tags.append("Vision")
    return tags


def _local_capabilities(path):
    """Tools and reasoning from a local GGUF's embedded chat template (cached)."""
    try:
        from ruinedfooocus.features.models.model_identity import file_signature

        return _template_capabilities(path, file_signature(Path(path)))
    except Exception:
        return {}


@remembered("chat tools")
def _template_capabilities(path, signature):
    from ruinedfooocus.features.chat.model_discovery import template_capabilities
    from ruinedfooocus.features.models.gguf_metadata import read_scalar_strings

    # An unreadable file raises, so its answer is not kept.
    found = read_scalar_strings(path, {"tokenizer.chat_template"}, max_string_bytes=1024 * 1024)
    return template_capabilities(found.get("tokenizer.chat_template", ""))
