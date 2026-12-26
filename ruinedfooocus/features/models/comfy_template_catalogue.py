"""Downloadable image templates, read from ComfyUI's installed template data.

The list comes from the official template index installed with ComfyUI
(`comfyui-workflow-templates`): title, description, model families, usage, date,
total size and thumbnail. The files a template needs come from the `models`
property of its loader nodes (name, Hugging Face URL, ComfyUI folder). Nothing is
cached: a file's commit, size and SHA256 are read from Hugging Face right before it
is downloaded, and the download is verified against them.
"""

from __future__ import annotations

import functools
import importlib.util
import json
from pathlib import Path
import re

from ruinedfooocus.backends.comfy.template_classes import local_template

SOURCE = "ComfyUI"
# RF category -> ComfyUI's index category title.
CATEGORIES = {
    "Image templates": "Image",
    "Image tool templates": "Image Tools",
    "Video templates": "Video",
    "Video tool templates": "Video Tools",
    "Audio templates": "Music & SFX",
    "3D templates": "3D Model",
}
# Each category's media folder and Models tab.
CATEGORY_MEDIA = {
    "Image templates": "images",
    "Image tool templates": "images",
    "Video templates": "video",
    "Video tool templates": "video",
    "Audio templates": "audio",
    "3D templates": "3d",
}
# Categories whose workflows may be built only from ComfyUI's own nodes (no download).
TOOL_CATEGORIES = frozenset(("Image tool templates", "Video tool templates"))
SORTS = ("Most used", "Newest", "Name")

# ComfyUI model folder -> RF folder setting (without the `path_` prefix).
FOLDERS = {
    "checkpoints": "checkpoints",
    "diffusion_models": "diffusion_models",
    "unet": "diffusion_models",
    "text_encoders": "clip",
    "clip": "clip",
    "clip_vision": "clip_vision",
    "audio_encoders": "audio_encoders",
    "vae": "vae",
    "loras": "loras",
    "controlnet": "controlnet",
    "model_patches": "model_patches",
    "upscale_models": "upscalers",
    "latent_upscale_models": "latent_upscalers",
    "embeddings": "embeddings",
    "style_models": "style_models",
}


def _folder(directory):
    """RF's model folder for a template file's ComfyUI directory, or None.

    Besides the listed ones, every ComfyUI model folder RF registers (geometry
    estimation, background removal, detection, ...) works without a change here.
    """
    from ruinedfooocus.backends.comfy.model_paths import NATIVE_IMAGE_FOLDERS

    found = FOLDERS.get(directory) or NATIVE_IMAGE_FOLDERS.get(directory)
    if found:
        return found
    # Any other model folder ComfyUI defines downloads to RF's models/<name>.
    try:
        import folder_paths

        roots = folder_paths.folder_names_and_paths.get(directory, ([], None))[0]
        models_dir = Path(folder_paths.models_dir).resolve()
        if any(Path(root).resolve().is_relative_to(models_dir) for root in roots):
            return directory
    except ImportError:
        pass
    return None


_HF_FILE = re.compile(
    r"^https://huggingface\.co/([A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*)/resolve/([^/?#]+)/([^?#]+)$"
)


def templates_root() -> Path | None:
    spec = importlib.util.find_spec("comfyui_workflow_templates_json")
    if spec is None or not spec.origin:
        return None
    root = Path(spec.origin).resolve().parent / "templates"
    return root if (root / "index.json").is_file() else None


def own_root(name: str = "") -> Path | None:
    """RF's own template folder, for an `rf_` template id (or any when no name)."""
    from ruinedfooocus.backends.comfy.workflow_templates import RF_PREFIX, rf_templates_root

    if name and not name.startswith(RF_PREFIX):
        return None
    return rf_templates_root()


def root_of(name: str) -> Path | None:
    """The folder holding one template: the official one, else RF's own."""
    from ruinedfooocus.backends.comfy.workflow_templates import template_file

    path = template_file(name)
    return path.parent if path is not None else None


# ComfyUI's template groups -> RF's media folders.
GROUP_MEDIA = {
    "Image": "images",
    "Image Tools": "images",
    "Brand & Design": "images",
    "Characters & Avatars": "images",
    "Product & Ads": "images",
    "Vector": "images",
    "Video": "video",
    "Video Tools": "video",
    "Music & SFX": "audio",
    "Speech & Voice": "audio",
    "3D Model": "3d",
    "3D & Textures": "3d",
}


@functools.lru_cache(maxsize=4)
def _media_map(root: str, stamp: float) -> dict:
    index = json.loads((Path(root) / "index.json").read_text(encoding="utf-8"))
    found = {}
    for group in index:
        media = GROUP_MEDIA.get(group.get("title"))
        for template in group.get("templates") or []:
            if media and isinstance(template.get("name"), str):
                found.setdefault(template["name"], media)
    return found


def template_media(name: str) -> str:
    """images, video, audio or 3d: the media folder a template's files go to."""
    root = root_of(name) or templates_root()
    if root is None:
        return "images"
    try:
        stamp = (root / "index.json").stat().st_mtime
        return _media_map(str(root), stamp).get(name, "images")
    except (OSError, ValueError):
        return "images"


def thumbnail(name: str) -> Path | None:
    """The installed official thumbnail of one template."""
    from ruinedfooocus.features.models.catalogue_previews import _template_thumbnail

    return _template_thumbnail(name)


def audio_preview(name: str) -> Path | None:
    """The installed official audio sample (.mp3) of an audio template, if any."""
    from ruinedfooocus.backends.comfy.template_package import template_assets

    found = template_assets(name, ".mp3")
    return found[0] if found else None


def _model_files(document) -> list[dict]:
    found: dict[str, dict] = {}

    def walk(value):
        if isinstance(value, dict):
            models = value.get("models")
            if isinstance(models, list):
                for item in models:
                    if not isinstance(item, dict):
                        continue
                    name, url = item.get("name"), item.get("url")
                    directory = item.get("directory")
                    if (
                        isinstance(name, str)
                        and isinstance(url, str)
                        and isinstance(directory, str)
                    ):
                        found.setdefault(
                            name, dict(name=name, url=url.split("?", 1)[0], directory=directory)
                        )
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(document)
    return [found[name] for name in sorted(found, key=str.casefold)]


def required_files(name: str, root: Path | None = None) -> list[dict] | None:
    """The files a template loads, or None when one cannot be downloaded here."""
    root = root or root_of(name)
    if root is None:
        return None
    try:
        document = json.loads((root / f"{name}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    files = _model_files(document)
    for item in files:
        match = _HF_FILE.match(item["url"])
        folder = _folder(item["directory"])
        if match is None or folder is None or Path(item["name"]).name != item["name"]:
            return None
        item.update(repository=match.group(1), revision=match.group(2), path=match.group(3))
        item["folder"] = folder
        item["media"] = template_media(name)
    return files + _added_files(name, document, files)


# Files RF's own graph steps need on top of a template's (see comfy_templates):
# Hunyuan3D gets the subject cut out with BiRefNet, as its own pipeline does.
CUT_OUT_FILE = "birefnet.safetensors"
CUT_OUT_SOURCE = "3d_pixal3d_trellis2_image_to_model"


def _added_files(name, document, files):
    if name == CUT_OUT_SOURCE or any(item["name"] == CUT_OUT_FILE for item in files):
        return []
    if "Hunyuan3Dv2Conditioning" not in json.dumps(document):
        return []
    # An official template: a workflow of RF's own (Hunyuan3D 2 mini) has another folder.
    source = required_files(CUT_OUT_SOURCE) or []
    return [
        dict(item, media=template_media(name)) for item in source if item["name"] == CUT_OUT_FILE
    ]


@functools.lru_cache(maxsize=4)
def _entries(root: str, stamp: float) -> tuple:
    root_path = Path(root)
    index = json.loads((root_path / "index.json").read_text(encoding="utf-8"))
    entries = []
    for category, title in CATEGORIES.items():
        for group in index:
            group_title = group.get("title")
            shader_examples = category == "Image tool templates" and group_title == "Node Basics"
            if (
                group_title != title
                and not shader_examples
                and not (category == "3D templates" and group_title == "3D & Textures")
            ):
                continue
            for template in group.get("templates") or []:
                name = template.get("name")
                if not isinstance(name, str) or not local_template(template):
                    continue
                # This bundled example contains its shader passes inline.
                if shader_examples and name != "basic_image_color_adjustment":
                    continue
                files = required_files(name, root_path)
                # A tool workflow built only from ComfyUI's own nodes needs no download.
                if files is None or (not files and category not in TOOL_CATEGORIES):
                    continue
                families = [str(model) for model in template.get("models") or []]
                entries.append(
                    dict(
                        key=f"comfyui:{name}",
                        source=SOURCE,
                        category=category,
                        template=name,
                        name=str(template.get("title") or name)[:120],
                        description=str(template.get("description") or ""),
                        version=", ".join(families),
                        base=families[0] if families else "Other",
                        family=families[0] if families else "Other",
                        tags=[str(tag) for tag in template.get("tags") or []],
                        published=str(template.get("date") or "")[:10],
                        downloads=int(template.get("usage") or 0),
                        likes=0,
                        files=files,
                        bytes=template.get("size")
                        if isinstance(template.get("size"), int)
                        else None,
                        page=str(
                            template.get("tutorialUrl")
                            or f"https://github.com/Comfy-Org/workflow_templates/blob/main/templates/{name}.json"
                        ),
                        mature=False,
                        # The index names what to start with; only RF's own does.
                        suggested=template.get("suggested") is True,
                    )
                )
    return tuple(entries)


def entries(category: str = "Image templates", sort: str = "Most used") -> list[dict]:
    """The downloadable templates of one category, read from the installed index."""
    if category not in CATEGORIES:
        return []
    rows = []
    root = templates_root()
    if root is not None:
        rows += [
            dict(entry)
            for entry in _entries(str(root), (root / "index.json").stat().st_mtime)
            if entry["category"] == category
        ]
    own = own_root()
    if own is not None:
        rows += [
            dict(entry)
            for entry in _entries(str(own), (own / "index.json").stat().st_mtime)
            if entry["category"] == category and _own_template_used(entry["template"])
        ]
    if sort == "Newest":
        rows.sort(key=lambda entry: entry["published"], reverse=True)
    elif sort == "Name":
        rows.sort(key=lambda entry: entry["name"].casefold())
    else:
        rows.sort(key=lambda entry: entry["downloads"], reverse=True)
    return rows


def _own_template_used(name: str) -> bool:
    """An RF template is listed while ComfyUI ships no template for its model class."""
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.backends.comfy.workflow_templates import RF_PREFIX

    if not name.startswith(RF_PREFIX):
        return False
    row = template_classes.load().get(name) or {}
    return not row.get("class") or name in template_classes.templates_for(row["class"])


def installed_file(item: dict, manager) -> Path | None:
    for root in manager.get_model_folders(item["folder"]):
        candidate = Path(root) / item["name"]
        if candidate.is_file():
            return candidate
    return None


def missing_files(entry: dict, manager) -> list[dict]:
    return [item for item in entry.get("files") or [] if installed_file(item, manager) is None]


def is_installed(entry: dict, manager) -> bool:
    # A tool workflow built only from ComfyUI nodes has no files and is always ready.
    return not missing_files(entry, manager)


def resolve(item: dict, *, metadata=None) -> dict:
    """Pin one file to its current Hugging Face commit, size and SHA256."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    read = metadata or (lambda url: get_hf_file_metadata(url, timeout=20))
    info = read(hf_hub_url(item["repository"], item["path"], revision=item["revision"]))
    digest = str(getattr(info, "etag", "") or "").strip('"').lower()
    commit = str(getattr(info, "commit_hash", "") or "")
    size = getattr(info, "size", None)
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"Hugging Face states no SHA256 for {item['name']}.")
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or not isinstance(size, int) or size <= 0:
        raise ValueError(f"Hugging Face did not describe {item['name']}.")
    return dict(
        item,
        sha256=digest,
        bytes=size,
        url=f"https://huggingface.co/{item['repository']}/resolve/{commit}/{item['path']}",
    )


def _own_media(item: dict) -> str | None:
    """The media folder a file belongs in, whichever page asked for it: a 3D workflow
    that uses Qwen Image Edit must not put it in the 3D folder, where the sorter would
    have to move it again."""
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.features.models.model_media import file_media, template_file_media

    try:
        return file_media(
            item["name"],
            family=template_classes.class_for_file(item["name"]),
            template_files=template_file_media(),
        )
    except Exception:  # No template data: as the asking workflow says.
        return item.get("media")


def start_download(item: dict, manager, *, progress=None, service=None, metadata=None):
    """Queue one missing file; returns its destination and the subscription."""
    from ruinedfooocus.core.preparation import PreparationRequest, preparation_service

    existing = installed_file(item, manager)
    if existing is not None:
        return existing, None
    pinned = resolve(item, metadata=metadata)
    destination = Path(
        manager.download_destination(item["folder"], item["name"], media=_own_media(item))
    )
    folder = destination.parent
    folder.mkdir(parents=True, exist_ok=True)
    service = preparation_service if service is None else service
    return destination, service.submit(
        PreparationRequest(
            pinned["url"],
            destination,
            expected_size=pinned["bytes"],
            sha256=pinned["sha256"],
            model_root=folder,
        ),
        progress=progress,
    )
