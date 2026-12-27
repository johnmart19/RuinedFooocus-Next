"""ComfyUI's open-source image templates, grouped by the task tags ComfyUI gives them.

Everything here is read from ComfyUI's template package and model detector:
which tasks exist, which files a template needs, where they go, their sizes,
and the options its workflow exposes. Nothing is kept per model by RF.
"""

from collections import Counter
import json
from pathlib import Path
import threading

from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

# Tags that describe a template rather than name a task.
DESCRIPTIVE_TAGS = frozenset(
    ("Image", "API", "Int8", "Turbo", "Anime", "Portrait", "Node Basics", "Brand Design")
)
# Working memory on top of the loaded weights at about one megapixel.
WORKING_BYTES = 2 * 1024**3
# What a text encoder needs on top of its weights: it reads the prompt before sampling
# starts, so neither the picture's nor the frames' memory comes on top of it.
ENCODING_BYTES = 512 * 1024**2
# Model folders whose largest file is the diffusion model loaded while sampling.
DIFFUSION_FOLDERS = ("diffusion_models", "checkpoints", "unet")

_SIZES_LOCK = threading.Lock()


def _templates(media=None):
    """Open-source templates, as the catalogue lists them; only one media's when given."""
    rows = []
    for category in catalogue.CATEGORIES:
        if media and catalogue.CATEGORY_MEDIA.get(category) != media:
            continue
        rows += catalogue.entries(category=category)
    return rows


def task_tags(entry):
    return [tag for tag in entry.get("tags") or [] if tag not in DESCRIPTIVE_TAGS]


def tasks(media=None, usable=lambda _template: True):
    """[(task, template count)] most common first."""
    counts = Counter(
        tag for entry in _templates(media) if usable(entry["template"]) for tag in task_tags(entry)
    )
    return counts.most_common()


def _sizes_file(cache_dir):
    return Path(cache_dir) / "template-file-sizes.json"


def known_sizes(cache_dir):
    try:
        data = json.loads(_sizes_file(cache_dir).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def fetch_sizes(entries, cache_dir, *, resolve=catalogue.resolve):
    """Look up each unknown file's size on Hugging Face and remember it."""
    known = known_sizes(cache_dir)
    found = {}
    for entry in entries:
        for item in entry.get("files") or []:
            key = item.get("url")
            if not key or key in known or key in found:
                continue
            try:
                found[key] = int(resolve(item)["bytes"])
            except Exception:
                continue  # Offline or not described: try again next time.
    if found:
        with _SIZES_LOCK:
            current = known_sizes(cache_dir) | found
            path = _sizes_file(cache_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(current, indent=1), encoding="utf-8")
    return len(found)


def _file_rows(entry, manager, sizes):
    rows = []
    for item in entry.get("files") or []:
        local = catalogue.installed_file(item, manager)
        size = local.stat().st_size if local is not None else sizes.get(item.get("url"))
        rows.append(
            dict(
                name=item["name"],
                folder=item["folder"],
                bytes=size,
                installed=local is not None,
            )
        )
    return rows


# Sampling memory per megapixel of each latent video frame (measured with Wan 2.2 5B
# on ROCm: ~0.5 GB per 0.9 MP latent frame). Video VAEs compress time four times.
VIDEO_FRAME_BYTES_PER_MP = int(0.55 * 1024**3)
VIDEO_TIME_COMPRESSION = 4


def working_bytes(canvas=None):
    """Working memory on top of the weights: 2 GB at about one megapixel, plus, for
    a video, memory that grows with its size and length (``canvas`` is
    (width, height, frames))."""
    if not canvas or not canvas[2]:
        return WORKING_BYTES
    width, height, frames = canvas
    latent_frames = (int(frames) - 1) // VIDEO_TIME_COMPRESSION + 1
    return WORKING_BYTES + int(VIDEO_FRAME_BYTES_PER_MP * width * height / 1e6 * latent_frames)


def vram_estimate(files, canvas=None):
    """Bytes a run needs: the diffusion model and the VAE stay loaded while sampling;
    text encoders load before it. A video adds working memory for its frames
    (``working_bytes``). None if sizes are still unknown."""
    if any(row["bytes"] is None for row in files):
        return None
    diffusion = max(
        (row["bytes"] for row in files if row["folder"] in DIFFUSION_FOLDERS), default=0
    )
    vae = sum(row["bytes"] for row in files if row["folder"] == "vae")
    encoders = max((row["bytes"] for row in files if row["folder"] == "clip"), default=0)
    return max(diffusion + vae + working_bytes(canvas), encoders and encoders + ENCODING_BYTES)


def first_use(template, manager, cache_dir, *, fetch=False):
    """What a template's first run downloads: the files not on disk, their total size
    and the memory the run needs (None while a size is unknown). None for a template
    the catalogue does not list. ``fetch`` looks up unknown sizes once (cached)."""
    entry = next((row for row in _templates() if row.get("template") == template), None)
    if entry is None:
        return None
    files = _file_rows(entry, manager, known_sizes(cache_dir))
    if fetch and any(row["bytes"] is None for row in files) and fetch_sizes([entry], cache_dir):
        files = _file_rows(entry, manager, known_sizes(cache_dir))
    missing = [row for row in files if not row["installed"]]
    return dict(
        template=template,
        files=missing,
        missing_bytes=None
        if any(row["bytes"] is None for row in missing)
        else sum(row["bytes"] for row in missing),
        vram_bytes=vram_estimate(files),
    )


def card_bytes():
    """The graphics card's memory; None without one, or when it cannot be read."""
    try:
        import comfy.model_management as mm

        device = mm.get_torch_device()
        # On CPU ComfyUI's device memory is system RAM: there is no GPU VRAM to report.
        if getattr(device, "type", str(device)) == "cpu":
            return None
        return int(mm.get_total_memory(device))
    except Exception:
        return None


def holds(card, need):
    """Whether a card holds a run; None while either is unknown."""
    return None if not card or need is None else need <= card * 0.95


def suggested_templates(manager, cache_dir, *, media=None, card=None):
    """The templates to start with that this card holds: a suggestion it cannot run well
    would only disappoint."""
    sizes = known_sizes(cache_dir)
    return {
        entry["template"]
        for entry in _templates(media)
        if entry.get("suggested") and holds(card, vram_estimate(_file_rows(entry, manager, sizes)))
    }


def items(task, manager, cache_dir, *, options=None, canvas=None, kind=None, media=None):
    """The templates for one task, with files, sizes, VRAM and options. ``canvas``
    gives a template's (width, height, frames) and ``kind`` what it makes."""
    sizes = known_sizes(cache_dir)
    rows = []
    for entry in _templates(media):
        if task and task not in task_tags(entry):
            continue
        files = _file_rows(entry, manager, sizes)
        missing = [row for row in files if not row["installed"]]
        rows.append(
            dict(
                template=entry["template"],
                title=entry["name"],
                description=entry.get("description") or "",
                family=entry.get("family") or "",
                tasks=task_tags(entry),
                usage=entry.get("downloads") or 0,
                suggested=bool(entry.get("suggested")),
                page=entry.get("page"),
                files=files,
                total_bytes=entry.get("bytes"),
                missing_bytes=None
                if any(row["bytes"] is None for row in missing)
                else sum(row["bytes"] for row in missing),
                installed=not missing,
                vram_bytes=vram_estimate(files, canvas(entry["template"]) if canvas else None),
                kind=kind(entry["template"]) if kind else "image",
                options=[
                    {key: option.get(key) for key in ("name", "label", "kind")}
                    for option in (options(entry["template"]) if options else [])
                ],
                _entry=entry,
            )
        )
    rows.sort(key=lambda row: (not row["installed"], -row["usage"]))
    return rows
