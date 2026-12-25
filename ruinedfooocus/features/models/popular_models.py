"""Live lists of popular models from Civitai, Hugging Face and ComfyUI's templates.

The bundled catalogue is reviewed by hand and ages. This module asks the two public
listings what people download now: Civitai for image checkpoints and LoRAs,
Hugging Face for GGUF chat models. Only public listing endpoints are read, with no
account and no data about this installation beyond the query itself.

An entry is kept only when the application supports its base model and the
publisher states a SHA256 for the file, so a download can be verified. Lists are
cached in the data cache and refreshed when older than `MAX_AGE_SECONDS`; a
failed refresh keeps showing the last good list. The ComfyUI source is read from
the template data installed with ComfyUI (`comfy_template_catalogue`) and needs no
request or cache.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

from ruinedfooocus.features.models import comfy_template_catalogue

MAX_AGE_SECONDS = 6 * 3600
LIST_LIMIT = 100
THUMBNAIL_WIDTH = 320
MAX_THUMBNAIL_BYTES = 4 * 1024 * 1024
# Chat files above this are impractical on consumer hardware and are not offered.
MAX_CHAT_BYTES = 24 * 1024**3
CHAT_QUANTIZATIONS = ("Q4_K_M", "Q5_K_M", "Q4_K_S", "Q6_K", "Q8_0", "Q4_0")
# Only where none of those fits: these lose some quality.
SMALL_CHAT_QUANTIZATIONS = ("IQ4_XS", "Q3_K_M", "IQ3_M", "Q3_K_S")

SOURCES = ("Civitai", "Hugging Face", "ComfyUI")
CATEGORIES = {
    "Civitai": ("Image models", "LoRAs", "Embeddings", "VAE", "ControlNet", "Upscalers"),
    "Hugging Face": ("Chat models",),
    "ComfyUI": tuple(comfy_template_catalogue.CATEGORIES),
}
SORTS = {
    "Civitai": {
        "Most downloaded": "Most Downloaded",
        "Highest rated": "Highest Rated",
        "Newest": "Newest",
    },
    "Hugging Face": {
        "Trending": "trendingScore",
        "Most downloaded": "downloads",
        "Most liked": "likes",
    },
    "ComfyUI": {"Most used": "Most used", "Newest": "Newest", "Name": "Name"},
}
PERIODS = {"This week": "Week", "This month": "Month", "All time": "AllTime"}
# Civitai's model types per category (its own names: LyCORIS is "LoCon").
_CIVITAI_TYPES = {
    "Image models": ("Checkpoint",),
    "LoRAs": ("LORA", "LoCon", "DoRA"),
    "Embeddings": ("TextualInversion",),
    "VAE": ("VAE",),
    "ControlNet": ("Controlnet",),
    "Upscalers": ("Upscaler",),
}
# The model folder each category's files go to.
CIVITAI_FOLDERS = {
    "Image models": ("checkpoints", "diffusion_models"),
    "LoRAs": ("loras",),
    "Embeddings": ("embeddings",),
    "VAE": ("vae",),
    "ControlNet": ("controlnet",),
    "Upscalers": ("upscale_models",),
}
# Categories whose files work without a model family (an upscaler is not "for" one).
_FAMILY_FREE = ("Upscalers",)
# Base-model names Civitai uses that the family table spells differently.
_EXTRA_FAMILIES = {
    "qwen21": "QwenImage21",
    "flux3": "Flux3",
    "flux2": "Flux2",
    "flux2d": "Flux2",
    "flux2klein9bbase": "Flux2Klein9B",
    "flux2klein4bbase": "Flux2Klein4B",
    "ideogram": "Ideogram4",
    "ideogram40": "Ideogram4",
    "ideogram46": "Ideogram4",
    # Civitai's video base models, by the class ComfyUI detects in their files: Wan
    # 2.2's A14B models keep Wan 2.1's layout; its TI2V-5B is ComfyUI's WAN22; LTX-2
    # (2, 2.3, 2.5) makes video with audio.
    "wanvideo": "WAN21_T2V",
    "wanvideo13bt2v": "WAN21_T2V",
    "wanvideo14bt2v": "WAN21_T2V",
    "wanvideo14bi2v480p": "WAN21_I2V",
    "wanvideo14bi2v720p": "WAN21_I2V",
    "wanvideo22t2va14b": "WAN21_T2V",
    "wanvideo22i2va14b": "WAN21_I2V",
    "wanvideo22ti2v5b": "WAN22_T2V",
    "hunyuanvideo": "HunyuanVideo",
    "ltxv": "LTXV",
    "ltxv2": "LTXAV",
    "ltxv23": "LTXAV",
    "ltxv25": "LTXAV",
}
# Families of the names above, and the installed model's class they are for as well.
_SAME_CLASS = {"Flux2Klein9B": "Flux2", "Flux2Klein4B": "Flux2", "Ideogram4": "Ideogram46"}
_locks, _locks_guard = {}, threading.Lock()
# Searches of the last minutes: they are not worth a file each.
_searches = {}
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._ ()+-]")


def offline():
    from ruinedfooocus.app.arguments import args

    return bool(getattr(args, "offline", False)) or any(
        os.environ.get(name, "").upper() in ("1", "TRUE", "YES", "ON")
        for name in ("RF_OFFLINE", "HF_HUB_OFFLINE")
    )


def _normal(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def supported_family(base):
    """Native family for a Civitai base-model name, or None when it does not run here."""
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.features.models.image_components import ALIASES, IMAGE_COMPONENTS
    from ruinedfooocus.features.models.image_scope import retired_family

    if not isinstance(base, str) or not base.strip():
        return None
    known = set(IMAGE_COMPONENTS) | set(template_classes.known_classes())
    table = {_normal(name): name for name in known}
    table.update({_normal(alias): family for alias, family in ALIASES.items()})
    table.update(_EXTRA_FAMILIES)
    names = [base, re.sub(r"(?i)\s*turbo$", "", base), re.sub(r"(?i)turbo$", "", base)]
    for name in names:
        family = table.get(_normal(name))
        if family in known and not retired_family(family):
            return family
    return None


def safe_filename(name):
    """A plain file name for the models folder; never a path."""
    name = _SAFE_NAME.sub("_", Path(str(name).replace("\\", "/")).name).strip(" .")
    return name[:120] if name else ""


def _thumbnail_url(url, video=None):
    """Ask Civitai's image host for a small still of a listed picture or video."""
    from ruinedfooocus.features.models.model_previews import civitai_still_url

    return civitai_still_url(url, THUMBNAIL_WIDTH, video=video)


def parse_civitai(items, category, *, include_mature=False, wanted=None):
    """Listed models this application can run, each with one verifiable file (``wanted``:
    of the version made for that model class)."""
    entries = []
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or item.get("type") not in _CIVITAI_TYPES[category]:
            continue
        if item.get("nsfw") and not include_mature:
            continue
        versions = [v for v in item.get("modelVersions") or [] if isinstance(v, dict)]
        candidates = (
            (version, family, file)
            for version in versions
            if version.get("availability", "Public") == "Public"
            and ((family := supported_family(version.get("baseModel"))) or category in _FAMILY_FREE)
            and made_for(family, wanted)
            for file in sorted(
                (f for f in version.get("files") or [] if isinstance(f, dict)),
                key=lambda file: not file.get("primary"),
            )
            if _civitai_weight(file, category)
        )
        selected = next(candidates, None)
        if selected is None:
            continue
        version, family, file = selected
        digest = str((file.get("hashes") or {}).get("SHA256", "")).lower()
        name = safe_filename(file.get("name", ""))
        url = file.get("downloadUrl")
        # Only a picture the site rates for everyone is shown by default;
        # when mature listings are explicitly enabled, fall back to the first one.
        # Pictures come before videos; a video-only listing gets its still frame.
        pictures = sorted(
            (
                picture
                for picture in version.get("images") or []
                if isinstance(picture, dict) and picture.get("type") in (None, "image", "video")
            ),
            key=lambda picture: picture.get("type") == "video",
        )
        chosen = next(
            (picture for picture in pictures if picture.get("nsfwLevel") == 1),
            next(iter(pictures), None) if include_mature else None,
        )
        image = chosen.get("url") if chosen else None
        video = chosen.get("type") == "video" if chosen else None
        stats = item.get("stats") or {}
        size = file.get("sizeKB")
        entries.append(
            dict(
                key=f"civitai:{version.get('id')}",
                source="Civitai",
                category=category,
                name=str(item.get("name", ""))[:120],
                version=str(version.get("name", ""))[:60],
                base=str(version.get("baseModel", "")),
                family=family,
                published=str(version.get("publishedAt") or "")[:10],
                downloads=int(stats.get("downloadCount") or 0),
                likes=int(stats.get("thumbsUpCount") or 0),
                file=name,
                bytes=int(size * 1024) if isinstance(size, (int, float)) else None,
                sha256=digest,
                url=url,
                image=_thumbnail_url(image, video),
                page=f"https://civitai.com/models/{item.get('id')}?modelVersionId={version.get('id')}",
                mature=bool(item.get("nsfw")),
                # Sold on Civitai: downloads only once the account has bought access.
                paid=bool(version.get("paidAccess")),
            )
        )
    return entries


def _civitai_weight(file, category):
    suffixes = {
        "Image models": (".safetensors", ".gguf"),
        "Upscalers": (".safetensors", ".pth"),
    }.get(category, (".safetensors",))
    if category == "Workflows":
        suffixes = (".json", ".zip")
    url = file.get("downloadUrl")
    return (
        (category == "Workflows" or file.get("type", "Model") == "Model")
        and safe_filename(file.get("name", "")).lower().endswith(suffixes)
        and re.fullmatch(r"[0-9a-fA-F]{64}", str((file.get("hashes") or {}).get("SHA256", "")))
        and isinstance(url, str)
        and url.startswith("https://civitai.com/api/download/models/")
    )


def parse_huggingface(items):
    """Public, ungated GGUF chat repositories; the file is chosen at download time."""
    from ruinedfooocus.features.models.model_sources import is_hf_artwork_url

    entries = []
    for item in items if isinstance(items, list) else []:
        identity = item.get("id") if isinstance(item, dict) else None
        if (
            not isinstance(identity, str)
            or not re.fullmatch(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*", identity)
            or item.get("private")
            or item.get("gated")
            or "gguf" not in (item.get("tags") or [])
        ):
            continue
        card_data = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
        raw_thumb = card_data.get("thumbnail")
        image = raw_thumb.strip() if is_hf_artwork_url(raw_thumb) else None
        entries.append(
            dict(
                key=f"huggingface:{identity}",
                source="Hugging Face",
                category="Chat models",
                name=identity.split("/", 1)[1][:120],
                version=identity.split("/", 1)[0],
                base="GGUF",
                family="Chat",
                published=str(item.get("createdAt") or "")[:10],
                downloads=int(item.get("downloads") or 0),
                likes=int(item.get("likes") or 0),
                repository=identity,
                image=image,
                page=f"https://huggingface.co/{identity}",
                mature=False,
            )
        )
    return entries


def chat_memory():
    """Bytes a chat model may take: the graphics card's memory, or on a PC without a
    usable one the RAM but 4 GB. None while the image runtime is not loaded."""
    management = sys.modules.get("comfy.model_management")
    if management is None:
        return None
    try:
        device = management.get_torch_device()
        total = int(management.get_total_memory(device))
    except Exception:  # Only a better choice depends on it.
        return None
    return max(0, total - 4 * 1024**3) if getattr(device, "type", "") == "cpu" else total


def choose_chat_file(manifest, memory=None):
    """One GGUF from a repository manifest: the first quantization that fits into
    ``memory`` with its context, else the smallest one (part of it then runs in RAM)."""
    files = []
    for sibling in manifest.get("siblings") or [] if isinstance(manifest, dict) else []:
        name = sibling.get("rfilename") if isinstance(sibling, dict) else None
        lfs = sibling.get("lfs") if isinstance(sibling, dict) else None
        if (
            isinstance(name, str)
            and name.lower().endswith(".gguf")
            and "/" not in name
            and "mmproj" not in name.lower()
            and not re.search(r"-\d{5}-of-\d{5}", name)
            and isinstance(lfs, dict)
            and re.fullmatch(r"[0-9a-fA-F]{64}", str(lfs.get("sha256", "")))
            and isinstance(lfs.get("size"), int)
            and 0 < lfs["size"] <= MAX_CHAT_BYTES
        ):
            files.append((name, lfs["size"], lfs["sha256"].lower()))
    listed = [
        (name, size, digest)
        for wanted in (*CHAT_QUANTIZATIONS, *(SMALL_CHAT_QUANTIZATIONS if memory else ()))
        for name, size, digest in sorted(files)
        if re.search(rf"(?<![a-z0-9]){wanted}(?![a-z0-9])", name, re.I)
    ]
    # The same estimate as the chat list shows ("~5 GiB VRAM").
    fitting = [row for row in listed if not memory or row[1] * 1.2 + 0.5 * 1024**3 <= memory]
    if listed:
        name, size, digest = fitting[0] if fitting else min(listed, key=lambda row: row[1])
        return dict(file=name, bytes=size, sha256=digest)
    # No recognised quantization: do not guess which file is the model.
    return None


_HTTP_SESSION = None
_HTTP_SESSION_LOCK = threading.Lock()


def _http_session():
    global _HTTP_SESSION
    if _HTTP_SESSION is None:
        with _HTTP_SESSION_LOCK:
            if _HTTP_SESSION is None:
                import requests
                from requests.adapters import HTTPAdapter

                session = requests.Session()
                adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32)
                session.mount("https://", adapter)
                session.mount("http://", adapter)
                session.headers.update({"User-Agent": "RuinedFooocus"})
                _HTTP_SESSION = session
    return _HTTP_SESSION


def _get_json(url, params):
    from ruinedfooocus.core.secrets import auth_headers

    response = _http_session().get(url, params=params, headers=auth_headers(url), timeout=(8, 40))
    response.raise_for_status()
    from ruinedfooocus.core.config_io import answer_json

    return answer_json(response, "Civitai or Hugging Face")


def resolve_civitai_download(url):
    """Translate model-page and version links into a verified downloadable file."""
    from urllib.parse import parse_qs, urlsplit

    parsed = urlsplit(url)
    if parsed.scheme != "https" or parsed.netloc.lower() not in ("civitai.com", "civitai.red"):
        return None
    page = re.fullmatch(r"/models/(\d+)(?:/[^/]+)?/?", parsed.path, re.ASCII)
    direct = re.fullmatch(r"/api/download/models/(\d+)/?", parsed.path, re.ASCII)
    if not page and not direct:
        return None
    params = parse_qs(parsed.query)
    version_id = direct[1] if direct else (params.get("modelVersionId") or [""])[0]
    if version_id and not re.fullmatch(r"[0-9]+", version_id):
        raise ValueError("Invalid Civitai model version.")
    endpoint = "https://civitai.com/api/v1/"
    item = _get_json(endpoint + f"models/{page[1]}", {}) if page else {}
    if page:
        versions = item.get("modelVersions") or []
        if version_id:
            versions = [v for v in versions if str(v.get("id")) == version_id]
    else:
        version = _get_json(endpoint + f"model-versions/{version_id}", {})
        item = version.get("model") or {}
        versions = [version]
    kind = str(item.get("type") or "").casefold().replace(" ", "")
    folder = {
        "lora": "loras",
        "locon": "loras",
        "checkpoint": "checkpoints",
        "workflow": "workflows",
        "workflows": "workflows",
        "comfyuiworkflow": "workflows",
    }.get(kind)
    category = {"loras": "LoRAs", "workflows": "Workflows"}.get(folder, "Image models")
    for version in versions:
        for file in sorted(
            (file for file in version.get("files") or [] if isinstance(file, dict)),
            key=lambda file: not file.get("primary"),
        ):
            if _civitai_weight(file, category):
                return {
                    "url": file["downloadUrl"],
                    "filename": safe_filename(file["name"]),
                    "sha256": file["hashes"]["SHA256"].lower(),
                    "folder": folder,
                    "base": version.get("baseModel"),
                }
    raise ValueError("This Civitai version has no verified model or workflow file RF can download.")


def made_for(family, wanted):
    """Whether a file of this family is for the model class ``wanted`` ("media:..." and
    None: any)."""
    if not wanted or wanted.startswith("media:"):
        return True
    return wanted in (family, _SAME_CLASS.get(family))


def listed_classes(cache_dir=None):
    """The model classes Civitai has a base model for."""
    families = {supported_family(name) for name in civitai_base_models(cache_dir)} - {None}
    return sorted(families | {_SAME_CLASS[f] for f in families if f in _SAME_CLASS})


def civitai_base_models(cache_dir=None):
    """Civitai's base-model names ("SDXL 1.0", "Anima"...), read from its enums once a
    day and kept on disk; [] when never read."""
    path = Path(cache_dir or ".") / "popular-models" / "civitai-base-models.json"
    saved = _saved(path)
    if saved and (offline() or _fresh(saved, time.time())):
        return saved["entries"]
    if offline():
        return []
    try:
        names = list(_get_json("https://civitai.com/api/v1/enums", {}).get("BaseModel") or [])
    except Exception:
        return saved["entries"] if saved else []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(time=time.time(), entries=names)), encoding="utf-8")
    return names


def base_models_for(model_class, cache_dir=None):
    """Civitai's base-model names that are this ComfyUI model class, or, for
    "media:<medium>", every base model whose class makes that medium."""
    if str(model_class).startswith("media:"):
        from ruinedfooocus.features.models.model_media import class_media

        medium = model_class.split(":", 1)[1]
        return [
            name
            for name in civitai_base_models(cache_dir)
            if (family := supported_family(name)) and class_media(family) == medium
        ]
    return [
        name
        for name in civitai_base_models(cache_dir)
        if made_for(supported_family(name), model_class)
    ]


def query(source, category, sort, period, *, include_mature=False, bases=(), text=""):
    """One request to a public listing; returns its raw item list."""
    if source == "Civitai":
        params = dict(
            types=list(_CIVITAI_TYPES[category]),
            sort=SORTS[source][sort],
            period=PERIODS[period],
            limit=LIST_LIMIT,
            nsfw="true" if include_mature else "false",
        )
        if bases:
            params["baseModels"] = list(bases)
        if text:
            # A period would leave out most of what the words find.
            params.update(query=text, period=PERIODS["All time"])
        data = _get_json("https://civitai.com/api/v1/models", params)
        return data.get("items") if isinstance(data, dict) else []
    return _get_json(
        "https://huggingface.co/api/models",
        dict(
            filter="gguf",
            pipeline_tag="text-generation",
            sort=SORTS[source][sort],
            direction=-1,
            limit=60,
            cardData="true",
        ),
    )


def _cache_file(cache_dir, source, category, sort, period, include_mature, base=None):
    key = [source, category, sort, period, bool(include_mature)] + ([base] if base else [])
    name = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
    return Path(cache_dir) / "popular-models" / f"{name}.json"


def thumbnail_path(entry, cache_dir):
    """Where an entry's cached thumbnail is kept; the file may not exist yet."""
    url = entry.get("image")
    if entry.get("source") == "ComfyUI" and entry.get("template"):
        key = f"comfy-template:{entry['template']}"
    elif isinstance(url, str) and url:
        key = url
    elif (
        entry.get("source") == "Hugging Face"
        and isinstance(entry.get("repository"), str)
        and entry["repository"]
    ):
        key = f"hf-repo:{entry['repository']}"
    else:
        return None
    name = hashlib.sha256(key.encode()).hexdigest()[:24] + ".jpeg"
    # Publisher artwork lives in the cache folder that the server already exposes
    # directly so thumbnails never need extra copies on refresh.
    return Path(cache_dir) / "catalogue-previews" / "popular" / name


def _resolve_popular_artwork_urls(entry):
    url = entry.get("image")
    if isinstance(url, str) and url:
        return [url]
    repo = entry.get("repository")
    if entry.get("source") != "Hugging Face" or not isinstance(repo, str) or not repo:
        return []
    from ruinedfooocus.features.models import model_sources
    from ruinedfooocus.features.models.catalogue_previews import _preview_rank

    manifest = model_sources.huggingface_manifest(repo, offline=offline())
    if not isinstance(manifest, dict):
        return []
    revision = manifest.get("sha") or "main"
    return model_sources.extract_hf_artwork_urls(
        manifest, repo, revision, offline=offline(), rank=_preview_rank
    )[:3]


def fetch_artwork_batches(entries, cache_dir, fetch_image=None, *, batch_size=6, max_wait=0.2):
    """Stream newly cached `(entry, target)` batches over pooled keep-alive sockets."""
    from ruinedfooocus.features.models.model_previews import write_preview

    fetch = fetch_image or _read_image
    missing = [
        (entry, target)
        for entry in entries
        if (target := thumbnail_path(entry, cache_dir)) is not None and not target.is_file()
    ]
    if offline():
        # Template thumbnails are installed files; publisher artwork needs a connection.
        missing = [item for item in missing if item[0].get("source") == "ComfyUI"]
    if not missing:
        return

    def one(item):
        entry, target = item
        try:
            if entry.get("source") == "ComfyUI":
                from ruinedfooocus.features.models import comfy_template_catalogue

                local = comfy_template_catalogue.thumbnail(entry["template"])
                if local is None:
                    return None
                target.parent.mkdir(parents=True, exist_ok=True)
                write_preview(local.read_bytes(), target)
                return entry, target
            urls = _resolve_popular_artwork_urls(entry)
            for url in urls:
                try:
                    body = fetch(url)
                    if not body or len(body) > MAX_THUMBNAIL_BYTES:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    write_preview(body, target)
                    return entry, target
                except Exception:
                    continue
            return None
        except Exception:  # One missing picture leaves that card on its placeholder.
            return None

    step = max(1, int(batch_size or 1))
    pending_batch = []
    last_flush = time.monotonic()
    with ThreadPoolExecutor(max_workers=24, thread_name_prefix="popular-artwork") as pool:
        futures = [pool.submit(one, item) for item in missing]
        for future in as_completed(futures):
            try:
                saved = future.result()
                if saved is not None:
                    pending_batch.append(saved)
                    now = time.monotonic()
                    if len(pending_batch) >= step or (max_wait and now - last_flush >= max_wait):
                        yield pending_batch
                        pending_batch = []
                        last_flush = now
            except Exception:
                continue
    if pending_batch:
        yield pending_batch


def fetch_artwork_iter(entries, cache_dir, fetch_image=None, *, batch_size=4):
    """Stream cumulative arrival counts in small batches."""
    arrived = 0
    for batch in fetch_artwork_batches(
        entries, cache_dir, fetch_image=fetch_image, batch_size=batch_size, max_wait=0
    ):
        arrived += len(batch)
        yield arrived


def fetch_artwork(entries, cache_dir, fetch_image=None):
    """Download the thumbnails that are not cached yet. Returns how many arrived."""
    arrived = 0
    for count in fetch_artwork_iter(entries, cache_dir, fetch_image=fetch_image):
        arrived = count
    return arrived


def _read_image(url):
    with _http_session().get(url, timeout=(6, 15), stream=True) as response:
        response.raise_for_status()
        body = io.BytesIO()
        for chunk in response.iter_content(64 * 1024):
            body.write(chunk)
            if body.tell() > MAX_THUMBNAIL_BYTES:
                return None
        return body.getvalue()


def _check_selection(source, category, sort, period):
    if (
        source not in SOURCES
        or category not in CATEGORIES[source]
        or sort not in SORTS[source]
        or period not in PERIODS
    ):
        raise ValueError("Choose a listed source, category, sort order and period.")


def _saved(path):
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(saved, dict) and isinstance(saved.get("entries"), list):
            return saved
    except (OSError, ValueError):
        pass
    return None


def _fresh(saved, now):
    age = now - saved["time"] if saved and isinstance(saved.get("time"), (int, float)) else None
    return age is not None and 0 <= age < MAX_AGE_SECONDS


def load(
    source,
    category,
    sort,
    period="This month",
    *,
    cache_dir,
    include_mature=False,
    force=False,
    is_offline=None,
    fetch_items=None,
    now=None,
    base=None,
    text="",
):
    """The list for one selection: fresh when possible, otherwise the last good one.

    ``base`` (a ComfyUI model class) lists only what is made for that model. ``text``
    searches the whole site, over all time, in the chosen order (Civitai, online).

    Returns `entries`, `fetched` (UTC text or None), `stale` and `error`. Artwork
    is fetched separately by `fetch_artwork`, so a list never waits for pictures.
    """
    _check_selection(source, category, sort, period)
    if source == "ComfyUI":
        return _templates(category, sort)
    now = time.time() if now is None else now
    if text and source == "Civitai" and not (offline if is_offline is None else is_offline)():
        return _search(text, category, sort, include_mature, base, cache_dir, now)
    path = _cache_file(cache_dir, source, category, sort, period, include_mature, base)
    saved = _saved(path)
    blocked = (offline if is_offline is None else is_offline)()
    if (
        saved
        and not force
        and _fresh(saved, now)
        # Lists saved before paid files were marked are fetched again.
        and (source != "Civitai" or all("paid" in e for e in saved.get("entries") or []))
    ):
        return dict(entries=saved["entries"], fetched=saved.get("fetched"), stale=False, error="")
    if blocked:
        return dict(
            entries=saved["entries"] if saved else [],
            fetched=saved.get("fetched") if saved else None,
            stale=bool(saved),
            error="Offline mode: popular lists need a connection.",
        )
    with _locks_guard:
        lock = _locks.setdefault(str(path), threading.Lock())
    try:
        with lock:
            # Two controls can ask for the same list at once; the second reuses
            # what the first has just saved instead of asking the site again.
            other = _saved(path)
            if other and other.get("time") != (saved or {}).get("time") and _fresh(other, now):
                return dict(
                    entries=other["entries"], fetched=other.get("fetched"), stale=False, error=""
                )
            items = (
                fetch_items(source, category, sort, period)
                if fetch_items is not None
                else query(
                    source,
                    category,
                    sort,
                    period,
                    include_mature=include_mature,
                    bases=base_models_for(base, cache_dir) if base else (),
                )
            )
            entries = (
                parse_civitai(items, category, include_mature=include_mature, wanted=base)
                if source == "Civitai"
                else parse_huggingface(items)
            )
            fetched = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(dict(time=now, fetched=fetched, entries=entries)), encoding="utf-8"
            )
            os.replace(temporary, path)
            return dict(entries=entries, fetched=fetched, stale=False, error="")
    except Exception as error:  # A listing outage must not break the page.
        return dict(
            entries=saved["entries"] if saved else [],
            fetched=saved.get("fetched") if saved else None,
            stale=bool(saved),
            error=f"The {source} list could not be refreshed: {str(error)[:160]}",
        )


def _search(text, category, sort, include_mature, base, cache_dir, now):
    """What Civitai finds for these words."""
    key = (text.casefold(), category, sort, bool(include_mature), base)
    asked, entries = _searches.get(key, (0, None))
    if entries is None or not 0 <= now - asked < 600:
        try:
            items = query(
                "Civitai",
                category,
                sort,
                "All time",
                include_mature=include_mature,
                bases=base_models_for(base, cache_dir) if base else (),
                text=text,
            )
        except Exception as error:
            message = f"Civitai could not be searched: {str(error)[:160]}"
            return dict(entries=[], fetched=None, stale=False, error=message)
        entries = parse_civitai(items, category, include_mature=include_mature, wanted=base)
        # Civitai mixes in what only mentions the words: named so first, each in the order
        # that was asked for.
        words = text.casefold().split()
        by = {"Most downloaded": "downloads", "Highest rated": "likes", "Newest": "published"}[sort]
        entries.sort(
            key=lambda entry: (
                all(word in str(entry.get("name")).casefold() for word in words),
                bool(entry.get(by)),
                entry.get(by) or 0,
            ),
            reverse=True,
        )
        while len(_searches) >= 20:
            _searches.pop(next(iter(_searches)), None)
        _searches[key] = (now, entries)
    fetched = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return dict(entries=entries, fetched=fetched, stale=False, error="")


def _templates(category, sort):
    """ComfyUI's installed templates: read from disk each time, never cached or stale."""
    from ruinedfooocus.features.models import comfy_template_catalogue

    rows = comfy_template_catalogue.entries(category, sort)
    error = "" if rows else "ComfyUI's template data is not installed."
    return dict(entries=rows, fetched="installed templates", stale=False, error=error)


def listed_size(entry):
    raw = entry.get("bytes")
    return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else None


def verification_size(entry):
    # Civitai reports a rounded size; verify its published SHA-256 instead.
    if entry.get("source") == "Civitai" and entry.get("sha256"):
        return None
    return listed_size(entry)


def different_file(entry, path):
    """Same name is not the same model: a clearly different size is another file."""
    listed = listed_size(entry)
    return listed is not None and abs(Path(path).stat().st_size - listed) > 1024


def installed_path(entry, manager):
    """Where an entry's file is, or would be, in the model folders: an installed copy
    in any of them, else the folder of its media (by its base model or family)."""
    from ruinedfooocus.features.models.model_media import class_media, family_media

    name = safe_filename(entry.get("file", ""))
    if not name:
        return None
    if entry["category"] == "Chat models":
        root = manager.model_paths["llm_path"]
        root = root[0] if isinstance(root, (list, tuple)) else root
        return Path(root) / name
    folders = CIVITAI_FOLDERS.get(entry["category"], ("loras",))
    for folder in folders:
        for root in manager.get_model_folders(folder):
            if (Path(root) / name).is_file():
                return Path(root) / name
    # ComfyUI's templates say what a model class makes (MiniMax H3 -> video); names
    # are the fallback for a family ComfyUI does not know.
    media = class_media(entry.get("family")) or family_media(
        entry.get("base"), entry.get("family"), entry.get("name")
    )
    return Path(manager.download_destination(folders[0], name, media=media))


def resolve_file(entry, *, manifest=None):
    """Fill in the file of a Hugging Face entry from its repository manifest."""
    if entry.get("file") and entry.get("sha256") and entry.get("url"):
        return entry
    if entry.get("source") != "Hugging Face":
        raise ValueError("This entry has no downloadable file.")
    if manifest is None:
        from ruinedfooocus.features.models.model_sources import huggingface_manifest

        manifest = huggingface_manifest(entry["repository"], offline=offline())
    chosen = choose_chat_file(manifest, chat_memory())
    if chosen is None:
        raise ValueError(
            "This repository has no single GGUF file in a common quantization and usable size."
        )
    revision = manifest["sha"]
    return dict(
        entry,
        **chosen,
        url=f"https://huggingface.co/{entry['repository']}/resolve/{revision}/{chosen['file']}",
    )


def start_download(entry, manager, *, progress=None, service=None):
    """Queue one entry for its model folder; the publisher's SHA256 is verified.

    Returns the destination and a subscription, which is None when the file exists.
    """
    from ruinedfooocus.core.preparation import PreparationRequest, preparation_service

    if offline():
        raise ValueError("Offline mode: downloads need a connection.")
    entry = resolve_file(entry)
    destination = installed_path(entry, manager)
    if destination is None:
        raise ValueError("This entry has no usable file name.")
    if destination.exists():
        if different_file(entry, destination):
            raise ValueError(
                f"A different file named {destination.name} is already in the model folder. "
                "Rename or remove it to download this model."
            )
        return destination, None
    destination.parent.mkdir(parents=True, exist_ok=True)
    service = preparation_service if service is None else service
    # Civitai lists sizes rounded to kilobytes; its SHA256 checks the file instead.
    expected_size = verification_size(entry)
    return destination, service.submit(
        PreparationRequest(
            entry["url"],
            destination,
            expected_size=expected_size,
            sha256=entry["sha256"],
            model_root=destination.parent,
        ),
        progress=progress,
    )


def download(entry, manager, *, progress=None, check_cancelled=None, service=None):
    """Download one entry and wait for it."""
    destination, subscription = start_download(entry, manager, progress=progress, service=service)
    if subscription is None:
        return destination
    while True:
        if check_cancelled is not None:
            check_cancelled()
        try:
            subscription.result(timeout=0.3)
            return destination
        except TimeoutError:
            if subscription.done():
                raise


# ComfyUI classes of listed Civitai files, read from each file's header and
# cached by SHA-256: {"class": "SDXL"} or {"error": "login"|"unreadable"}.
_CLASS_LOCK = threading.Lock()


def _class_cache_file(cache_dir):
    return Path(cache_dir) / "civitai-classes.json"


def file_classes(cache_dir):
    try:
        data = json.loads(_class_cache_file(cache_dir).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def classify_files(entries, cache_dir, *, workers=4):
    """Read each unknown listed file's header and store its ComfyUI class."""
    import requests

    from ruinedfooocus.backends.comfy.template_classes import classify, remote_header

    from ruinedfooocus.core import secrets

    authenticated = bool(secrets.get(secrets.CIVITAI))
    known = file_classes(cache_dir)
    todo = [
        e
        for e in entries
        if e.get("sha256")
        and e.get("category") != "LoRAs"
        and (
            e["sha256"] not in known or (authenticated and known[e["sha256"]] == {"error": "login"})
        )
        and str(e.get("file", "")).endswith(".safetensors")
    ]

    def one(entry):
        try:
            found = classify(remote_header(entry["url"], timeout=20))
            return entry["sha256"], {"class": found} if found else {"error": "unreadable"}
        except requests.HTTPError as error:
            status = getattr(error.response, "status_code", None)
            if status in (401, 403):
                return entry["sha256"], {"error": "login", "checked_with_key": authenticated}
            return entry["sha256"], {"error": "unreadable"}
        except Exception:
            return entry["sha256"], None  # Network trouble: try again next time.

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = [r for r in pool.map(one, todo) if r[1] is not None]
    if results:
        with _CLASS_LOCK:
            current = file_classes(cache_dir) | dict(results)
            path = _class_cache_file(cache_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(current, indent=1), encoding="utf-8")
    return len(results)


def apply_file_classes(entries, cache_dir):
    """Entries with their file's ComfyUI class. Files whose class has no ComfyUI image
    workflow are left out; files that need a Civitai login are marked. Returns
    (entries, hidden)."""
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.core import secrets

    known = file_classes(cache_dir)
    authenticated = bool(secrets.get(secrets.CIVITAI))
    runnable = {row.get("class") for row in template_classes.load().values()}
    kept, hidden = [], 0
    for entry in entries:
        if entry.get("category") == "LoRAs":
            kept.append(entry)
            continue
        found = known.get(entry.get("sha256") or "")
        if found and found.get("error") == "login" and not authenticated:
            entry = entry | {"needs_login": True}
        if found and found.get("class"):
            if found["class"] not in runnable:
                hidden += 1
                continue
            entry = entry | {"family": found["class"], "family_source": "file"}
        kept.append(entry)
    return kept, hidden


def forget_login_results(cache_dir):
    """Drop cached "needs a login" results so the files are checked again."""
    with _CLASS_LOCK:
        known = file_classes(cache_dir)
        kept = {k: v for k, v in known.items() if v.get("error") != "login"}
        if kept != known:
            _class_cache_file(cache_dir).write_text(json.dumps(kept, indent=1), encoding="utf-8")
