from ruinedfooocus.core.paths import asset_path
import datetime
import os
import random
import time
from pathlib import Path

from typing import Optional
from urllib.parse import urlparse
from ruinedfooocus.app.state import path_manager, shared_cache
import json


def get_wildcard_files():
    from ruinedfooocus.features.prompting.wildcards import wildcard_files

    files = list(wildcard_files(path_manager.paths.get("path_wildcards")))

    onebutton = [
        "onebuttonprompt",
        "onebuttonsubject",
        "onebuttonhumanoid",
        "onebuttonmale",
        "onebuttonfemale",
        "onebuttonanimal",
        "onebuttonobject",
        "onebuttonlandscape",
        "onebuttonconcept",
        "onebuttonartist",
        "onebutton1girl",
        "onebutton1boy",
        "onebuttonfurry",
    ]
    both = files + onebutton
    return both


def generate_temp_filename(folder="./outputs/", extension="png"):
    current_time = datetime.datetime.now()
    date_string = current_time.strftime("%Y-%m-%d")
    time_string = current_time.strftime("%Y-%m-%d_%H-%M-%S")
    random_number = random.randint(1000, 9999)
    filename = f"{time_string}_{random_number}.{extension}"
    result = Path(folder) / date_string / filename
    return result.absolute()


def load_keywords(lora):
    from ruinedfooocus.core.model_cache import cache_file

    filename = cache_file(path_manager.model_paths["cache_path"] / "loras", lora).with_suffix(
        ".txt"
    )
    try:
        raw = filename.read_bytes()
    except FileNotFoundError:
        return " "
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        # Files from earlier versions used the system's code page.
        return raw.decode("mbcs" if os.name == "nt" else "latin-1", errors="replace")


def _get_model_hashes(cache_path, not_found=None):
    hashes = {"AutoV1": "", "AutoV2": "", "SHA256": "", "CRC32": "", "BLAKE3": "", "AutoV3": ""}
    filename = cache_path.with_suffix(".json")
    if Path(filename).is_file():
        try:
            with open(filename) as f:
                data = json.load(f)
        except (OSError, ValueError):
            print(f"ERROR: model {cache_path} is missing json-file")
            data = {}
        if "files" not in data:
            data = {"files": [{"hashes": {}}]}
        from ruinedfooocus.features.models.model_identity import checkpoint_hashes

        hashes.update(checkpoint_hashes(data))
        return hashes
    else:
        if not_found:
            return not_found
        else:
            return hashes


def get_checkpoint_hashes(model):
    from ruinedfooocus.core.model_cache import cache_file

    return _get_model_hashes(
        cache_file(path_manager.model_paths["cache_path"] / "checkpoints", model)
    )


def get_lora_hashes(model):
    from ruinedfooocus.core.model_cache import cache_file

    return _get_model_hashes(cache_file(path_manager.model_paths["cache_path"] / "loras", model))


def _get_model_thumbnail(cache_path, not_found=None):
    if not_found is None:
        not_found = str(asset_path("warning.png"))
    from ruinedfooocus.features.models.model_previews import is_warning, valid_preview

    cached = shared_cache.get(cache_path)
    if (
        cached is not None
        and Path(cached).is_file()
        and valid_preview(cached)
        and not is_warning(cached)
    ):
        return cached
    shared_cache.pop(cache_path, None)
    suffixes = [".gif", ".jpeg", ".jpg", ".png", ".webp"]
    for suffix in suffixes:
        filename = cache_path.with_suffix(suffix)
        if Path(filename).is_file() and valid_preview(filename) and not is_warning(filename):
            shared_cache[cache_path] = str(filename)
            return str(filename)
    return not_found


def get_checkpoint_thumbnail(model):
    from ruinedfooocus.core.model_cache import cache_file
    from ruinedfooocus.features.models.resource_cards import default_preview

    not_found = default_preview("Image model", path_manager.model_paths["cache_path"])

    return _get_model_thumbnail(
        cache_file(path_manager.model_paths["cache_path"] / "checkpoints", model),
        not_found=not_found,
    )


def get_lora_thumbnail(model):
    from ruinedfooocus.core.model_cache import cache_file

    return _get_model_thumbnail(cache_file(path_manager.model_paths["cache_path"] / "loras", model))


def url_to_filename(url):
    import string

    keep = "-_.() %s%s" % (string.ascii_letters, string.digits)
    url = url.replace(" ", "_")
    url = "".join(c for c in url if c in keep)
    return url


def load_file_from_url(
    url: str,
    *,
    model_dir: str,
    progress: bool = True,
    file_name: Optional[str] = None,
) -> str:
    """Download a file from `url` into `model_dir`, using the file present if possible.

    Routes transfers through ``preparation_service`` for atomic staging,
    single-flight deduplication, offline enforcement, and inventory sync.
    """
    target_dir = Path(model_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    if not file_name:
        parts = urlparse(url)
        file_name = Path(parts.path).name or Path(parts.path).stem

    for file in target_dir.glob("**/*"):
        if file.is_file() and file.name == file_name:
            return str(file)

    cached_file = target_dir / file_name
    if not cached_file.exists():
        from ruinedfooocus.features.models.ui_model_components import offline

        if offline():
            raise RuntimeError(
                f"Offline mode: cannot download {file_name}. Place it in {target_dir} or restart online."
            )
        from ruinedfooocus.core.preparation import PreparationRequest, preparation_service

        print(f'Downloading: "{url}" to {cached_file}\n')
        request = PreparationRequest(url, cached_file, model_root=target_dir)
        prepared = preparation_service.submit(request).result()
        return str(prepared)
    return str(cached_file)


class TimeIt:
    def __init__(self, text=""):
        self.text = text

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.end = time.time()
        self.interval = self.end - self.start
        print(f"\033[91mTime taken: {self.interval:0.2f} seconds {self.text}\033[0m")
