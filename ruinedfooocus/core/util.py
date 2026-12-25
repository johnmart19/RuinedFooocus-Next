import datetime
import random
import time
from pathlib import Path

from ruinedfooocus.app.state import path_manager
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


def _get_model_hashes(cache_path):
    from ruinedfooocus.features.models.model_identity import checkpoint_hashes

    hashes = {"AutoV1": "", "AutoV2": "", "SHA256": "", "CRC32": "", "BLAKE3": "", "AutoV3": ""}
    try:
        data = json.loads(cache_path.with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):  # Not looked up yet, or cut off.
        return hashes
    if isinstance(data, dict):
        hashes.update(checkpoint_hashes(data))
    return hashes


def get_checkpoint_hashes(model):
    from ruinedfooocus.core.model_cache import cache_file

    return _get_model_hashes(
        cache_file(path_manager.model_paths["cache_path"] / "checkpoints", model)
    )


def get_lora_hashes(model):
    from ruinedfooocus.core.model_cache import cache_file

    return _get_model_hashes(cache_file(path_manager.model_paths["cache_path"] / "loras", model))


def url_to_filename(url):
    import string

    keep = f"-_.() {string.ascii_letters}{string.digits}"
    url = url.replace(" ", "_")
    url = "".join(c for c in url if c in keep)
    return url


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
