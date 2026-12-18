"""Service keys the user saves (Civitai API key, Hugging Face token), kept apart from settings.json.

The file sits beside the profile's settings.json but is never exported with a
profile, written into image metadata or returned by the API. Each key is sent
only to its own service.
"""

import json
from pathlib import Path
from threading import Lock
from urllib.parse import urlparse

_LOCK = Lock()
CIVITAI = "civitai_api_key"
HUGGINGFACE = "huggingface_token"


def _path() -> Path:
    import ruinedfooocus.app.state as shared

    return Path(shared.settings.settings_path).parent / "secrets.json"


def _read() -> dict:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (AttributeError, OSError, ValueError):
        return {}


def get(name: str) -> str:
    value = _read().get(name)
    return value if isinstance(value, str) else ""


def put(name: str, value: str | None) -> None:
    """Save a key, or remove it when value is empty."""
    value = (value or "").strip()
    with _LOCK:
        data = _read()
        if value:
            data[name] = value
        else:
            data.pop(name, None)
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(".secrets.json.tmp")
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(path)


def _civitai_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == "civitai.com" or host.endswith(".civitai.com")


def _huggingface_host(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host == "huggingface.co" or host.endswith(".huggingface.co")


def auth_headers(url: str) -> dict:
    """Authorization for this URL's own service, or none. Requests drops it on a
    redirect to another host (Civitai and Hugging Face storage links)."""
    if urlparse(url).scheme != "https":
        return {}
    if _civitai_host(url):
        key = get(CIVITAI)
        if key:
            return {"Authorization": f"Bearer {key}"}
    if _huggingface_host(url):
        token = get(HUGGINGFACE)
        if token:
            return {"Authorization": f"Bearer {token}"}
    return {}
