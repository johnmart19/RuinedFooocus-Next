"""The ComfyUI model class each official template runs, from ComfyUI's own data.

For every open-source image template, the safetensors header of the file in its main
model loader (UNETLoader or CheckpointLoaderSimple) is read with an HTTP range request
(no weights) and classified by ComfyUI's own detector (`model_detection` ->
`supported_models`). Templates are then chosen by the class of the user's installed
file, so a new ComfyUI model needs no RF code or name table.

The result is generated data for one template-data version and ComfyUI revision:
`resources/comfy_template_classes.json` is bundled for the pinned versions, and after
an update a regenerated copy is written to the cache (`regenerate`).
"""

from __future__ import annotations

from functools import lru_cache
import importlib.metadata
import json
from pathlib import Path
import re
import struct
import sys
import threading

# ImageOnlyCheckpointLoader: Hunyuan3D 2.1 and Stable Video Diffusion load through it.
MODEL_LOADERS = ("UNETLoader", "CheckpointLoaderSimple", "ImageOnlyCheckpointLoader")
# Raised when RF changes which templates it maps, so the map is rebuilt.
# 7: a helper model (SAM, Lotus depth, super-resolution) is not a template's own model.
RULES = 7
MAX_HEADER = 64 * 1024 * 1024


def versions() -> dict:
    """The template data and ComfyUI revision this map belongs to."""
    from ruinedfooocus.packaging import native_sources

    try:
        templates = importlib.metadata.version("comfyui-workflow-templates-json")
    except importlib.metadata.PackageNotFoundError:
        templates = None
    comfy = None
    try:
        rows = native_sources.status().get("repos", [])
        comfy = next((row["current"] for row in rows if row["name"] == "ComfyUI"), None)
    except Exception:  # Status reads git state; an unusual checkout only loses the label.
        comfy = None
    if comfy is None:
        # Before bootstrap registers the repositories (tools, tests): the checkout itself.
        try:
            from ruinedfooocus.packaging.launch_util import repo_dir

            comfy = native_sources._head(Path(repo_dir("ComfyUI")))
        except Exception:
            comfy = None
    return {"templates": templates, "comfy": comfy, "rules": RULES}


def local_template(template) -> bool:
    """A workflow that runs on this PC: not a cloud API workflow. Many local
    templates carry no openSource field, so only an explicit False excludes one."""
    return template.get("openSource") is not False and "API" not in (template.get("tags") or [])


# Models that prepare or finish a result: they cut out, estimate depth or enlarge.
HELPERS = re.compile(r"(?:^|[._-])(?:sam\d|lotus|rt_detr|sr)(?:[._-]|$)", re.I)


def model_file(document) -> dict | None:
    """The file in a template's main model loader, from its `models` property. A helper
    model counts only when the template loads no other."""
    helper = None
    nodes = list(document.get("nodes", []))
    for subgraph in document.get("definitions", {}).get("subgraphs", []):
        nodes.extend(subgraph.get("nodes", []))
    for node in nodes:
        if node.get("type") not in MODEL_LOADERS:
            continue
        for item in node.get("properties", {}).get("models") or []:
            name, url = item.get("name"), item.get("url")
            if isinstance(name, str) and isinstance(url, str) and name.endswith(".safetensors"):
                found = {"name": name, "url": url.split("?", 1)[0], "loader": node["type"]}
                if not HELPERS.search(name):
                    return found
                helper = helper or found
    return helper


def remote_header(url: str, *, session=None, timeout=30) -> dict:
    """The safetensors header of a remote file: two range requests, never weights."""
    from urllib.parse import urlparse

    import requests
    from huggingface_hub.utils import build_hf_headers

    session = session or requests
    # Hugging Face headers can carry the user's HF token: never send them elsewhere.
    host = (urlparse(url).hostname or "").lower()
    hf = host == "huggingface.co" or host.endswith(".huggingface.co")
    if hf:
        from ruinedfooocus.core import secrets

        saved_token = secrets.get(secrets.HUGGINGFACE) or None
        headers = build_hf_headers(token=saved_token)
    else:
        from ruinedfooocus.core.secrets import auth_headers

        headers = auth_headers(url)  # Civitai's key, only for civitai.com

    def read_range(start, length):
        end = start + length - 1
        with session.get(
            url,
            headers={**headers, "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"},
            timeout=timeout,
            stream=True,
        ) as response:
            response.raise_for_status()
            if response.status_code != 206 or not response.headers.get(
                "Content-Range", ""
            ).startswith(f"bytes {start}-{end}/"):
                raise ValueError("The download host did not serve the requested header range")
            body = response.raw.read(length)
            if len(body) != length:
                raise ValueError("Incomplete safetensors header range")
            return body

    size = struct.unpack("<Q", read_range(0, 8))[0]
    if not 0 < size <= MAX_HEADER:
        raise ValueError(f"Implausible safetensors header size {size}")
    return json.loads(read_range(8, size))


def classify(header: dict) -> str | None:
    """ComfyUI's supported-model class for a header (ComfyUI must be importable)."""
    from ruinedfooocus.features.models.model_architecture import inspect_tensor_model

    result = inspect_tensor_model(header, include_config=True)
    return (result or {}).get("native_class")


def _out_of_reach(error) -> bool:
    """A lost connection or a busy host: the same file can be read another time."""
    import requests
    import urllib3

    if isinstance(error, requests.HTTPError):
        status = getattr(error.response, "status_code", 0)
        return status == 429 or status >= 500
    return isinstance(
        error, requests.ConnectionError | requests.Timeout | urllib3.exceptions.HTTPError
    )


def generate(
    templates_root: Path, *, fetch=remote_header, classify=classify, log=print, missed=None
) -> dict:
    """{template id: {"class", "file"}} for every open-source image and audio template.
    ``missed`` collects the templates whose file was out of reach (no connection)."""
    index = json.loads((Path(templates_root) / "index.json").read_text(encoding="utf-8"))
    rows, headers, labels, unread, unreachable = {}, {}, {}, [], set()
    for group in index:
        for template in group.get("templates") or []:
            name = template.get("name")
            if template.get("mediaType") not in ("image", "audio") or not local_template(template):
                continue
            try:
                document = json.loads((Path(templates_root) / f"{name}.json").read_text("utf-8"))
            except (OSError, ValueError):
                continue
            item = model_file(document)
            if item is None:
                continue
            labels[name] = tuple(template.get("models") or ())
            if item["url"] not in headers:
                try:
                    headers[item["url"]] = classify(fetch(item["url"]))
                except Exception as error:  # A gated or moved file leaves only its template out.
                    log(f"Template classes: {name}: {type(error).__name__}: {str(error)[:120]}")
                    headers[item["url"]] = False
                    if _out_of_reach(error):
                        unreachable.add(item["url"])
            if headers[item["url"]]:
                rows[name] = {"class": headers[item["url"]], "file": item["name"]}
            elif item["url"] in unreachable:
                if missed is not None:
                    missed.append((name, item["name"]))
            elif headers[item["url"]] is False:
                unread.append((name, item["name"]))
    # A gated file's header can't be read without accepting its licence; its template
    # takes the class every readable template with the same ComfyUI model labels has.
    for name, file in unread:
        peers = {
            row["class"]
            for other, row in rows.items()
            if labels[name] and labels.get(other) == labels[name]
        }
        if len(peers) == 1:
            rows[name] = {"class": peers.pop(), "file": file}
    return rows


def bundled_path() -> Path:
    from ruinedfooocus.core.paths import resource_path

    return Path(resource_path("comfy_template_classes.json"))


def cache_path(current: dict) -> Path:
    from ruinedfooocus.core.paths import data_path

    key = (
        f"{current.get('templates')}-{str(current.get('comfy') or '')[:12]}-r{current.get('rules')}"
    )
    return Path(data_path("cache", "native-snapshots")) / f"template-classes-{key}.json"


def _with_own(rows: dict) -> dict:
    """The map with RF's own templates as this RF ships them. A map kept from an earlier RF
    did not know a new one: its model ran another workflow, without what the page had set."""
    try:
        bundled = json.loads(bundled_path().read_text(encoding="utf-8")).get("templates", {})
    except (OSError, ValueError):
        return rows
    own = {name: row for name, row in bundled.items() if name.startswith("rf_")}
    return {**{name: row for name, row in rows.items() if not name.startswith("rf_")}, **own}


@lru_cache(maxsize=1)
def _loaded() -> tuple[dict, str]:
    rows, freshness = _kept_map()
    return _with_own(rows), freshness


def _kept_map() -> tuple[dict, str]:
    """(map, freshness): "current" for the installed versions, "comfy" when only the
    ComfyUI revision differs or some files were out of reach, "stale" for an earlier
    template version, "missing"."""
    current = versions()
    paths = [cache_path(current), bundled_path()]
    folder = cache_path(current).parent
    if folder.is_dir():
        earlier = sorted(
            folder.glob("template-classes-*.json"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        paths += [path for path in earlier if path not in paths]
    best = None
    for path in paths:
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found = document.get("versions", {})
        rows = document.get("templates", {})
        if not rows:
            continue
        if found.get("templates") == current.get("templates") and found.get("rules") == current.get(
            "rules"
        ):
            if not document.get("incomplete") and (
                current.get("comfy") in (None, found.get("comfy"))
            ):
                return rows, "current"
            if best is None or best[1] == "stale":
                best = (rows, "comfy")
        elif best is None:
            # An earlier map keeps models on their templates until the rebuild;
            # templates it lists that ComfyUI no longer ships are simply not found.
            best = (rows, "stale")
    return best or ({}, "missing")


def load() -> dict:
    """{template id: {"class", "file"}} for the installed versions, else the closest
    earlier map; {} when none exists."""
    return _loaded()[0]


def freshness() -> str:
    return _loaded()[1]


load.cache_clear = _loaded.cache_clear


def generate_all(templates_root: Path | None, **options) -> dict:
    """The official templates' rows, then RF's own templates' (`rf_` ids) rows."""
    from ruinedfooocus.backends.comfy.workflow_templates import RF_PREFIX, rf_templates_root

    rows = generate(templates_root, **options) if templates_root is not None else {}
    own = rf_templates_root()
    if own is not None:
        for name, row in generate(own, **options).items():
            if name.startswith(RF_PREFIX) and name not in rows:
                rows[name] = row
    return rows


def regenerate(templates_root: Path, destination: Path | None = None, **options) -> Path:
    """Write the map for the installed versions (after a ComfyUI or template update)."""
    current = versions()
    earlier, missed = load(), []
    rows = generate_all(templates_root, missed=missed, **options)
    for name, file in missed:
        if (earlier.get(name) or {}).get("file") == file:
            rows[name] = earlier[name]
    destination = destination or cache_path(current)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {"schema_version": 1, "versions": current, "templates": dict(sorted(rows.items()))}
    if missed:
        payload["incomplete"] = True  # Built again at the next start.
    temporary = destination.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    load.cache_clear()
    if templates := sys.modules.get("ruinedfooocus.features.generation.comfy_templates"):
        templates.forget_classes()
    return destination


_refresh = {"started": False}
_refresh_lock = threading.Lock()


def ensure_current(*, offline=None, start=threading.Thread):
    """After a ComfyUI or template-data update, rebuild the map once in the background
    (online). Until then the closest earlier map stays in use."""
    if freshness() == "current":
        return False
    import importlib.util

    # Classifying needs ComfyUI's own model detection. Where ComfyUI is not on the
    # path (tests, tools), a rebuild would only fail on every template, after
    # fetching their headers: the closest earlier map stays in use instead.
    if importlib.util.find_spec("comfy") is None:
        return False
    if offline is None:
        from ruinedfooocus.app.arguments import args

        offline = bool(getattr(args, "offline", False))
    with _refresh_lock:
        if offline or _refresh["started"]:
            return False
        _refresh["started"] = True

    def run():
        from ruinedfooocus.backends.comfy.workflow_templates import templates_root

        try:
            print(
                f"Template classes: rebuilt for this template data: {regenerate(templates_root())}",
                flush=True,
            )
        except Exception as error:  # The earlier map stays until the next start.
            print(
                f"Template classes: could not rebuild ({type(error).__name__}: {error})", flush=True
            )

    start(target=run, name="template-classes", daemon=True).start()
    return True


def templates_for(native_class: str) -> list[str]:
    """The class's templates. RF's own templates count only while ComfyUI ships none for the
    class, or for a model file that no official template loads (SDForcer's is a Trellis2)."""
    from ruinedfooocus.backends.comfy.workflow_templates import RF_PREFIX

    ensure_current()
    rows = load()
    found = sorted(name for name, row in rows.items() if row.get("class") == native_class)
    official = [name for name in found if not name.startswith(RF_PREFIX)]
    if not official:
        return found
    served = {rows[name].get("file") for name in official}
    return [name for name in found if name in official or rows[name].get("file") not in served]


def class_for_file(name: str) -> str | None:
    """The ComfyUI class of a model file a template loads, by its file name: what a
    model not downloaded yet (a new install's default) is, before its header exists."""
    wanted = Path(str(name)).name.lower()
    for row in load().values():
        if str(row.get("file") or "").lower() == wanted and row.get("class"):
            return row["class"]
    return None


def template_for_file(name: str) -> str | None:
    """The template that ships a model file, by file name: official before RF's own, then
    the most used (MiniMax H3's video model also draws pictures in one workflow)."""
    from ruinedfooocus.features.generation.comfy_templates import template_index

    wanted = Path(str(name)).name.lower()
    found = sorted(
        template for template, row in load().items() if str(row.get("file") or "").lower() == wanted
    )
    official = [template for template in found if not template.startswith("rf_")]
    index = template_index() if len(found) > 1 else {}
    return min(
        official or found,
        key=lambda template: (-int((index.get(template) or {}).get("usage") or 0), template),
        default=None,
    )


def known_classes() -> frozenset[str]:
    """Every ComfyUI model class mapped to at least one template (official or RF's own)."""
    return frozenset(row["class"] for row in load().values() if row.get("class"))
