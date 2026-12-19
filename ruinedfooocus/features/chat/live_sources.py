"""Chat model downloads follow the publisher's current file on Hugging Face.

RF's chat lists (``model_catalogue/llm*.json``) pin each file to a commit. A pin dies
when a publisher rewrites a repository, and an old pin keeps serving a file the
publisher has since replaced. So, when a chat file is about to be downloaded, RF
asks Hugging Face for the repository's current commit and the file's LFS size and
SHA-256, downloads that commit and verifies against that hash. Without a network
(offline mode, or Hugging Face unreachable) the last listing seen is used, then the
pinned link.

Each listing is cached for a day under ``<cache>/model-sources/huggingface`` with
the hashes each filename has had, so a file downloaded from an updated repository
is still recognized later, offline, as "the publisher's file under this name"
(``updated_source_artifact``): it keeps its reviewed model's sampling and thinking
profile, marked as an updated file rather than the reviewed bytes.
"""

import hashlib
import json
from pathlib import Path
import re
import threading
import time
from types import MappingProxyType
from urllib.parse import quote, unquote, urlparse

from ruinedfooocus.core.config_io import save_json

SCHEMA = 1
FRESH_SECONDS = 24 * 3600
RETRY_SECONDS = 600
HISTORY = 8
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_failures = {}
_lock = threading.Lock()


def parse_resolve_url(url):
    """(repository, revision, filename) of a huggingface.co resolve link, or None."""
    if not isinstance(url, str):
        return None
    parsed = urlparse(url)
    parts = parsed.path.strip("/").split("/")
    if (
        parsed.scheme != "https"
        or parsed.netloc.lower() not in ("huggingface.co", "huggingface.co:443")
        or parsed.query
        or parsed.fragment
        or len(parts) < 5
        or parts[2] != "resolve"
    ):
        return None
    repository = "/".join(parts[:2])
    filename = unquote("/".join(parts[4:]))
    if not _REPOSITORY.fullmatch(repository) or any(
        part in ("", ".", "..") for part in filename.split("/")
    ):
        return None
    return repository, unquote(parts[3]), filename


def _cache_dir(cache_dir=None):
    if cache_dir is not None:
        return Path(cache_dir)
    from ruinedfooocus.core.cache_contract import configured_cache_root

    return configured_cache_root() / "model-sources" / "huggingface"


def _record_path(repository, cache_dir=None):
    name = hashlib.sha256(repository.casefold().encode()).hexdigest()[:32]
    return _cache_dir(cache_dir) / f"{name}.json"


def _valid_entry(entry):
    return (
        isinstance(entry, dict)
        and type(entry.get("size")) is int
        and entry["size"] > 0
        and isinstance(entry.get("sha256"), str)
        and _SHA256.fullmatch(entry["sha256"]) is not None
    )


def read_record(repository, cache_dir=None):
    """The cached listing of a repository (any age), or {}; never touches the network."""
    try:
        target = _record_path(repository, cache_dir)
        if target.stat().st_size > 4 * 2**20:
            return {}
        value = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        return {}
    if not (
        isinstance(value, dict)
        and value.get("schema") == SCHEMA
        and isinstance(value.get("requested"), str)
        and value["requested"].casefold() == repository.casefold()
        and isinstance(value.get("repository"), str)
        and _REPOSITORY.fullmatch(value["repository"])
        and isinstance(value.get("commit"), str)
        and _COMMIT.fullmatch(value["commit"])
        and type(value.get("checked")) in (int, float)
        and isinstance(value.get("files"), dict)
        and isinstance(value.get("history"), dict)
    ):
        return {}
    value["files"] = {name: item for name, item in value["files"].items() if _valid_entry(item)}
    value["history"] = {
        name: [item for item in items if _valid_entry(item)][-HISTORY:]
        for name, items in value["history"].items()
        if isinstance(items, list)
    }
    return value


def _merge(repository, previous, listing, now):
    history = {name: list(items) for name, items in (previous.get("history") or {}).items()}
    for name, entry in listing["files"].items():
        seen = history.setdefault(name, [])
        if entry not in seen:
            seen.append(entry)
        history[name] = seen[-HISTORY:]
    return dict(
        schema=SCHEMA,
        requested=repository,
        repository=listing["repository"],
        commit=listing["commit"],
        checked=now,
        files=listing["files"],
        history=history,
    )


def repository_record(repository, *, offline=None, cache_dir=None, fetch=None):
    """The repository's current listing: a fresh cache, else Hugging Face, else the
    last listing seen (stale), else None. A failed lookup is not retried for ten
    minutes, so an unreachable Hub does not stall every preparation."""
    from ruinedfooocus.features.chat.sampling_sources import offline_mode

    if not _REPOSITORY.fullmatch(repository or ""):
        return None
    record = read_record(repository, cache_dir)
    now = time.time()
    if record and 0 <= now - record["checked"] < FRESH_SECONDS:
        return record
    key = (str(_cache_dir(cache_dir)), repository.casefold())
    with _lock:
        failed = _failures.get(key)
    if offline_mode(offline) or (failed is not None and time.monotonic() - failed < RETRY_SECONDS):
        return record or None
    if fetch is None:
        from ruinedfooocus.core.hub_download import repository_files as fetch
    try:
        listing = fetch(repository)
        if not (
            isinstance(listing, dict)
            and _REPOSITORY.fullmatch(str(listing.get("repository")))
            and _COMMIT.fullmatch(str(listing.get("commit")))
            and isinstance(listing.get("files"), dict)
        ):
            raise ValueError("Unexpected repository listing")
        listing["files"] = {
            name: {"size": item["size"], "sha256": item["sha256"]}
            for name, item in listing["files"].items()
            if _valid_entry(item)
        }
    except Exception as error:  # Transport, HTTP or format: keep the last listing seen.
        with _lock:
            _failures[key] = time.monotonic()
        if not record:
            print(f"[Chat] Hugging Face listing unavailable for {repository}: {error}")
        return record or None
    with _lock:
        _failures.pop(key, None)
    merged = _merge(repository, record, listing, now)
    try:
        save_json(_record_path(repository, cache_dir), merged)
    except OSError as error:
        print(f"[Chat] Could not cache the {repository} listing: {error}")
    return merged


def current_file(url, *, pinned_sha256=None, **options):
    """The publisher's current copy of a pinned chat file, or None.

    {"repository", "commit", "filename", "size", "sha256", "url"}. A file renamed
    upstream with unchanged bytes is found by its pinned SHA-256."""
    parsed = parse_resolve_url(url)
    if parsed is None:
        return None
    repository, _revision, filename = parsed
    record = repository_record(repository, **options)
    if not record:
        return None
    entry = record["files"].get(filename)
    if entry is None and pinned_sha256:
        renamed = [
            name
            for name, item in record["files"].items()
            if item["sha256"] == str(pinned_sha256).lower()
        ]
        if len(renamed) == 1:
            filename, entry = renamed[0], record["files"][renamed[0]]
    if entry is None:
        return None
    return dict(
        repository=record["repository"],
        commit=record["commit"],
        filename=filename,
        size=entry["size"],
        sha256=entry["sha256"],
        url=f"https://huggingface.co/{record['repository']}/resolve/{record['commit']}/"
        + quote(filename),
    )


def published_sizes(url, cache_dir=None):
    """Sizes the publisher has had under this link's filename (cached listings only)."""
    parsed = parse_resolve_url(url)
    if parsed is None:
        return set()
    record = read_record(parsed[0], cache_dir)
    return {item["size"] for item in (record.get("history") or {}).get(parsed[2], ())}


def published_identity(url, size, sha256, cache_dir=None):
    """Whether the publisher has published these exact bytes under this link's
    repository and filename, as recorded in the cached listings (no network)."""
    parsed = parse_resolve_url(url)
    if parsed is None or not isinstance(sha256, str):
        return False
    record = read_record(parsed[0], cache_dir)
    entry = {"size": size, "sha256": sha256.lower()}
    return entry in (record.get("history") or {}).get(parsed[2], ())


def follow_live_source(info, destination=None, **options):
    """A chat download entry that fetches and verifies the publisher's current file.

    ``info`` is a catalogue entry after registry annotation (url, size, sha256).
    A missing destination follows the live listing; an existing file keeps the
    pinned contract, or the recorded publisher file its size matches, so a file
    downloaded from an updated repository still verifies offline later. Anything
    unresolved keeps the pinned entry: SHA-256 verification is never dropped."""
    parsed = parse_resolve_url(info.get("url"))
    if parsed is None:
        return info
    cache_dir = options.get("cache_dir")
    try:
        if destination is not None and Path(destination).is_file():
            size = Path(destination).stat().st_size
            if info.get("size") in (None, size):
                return info
            record = read_record(parsed[0], cache_dir)
            matches = {
                item["sha256"]
                for item in (record.get("history") or {}).get(parsed[2], ())
                if item["size"] == size
            }
            if len(matches) != 1:
                return info
            return {**info, "size": size, "sha256": matches.pop()}
        live = current_file(info["url"], pinned_sha256=info.get("sha256"), **options)
    except OSError:
        return info
    if live is None:
        return info
    result = {**info, "url": live["url"], "size": live["size"], "sha256": live["sha256"]}
    result["live_source"] = {key: live[key] for key in ("repository", "commit", "filename")}
    if info.get("sha256") and info["sha256"].lower() != live["sha256"]:
        result["live_source"]["replaced_sha256"] = info["sha256"].lower()
        print(
            f"[Chat] {info.get('filename')}: the publisher has updated this file since RF pinned it."
        )
    return result


def updated_source_artifact(path, row, downloads, *, cache_dir=None):
    """A reviewed artifact's identity for the publisher's updated file of the same
    repository and filename, or None.

    ``row`` is the reviewed registry annotation whose pinned bytes this file does
    not match. The local bytes must be ones Hugging Face listed under that
    repository and filename (recorded when RF resolved it). The result keeps the
    reviewed model's profile and companions, carries the local size and SHA-256,
    and says it is an updated file, not the reviewed bytes."""
    from ruinedfooocus.core.paths import data_path
    from ruinedfooocus.features.models.model_identity import cached_file_sha256

    path = Path(path)
    if row is None or not row.get("artifact", {}).get("sha256"):
        return None
    key = row.get("catalogue_key")
    source = row["artifact"].get("pinned_url") or (downloads.get(key) or {}).get("url")
    size = path.stat().st_size
    if size not in published_sizes(source, cache_dir):
        return None  # Never hash a file the publisher has not listed at this size.
    checksum = cached_file_sha256(path, data_path("cache", "hashes")).lower()
    if checksum == row["artifact"]["sha256"].lower():
        return row
    if not published_identity(source, size, checksum, cache_dir):
        return None
    result = dict(row)
    result["artifact"] = MappingProxyType(
        {
            **dict(row["artifact"]),
            "bytes": size,
            "sha256": checksum,
            "hash_evidence": "publisher_hf_lfs_current",
            "reviewed_bytes": row["artifact"]["bytes"],
            "reviewed_sha256": row["artifact"]["sha256"],
        }
    )
    result["identity_evidence"] = "same_repository_filename_updated"
    return MappingProxyType(result)
