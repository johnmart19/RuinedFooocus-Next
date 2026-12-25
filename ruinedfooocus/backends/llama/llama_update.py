"""Managed and opt-in automatic updates for official llama.cpp prebuilt releases."""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit
import zipfile

import requests

from ruinedfooocus.backends.llama import llama_installer as installer
from ruinedfooocus.core.config_io import save_json
from ruinedfooocus.core.native_runtime_paths import native_runtime_root
from ruinedfooocus.core.preparation import damaged_download, flush_folder
from ruinedfooocus.packaging.install_lock import installation_lock, publish_runtime_directory
from ruinedfooocus.packaging.startup_options import skip_dependency_install


_RELEASES = "https://api.github.com/repos/ggml-org/llama.cpp/releases"
_DOWNLOAD = "https://github.com/ggml-org/llama.cpp/releases/download"
_ASSET_HOSTS = {"release-assets.githubusercontent.com", "objects.githubusercontent.com"}
MANAGED_BACKENDS = ("CPU", "Vulkan", "ROCm", "SYCL")
# Callers that do not pass the channel decision keep automatic installs off;
# llama_server follows the shared native update channel instead.
AUTO_UPDATE_DEFAULT = False
AUTO_UPDATE_CHECK_INTERVAL_SECONDS = 6 * 3600
# The reviewed Linux CUDA 12.8 cudart companion is 594 MB.
_MAX_ARCHIVE = 768 * 1024**2
_MAX_EXTRACTED = 2 * 1024**3
_MAX_FILES = 10_000
_CHUNK = 1024**2
_TAG = re.compile(r"b[1-9][0-9]{0,8}\Z")
_VERSION_BUILD = re.compile(
    r"version:\s*(?:b?([0-9]+)(?:\s+\([^)]*\))?"
    r"|[0-9]+\.[0-9]+\.[0-9]+[^\s]*\s+\(build\s+([0-9]+),\s+commit\s+[0-9a-f]+\))",
    re.I,
)


@dataclass(frozen=True)
class PrebuiltUpdate:
    backend: str
    tag: str
    name: str
    url: str
    sha256: str
    size: int
    prerelease: bool

    def archive(self):
        return {"name": self.name, "url": self.url, "sha256": self.sha256}


def resolve_backend(backend):
    """Resolve 'Auto' to the host's preferred managed backend."""
    if backend == "Auto":
        system, machine = platform.system(), platform.machine().lower()
        return installer.preferred_backend(system, machine)
    return backend


def _family(backend):
    system, machine = platform.system(), platform.machine().lower()
    backend = resolve_backend(backend)
    if (
        backend not in MANAGED_BACKENDS
        or system not in {"Windows", "Linux"}
        or machine not in {"amd64", "x86_64", "arm64", "aarch64"}
    ):
        raise RuntimeError(
            "Select CPU, Vulkan, ROCm, SYCL, or Auto on supported Windows/Linux hardware."
        )
    if os.environ.get("LLAMA_SERVER"):
        raise RuntimeError(
            "LLAMA_SERVER selects a custom binary. Managed updates apply to the packaged runtime."
        )
    return system, machine, backend


def _pointer(backend):
    system, machine, backend = _family(backend)
    return native_runtime_root("llama.cpp", "selected", f"{system}-{machine}-{backend}.json")


def _check_stamp(backend):
    system, machine, backend = _family(backend)
    return native_runtime_root(
        "llama.cpp", "selected", f"{system}-{machine}-{backend}.checked.json"
    )


def _package(backend, tag):
    system, machine, backend = _family(backend)
    return installer.package_name(system, machine, backend != "CPU", backend=backend, version=tag)


def _read_selected(backend):
    try:
        value = json.loads(_pointer(backend).read_text(encoding="utf-8"))
        tag = value.get("tag") if isinstance(value, dict) else None
        digest = value.get("sha256") if isinstance(value, dict) else None
        if (
            isinstance(tag, str)
            and _TAG.fullmatch(tag)
            # Preserve an explicit verified selection across an app pin update.
            and int(tag[1:]) >= 12110
            and isinstance(digest, str)
            and re.fullmatch(r"[0-9a-f]{64}", digest)
        ):
            return tag, digest
    except (OSError, ValueError):
        pass
    return installer.pinned_version(platform.system(), backend), None


def selected_build(backend, *, progress_callback=None, check_cancelled=None):
    """Return the verified, selected build for a new Chat process."""
    if os.environ.get("LLAMA_SERVER"):
        return installer.VERSION, None
    try:
        _, _, backend = _family(backend)
    except RuntimeError:
        return installer.VERSION, None
    installer._check(check_cancelled)
    try:
        tag, digest = _read_selected(backend)
        if digest:
            package = _package(backend, tag)
            directory = installer.package_directory(package, version=tag)
            executable = installer._install_server(
                directory,
                package,
                acquire=False,
                version=tag,
                backend=backend,
                **installer._callbacks(progress_callback, check_cancelled),
            )
            archive = {"name": package, "url": f"{_DOWNLOAD}/{tag}/{package}", "sha256": digest}
            manifest = json.loads((directory / "rf-runtime.json").read_text(encoding="utf-8"))
            if executable.is_relative_to(directory.resolve()) and manifest.get("archives") == [
                archive
            ]:
                return tag, executable
    except (OSError, RuntimeError, ValueError):
        pass
    return installer.pinned_version(platform.system(), backend), None


def _candidate(release, backend):
    if not isinstance(release, dict) or release.get("draft") is not False:
        return None
    tag, assets = release.get("tag_name"), release.get("assets")
    if not isinstance(tag, str) or not _TAG.fullmatch(tag) or not isinstance(assets, list):
        return None
    _, _, backend = _family(backend)
    name = _package(backend, tag)
    url = f"{_DOWNLOAD}/{tag}/{name}"
    for asset in assets:
        if not isinstance(asset, dict) or asset.get("name") != name:
            continue
        digest, size = asset.get("digest"), asset.get("size")
        if (
            asset.get("state") == "uploaded"
            and asset.get("browser_download_url") == url
            and isinstance(digest, str)
            and re.fullmatch(r"sha256:[0-9a-f]{64}", digest)
            and type(size) is int
            and 0 < size <= _MAX_ARCHIVE
        ):
            return PrebuiltUpdate(
                backend, tag, name, url, digest[7:], size, release.get("prerelease") is True
            )
    return None


def _get_json(url, check_cancelled, *, params=None, limit=8 * 1024**2):
    installer._check(check_cancelled)
    try:
        with requests.get(
            url,
            params=params,
            timeout=(5, 10),
            stream=True,
            allow_redirects=False,
            # GitHub refuses some API calls (a tag's commit) from the library's
            # default agent with HTTP 429; a named client with its media type passes.
            headers={"User-Agent": "RuinedFooocus", "Accept": "application/vnd.github+json"},
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(f"GitHub returned HTTP {response.status_code}.")
            payload = bytearray()
            for chunk in response.iter_content(64 * 1024):
                installer._check(check_cancelled)
                payload.extend(chunk)
                if len(payload) > limit:
                    raise RuntimeError("GitHub metadata exceeded the size limit.")
    except requests.RequestException as error:
        raise RuntimeError("Could not check the official llama.cpp releases.") from error
    try:
        return json.loads(payload)
    except ValueError as error:
        raise RuntimeError(
            "GitHub sent an unreadable answer. Check the connection and try again."
        ) from error


def _stable_release(check_cancelled):
    """The numbered build at the commit of llama.cpp's latest stable release.

    Numbered builds (``bNNNNN``) are published as prereleases; a stable release
    such as ``v1.1.1`` carries no binaries, so its commit selects the build.
    """
    latest = _get_json(f"{_RELEASES}/latest", check_cancelled)
    # The release names its build in nightly-tag.txt ("b13701"): one small file.
    for asset in latest.get("assets") or []:
        if asset.get("name") == "nightly-tag.txt":
            try:
                with requests.get(
                    asset["browser_download_url"],
                    timeout=(5, 10),
                    headers={"User-Agent": "RuinedFooocus"},
                ) as response:
                    tag = response.text.strip() if response.status_code == 200 else ""
            except requests.RequestException:
                tag = ""
            if _TAG.fullmatch(tag):
                return _get_json(f"{_RELEASES}/tags/{tag}", check_cancelled)
    commit = _get_json(
        f"https://api.github.com/repos/ggml-org/llama.cpp/commits/{latest['tag_name']}",
        check_cancelled,
    ).get("sha")
    for page in range(1, 6):
        tags = _get_json(
            "https://api.github.com/repos/ggml-org/llama.cpp/tags",
            check_cancelled,
            params={"per_page": 100, "page": page},
        )
        if not tags:
            break
        for tag in tags:
            if tag.get("commit", {}).get("sha") == commit and _TAG.fullmatch(tag.get("name", "")):
                return _get_json(f"{_RELEASES}/tags/{tag['name']}", check_cancelled)
    return None


def check_update(backend, *, channel="latest", progress_callback=None, check_cancelled=None):
    """Discover a newer compatible build: the newest one, or the stable release's one."""
    _, _, backend = _family(backend)
    installer._check(check_cancelled)
    if skip_dependency_install():
        raise RuntimeError("Update checks are disabled by offline or skip-install mode.")
    selected, _ = selected_build(
        backend, **installer._callbacks(progress_callback, check_cancelled)
    )
    installer._emit(
        progress_callback,
        "resolving_runtime",
        backend=backend,
        message="Checking official llama.cpp releases",
    )
    if channel == "stable":
        release = _stable_release(check_cancelled)
        releases = [release] if release else []
    else:
        releases = _get_json(_RELEASES, check_cancelled, params={"per_page": 20})
    if not isinstance(releases, list):
        raise RuntimeError("GitHub did not return a release list.")
    candidate = max(
        (
            candidate
            for release in releases
            if (candidate := _candidate(release, backend))
            and int(candidate.tag[1:]) > int(selected[1:])
        ),
        key=lambda candidate: int(candidate.tag[1:]),
        default=None,
    )
    return selected, candidate


def _partial(candidate):
    """Where an archive is kept while it downloads: found again after a break or a restart."""
    return native_runtime_root("llama.cpp", ".downloads", candidate.sha256 + ".part")


def _partial_offset(part, candidate):
    """How much of the archive is there; what cannot be a beginning of it goes."""
    from ruinedfooocus.core.preparation import trim_lost_tail

    try:
        size = trim_lost_tail(part)
    except FileNotFoundError:
        return 0
    if size > candidate.size:
        part.unlink()
        return 0
    return size


def _write_archive(
    response, candidate, part, progress, *, offset=0, progress_callback=None, check_cancelled=None
):
    from ruinedfooocus.core.preparation import (
        DownloadRefused,
        DurableWriter,
        _http_refusal,
        _require_room,
    )

    if response.status_code == 206 and offset:
        expected = f"bytes {offset}-{candidate.size - 1}/{candidate.size}"
        if response.headers.get("Content-Range") != expected:
            part.unlink(missing_ok=True)
            raise RuntimeError("GitHub answered with another part of the llama.cpp archive.")
    elif response.status_code == 200:
        offset = 0  # The whole file: also when a part was asked for.
    else:
        raise DownloadRefused(_http_refusal(response.status_code, candidate.url))
    _require_room(part.parent, candidate.size - offset, candidate.name)
    received = offset
    last_update = 0.0
    started = time.monotonic()
    installer._emit(
        progress_callback,
        "downloading_runtime",
        backend=candidate.backend,
        package=candidate.name,
        version=candidate.tag,
        received=received,
        total=candidate.size,
        message="Downloading llama.cpp",
    )
    with part.open("ab" if offset else "wb") as output:
        durable = DurableWriter(output)
        for chunk in response.iter_content(_CHUNK):
            installer._check(check_cancelled)
            if not chunk:
                continue
            received += len(chunk)
            if received > candidate.size:
                output.close()
                part.unlink()
                raise RuntimeError("The llama.cpp archive exceeds its published size.")
            durable.write(chunk)
            now = time.monotonic()
            if now - last_update >= 0.25:
                progress(0.9 * received / candidate.size, "Downloading llama.cpp")
                installer._emit(
                    progress_callback,
                    "downloading_runtime",
                    backend=candidate.backend,
                    package=candidate.name,
                    version=candidate.tag,
                    received=received,
                    total=candidate.size,
                    rate=(received - offset) / max(now - started, 0.001),
                    message="Downloading llama.cpp",
                )
                last_update = now
        durable.flush()
    if received != candidate.size:
        raise ConnectionError("The connection closed before the end of the llama.cpp archive")


def _verify_archive(part, candidate, *, progress_callback=None, check_cancelled=None):
    received, digest = 0, hashlib.sha256()
    with part.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            installer._check(check_cancelled)
            received += len(chunk)
            digest.update(chunk)
    if received != candidate.size or digest.hexdigest() != candidate.sha256:
        part.unlink()
        raise RuntimeError(damaged_download(candidate.name))
    installer._emit(
        progress_callback,
        "verifying_runtime",
        backend=candidate.backend,
        package=candidate.name,
        version=candidate.tag,
        received=received,
        total=candidate.size,
        message="Verifying llama.cpp",
    )
    installer._check(check_cancelled)


def _fetch(candidate, part, progress, **callbacks):
    """One attempt, going on from what is there. Both hosts are checked each time."""
    offset = _partial_offset(part, candidate)
    if offset == candidate.size:
        return
    options = {"stream": True, "timeout": (10, 30), "allow_redirects": False}
    # Asked for as stored: a compressed answer could not be continued.
    options["headers"] = {"Accept-Encoding": "identity"}
    if offset:
        options["headers"]["Range"] = f"bytes={offset}-"
    with requests.get(candidate.url, **options) as response:
        if not response.is_redirect:
            return _write_archive(response, candidate, part, progress, offset=offset, **callbacks)
        target = response.headers.get("Location", "")
        parsed = urlsplit(target)
        if (
            parsed.scheme != "https"
            or parsed.netloc not in _ASSET_HOSTS
            or parsed.username
            or parsed.password
        ):
            raise RuntimeError("GitHub asset download returned an unexpected redirect.")
    installer._check(callbacks["check_cancelled"])
    with requests.get(target, **options) as response:
        _write_archive(response, candidate, part, progress, offset=offset, **callbacks)


def _download(candidate, archive, progress, *, progress_callback=None, check_cancelled=None):
    from ruinedfooocus.core.preparation import _partial_size, plain_error, retry_transient

    installer._check(check_cancelled)
    part = _partial(candidate)
    part.parent.mkdir(parents=True, exist_ok=True)

    def attempt():
        installer._check(check_cancelled)
        _fetch(
            candidate,
            part,
            progress,
            progress_callback=progress_callback,
            check_cancelled=check_cancelled,
        )

    def pause(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            installer._check(check_cancelled)
            time.sleep(0.2)

    try:
        retry_transient(attempt, None, sleep=pause, received=lambda: _partial_size(part))
    except (requests.RequestException, OSError) as error:
        # A lost connection, a refusal or a full drive: the next try goes on from here.
        failure = RuntimeError(str(plain_error(error)))
        failure.readable = True  # Shown as it is (core/task_errors.py).
        raise failure from error
    _verify_archive(
        part, candidate, progress_callback=progress_callback, check_cancelled=check_cancelled
    )
    os.replace(part, archive)


def _extract(archive, directory, *, check_cancelled=None):
    installer._check(check_cancelled)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            files = bundle.infolist()
            if len(files) > _MAX_FILES or sum(item.file_size for item in files) > _MAX_EXTRACTED:
                raise RuntimeError("The llama.cpp archive exceeds the extraction limits.")
            for item in files:
                installer._check(check_cancelled)
                path = PurePosixPath(item.filename)
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or ":" in item.filename
                    or "\\" in item.filename
                    or stat.S_ISLNK(item.external_attr >> 16)
                ):
                    raise RuntimeError("The llama.cpp ZIP contains an unsafe path.")
            for item in files:
                installer._check(check_cancelled)
                bundle.extract(item, directory)
    else:
        if not hasattr(tarfile, "data_filter"):
            raise RuntimeError("This Python build does not support safe tar extraction.")
        with tarfile.open(archive) as bundle:
            files = []
            size = 0
            for item in bundle:
                installer._check(check_cancelled)
                files.append(item)
                size += item.size
                if len(files) > _MAX_FILES or size > _MAX_EXTRACTED:
                    raise RuntimeError("The llama.cpp archive exceeds the extraction limits.")
                if not (item.isfile() or item.isdir() or item.issym() or item.islnk()):
                    raise RuntimeError("The llama.cpp TAR contains a special file.")
            for item in files:
                installer._check(check_cancelled)
                bundle.extract(item, directory, filter="data")
    installer._check(check_cancelled)


def _verify_executable(executable, candidate, *, progress_callback=None, check_cancelled=None):
    from ruinedfooocus.backends.llama.runtime_probe import probe_runtime

    gpu = candidate.backend != "CPU"
    environment = installer.runtime_environment(gpu, backend=candidate.backend, acquire=False)
    installer._emit(
        progress_callback,
        "probing_device",
        backend=candidate.backend,
        package=candidate.name,
        version=candidate.tag,
        message="Verifying staged llama.cpp",
    )
    installer._check(check_cancelled)
    try:
        result = installer._run_cancellable(
            [str(executable), "--version"],
            env=environment,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            check_cancelled=check_cancelled,
        )
        build_numbers = {
            match.group(1) or match.group(2)
            for line in (result.stdout + "\n" + result.stderr).splitlines()
            if (match := _VERSION_BUILD.fullmatch(line.strip()))
        }
        if result.returncode or build_numbers != {candidate.tag.removeprefix("b")}:
            raise RuntimeError("The staged llama.cpp executable did not report the selected build.")
        callbacks = installer._callbacks(progress_callback, check_cancelled)
        if progress_callback is not None:
            callbacks["progress_callback"] = lambda event: progress_callback(
                event
                | {
                    "runtime": {
                        "tag": candidate.tag,
                        "backend": candidate.backend,
                        "package": candidate.name,
                    }
                }
            )
        if gpu and not probe_runtime(executable, environment, candidate.backend, **callbacks):
            raise RuntimeError(
                f"The staged llama.cpp build did not expose a usable {candidate.backend} device."
            )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(
            "The staged llama.cpp executable could not be verified on this host."
        ) from error


def install_update(backend, candidate, progress, *, progress_callback=None, check_cancelled=None):
    """Stage and validate the selected candidate before atomically enabling it."""
    _, _, backend = _family(backend)
    pointer = _pointer(backend)
    installer._check(check_cancelled)
    callbacks = installer._callbacks(progress_callback, check_cancelled)
    if skip_dependency_install():
        raise RuntimeError("Updates are disabled by offline or skip-install mode.")
    if (
        not isinstance(candidate, PrebuiltUpdate)
        or candidate.backend != backend
        or not _TAG.fullmatch(candidate.tag)
        or candidate.name != _package(backend, candidate.tag)
        or candidate.url != f"{_DOWNLOAD}/{candidate.tag}/{candidate.name}"
        or not re.fullmatch(r"[0-9a-f]{64}", candidate.sha256)
        or type(candidate.size) is not int
        or not 0 < candidate.size <= _MAX_ARCHIVE
    ):
        raise RuntimeError("Check for a compatible update before installing it.")
    directory = installer.package_directory(candidate.name, version=candidate.tag)
    with installation_lock(pointer, timeout=0):
        current_tag, _ = _read_selected(backend)
        if int(candidate.tag[1:]) <= int(current_tag[1:]):
            raise RuntimeError("The selected update is no longer newer than the configured build.")
        progress(0, "Downloading llama.cpp")
        if directory.exists():
            executable = installer._install_server(
                directory,
                candidate.name,
                acquire=False,
                version=candidate.tag,
                backend=backend,
                **callbacks,
            )
            saved = json.loads((directory / "rf-runtime.json").read_text(encoding="utf-8"))
            if saved.get("archives") != [candidate.archive()]:
                raise RuntimeError("The cached build differs from the selected GitHub asset.")
            _verify_executable(executable, candidate, **callbacks)
        else:
            directory.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".staging-llama-", dir=directory.parent) as temporary:
                archive = Path(temporary) / candidate.name
                extracted = Path(temporary) / "runtime"
                _download(candidate, archive, progress, **callbacks)
                progress(0.92, "Verifying llama.cpp")
                try:
                    _extract(archive, extracted, check_cancelled=check_cancelled)
                except (zipfile.BadZipFile, tarfile.TarError) as error:
                    raise RuntimeError(
                        "The verified llama.cpp archive could not be extracted."
                    ) from error
                executable_name = (
                    "llama-server.exe" if platform.system() == "Windows" else "llama-server"
                )
                executables = list(extracted.rglob(executable_name))
                if (
                    len(executables) != 1
                    or not executables[0].is_file()
                    or executables[0].is_symlink()
                ):
                    raise RuntimeError("The staged archive has no unique llama-server executable.")
                _verify_executable(executables[0], candidate, **callbacks)
                manifest = installer._runtime_manifest(
                    extracted,
                    candidate.name,
                    version=candidate.tag,
                    check_cancelled=check_cancelled,
                )
                if (extracted / "rf-runtime.json").exists() or (
                    extracted / "rf-runtime.json"
                ).is_symlink():
                    raise RuntimeError("The llama.cpp archive contains reserved runtime metadata.")
                save_json(
                    extracted / "rf-runtime.json", manifest | {"archives": [candidate.archive()]}
                )
                installer._check(check_cancelled)
                flush_folder(extracted)
                publish_runtime_directory(extracted, directory, check_cancelled=check_cancelled)
        installer._emit(
            progress_callback,
            "staging_runtime",
            backend=backend,
            package=candidate.name,
            version=candidate.tag,
            message="Selecting verified llama.cpp for the next load",
        )
        installer._check(check_cancelled)
        save_json(pointer, {"tag": candidate.tag, "sha256": candidate.sha256})
    prune_unused_builds()
    progress(1, "Ready for the next Chat load")
    return candidate.tag


def prune_unused_builds(root=None) -> list[str]:
    """Remove numbered builds (``b12000``) no backend selects any more: neither the
    tested pin nor a ``selected/*.json`` pointer names them, and no running process
    uses them. Returns the removed tags."""
    import json
    import re
    import shutil

    root = Path(root) if root is not None else native_runtime_root("llama.cpp")
    if not root.is_dir():
        return []
    keep = {installer.VERSION, installer.pinned_version(platform.system(), "ROCm")}
    for pointer in (root / "selected").glob("*.json"):
        if pointer.name.endswith(".checked.json"):
            continue  # When updates were last checked, not a build selection.
        try:
            tag = json.loads(pointer.read_text(encoding="utf-8")).get("tag")
        except (OSError, ValueError, AttributeError):
            return []  # An unreadable pointer: keep everything.
        if tag:
            keep.add(str(tag))
    in_use = set()
    try:
        import psutil

        for process in psutil.process_iter(["exe"]):
            exe = process.info.get("exe")
            if exe:
                in_use.add(Path(exe).resolve())
    except Exception:  # Without a process list nothing is removed.
        return []
    removed = []
    for directory in root.iterdir():
        if not re.fullmatch(r"b\d+", directory.name) or directory.name in keep:
            continue
        if directory.is_symlink() or not directory.is_dir():
            continue
        if any(path.is_relative_to(directory.resolve()) for path in in_use):
            continue
        try:
            shutil.rmtree(directory)
            removed.append(directory.name)
        except OSError:  # A file still open: tried again after the next update.
            continue
    return removed


def update_channel():
    """The shared native update channel (pinned, stable or latest)."""
    from ruinedfooocus.packaging import native_channels

    try:
        import ruinedfooocus.app.state as shared

        values = getattr(getattr(shared, "settings", None), "default_settings", {}) or {}
    except Exception:
        values = {}
    return native_channels.selected_channel(None, values)


def automatic_update_enabled():
    """llama.cpp follows the native update channel; ``pinned`` keeps the tested build."""
    return update_channel() != "pinned"


def ensure_latest_build(
    backend,
    *,
    auto_update=AUTO_UPDATE_DEFAULT,
    max_age_seconds=AUTO_UPDATE_CHECK_INTERVAL_SECONDS,
    progress_callback=None,
    check_cancelled=None,
):
    """Check and install the latest official llama.cpp release when explicitly enabled.

    Throttled per backend via a local timestamp so startup/Chat loads never exceed
    GitHub API rate limits. Failures never block Chat startup; callers fall back to
    the existing selected or pinned build.
    """
    if auto_update is not True or os.environ.get("LLAMA_SERVER"):
        return None
    try:
        if skip_dependency_install():
            return None
        _, _, backend = _family(backend)
        stamp = _check_stamp(backend)
    except (RuntimeError, OSError, ValueError):
        return None
    now = time.time()
    if max_age_seconds > 0:
        try:
            saved = json.loads(stamp.read_text(encoding="utf-8"))
            if (
                isinstance(saved, dict)
                and now - float(saved.get("checked_at", 0)) < max_age_seconds
            ):
                return None
        except (OSError, ValueError, TypeError):
            pass
    callbacks = installer._callbacks(progress_callback, check_cancelled)
    try:
        selected, candidate = check_update(backend, channel=update_channel(), **callbacks)
        try:
            stamp.parent.mkdir(parents=True, exist_ok=True)
            save_json(stamp, {"checked_at": now, "tag": candidate.tag if candidate else selected})
        except OSError:
            pass
        if candidate is None:
            return None
        tag = install_update(backend, candidate, lambda *_: None, **callbacks)
        print(f"Auto-updated llama.cpp ({backend}) to {tag}.")
        return tag
    except (RuntimeError, OSError, ValueError) as error:
        print(f"llama.cpp auto-update check skipped ({backend}): {error}")
        return None
