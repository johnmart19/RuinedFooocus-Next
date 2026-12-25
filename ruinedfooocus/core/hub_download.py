"""Hub downloads with the application's byte-progress callback."""

import json
import re
import time
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlparse
from uuid import uuid4

from filelock import FileLock
from huggingface_hub import constants, try_to_load_from_cache
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import build_hf_headers, get_session
from tqdm import tqdm

from ruinedfooocus.core.config_io import save_json


_HUB = "https://huggingface.co"
_HTTP_TIMEOUT = 15


def _saved_token():
    """The token saved in Settings, or None so huggingface_hub uses its own login
    (hf auth login, HF_TOKEN). Only huggingface.co requests reach this module."""
    try:
        from ruinedfooocus.core.secrets import HUGGINGFACE, get

        return get(HUGGINGFACE) or None
    except Exception:
        return None


def _transfer_hub_file(url, staging, progress, cancelled, *, expected_size=None, sha256=None):
    """Keep downloads in destination-owned staging."""
    from ruinedfooocus.core.preparation import (
        DEFAULT_DOWNLOAD_BYTES,
        DEFAULT_DOWNLOAD_SECONDS,
        _check_cancelled,
    )

    parsed = urlparse(url)
    parts = parsed.path.strip("/").split("/")
    if parsed.hostname != "huggingface.co" or len(parts) < 5 or parts[2] != "resolve":
        raise ValueError("Expected a Hugging Face model resolve URL")
    repository = "/".join(parts[:2])
    revision = unquote(parts[3])
    filename = unquote("/".join(parts[4:]))
    relative = Path(filename)
    if relative.anchor or ".." in relative.parts or ":" in filename or "\\" in filename:
        raise ValueError("Invalid Hugging Face filename")
    _check_cancelled(cancelled)
    verify_sha256 = None
    if not (expected_size and sha256 and re.fullmatch("[0-9a-f]{40}", revision)):
        # A pasted link or a branch name: pin its commit, size and SHA-256 first, so
        # RF's own resumable transfer can fetch it (huggingface_hub restarts a file
        # from zero after a pause or a restart).
        pinned = _pin(repository, filename, revision)
        if pinned is not None:
            repository, revision, pinned_size, pinned_sha = pinned
            if sha256 is None:
                verify_sha256 = pinned_sha
            sha256 = sha256 or pinned_sha
            expected_size = expected_size or pinned_size
            url = f"{_HUB}/{repository}/resolve/{revision}/{quote(filename)}"
            parsed = urlparse(url)

    class DownloadProgress(tqdm):
        def __init__(self, *args, **kwargs):
            self.started = self.last_update = time.monotonic()
            super().__init__(*args, **kwargs)
            self.initial_bytes = self.n
            if progress:
                progress(self.n, self.total or 0, 0)

        def update(self, amount=1):
            _check_cancelled(cancelled)
            # tqdm skips its counter when terminal bars are disabled; UI still needs it.
            if self.disable:
                self.n += amount
            result = super().update(amount)
            now = time.monotonic()
            # huggingface_hub opens several bars (Xet counts network bytes beside the
            # rebuilt file, a little over its size); the finished file's size and
            # SHA-256 are checked afterwards, so this only stops a runaway download.
            if self.n > (expected_size or DEFAULT_DOWNLOAD_BYTES) * 1.25 + 64 * 2**20:
                raise OSError("Artifact download exceeds its size limit")
            if now - self.started >= DEFAULT_DOWNLOAD_SECONDS:
                raise TimeoutError("Artifact download exceeded its time limit")
            if progress and now - self.last_update >= 0.5:
                progress(
                    self.n,
                    self.total or 0,
                    (self.n - self.initial_bytes) / max(now - self.started, 0.001),
                )
                self.last_update = now
            return result

    try:
        if (
            expected_size is not None
            and sha256 is not None
            and re.fullmatch("[0-9a-f]{40}", revision)
            and parsed.scheme == "https"
            and parsed.netloc.lower() in ("huggingface.co", "huggingface.co:443")
            and not (parsed.query or parsed.fragment)
            and constants.ENDPOINT == _HUB
            and not constants.HF_HUB_OFFLINE
            and not isinstance(try_to_load_from_cache(repository, filename, revision=revision), str)
        ):
            from ruinedfooocus.core.preparation import _partial_size, retry_transient

            downloaded = retry_transient(
                lambda: _download_verified_http(
                    url, revision, expected_size, sha256, staging, progress, cancelled
                ),
                cancelled,
                received=lambda: _partial_size(staging / "hub-http.part"),
            )
            if downloaded is not None:
                if verify_sha256 is not None:
                    _check_sha256(downloaded, verify_sha256, cancelled)
                return downloaded
        downloaded = _download_in_child(
            repository, filename, revision, staging, DownloadProgress, cancelled
        )
    except HfHubHTTPError as error:
        if error.response is not None and error.response.status_code in (401, 403):
            raise RuntimeError(_access_message(relative.name, repository)) from error
        raise
    _check_cancelled(cancelled)
    return downloaded


def _access_message(name, repository):
    return (
        f"Cannot download {name}: Hugging Face access is required. "
        f"Accept the licence at https://huggingface.co/{repository}, then save your "
        "Hugging Face token in Settings → Connections & Keys (or use hf auth login or "
        "HF_TOKEN). Alternatively, place the file in its configured model folder."
    )


def _download_in_child(repository, filename, revision, staging, progress_class, cancelled):
    """``hf_hub_download`` in a child process (``hub_child``), ended at once when the
    download is paused or stopped: the Xet downloader cannot be stopped in-process.
    Its progress lines drive ``progress_class`` bars, which also enforce the size and
    time limits; any error they raise ends the child too."""
    import os
    import subprocess
    import sys
    import threading

    from ruinedfooocus.core.preparation import _check_cancelled

    env = dict(os.environ)
    token = _saved_token()
    if token:
        env["RF_HF_TOKEN"] = token
    root = Path(__file__).resolve().parents[2]
    child = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ruinedfooocus.core.hub_child",
            repository,
            filename,
            revision,
            str(staging),
        ],
        cwd=str(root),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        # Held open by this process only: when the app dies (even killed), the pipe
        # closes and the child stops instead of downloading on alone.
        stdin=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines = []
    reader = threading.Thread(
        target=lambda: lines.extend(iter(child.stdout.readline, "")), daemon=True
    )
    reader.start()
    bars, seen, result, failure = {}, 0, None, None
    try:
        while True:
            _check_cancelled(cancelled)
            fresh, seen = lines[seen:], len(lines)
            for line in fresh:
                kind, _, rest = line.rstrip("\n").partition(" ")
                if kind == "P":
                    bar, done, total = rest.split(" ")
                    if bar not in bars:
                        bars[bar] = progress_class(total=int(total) or None, disable=True)
                    bars[bar].update(int(done) - bars[bar].n)
                elif kind == "D":
                    result = Path(rest)
                elif kind == "E":
                    failure = json.loads(rest)
            if child.poll() is not None and not reader.is_alive() and seen == len(lines):
                break
            time.sleep(0.2)
    except BaseException:
        child.kill()
        child.wait()
        raise
    if failure:
        if failure.get("status") in (401, 403):
            raise RuntimeError(_access_message(Path(filename).name, repository))
        raise OSError(failure.get("message") or "Hugging Face download failed")
    if result is None:
        raise OSError("Hugging Face download ended without a file")
    return result


def _pin(repository, filename, revision):
    """(repository, commit, size, sha256) of a Hugging Face file, or None.

    Follows a renamed repository's redirect on huggingface.co; the file's own
    commit, size and SHA-256 come from the final response's headers."""
    url = f"{_HUB}/{repository}/resolve/{quote(revision, safe='')}/{quote(filename)}"
    client = get_session()
    headers = build_hf_headers(token=_saved_token())
    headers["accept-encoding"] = "identity"
    try:
        for _ in range(4):
            response = client.head(url, headers=headers, follow_redirects=False, timeout=30)
            location = response.headers.get("location") or ""
            if (
                response.is_redirect
                and urlparse(urljoin(url, location)).hostname == "huggingface.co"
            ):
                url = urljoin(url, location)  # A renamed repository.
                continue
            break
        commit = response.headers.get("x-repo-commit") or ""
        sha = (response.headers.get("x-linked-etag") or "").strip('"')
        size = response.headers.get("x-linked-size") or ""
    except Exception:
        return None
    if not (
        re.fullmatch("[0-9a-f]{40}", commit)
        and re.fullmatch("[0-9a-f]{64}", sha)
        and size.isdecimal()
    ):
        return None  # A small Git file (no LFS hash): huggingface_hub fetches it.
    parts = urlparse(url).path.strip("/").split("/")
    return "/".join(parts[:2]), commit, int(size), sha


def repository_files(repository):
    """The current commit and LFS files of a Hugging Face model repository.

    One ``/api/models/<repo>?blobs=true`` call: ``{"repository", "commit", "files":
    {filename: {"size", "sha256"}}}``. A renamed repository answers under its new
    name. Small Git files (no LFS hash) are left out: they cannot be verified."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*", repository):
        raise ValueError("Invalid Hugging Face repository")
    client = get_session()
    response = client.get(
        f"{_HUB}/api/models/{repository}",
        params={"blobs": "true"},
        headers=build_hf_headers(token=_saved_token()),
        follow_redirects=True,
        timeout=_HTTP_TIMEOUT,
    )
    if urlparse(str(response.url)).hostname != "huggingface.co":
        raise ValueError("Hugging Face listing redirected off huggingface.co")
    response.raise_for_status()
    from ruinedfooocus.core.config_io import answer_json

    data = answer_json(response, "Hugging Face")
    commit, name = data.get("sha"), data.get("id")
    if not (
        isinstance(commit, str)
        and re.fullmatch("[0-9a-f]{40}", commit)
        and isinstance(name, str)
        and name.casefold().count("/") == 1
    ):
        raise ValueError("Unexpected Hugging Face listing")
    files = {}
    for sibling in data.get("siblings") or ():
        lfs = sibling.get("lfs") if isinstance(sibling, dict) else None
        filename = sibling.get("rfilename") if isinstance(sibling, dict) else None
        if (
            isinstance(lfs, dict)
            and isinstance(filename, str)
            and isinstance(lfs.get("sha256"), str)
            and re.fullmatch("[0-9a-f]{64}", lfs["sha256"])
            and type(lfs.get("size")) is int
            and lfs["size"] > 0
        ):
            files[filename] = {"size": lfs["size"], "sha256": lfs["sha256"]}
    return {"repository": name, "commit": commit, "files": files}


def _check_sha256(path, sha256, cancelled):
    import hashlib

    from ruinedfooocus.core.preparation import _check_cancelled

    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 2**20), b""):
            _check_cancelled(cancelled)
            digest.update(chunk)
    if digest.hexdigest() != sha256:
        Path(path).unlink(missing_ok=True)
        raise OSError(
            "The downloaded file is damaged: its SHA-256 is not the published one. Try again."
        )


def _finished_download(staging, size, sha256, cancelled):
    """A file this staging folder already finished before the app stopped (between
    the download and its move into the models folder): reused once its SHA-256
    matches, instead of downloading it again (27 GB were downloaded twice and the
    first copy stayed behind). Any other finished file here is stale and removed."""
    found = None
    for path in sorted(staging.glob("hub-http-*.complete"), key=lambda p: p.stat().st_mtime):
        if found is None and path.stat().st_size == size:
            try:
                _check_sha256(path, sha256, cancelled)  # Removes it when it does not match.
                found = path
                continue
            except OSError:
                continue
        path.unlink(missing_ok=True)
    return found


def _download_verified_http(url, revision, size, sha256, staging, progress, cancelled):
    from ruinedfooocus.core.preparation import _check_cancelled, _require_room

    part = staging / "hub-http.part"
    receipt = staging / "hub-http.json"
    etag = f'"{sha256}"'
    identity = {"url": url, "etag": etag, "size": size}
    headers = build_hf_headers(token=_saved_token())
    headers["accept-encoding"] = "identity"
    client = get_session()
    # Multiple RF processes can share a data root. The stable partial has one writer.
    with FileLock(staging / "hub-http.lock", timeout=0):
        _check_cancelled(cancelled)
        finished = _finished_download(staging, size, sha256, cancelled)
        if finished is not None:
            return finished
        with client.stream(
            "HEAD", url, headers=headers, timeout=_HTTP_TIMEOUT, follow_redirects=False
        ) as response:
            _check_http_status(response)
            _check_web_page(response, url)
            source = _ordinary_http_source(url, response, revision, etag, size)
            # Xet storage serves the bytes from its CDN under the Xet hash, with ranges.
            xet = response.headers.get("x-xet-hash")
        transfer_etag = f'"{xet}"' if xet else etag
        if source is None:
            part.unlink(missing_ok=True)
            receipt.unlink(missing_ok=True)
            return None

        offset = _resume_offset(part, receipt, identity)
        if offset < size:
            _check_cancelled(cancelled)
            if urlparse(source).hostname != "huggingface.co":
                headers.pop("authorization", None)
            if offset:
                headers.update({"range": f"bytes={offset}-", "if-range": transfer_etag})
            with client.stream(
                "GET",
                source,
                headers=headers,
                timeout=_HTTP_TIMEOUT,
                follow_redirects=False,
                auth=None,
            ) as response:
                _check_http_status(response)
                if offset == 0 and (
                    response.is_redirect or response.headers.get("etag") != transfer_etag
                ):
                    return None
                _check_web_page(response, url)
                offset = _response_offset(response, offset, size, transfer_etag)
                _require_room(staging, size - offset, unquote(url.rsplit("/", 1)[-1]))
                save_json(receipt, identity)
                _stream_verified_response(response, part, offset, size, progress, cancelled)
        _check_cancelled(cancelled)
        # Transfer ownership of the complete bytes to this caller before unlocking.
        completed = staging / f"hub-http-{uuid4().hex}.complete"
        receipt.unlink(missing_ok=True)
        part.replace(completed)
        return completed


def _check_web_page(response, url):
    from ruinedfooocus.core.preparation import sign_in_page

    headers = response.headers
    kind = headers.get("content-type", "").split(";")[0].strip().lower()
    # Hugging Face names the commit, or sends to its own new address of a renamed model.
    moved = urlparse(urljoin(url, headers.get("location", ""))).hostname == "huggingface.co"
    if (
        kind == "text/html"
        and "x-repo-commit" not in headers
        and not (response.is_redirect and moved)
    ):
        raise sign_in_page(unquote(url.rsplit("/", 1)[-1]))


def _check_http_status(response):
    if response.status_code in (401, 403):
        raise HfHubHTTPError("Hub access is required", response=response)
    if response.status_code >= 400:
        response.raise_for_status()


def _ordinary_http_source(url, response, revision, etag, size):
    headers = response.headers
    if (
        (response.status_code != 200 and not (response.is_redirect and "location" in headers))
        or headers.get("x-repo-commit") != revision
        or (headers.get("x-linked-etag") or headers.get("etag")) != etag
        or (headers.get("x-linked-size") or headers.get("content-length")) != str(size)
    ):
        return None
    source = urljoin(url, headers["location"]) if response.is_redirect else url
    target = urlparse(source)
    host = target.hostname or ""
    if (
        target.scheme == "https"
        and target.netloc.lower() in (host, f"{host}:443")
        and (host == "huggingface.co" or host.endswith((".huggingface.co", ".hf.co")))
    ):
        return source
    return None


def _validated_resume_offset(part, receipt, identity):
    """Read a bounded receipt without changing a partial or claiming verification."""
    try:
        with receipt.open("rb") as stream:
            data = stream.read(16 * 1024 + 1)
        if len(data) <= 16 * 1024 and json.loads(data) == identity:
            size = part.stat().st_size
            if size <= identity["size"]:
                return size
    except (OSError, ValueError, UnicodeError):
        pass
    return None


def _resume_offset(part, receipt, identity):
    from ruinedfooocus.core.preparation import trim_lost_tail

    offset = _validated_resume_offset(part, receipt, identity)
    if offset:
        return trim_lost_tail(part)
    if offset is not None:
        return offset
    part.unlink(missing_ok=True)
    receipt.unlink(missing_ok=True)
    return 0


def _response_offset(response, offset, size, etag):
    headers = response.headers
    if headers.get("etag") != etag or headers.get("content-encoding", "identity") != "identity":
        raise OSError("Hub response identity does not match the requested artifact")
    if response.status_code == 200:
        if "content-range" in headers:
            raise OSError("Unexpected Content-Range on a full Hub response")
        offset = 0
    elif (
        response.status_code != 206
        or not offset
        or headers.get("content-range") != f"bytes {offset}-{size - 1}/{size}"
    ):
        raise OSError("Invalid Content-Range for resumed Hub response")
    if "content-length" in headers and headers["content-length"] != str(size - offset):
        raise OSError("Hub response length does not match the requested artifact")
    return offset


def _stream_verified_response(response, part, offset, size, progress, cancelled):
    from ruinedfooocus.core.preparation import (
        DurableWriter,
        StallWatch,
        _check_cancelled,
        download_limits,
    )

    received = offset
    started = last_update = time.monotonic()
    watch = StallWatch(part)
    if progress:
        progress(received, size, 0)
    with part.open("ab" if offset else "wb") as output:
        durable = DurableWriter(output)
        for chunk in response.iter_raw(chunk_size=1024 * 1024):
            _check_cancelled(cancelled)
            if received + len(chunk) > size:
                raise OSError("Hub response exceeded the requested artifact size")
            received += durable.write(chunk)
            download_limits.throttle(len(chunk), lambda: _check_cancelled(cancelled))
            watch.update(received)
            now = time.monotonic()
            if progress and now - last_update >= 0.5:
                progress(received, size, (received - offset) / (now - started))
                last_update = now
    if received != size:
        # The connection closed early: a network fault, resumed from these bytes.
        raise ConnectionError("Incomplete Hub response; retry to resume")
