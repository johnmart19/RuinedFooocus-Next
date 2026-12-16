"""Hub downloads with the application's byte-progress callback."""

import json
import re
import time
from pathlib import Path
from urllib.parse import unquote, urljoin, urlparse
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
                raise IOError("Artifact download exceeds its size limit")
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
            downloaded = _download_verified_http(
                url, revision, expected_size, sha256, staging, progress, cancelled
            )
            if downloaded is not None:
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
        stdin=subprocess.DEVNULL,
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
        raise IOError(failure.get("message") or "Hugging Face download failed")
    if result is None:
        raise IOError("Hugging Face download ended without a file")
    return result


def _download_verified_http(url, revision, size, sha256, staging, progress, cancelled):
    from ruinedfooocus.core.preparation import _check_cancelled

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
        with client.stream(
            "HEAD", url, headers=headers, timeout=_HTTP_TIMEOUT, follow_redirects=False
        ) as response:
            _check_http_status(response)
            source = _ordinary_http_source(url, response, revision, etag, size)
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
                headers.update({"range": f"bytes={offset}-", "if-range": etag})
            with client.stream(
                "GET",
                source,
                headers=headers,
                timeout=_HTTP_TIMEOUT,
                follow_redirects=False,
                auth=None,
            ) as response:
                _check_http_status(response)
                if offset == 0 and (response.is_redirect or response.headers.get("etag") != etag):
                    return None
                offset = _response_offset(response, offset, size, etag)
                save_json(receipt, identity)
                _stream_verified_response(response, part, offset, size, progress, cancelled)
        _check_cancelled(cancelled)
        # Transfer ownership of the complete bytes to this caller before unlocking.
        completed = staging / f"hub-http-{uuid4().hex}.complete"
        receipt.unlink(missing_ok=True)
        part.replace(completed)
        return completed


def _check_http_status(response):
    if response.status_code in (401, 403):
        raise HfHubHTTPError("Hub access is required", response=response)
    if response.status_code >= 400:
        response.raise_for_status()


def _ordinary_http_source(url, response, revision, etag, size):
    headers = response.headers
    if (
        (response.status_code != 200 and not (response.is_redirect and "location" in headers))
        or "x-xet-hash" in headers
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
    offset = _validated_resume_offset(part, receipt, identity)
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
    from ruinedfooocus.core.preparation import _check_cancelled

    received = offset
    started = last_update = time.monotonic()
    if progress:
        progress(received, size, 0)
    with part.open("ab" if offset else "wb") as output:
        for chunk in response.iter_raw(chunk_size=1024 * 1024):
            _check_cancelled(cancelled)
            if received + len(chunk) > size:
                raise OSError("Hub response exceeded the requested artifact size")
            received += output.write(chunk)
            now = time.monotonic()
            if progress and now - last_update >= 0.5:
                progress(received, size, (received - offset) / (now - started))
                last_update = now
    if received != size:
        raise OSError("Incomplete Hub response; retry to resume")
