"""Bounded file preparation, independent of model loading and compute ownership.

Leases and single-flight are process-local. Every cooperating importer, remover or
loader must use this service's artifact lease for the captured canonical path.
"""

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass, field
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
from tempfile import NamedTemporaryFile
from types import MappingProxyType, SimpleNamespace
from urllib.parse import urlparse

from ruinedfooocus.core.config_io import save_json
from ruinedfooocus.core.file_moves import publish as _publish_no_clobber

from ruinedfooocus.core.cache_contract import (
    canonical_path_key,
    configured_cache_root,
    resolved_path,
    file_identity,
)

DEFAULT_DOWNLOAD_BYTES = 64 * 1024**3
DEFAULT_DOWNLOAD_SECONDS = 6 * 60 * 60
RETAINED_PART_FILES = ("artifact.part", "artifact.part.json", "hub-http.part", "hub-http.json")


def hub_partials(staging):
    """huggingface_hub's own partial files in a staging folder (it resumes them)."""
    folder = Path(staging) / ".cache" / "huggingface" / "download"
    if not folder.is_dir() or folder.is_symlink():
        return []
    return [
        path for path in folder.rglob("*.incomplete") if path.is_file() and not path.is_symlink()
    ]


class PreparationBusy(RuntimeError):
    """The bounded preparation queue is full."""


class PreparationConflict(RuntimeError):
    """A destination already has an incompatible or cancelling preparation."""


@dataclass(frozen=True)
class PreparationRequest:
    url: str
    destination: Path
    expected_size: int | None = None
    sha256: str | None = None
    model_root: Path | None = None

    def __post_init__(self):
        object.__setattr__(self, "destination", resolved_path(self.destination))
        if self.model_root is not None:
            root = resolved_path(self.model_root)
            if not self.destination.is_relative_to(root):
                raise ValueError("Model destination is outside its captured root")
            object.__setattr__(self, "model_root", root)
        if self.expected_size is not None and self.expected_size <= 0:
            raise ValueError("Expected size must be positive")
        if self.sha256 is not None:
            digest = self.sha256.lower()
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError("Expected a SHA256 hexadecimal digest")
            object.__setattr__(self, "sha256", digest)


@dataclass
class _Artifact:
    users: int = 0
    readers: int = 0
    writer: bool = False
    waiting_writers: int = 0


@dataclass
class _Job:
    request: PreparationRequest
    subscribers: dict = field(default_factory=dict)
    cancelled: threading.Event = field(default_factory=threading.Event)
    progress: tuple = (0, None, 0)
    verified_signature: object = None
    future: object = None


class PreparationSubscription:
    """One caller's result/cancel handle; cancelling never cancels another caller."""

    def __init__(self, service, job, progress):
        self._service = service
        self._job = job
        self._progress = progress
        self._context = copy_context()
        self._future = Future()
        self._callback_lock = threading.RLock()

    @property
    def request(self):
        return self._job.request

    @property
    def verified_signature(self):
        """Immutable identity captured after SHA verification under the write lease."""
        if (
            not self._future.done()
            or self._future.cancelled()
            or self._future.exception() is not None
        ):
            return None
        return self._job.verified_signature

    def result(self, timeout=None):
        return self._future.result(timeout)

    def done(self):
        return self._future.done()

    def cancel(self):
        # Return only after an in-progress callback has finished.
        with self._callback_lock, self._service._condition:
            if self._future.done():
                return False
            self._future.cancel()
            self._job.subscribers.pop(id(self), None)
            if not self._job.subscribers:
                self._job.cancelled.set()
                # A cancelled waiting transfer must return its admission slot
                # immediately, even while another transfer is blocked in I/O.
                future = self._job.future
                if future is not None and future.cancel():
                    key = self._service._key(self.request.destination)
                    if self._service._jobs.get(key) is self._job:
                        self._service._jobs.pop(key)
                self._service._condition.notify_all()
            return True

    def _report(self, received, total, speed):
        with self._callback_lock:
            if self._future.done() or self._progress is None:
                return
            try:
                self._context.run(self._progress, received, total, speed)
            except Exception:
                # A disconnected UI subscriber cannot fail a shared transfer.
                pass


class DownloadLimits:
    """How many transfers run at once and how fast they may go in all, read live from
    Settings (Downloads): download_parallel (1-8, default 3) and
    download_speed_limit_mbps (MB/s for all downloads together; 0 is uncapped). A
    change applies to the next transfer and, for speed, to running ones at once."""

    MAX_PARALLEL = 8
    DEFAULT_PARALLEL = 3

    def __init__(self, values=None):
        self._values = values  # Tests pass a dict; the app reads its settings.
        self._condition = threading.Condition()
        self.active = 0
        self._tokens = 0.0
        self._last = time.monotonic()

    def _settings(self):
        if self._values is not None:
            return self._values
        state = sys.modules.get("ruinedfooocus.app.state")
        return getattr(getattr(state, "settings", None), "default_settings", None) or {}

    def parallel(self):
        try:
            value = int(self._settings().get("download_parallel", self.DEFAULT_PARALLEL))
        except (TypeError, ValueError):
            value = self.DEFAULT_PARALLEL
        return max(1, min(self.MAX_PARALLEL, value))

    def rate(self):
        """The speed cap in bytes per second, 0 for none."""
        try:
            value = float(self._settings().get("download_speed_limit_mbps", 0) or 0)
        except (TypeError, ValueError):
            value = 0.0
        return max(0.0, value) * 1024**2

    @contextmanager
    def slot(self, cancelled=None):
        """Hold one of the parallel transfer slots while a file downloads."""
        with self._condition:
            while self.active >= self.parallel():
                _check_cancelled(cancelled)
                self._condition.wait(0.25)  # Also notices a raised limit.
            self.active += 1
        try:
            yield
        finally:
            with self._condition:
                self.active -= 1
                self._condition.notify_all()

    def throttle(self, size, check=None):
        """Wait as long as ``size`` more bytes take at the cap (one shared bucket for
        every download, with up to a second of burst). Nothing without a cap."""
        rate = self.rate()
        if rate <= 0:
            return
        with self._condition:
            now = time.monotonic()
            self._tokens = min(rate, self._tokens + (now - self._last) * rate)
            self._last = now
            self._tokens -= size
            wait = -self._tokens / rate if self._tokens < 0 else 0.0
        end = time.monotonic() + wait
        while (left := end - time.monotonic()) > 0:
            if check is not None:
                check()
            time.sleep(min(left, 0.2))


download_limits = DownloadLimits()


class PreparationService:
    def __init__(
        self,
        max_workers=DownloadLimits.MAX_PARALLEL,
        max_jobs=64,
        transport=None,
        *,
        staging_root=None,
    ):
        if max_workers < 1 or max_jobs < max_workers:
            raise ValueError("Require 1 <= max_workers <= max_jobs")
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="prepare")
        self._condition = threading.Condition(threading.RLock())
        self._jobs = {}
        self._artifacts = {}
        self._max_jobs = max_jobs
        self._transport = transport or transfer_file
        self._staging_root = Path(staging_root).resolve() if staging_root is not None else None
        self._closed = False
        self._completion_listeners = []

    def add_completion_listener(self, listener):
        """Register a callback invoked as ``listener(request, destination, verified_signature)``."""
        with self._condition:
            if listener not in self._completion_listeners:
                self._completion_listeners.append(listener)

    @staticmethod
    def _key(destination):
        return canonical_path_key(destination)

    def _staging_directory(self, request):
        key = self._key(request.destination)
        identity = hashlib.sha256((key + "\0" + request.url).encode("utf-8")).hexdigest()
        root = resolved_path(self._staging_root or configured_cache_root() / "preparation")
        staging = root / identity
        if not resolved_path(staging).is_relative_to(root):
            raise ValueError("Preparation staging path escapes its configured cache root")
        return staging

    def wait_until_clear(self, destination, timeout=2.0) -> bool:
        """Wait briefly for any cancelling job on ``destination`` to finish releasing its slot."""
        key = self._key(destination)
        deadline = time.monotonic() + max(0.0, timeout)
        with self._condition:
            while key in self._jobs:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def discard_partial(self, url, destination, timeout=30.0) -> None:
        """Delete a stopped download's partial data (Pause keeps it to resume from).
        Waits for a cancelling job on ``destination`` to let go of its files first."""
        if not self.wait_until_clear(destination, timeout=timeout):
            return
        staging = self._staging_directory(SimpleNamespace(destination=destination, url=url))
        if not staging.is_dir():
            return
        try:
            with self.idle_staging(staging):
                for name in RETAINED_PART_FILES:
                    (staging / name).unlink(missing_ok=True)
                for path in hub_partials(staging):
                    path.unlink(missing_ok=True)
        except (PreparationBusy, OSError):
            pass

    @contextmanager
    def idle_staging(self, staging):
        """Prevent a queued transfer in this process from starting during partial cleanup."""
        from filelock import FileLock, Timeout

        with self._condition:
            if any(
                self._staging_directory(job.request) == resolved_path(staging)
                for job in self._jobs.values()
            ):
                raise PreparationBusy("This download is active")
            try:
                with FileLock(staging / "preparation.lock", timeout=0):
                    yield
            except Timeout as error:
                raise PreparationBusy("This download is active in another process") from error

    def submit(self, request, progress=None):
        key = self._key(request.destination)
        with self._condition:
            if self._closed:
                raise RuntimeError("Preparation service is closed")
            job = self._jobs.get(key)
            if job is not None:
                if job.request != request or job.cancelled.is_set():
                    raise PreparationConflict(f"Destination is already being prepared: {key}")
            else:
                if len(self._jobs) >= self._max_jobs:
                    raise PreparationBusy("Preparation queue is full")
                job = _Job(request)
                self._jobs[key] = job
            subscriber = PreparationSubscription(self, job, progress)
            job.subscribers[id(subscriber)] = subscriber
            if len(job.subscribers) == 1:
                try:
                    job.future = self._executor.submit(self._run, key, job)
                except BaseException:
                    self._jobs.pop(key, None)
                    job.subscribers.pop(id(subscriber), None)
                    subscriber._future.cancel()
                    raise
            return subscriber

    @contextmanager
    def artifact_lease(self, destination, *, write=False, cancelled=None, blocking=True):
        """Read leases protect loaded files; write leases cover import/delete/replace.

        Acquire outside compute admission; do not submit/wait for preparation while
        holding a lease on that destination. Cancellation is cooperative.
        """
        destination = Path(destination).resolve()
        key = self._key(destination)
        acquired = False
        with self._condition:
            if not blocking and write and key in self._jobs:
                raise PreparationBusy("Artifact has a pending preparation; retry after it finishes")
            artifact = self._artifacts.setdefault(key, _Artifact())
            artifact.users += 1
            if write:
                artifact.waiting_writers += 1
            self._condition.notify_all()
            try:
                while artifact.writer or (artifact.readers if write else artifact.waiting_writers):
                    if not blocking:
                        raise PreparationBusy(
                            "Artifact is in use; retry after its operation finishes"
                        )
                    _check_cancelled(cancelled)
                    self._condition.wait(0.1 if cancelled is not None else None)
                _check_cancelled(cancelled)
                if write:
                    artifact.writer = True
                else:
                    artifact.readers += 1
                acquired = True
            except BaseException:
                artifact.users -= 1
                if not artifact.users:
                    self._artifacts.pop(key)
                raise
            finally:
                if write:
                    artifact.waiting_writers -= 1
                self._condition.notify_all()
        try:
            yield destination
        finally:
            with self._condition:
                if acquired and write:
                    artifact.writer = False
                elif acquired:
                    artifact.readers -= 1
                artifact.users -= 1
                if not artifact.users:
                    self._artifacts.pop(key)
                self._condition.notify_all()

    def _report(self, job, received, total, speed):
        _check_cancelled(job.cancelled)
        with self._condition:
            job.progress = (received, total, speed)
            subscribers = list(job.subscribers.values())
        for subscriber in subscribers:
            subscriber._report(received, total, speed)
        _check_cancelled(job.cancelled)

    def _run(self, key, job):
        result = error = None
        published = False
        try:
            request = job.request
            destination = request.destination
            with self.artifact_lease(destination, write=True, cancelled=job.cancelled):
                if destination.exists():
                    self._report(job, 0, request.expected_size, 0)
                    try:
                        verify_file(destination, request, job.cancelled)
                    except OSError as error:
                        if error.errno is not None:
                            raise  # The disk's own error: it could not be read.
                        # Trying again would find it again: only the user can move it.
                        raise DownloadRefused(other_file_there(destination)) from error
                else:
                    if request.model_root is not None:
                        from ruinedfooocus.core.model_folders import ensure_model_root

                        ensure_model_root(request.model_root, required=True)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    # SDK-complete filenames must never appear under model roots.
                    staging = self._staging_directory(request)
                    staging.mkdir(parents=True, exist_ok=True)
                    if staging.stat().st_dev != destination.parent.stat().st_dev:
                        # Copied there at the end: a full drive then cost the whole download.
                        _require_room(
                            destination.parent, request.expected_size or 0, destination.name
                        )
                    # The Hub SDK returns an extended `\\?\` path once a staging path is
                    # long; compare both sides in the same plain form.
                    from filelock import FileLock

                    with (
                        FileLock(staging / "preparation.lock", timeout=0),
                        download_limits.slot(job.cancelled),
                    ):
                        # Only now does it leave the queue (Downloads at once).
                        self._report(job, 0, request.expected_size, 0)
                        prepared = resolved_path(
                            self._transport(
                                request,
                                staging,
                                lambda *values: self._report(job, *values),
                                job.cancelled,
                            )
                        )
                    if not prepared.is_relative_to(resolved_path(staging)):
                        raise ValueError(
                            "Transport returned an artifact outside its staging directory"
                        )
                    try:
                        verify_file(prepared, request, job.cancelled)
                        self._publish(prepared, request, job.cancelled)
                        published = True
                    finally:
                        # Complete transfers have separate paths from resumable partials.
                        # Remove rejected and published staged files.
                        prepared.unlink(missing_ok=True)
                if request.sha256 is not None:
                    job.verified_signature = MappingProxyType(file_identity(destination))
                result = destination
                size = destination.stat().st_size
                self._report(job, size, size, 0)
        except BaseException as caught:
            job.verified_signature = None
            error = plain_error(caught) if isinstance(caught, Exception) else caught
        with self._condition:
            if self._jobs.get(key) is job:
                self._jobs.pop(key)
                self._condition.notify_all()
            subscribers = list(job.subscribers.values())
            listeners = tuple(self._completion_listeners) if error is None and published else ()
        for listener in listeners:
            try:
                listener(job.request, result, job.verified_signature)
            except BaseException:
                # A sync/UI observer cannot fail a completed verified transfer, not even
                # by exiting: the subscribers below must always get their result.
                pass
        for subscriber in subscribers:
            with subscriber._callback_lock:
                if not subscriber._future.done():
                    if error is None:
                        subscriber._future.set_result(result)
                    else:
                        subscriber._future.set_exception(error)

    def _publish(self, prepared, request, cancelled):
        destination = request.destination
        # A verified download can still sit in Windows' write cache; a crash then leaves
        # zeros where the unwritten data was, in the published model file.
        _flush_to_disk(prepared)

        def publish(source):
            # Cancellation and final publication have one linearization point.
            with self._condition:
                _check_cancelled(cancelled)
                _publish_no_clobber(source, destination)

        try:
            publish(prepared)
        except OSError as error:
            if error.errno != errno.EXDEV and getattr(error, "winerror", None) != 17:
                raise
            # External cache may be on another volume. Only a non-loadable .part
            # exists in the model root until the copied artifact is fully verified.
            temporary = None
            try:
                expected_size = prepared.stat().st_size
                with (
                    prepared.open("rb") as source,
                    NamedTemporaryFile(
                        dir=destination.parent, suffix=".part", delete=False
                    ) as output,
                ):
                    temporary = Path(output.name)
                    copied = 0
                    while chunk := source.read(1024 * 1024):
                        _check_cancelled(cancelled)
                        copied += output.write(chunk)
                    output.flush()
                    os.fsync(output.fileno())
                if copied != expected_size:
                    raise OSError("Prepared artifact changed while copying for publication")
                verify_file(temporary, request, cancelled)
                publish(temporary)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    def close(self, *, wait=True):
        """Stop accepting jobs and cancel subscriptions; retain Hub resume state."""
        with self._condition:
            self._closed = True
            subscribers = [sub for job in self._jobs.values() for sub in job.subscribers.values()]
        for subscriber in subscribers:
            subscriber.cancel()
        self._executor.shutdown(wait=wait)


def _flush_to_disk(path):
    """Write a file's cached data to the disk (FlushFileBuffers needs write access)."""
    with Path(path).open("r+b") as handle:
        os.fsync(handle.fileno())


# A partial file is written to the disk this often; only what came after can be lost.
FLUSH_BYTES = 64 * 1024**2
_PAGE = 4096


class DurableWriter:
    """Counts what a download wrote and sends it to the disk every FLUSH_BYTES."""

    def __init__(self, output):
        self.output, self.waiting = output, 0

    def write(self, chunk):
        written = self.output.write(chunk)
        self.waiting += written
        if self.waiting >= FLUSH_BYTES:
            self.flush()
        return written

    def flush(self):
        self.waiting = 0
        self.output.flush()
        os.fsync(self.output.fileno())


def _before_this_start(moment) -> bool:
    try:
        import psutil

        return moment < psutil.boot_time()
    except Exception:  # Unknown: look at the file.
        return True


def trim_lost_tail(part):
    """Cut a partial file where a power cut left zeros instead of the last data written.

    Windows keeps the new length and fills what it had not written yet with zeros; the
    download went on behind them and failed its checksum at the very end. Real zeros in
    a model cost a few MB fetched again. Returns the size that is left.

    Only for a file from before the PC started: closing RF loses nothing."""
    part = Path(part)
    status = part.stat()
    size = status.st_size
    if not _before_this_start(status.st_mtime):
        return size
    start = max(0, size - 2 * FLUSH_BYTES) // _PAGE * _PAGE
    zeros = bytes(_PAGE)
    with part.open("r+b") as stream:
        stream.seek(start)
        position = start
        while block := stream.read(1024**2):
            for offset in range(0, len(block), _PAGE):
                page = block[offset : offset + _PAGE]
                if page == zeros[: len(page)]:
                    # The page before may end in zeros too.
                    end = max(0, position + offset - _PAGE)
                    stream.truncate(end)
                    return end
            position += len(block)
    return size


def _require_room(folder, missing, name):
    """Refuse a download the drive cannot hold before it fills the drive."""
    import shutil

    from ruinedfooocus.core.task_errors import full_disk_text
    from ruinedfooocus.core.translation_manager import localize

    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return
    if missing > free:
        gigabyte = 1024**3
        raise DownloadRefused(
            full_disk_text(
                localize(
                    "{name}: {needed} GB needed, {free} GB free.",
                    None,
                    name=name,
                    needed=f"{missing / gigabyte:.1f}",
                    free=f"{free / gigabyte:.1f}",
                )
            )
        )


def plain_error(error):
    """A failed download's reason in words for the user; others stay as they are."""
    from ruinedfooocus.core.task_errors import connection_lost_text, disk_full, full_disk_text

    if isinstance(error, DownloadRefused):
        return error
    if disk_full(error):
        plain = DownloadRefused(full_disk_text())
    elif transient_network_error(error):
        plain = DownloadRefused(connection_lost_text())
    else:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        if not isinstance(status, int) or status < 400:
            return error
        plain = DownloadRefused(_http_refusal(status, str(getattr(response, "url", ""))))
    plain.__cause__ = error
    # Not its text: that can hold a signed, private address.
    print(f"Download failed: {type(error).__name__}", flush=True)
    return plain


def flush_folder(folder):
    """Send every file of an unpacked engine to the disk, before a record says it is there."""
    for path in Path(folder).rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                _flush_to_disk(path)
        except OSError:  # A read-only file: the system writes it in its own time.
            pass


class _Stopped:
    """A ``cancelled()`` function as the event a transfer asks."""

    def __init__(self, cancelled):
        self.is_set = cancelled


def fetch_release_file(url, target, *, size, sha256, cancelled, received=lambda total: None):
    """Download an engine's archive to ``target``: a lost connection goes on from the bytes
    that are there, and the finished file must have its published SHA-256."""
    target = Path(target)
    request = PreparationRequest(url, target, expected_size=size or None, sha256=sha256)
    stopped = _Stopped(cancelled)
    part = transfer_file(request, target.parent, lambda done, *_: received(done), stopped)
    try:
        try:
            verify_file(part, request, stopped)
        except OSError as error:
            raise ValueError(damaged_download(target.name)) from error
        os.replace(part, target)
    finally:
        Path(part).unlink(missing_ok=True)
    return target


def _check_cancelled(event):
    if event is not None and event.is_set():
        raise CancelledError()


def verify_file(path, request, cancelled=None):
    _check_cancelled(cancelled)
    size = path.stat().st_size
    if not path.is_file() or size <= 0:
        raise OSError("Prepared artifact must be a nonempty regular file")
    if request.expected_size is not None and size != request.expected_size:
        raise OSError("Prepared artifact size does not match expected size")
    if request.sha256 is not None:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                _check_cancelled(cancelled)
                digest.update(chunk)
        if digest.hexdigest() != request.sha256:
            raise OSError(damaged_download())
    _check_cancelled(cancelled)


def _read_http_resume_state(temporary, receipt, url, expected_size, limit):
    """Return ``(offset, validator)`` for a resumable HTTP partial file, else ``(0, None)``."""
    try:
        if not temporary.is_file() or not receipt.is_file():
            raise ValueError("missing partial state")
        data = receipt.read_bytes()
        if len(data) > 16 * 1024:
            raise ValueError("oversized receipt")
        meta = json.loads(data.decode("utf-8"))
        if not isinstance(meta, dict) or meta.get("url") != url:
            raise ValueError("mismatched url")
        recorded_expected = meta.get("expected_size")
        if expected_size is not None and recorded_expected not in (None, expected_size):
            raise ValueError("mismatched expected_size")
        size = temporary.stat().st_size
        recorded_total = meta.get("total")
        if size <= 0 or size > limit:
            raise ValueError("invalid partial size")
        size = trim_lost_tail(temporary)
        if size <= 0:
            raise ValueError("nothing usable is left")
        if isinstance(recorded_total, int) and size > recorded_total:
            raise ValueError("partial beyond the recorded total")
        validator = meta.get("etag") or meta.get("last_modified")
        if isinstance(validator, str) and validator:
            return size, validator
        return size, None
    except Exception:
        temporary.unlink(missing_ok=True)
        receipt.unlink(missing_ok=True)
        return 0, None


def _recorded_total(receipt):
    try:
        return json.loads(receipt.read_text(encoding="utf-8")).get("total")
    except (OSError, ValueError, AttributeError):
        return None


def _parse_content_range(header_value, offset):
    match = re.fullmatch(
        r"bytes\s+(\d+)-(\d+)/(\d+|\*)", (header_value or "").strip(), re.IGNORECASE
    )
    if not match:
        raise OSError("Invalid Content-Range header for resumed download")
    start = int(match.group(1))
    end = int(match.group(2))
    total_raw = match.group(3)
    parsed_total = None if total_raw == "*" else int(total_raw)
    if start != offset or end < start:
        raise OSError("Unexpected Content-Range bounds for resumed download")
    if parsed_total is not None and end + 1 != parsed_total:
        raise OSError("Inconsistent Content-Range total for resumed download")
    return end, parsed_total


# A dropped connection, a TLS record error or a stalled read retries this many times
# in all, resuming from the bytes already on disk.
TRANSIENT_ATTEMPTS = 6  # In a row without new bytes; waits 2, 4, 8, 16, 32 s.


def _http_refusal(status, url):
    """What a refused transfer tells the user. It names the host asked, never the
    URL: a redirect target carries a signed, private address."""
    from urllib.parse import urlsplit

    from ruinedfooocus.core.translation_manager import localize

    host = urlsplit(url).hostname or "The download host"
    if status in (404, 410):
        return localize(
            "{host} no longer has this file (HTTP {status}). The link may have moved: "
            "check for an app update, or download the file yourself into its model folder.",
            None,
            host=host,
            status=status,
        )
    if status == 429:
        return localize(
            "{host} is limiting downloads (HTTP 429). Wait a few minutes, then retry.",
            None,
            host=host,
        )
    if status >= 500:
        return localize(
            "{host} had an error (HTTP {status}). Retry later.", None, host=host, status=status
        )
    return localize("{host} refused this file (HTTP {status}).", None, host=host, status=status)


def licence_needed(name, repository=None):
    """Hugging Face wants an account for this file: what to do, the file and its page."""
    from ruinedfooocus.core.translation_manager import localize

    text = localize(
        "Hugging Face gives this file only to an account that accepted its licence. Accept it "
        "on the model's page, then save your Hugging Face token under Settings > "
        "Connections & Keys."
    )
    page = f"\nhttps://huggingface.co/{repository}" if repository else ""
    return DownloadRefused(f"{text}\n{name}{page}")


def damaged_download(name=""):
    from ruinedfooocus.core.translation_manager import localize

    text = localize(
        "The downloaded file is damaged: its SHA-256 is not the published one. Try again."
    )
    return f"{text}\n{name}" if name else text


def other_file_there(path):
    from ruinedfooocus.core.translation_manager import localize

    text = localize(
        "Another file with this name is already there, or it is damaged. Move or delete it, "
        "then download again."
    )
    return f"{text}\n{path}"


class DownloadRefused(OSError):
    """No file for a reason the user can act on: what is on the disk stays for a retry."""

    readable = True  # Shown as it is (core/task_errors.py).


def sign_in_page(name):
    """A web page instead of the file: a hotel or train network that wants a sign-in."""
    from ruinedfooocus.core.translation_manager import localize

    text = localize(
        "A web page came instead of the file. This network may ask you to sign in first: "
        "open your browser, then try again."
    )
    return DownloadRefused(f"{text}\n{name}")


def transient_network_error(error) -> bool:
    """A network fault worth retrying: not a refusal (HTTP status), a cancel, a bad
    file or RF's own size and time limits."""
    import ssl

    if isinstance(error, (ssl.SSLError, ConnectionError)):
        return True
    try:
        import requests
        import urllib3

        if isinstance(
            error,
            (
                requests.ConnectionError,
                requests.Timeout,
                requests.exceptions.ChunkedEncodingError,
                # What reading the body of a requests answer directly raises.
                urllib3.exceptions.ProtocolError,
                urllib3.exceptions.TimeoutError,
                urllib3.exceptions.SSLError,
            ),
        ):
            return True
    except ImportError:
        pass
    # huggingface_hub's client is httpx2; plain httpx where a package still uses it.
    for name in ("httpx2", "httpx"):
        try:
            module = __import__(name)
        except ImportError:
            continue
        if isinstance(error, module.TransportError):
            return True
    return False


class SlowStream(ConnectionError):
    """A stream that kept running far below what the link can do: dropped and resumed
    from the bytes on disk (retry_transient), like a download manager reconnects."""


class StallWatch:
    """Reconnect a transfer whose connection got stuck on a slow path.

    Seen with Hugging Face's CDN: one long 17 GB stream ran at 1.3 MB/s for its
    whole life while a fresh connection to the same file, at the same offset, ran
    at 28-34 MB/s. After 30 s of streaming, a 20 s window below 3 MB/s gets one
    probe reconnect, and below a quarter of the best this file reached, more; at
    most 5 per file, so a link that is just slow keeps its single connection."""

    WINDOW = 20.0
    MIN_RUN = 30.0
    SLOW = 3 * 1024**2
    MAX_RECONNECTS = 5
    _files: dict = {}

    def __init__(self, key, clock=time.monotonic):
        self.key, self.clock = str(key), clock
        self.started = clock()
        self.samples = []
        self.state = StallWatch._files.setdefault(self.key, {"best": 0.0, "reconnects": 0})

    def update(self, received):
        if download_limits.rate():
            return  # Capped on purpose: slow is not stuck.
        now = self.clock()
        self.samples.append((now, received))
        while len(self.samples) > 2 and now - self.samples[1][0] >= self.WINDOW:
            self.samples.pop(0)
        if now - self.started < self.MIN_RUN or now - self.samples[0][0] < self.WINDOW * 0.9:
            return
        first_time, first_bytes = self.samples[0]
        rate = (received - first_bytes) / max(now - first_time, 0.001)
        state = self.state
        state["best"] = max(state["best"], rate)
        slow = rate < self.SLOW and (state["reconnects"] == 0 or rate < state["best"] / 4)
        if slow and state["reconnects"] < self.MAX_RECONNECTS:
            state["reconnects"] += 1
            raise SlowStream(f"connection slowed to {rate / 1024**2:.1f} MB/s; reconnecting")


def retry_transient(
    attempt_once, cancelled, *, attempts=TRANSIENT_ATTEMPTS, sleep=time.sleep, received=None
):
    """Run ``attempt_once()``; after a transient network error wait 2, 4, 8 s and
    run it again (each attempt resumes from its partial file).

    ``received()`` gives the bytes on disk so far: an attempt that added bytes
    resets the count, so a long download on a link that drops now and then keeps
    going, and only failures without progress use up the attempts."""
    failures = 0
    before = received() if received else 0
    while True:
        try:
            return attempt_once()
        except Exception as error:
            if not transient_network_error(error):
                raise
            now = received() if received else 0
            failures = 1 if now > before else failures + 1
            before = now
            if failures >= attempts:
                raise
            print(
                f"Download interrupted ({type(error).__name__}: {error}); "
                f"resuming in {2**failures} s ({now} bytes kept)",
                flush=True,
            )
            _check_cancelled(cancelled)
            sleep(2**failures)
            _check_cancelled(cancelled)


def _partial_size(path) -> int:
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def transfer_file(request, staging, progress, cancelled):
    """Transport contract: return a complete staged file, never write the final path.
    Transient network errors retry from the bytes already received."""
    return retry_transient(
        lambda: _transfer_file_once(request, staging, progress, cancelled),
        cancelled,
        received=lambda: _partial_size(staging / "artifact.part"),
    )


_MAX_REDIRECTS = 10


def _is_public_ip(address) -> bool:
    import ipaddress

    ip = ipaddress.ip_address(address)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(ip.is_global)


def _stand_in_address(address) -> bool:
    """A VPN's own placeholder (198.18.0.0/15: Clash, sing-box), which it turns into the real
    address on the way: not a computer of the user's network."""
    import ipaddress

    ip = ipaddress.ip_address(address)
    return ip.version == 4 and ip in ipaddress.ip_network("198.18.0.0/15")


def _goes_through_a_proxy(url) -> bool:
    """The proxy looks the name up then, this PC may not be able to."""
    from requests.utils import get_environ_proxies, select_proxy

    return bool(select_proxy(url, get_environ_proxies(url)))


def validate_public_download_url(url: str) -> None:
    """Allow only HTTPS URLs pointing to public (non-local, non-private) addresses."""
    import ipaddress
    import socket
    from urllib.parse import urlsplit

    if not isinstance(url, str) or not url.strip():
        raise ValueError("Invalid download URL.")
    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError("Only https:// download URLs are allowed.")
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        raise ValueError("Downloads from local or private addresses are not allowed.")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        if not _is_public_ip(literal):
            raise ValueError("Downloads from local or private addresses are not allowed.")
        return
    try:
        port = parsed.port or 443
    except ValueError as error:
        raise ValueError("Invalid download URL port.") from error
    if _goes_through_a_proxy(url):
        return
    try:
        entries = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return  # The download says so itself, and tries again.
    for entry in entries:
        address = str(entry[4][0]).split("%", 1)[0]
        if not _is_public_ip(address) and not _stand_in_address(address):
            raise ValueError("Downloads from local or private addresses are not allowed.")


def _open_download_response(url: str, headers: dict, *, timeout=(15, 60)):
    """Open a streaming GET, validating each redirect hop for HTTPS downloads."""
    import requests
    from urllib.parse import urljoin, urlsplit

    current_url = url
    current_headers = dict(headers)
    check_redirects = urlsplit(url).scheme.lower() == "https"
    if not check_redirects:
        return requests.get(current_url, stream=True, timeout=timeout, headers=current_headers)
    for _ in range(_MAX_REDIRECTS + 1):
        response = requests.get(
            current_url,
            stream=True,
            timeout=timeout,
            headers=current_headers,
            allow_redirects=False,
        )
        if response.status_code not in (301, 302, 303, 307, 308):
            return response
        location = response.headers.get("location")
        response.close()
        if not location:
            raise DownloadRefused("The server redirected without a target address.")
        next_url = urljoin(current_url, location)
        validate_public_download_url(next_url)
        if (urlsplit(next_url).hostname or "").lower() != (
            urlsplit(current_url).hostname or ""
        ).lower():
            current_headers.pop("Authorization", None)
        current_url = next_url
    raise DownloadRefused("Too many redirects while downloading this file.")


def _transfer_file_once(request, staging, progress, cancelled):
    """Transport contract: return a complete staged file, never write the final path."""
    from ruinedfooocus.features.models.component_status import started_offline

    if started_offline():
        # The last door: whoever asked, --offline means no downloads.
        from ruinedfooocus.core.translation_manager import localize

        raise RuntimeError(
            localize(
                "Offline mode: downloads need a connection ({name}).",
                None,
                name=request.destination.name,
            )
        )
    if urlparse(request.url).hostname == "huggingface.co":
        from ruinedfooocus.core.hub_download import _transfer_hub_file

        return _transfer_hub_file(
            request.url,
            staging,
            progress,
            cancelled,
            expected_size=request.expected_size,
            sha256=request.sha256,
        )

    temporary = staging / "artifact.part"
    receipt = staging / "artifact.part.json"
    limit = request.expected_size or DEFAULT_DOWNLOAD_BYTES
    started = time.monotonic()
    deadline = started + DEFAULT_DOWNLOAD_SECONDS

    def check_transfer():
        _check_cancelled(cancelled)
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError("Artifact download exceeded its time limit")
        return now

    try:
        offset, validator = _read_http_resume_state(
            temporary, receipt, request.url, request.expected_size, limit
        )
        if offset and offset == _recorded_total(receipt):
            # Stopped between the last byte and the move: nothing is left to fetch.
            receipt.unlink(missing_ok=True)
            return temporary
        headers = {"Accept-Encoding": "identity", **_service_auth(request.url)}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
            if validator:
                headers["If-Range"] = validator
        # Ask for the bytes as stored: a compressed transfer reports the compressed
        # length while the body arrives decoded, so the two could never be compared.
        with _open_download_response(request.url, headers, timeout=(15, 60)) as response:
            if response.status_code in (401, 403):
                try:
                    from ruinedfooocus.core.secrets import _civitai_host, _huggingface_host
                    from ruinedfooocus.core.translation_manager import localize

                    if _huggingface_host(request.url):
                        raise licence_needed(request.destination.name)
                    if _civitai_host(request.url):
                        raise DownloadRefused(
                            localize(
                                "Civitai refused this file. Paid and early-access files download "
                                "only after the account has access on the model's Civitai page; "
                                "otherwise check the Civitai key saved in Settings."
                            )
                        )
                except ImportError:
                    pass
            if response.status_code == 416:
                raise OSError("The partial download does not fit the file any more; try again.")
            if response.status_code >= 400:
                raise DownloadRefused(_http_refusal(response.status_code, request.url))
            page = response.headers.get("content-type", "").split(";")[0].strip().lower()
            if page == "text/html" and request.destination.suffix.lower() not in (".html", ".htm"):
                raise sign_in_page(request.destination.name)
            last_update = check_transfer()
            encoded = response.headers.get("content-encoding", "identity").lower() != "identity"
            declared = response.headers.get("content-length")
            if declared is not None:
                if not declared.isascii() or not declared.isdecimal():
                    raise OSError("Invalid artifact download length")
                declared = declared.lstrip("0") or "0"
                wire_limit = max(limit, DEFAULT_DOWNLOAD_BYTES) if encoded else limit
                if len(declared) > len(str(wire_limit)) or int(declared) > wire_limit:
                    raise OSError("Declared artifact download exceeds its size limit")
                declared = int(declared)

            resuming = response.status_code == 206 and offset > 0 and not encoded
            if resuming:
                range_end, parsed_total = _parse_content_range(
                    response.headers.get("content-range"), offset
                )
                total = parsed_total
                if total is not None and total > limit:
                    raise OSError("Declared artifact download exceeds its size limit")
                if declared is not None and declared != (range_end - offset + 1):
                    raise OSError("Declared Content-Length does not match resumed range")
            else:
                offset = 0
                total = None if encoded else declared

            if total is not None and request.expected_size is not None and total != limit:
                raise OSError("Declared artifact download does not match its expected size")

            save_json(
                receipt,
                {
                    "url": request.url,
                    "expected_size": request.expected_size,
                    "etag": response.headers.get("etag"),
                    "last_modified": response.headers.get("last-modified"),
                    "total": total,
                },
            )

            received = offset
            _require_room(staging, max(0, (total or 0) - offset), request.destination.name)
            progress(received, total or 0, 0)
            with temporary.open("ab" if resuming else "wb") as output:
                # read1 hands over what has arrived (up to 1 MiB): a full-size read
                # waits for the whole MiB, so on a slow link Stop took seconds and
                # the destination stayed busy for a new request meanwhile.
                size = min(1024 * 1024, limit + 1)
                watch, durable = StallWatch(temporary), DurableWriter(output)
                while chunk := response.raw.read1(size, decode_content=True):
                    now = check_transfer()
                    if received + len(chunk) > limit:
                        raise OSError("Artifact download exceeds its size limit")
                    received += durable.write(chunk)
                    download_limits.throttle(len(chunk), check_transfer)
                    watch.update(received)
                    if now - last_update >= 0.5:
                        progress(
                            received,
                            total or 0,
                            (received - offset) / max(now - started, 0.001),
                        )
                        last_update = now
                durable.flush()
            if total is not None and received != total:
                raise ConnectionError("Incomplete model download; retry to resume")
        check_transfer()
        receipt.unlink(missing_ok=True)
        return temporary
    except CancelledError:
        raise
    except BaseException as error:
        from ruinedfooocus.core.task_errors import disk_full

        if not (
            transient_network_error(error) or isinstance(error, DownloadRefused) or disk_full(error)
        ):
            # A network fault, a refusal or a full drive keeps the bytes for a retry.
            temporary.unlink(missing_ok=True)
            receipt.unlink(missing_ok=True)
        raise


# No threads are started until the first submission.
preparation_service = PreparationService()

from ruinedfooocus.core.download_sync import install_default_sync as _install_default_sync

_install_default_sync(preparation_service)


def _service_auth(url):
    """The user's saved key for this URL's service (Civitai or Hugging Face), never for other hosts."""
    try:
        from ruinedfooocus.core.secrets import auth_headers

        return auth_headers(url)
    except Exception:
        return {}
