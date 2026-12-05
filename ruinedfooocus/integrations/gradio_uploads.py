"""Bound browser uploads and keep Gradio's content-addressed file handling.

Gradio stores an upload in a folder named after the SHA-256 of its bytes. The
image editor sends the same picture several times at once (for example a blank
layer as both `layer_0.png` and `image.png`). On Windows a file cannot be
renamed over an existing one, so the second arrival falls back to copying over
a file another request has open, fails with WinError 32 and leaves its
temporary file in the upload folder. As the folder name is the content hash, a
file already stored under the same name has the same bytes, and the arrival
can simply be dropped.

A browser that cancels an upload ends the request mid-stream. Gradio then
raises `ClientDisconnect`, which the server logs as an application error, and
keeps the partial temporary file. Nobody is left to answer, so the request ends
quietly and the partial file is removed.
"""

from contextvars import ContextVar
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import threading
import time

from filelock import FileLock, Timeout
from starlette.exceptions import HTTPException

from ruinedfooocus.integrations.web_access import authenticated_owner

_INSTALLED = False
MAX_UPLOAD_FILE_BYTES = 512 * 1024**2
MAX_UPLOAD_REQUEST_BYTES = 3 * MAX_UPLOAD_FILE_BYTES + 4 * 1024**2
MAX_OWNER_BYTES = 4 * 1024**3
MAX_CACHE_BYTES = 16 * 1024**3
MAX_OWNER_FILES = 1024
MAX_CACHE_FILES = 4096
MIN_FREE_BYTES = 1024**3
MAX_FILES_PER_UPLOAD = 32
MAX_UPLOAD_AGE_SECONDS = 24 * 3600
_DISK_CHECK_STRIDE = 4 * 1024**2
_UPLOAD_ACTIVE = ContextVar("rf_upload_active", default=False)
_SLOTS = threading.BoundedSemaphore(4)
_DISK_LOCK = threading.Lock()
_RESERVED = 0


def _same_stored_file(source, destination):
    """True when the destination already holds this upload.

    The destination folder is named after the upload's SHA-256, so a stored
    file of the same size under it is the same content.
    """
    try:
        return destination.is_file() and destination.stat().st_size == source.stat().st_size
    except OSError:
        return False


def _discard(path):
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        # Still open elsewhere; the cache folder is disposable and cleared later.
        pass


def move_to_cache(files, destinations):
    """Gradio's `move_uploaded_files_to_cache`, tolerant of identical uploads."""
    for file, dest in zip(files, destinations, strict=False):
        source, destination = Path(file), Path(dest)
        if _same_stored_file(source, destination):
            _discard(source)
            continue
        try:
            shutil.move(source, destination)
        except OSError:
            # Another request stored the same bytes while this one was moving.
            if not _same_stored_file(source, destination):
                raise
            _discard(source)


def _discard_partial_uploads(parser):
    for file in getattr(parser, "_files_to_close_on_error", ()):
        try:
            file.close()
        except OSError:
            pass
        _discard(file.name)


def _usage(root, file_limit):
    """Read the durable ownership tree, bounded even if files were changed on disk."""
    files = size = entries = 0
    if not root.exists():
        return files, size

    def fail(error):
        raise HTTPException(503, "Upload storage is unavailable.") from error

    for directory, folders, names in os.walk(root, onerror=fail):
        parent = Path(directory)
        folders[:] = [name for name in folders if (parent / name).resolve() == parent / name]
        entries += len(folders) + len(names)
        if entries > 3 * file_limit:
            raise HTTPException(413, "Upload storage has reached its file limit.")
        for name in names:
            path = parent / name
            if path.is_symlink():
                continue
            try:
                files += 1
                size += path.stat().st_size
            except FileNotFoundError:
                files -= 1
    return files, size


def _prune_expired(root, max_age_seconds):
    """Remove expired cached uploads under `root` and any emptied folders."""
    if max_age_seconds is None or max_age_seconds < 0 or not root.exists():
        return 0
    cutoff = time.time() - max_age_seconds
    removed = 0
    for directory, _folders, names in os.walk(root, topdown=False):
        parent = Path(directory)
        if parent.is_symlink():
            continue
        for name in names:
            path = parent / name
            if path.is_symlink():
                continue
            try:
                if path.stat().st_mtime < cutoff:
                    path.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                pass
        if parent != root:
            try:
                parent.rmdir()
            except OSError:
                pass
    return removed


def _publish_uploads(root, owner_dir, staging, output_files):
    """Keep original Gradio names and hashes, with a durable account directory."""
    collection = root / "rf-owned-uploads"
    owner_root = collection / owner_dir
    sources = {Path(path): owner_root / Path(path).relative_to(staging) for path in output_files}
    if collection.is_symlink() or collection.resolve() != collection:
        raise HTTPException(503, "Upload storage is unavailable.")
    collection.mkdir(exist_ok=True)
    try:
        with FileLock(str(root / ".rf-upload-commit.lock"), timeout=10):
            if any(dest.resolve() != dest for dest in sources.values()):
                raise HTTPException(503, "Upload storage is unavailable.")
            additions = {
                source: dest
                for source, dest in sources.items()
                if not _same_stored_file(source, dest)
            }
            if additions:
                owner_count, owner_bytes = _usage(owner_root, MAX_OWNER_FILES)
                count, cache_bytes = _usage(collection, MAX_CACHE_FILES)
                size = sum(path.stat().st_size for path in additions)
                if (
                    owner_count + len(additions) > MAX_OWNER_FILES
                    or owner_bytes + size > MAX_OWNER_BYTES
                ):
                    if _prune_expired(owner_root, MAX_UPLOAD_AGE_SECONDS):
                        owner_count, owner_bytes = _usage(owner_root, MAX_OWNER_FILES)
                        count, cache_bytes = _usage(collection, MAX_CACHE_FILES)
                if (
                    owner_count + len(additions) > MAX_OWNER_FILES
                    or owner_bytes + size > MAX_OWNER_BYTES
                ):
                    raise HTTPException(413, "Your stored upload quota has been reached.")
                if count + len(additions) > MAX_CACHE_FILES or cache_bytes + size > MAX_CACHE_BYTES:
                    if _prune_expired(collection, MAX_UPLOAD_AGE_SECONDS):
                        count, cache_bytes = _usage(collection, MAX_CACHE_FILES)
                if count + len(additions) > MAX_CACHE_FILES or cache_bytes + size > MAX_CACHE_BYTES:
                    raise HTTPException(413, "Shared upload storage is full.")

                stored = []
                try:
                    for source, dest in additions.items():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        move_to_cache([source], [dest])
                        stored.append(dest)
                except BaseException:
                    for dest in reversed(stored):
                        _discard(dest)
                        try:
                            dest.parent.rmdir()
                        except OSError:
                            pass
                    raise
    except Timeout as error:
        raise HTTPException(503, "Upload storage is busy. Try again.") from error
    return [str(sources[Path(path)]) for path in output_files]


async def _stage_upload(original, request, upload_dir, max_file_size, upload_id, upload_progress):
    from starlette.concurrency import run_in_threadpool
    from starlette.requests import Request

    global _RESERVED

    length = request.headers.get("content-length")
    if length is not None:
        maximum = str(MAX_UPLOAD_REQUEST_BYTES)
        if not length.isascii() or not length.isdecimal():
            raise HTTPException(400, "Invalid upload length.")
        length = length.lstrip("0") or "0"
        if (len(length), length) > (len(maximum), maximum):
            raise HTTPException(413, "Upload request exceeds the size limit.")

    if not _SLOTS.acquire(blocking=False):
        raise HTTPException(429, "Too many uploads in progress. Try again.")
    consumed = held = 0
    marker = _UPLOAD_ACTIVE.set(True)
    try:
        root = Path(upload_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        owner = authenticated_owner(request)
        key = "login:" + owner[1] if owner is not None else "local"
        owner_dir = hashlib.sha256(key.encode()).hexdigest()

        since_disk_check = _DISK_CHECK_STRIDE
        last_free = None

        async def receive():
            nonlocal consumed, held, since_disk_check, last_free
            global _RESERVED
            event = await request.receive()
            size = len(event.get("body", b""))
            consumed += size
            if consumed > MAX_UPLOAD_REQUEST_BYTES:
                raise HTTPException(413, "Upload request exceeds the size limit.")
            with _DISK_LOCK:
                _RESERVED -= held
                held = 0
                if size:
                    since_disk_check += size
                    near_limit = (
                        last_free is None
                        or last_free - _RESERVED - size < MIN_FREE_BYTES + 64 * 1024**2
                    )
                    if since_disk_check >= _DISK_CHECK_STRIDE or near_limit:
                        last_free = shutil.disk_usage(root).free
                        since_disk_check = 0
                    if last_free - _RESERVED - size < MIN_FREE_BYTES:
                        raise HTTPException(413, "Upload storage is low on disk space.")
                _RESERVED += size
                held = size
            return event

        file_limit = (
            MAX_UPLOAD_FILE_BYTES
            if max_file_size is None
            else min(max_file_size, MAX_UPLOAD_FILE_BYTES)
        )
        with TemporaryDirectory(prefix=".rf-upload-", dir=root) as directory:
            staging = Path(directory)
            outputs, sources, destinations = await original(
                Request(request.scope, receive=receive),
                staging,
                file_limit,
                upload_id,
                force_move=False,
                upload_progress=upload_progress,
            )
            await run_in_threadpool(move_to_cache, sources, destinations)
            paths = await run_in_threadpool(_publish_uploads, root, owner_dir, staging, outputs)
        return paths, [], []
    finally:
        with _DISK_LOCK:
            _RESERVED -= held
        _UPLOAD_ACTIVE.reset(marker)
        _SLOTS.release()


def install():
    """Patch Gradio's upload handling once; later calls do nothing."""
    global _INSTALLED
    if _INSTALLED:
        return
    import gradio.route_utils as route_utils
    import gradio.routes as routes
    from asyncio import CancelledError
    from starlette.requests import ClientDisconnect

    route_utils.move_uploaded_files_to_cache = move_to_cache
    # `routes` imported the function by name before this patch.
    routes.move_uploaded_files_to_cache = move_to_cache
    parser_class = route_utils.GradioMultiPartParser
    original_parse = parser_class.parse
    original_upload = routes.upload_fn

    async def upload(
        request, upload_dir, max_file_size, upload_id, force_move=True, upload_progress=None
    ):
        return await _stage_upload(
            original_upload, request, upload_dir, max_file_size, upload_id, upload_progress
        )

    async def parse(self):
        if _UPLOAD_ACTIVE.get():
            self.max_files = min(self.max_files, MAX_FILES_PER_UPLOAD)
            self.max_fields = 0
        try:
            return await original_parse(self)
        except (ClientDisconnect, CancelledError, HTTPException):
            _discard_partial_uploads(self)
            raise
        finally:
            if _UPLOAD_ACTIVE.get() and self.upload_progress is not None:
                self.upload_progress.set_done(self.upload_id)

    routes.upload_fn = upload
    parse.__wrapped__ = original_parse
    parser_class.parse = parse
    _INSTALLED = True


class UploadGuard:
    """ASGI middleware: a request whose browser went away ends without an error.

    Constructing it installs the upload fixes above, so every launcher that
    lists this middleware gets both.
    """

    def __init__(self, app):
        install()
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        from starlette.requests import ClientDisconnect

        try:
            await self.app(scope, receive, send)
        except ClientDisconnect:
            # The browser cancelled the request; there is no one to answer.
            return
