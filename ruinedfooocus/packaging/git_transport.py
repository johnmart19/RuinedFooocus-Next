"""Bound optional Git network work without leaving a live background fetch."""

from pathlib import Path
import os
import queue
import subprocess
import sys
import threading
import time
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass

# Seconds without any progress, not for the whole transfer: a slow line may take as long
# as it needs, a dead one ends soon.
FETCH_TIMEOUT = 10
CLONE_TIMEOUT = 120
_PROGRESS = "progress "


def proxy_for(url):
    """The proxy pip would use for this address, or None. libgit2 looks for none itself."""
    host = urlsplit(url).hostname
    if not host or proxy_bypass(host):
        return None
    proxies = getproxies()
    proxy = proxies.get(urlsplit(url).scheme) or proxies.get("all")
    return proxy if not proxy or "://" in proxy else "http://" + proxy


def bounded_git_operation(operation, path, source, *, timeout=None):
    """Only the child imports libgit2; terminating it also stops blocked I/O.

    ``timeout`` is how long the child may show no progress. Fetch updates objects/remote
    refs. Worktree/branch publication remains in the caller, after its local-change
    checks. Clone callers supply a staging path.
    """
    if operation not in {"fetch", "clone"}:
        raise ValueError(f"Unknown Git network operation: {operation}")
    if timeout is None:
        timeout = FETCH_TIMEOUT if operation == "fetch" else CLONE_TIMEOUT
    process = subprocess.Popen(
        [sys.executable, "-u", str(Path(__file__).resolve()), operation, str(path), source],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        env=dict(os.environ, PYTHONIOENCODING="utf-8"),
    )
    lines = queue.Queue()

    def read():
        for line in process.stdout:
            lines.put(line.rstrip())
        lines.put(None)

    reader = threading.Thread(target=read, name="rf-git-progress", daemon=True)
    reader.start()
    messages, shown = [], time.monotonic()
    try:
        while (line := lines.get(timeout=timeout)) is not None:
            if not line.startswith(_PROGRESS):
                messages.append(line)
            elif time.monotonic() - shown >= 10:
                shown = time.monotonic()
                print(f"  {line[len(_PROGRESS) :]}", flush=True)
        process.wait(timeout=timeout)
    except (queue.Empty, subprocess.TimeoutExpired) as error:
        raise TimeoutError(f"Git {operation} made no progress for {timeout:g} seconds.") from error
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        reader.join(timeout=5)
        process.stdout.close()
    if process.returncode:
        detail = "\n".join(messages).strip()[-2000:]
        raise RuntimeError(f"Git {operation} failed: {detail or 'worker exited unexpectedly'}")


def _callbacks():
    import pygit2

    class Progress(pygit2.RemoteCallbacks):
        last = 0.0

        def tell(self, text):
            if time.monotonic() - self.last >= 1:
                self.last = time.monotonic()
                print(_PROGRESS + text, flush=True)

        def transfer_progress(self, stats):
            self.tell(
                f"{stats.received_objects} of {stats.total_objects} objects, "
                f"{stats.received_bytes / 2**20:.0f} MB"
            )

        def sideband_progress(self, string):
            self.tell("waiting for the server")

    return Progress()


def _worker(operation, path, source):
    import pygit2

    pygit2.option(pygit2.GIT_OPT_SET_OWNER_VALIDATION, 0)
    repo = None
    try:
        if operation == "clone":
            repo = pygit2.clone_repository(
                source, path, callbacks=_callbacks(), proxy=proxy_for(source)
            )
        elif operation == "fetch":
            repo = pygit2.Repository(path)
            remote = repo.remotes[source]
            remote.fetch(callbacks=_callbacks(), proxy=proxy_for(remote.url))
        else:
            raise ValueError(f"Unknown Git network operation: {operation}")
    finally:
        if repo is not None:
            repo.free()


if __name__ == "__main__":
    try:
        _worker(*sys.argv[1:])
    except Exception as error:
        print(str(error), flush=True)
        raise SystemExit(1) from None
