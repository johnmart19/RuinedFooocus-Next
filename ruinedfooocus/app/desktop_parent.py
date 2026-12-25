"""On Linux the backend ends when the desktop app is gone.

The app stops its backend when it closes. After a crash, or a kill, no code of the app runs:
the backend would go on holding the graphics card's memory, without a window. Windows ends
it by itself (frontend/src-tauri/src/session_job.rs)."""

import os
import signal
import threading


def _end_group():
    # The app starts the backend as the leader of its own process group.
    os.killpg(os.getpgrp(), signal.SIGKILL)


def watch(environ=os.environ, *, end=_end_group, every=2.0):
    """Start watching the app named in RF_DESKTOP_PID; the thread, or None."""
    if os.name == "nt" or not environ.get("RF_DESKTOP_PID", "").isdigit():
        return None
    try:
        import psutil
    except ImportError:  # Comes with ComfyUI's packages.
        return None
    try:
        # Keeps the start time too: another program may get the same number later.
        app = psutil.Process(int(environ["RF_DESKTOP_PID"]))
    except psutil.NoSuchProcess:
        app = None

    def wait():
        pause = threading.Event()
        while app is not None and app.is_running() and app.status() != psutil.STATUS_ZOMBIE:
            pause.wait(every)
        end()

    def guarded():
        try:
            wait()
        except psutil.NoSuchProcess:
            end()

    thread = threading.Thread(target=guarded, name="rf-desktop-app", daemon=True)
    thread.start()
    return thread
