"""Run audio.cpp's server for the installed models and call it.

The server starts on first use with every installed model registered (loaded on
first request, one resident at a time) and restarts when the installed set
changes. RF stops it before other GPU work so its memory and ComfyUI's never
compete for VRAM.
"""

import atexit
import json
import socket
import subprocess
import threading
import time
from pathlib import Path

from ruinedfooocus.backends.audiocpp import models, runtime

_LOCK = threading.Lock()
_SERVER = {"process": None, "port": None, "signature": None, "log": None}
START_SECONDS = 120


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _config(port, entries):
    info = runtime.installed()
    return {
        "host": "127.0.0.1",
        "port": port,
        "backend": info["backend"],
        "device": 0,
        "lazy_load": True,
        "max_loaded_models": 1,
        "models": [
            {
                "id": entry["id"],
                "family": entry["family"],
                "path": entry["path"],
                "task": entry["task"],
                "mode": "offline",
            }
            for entry in entries
        ],
    }


def _cache() -> Path:
    import ruinedfooocus.app.state as shared

    cache = Path(shared.path_manager.model_paths["cache_path"]) / "audio.cpp"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _stop_leftover():
    """Stop a server an earlier RF process started and could not stop (killed)."""
    marker = _cache() / "server.pid"
    try:
        pid = int(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    try:
        import psutil

        process = psutil.Process(pid)
        if process.name().lower().startswith("audiocpp_server"):
            process.terminate()
            process.wait(timeout=15)
    except Exception:  # Gone already, or not ours.
        pass
    marker.unlink(missing_ok=True)


def _environment():
    """The server's environment: eSpeak-ng's library and data (espeakng-loader) for
    the TTS models that phonemize with it, unless the user set their own."""
    import os

    env = dict(os.environ)
    try:
        import espeakng_loader

        env.setdefault("AUDIOCPP_ESPEAK_LIBRARY", str(espeakng_loader.get_library_path()))
        env.setdefault("AUDIOCPP_ESPEAK_DATA", str(espeakng_loader.get_data_path()))
    except ImportError:  # Models that need eSpeak-ng then say so.
        pass
    return env


def running() -> bool:
    process = _SERVER["process"]
    return process is not None and process.poll() is None


def stop():
    with _LOCK:
        process = _SERVER["process"]
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
        if _SERVER["log"] is not None:
            _SERVER["log"].close()
        _SERVER.update(process=None, port=None, signature=None, log=None)
    try:
        _stop_leftover()  # Also one a killed RF process left running.
    except Exception:  # No path manager yet (startup, tests).
        pass


atexit.register(stop)


def _healthy(port):
    import requests

    try:
        return requests.get(f"http://127.0.0.1:{port}/health", timeout=2).ok
    except requests.RequestException:
        return False


def ensure_running() -> int:
    """The port of a server that serves every installed model."""
    server = runtime.server_path()
    if server is None:
        raise RuntimeError("Install audio.cpp in Models → Audio first.")
    entries = models.installed_models()
    if not entries:
        raise RuntimeError("Install an audio.cpp model in Models → Audio first.")
    signature = json.dumps([str(server), entries], sort_keys=True)
    if running() and _SERVER["signature"] == signature:
        return _SERVER["port"]
    stop()
    _stop_leftover()
    with _LOCK:
        port = _free_port()
        cache = _cache()
        config = cache / "server.json"
        config.write_text(json.dumps(_config(port, entries), indent=2), encoding="utf-8")
        log = (cache / "server.log").open("ab")
        process = subprocess.Popen(
            [str(server), "--config", str(config)],
            cwd=str(server.parent),
            env=_environment(),
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        _SERVER.update(process=process, port=port, signature=signature, log=log)
        (cache / "server.pid").write_text(str(process.pid), encoding="utf-8")
    deadline = time.monotonic() + START_SECONDS
    while time.monotonic() < deadline:
        if process.poll() is not None:
            stop()
            raise RuntimeError(
                f"audio.cpp's server stopped while starting; see {cache / 'server.log'}"
            )
        if _healthy(port):
            return port
        time.sleep(0.5)
    stop()
    raise RuntimeError("audio.cpp's server did not start in time.")


def speech(model_id: str, text: str, *, options=None, seed=None, voice=None) -> bytes:
    """WAV bytes for ``text`` spoken by an installed text-to-speech model."""
    import requests

    port = ensure_running()
    body = {"model": model_id, "input": text}
    if options:
        body["options"] = options
    if voice:
        body["voice"] = voice
    if seed is not None:
        body["seed"] = str(seed)
    response = requests.post(f"http://127.0.0.1:{port}/v1/audio/speech", json=body, timeout=1800)
    if not response.ok:
        try:
            message = response.json().get("error", {})
            message = message.get("message") if isinstance(message, dict) else message
        except ValueError:
            message = response.text[:300]
        raise RuntimeError(f"audio.cpp: {message or response.status_code}")
    return response.content
