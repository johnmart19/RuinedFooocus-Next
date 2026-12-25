"""One small llama-server that turns text into vectors for document search.

It runs beside the loaded chat model, so it takes the processor unless the graphics card
has room to spare. It stops after two idle minutes, on the card as soon as it is done.
"""

import contextlib
import math
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time
import weakref

import requests

from ruinedfooocus.core.child_process import start_process
from ruinedfooocus.core.paths import data_path

IDLE_SECONDS = 120
SLOTS = 4
MAX_TOKENS = 1024  # Of one text: passages have about 100, a long question a few hundred.
BATCH = 16  # Texts per request, so Stop is noticed soon on a slow processor.
# Beside the weights: the work buffers of the graphics card's driver and of llama.cpp.
CARD_OVERHEAD = 512 * 1024**2


def card_has_room(model, settings):
    """Whether the card holds the model without taking memory a loaded model, the desktop or
    a game needs."""
    from ruinedfooocus.app import game_watch, resource_monitor
    from ruinedfooocus.backends.llama.llama_server import vram_margin_mb

    if game_watch.running():
        return False
    try:
        vram = resource_monitor.sample().get("vram") or {}
        free = vram.get("free")
        if free is None:
            return False
        margin = vram_margin_mb(settings, vram.get("total")) * 1024**2
        return free - margin >= Path(model).stat().st_size * 1.2 + CARD_OVERHEAD
    except Exception:
        return False


def server_command(executable, model, *, gpu, port, token, pooling=None, max_tokens=MAX_TOKENS):
    command = [
        str(executable),
        "--model",
        str(Path(model).resolve()),
        "--embedding",
        "--parallel",
        str(SLOTS),
        "--kv-unified",
        "--ctx-size",
        str(SLOTS * max_tokens),
        # A text must fit one physical batch: these models read it in both directions.
        "--batch-size",
        str(max(2048, max_tokens)),
        "--ubatch-size",
        str(max(2048, max_tokens)),
        "--fit",
        "off",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--api-key",
        token,
        "--no-webui",
    ]
    if pooling:
        command += ["--pooling", pooling]
    if gpu:
        return [*command, "--n-gpu-layers", "all"]
    return [
        *command,
        "--device",
        "none",
        "--n-gpu-layers",
        "0",
        "--no-kv-offload",
        "--no-op-offload",
    ]


class EmbeddingServer:
    def __init__(self, model, settings, *, gpu, pooling=None, max_tokens=MAX_TOKENS, check=None):
        from ruinedfooocus.backends.llama.llama_installer import canonical_backend
        from ruinedfooocus.backends.llama.llama_server import (
            LIVE_LOGS,
            exit_reason,
            prune_server_logs,
            resolve_runtime,
            without_shader_generator,
        )

        self.max_tokens = min(max_tokens, MAX_TOKENS)
        check = check or (lambda: None)
        # Chat's own build, also for work on the processor: a second one would be a download.
        executable, environment, usable, backend, _ = resolve_runtime(
            not settings.get("cpu_only_build"),
            canonical_backend(settings.get("llama_backend") or "Auto"),
            check_cancelled=check,
        )
        self.gpu = bool(gpu and usable)
        environment = without_shader_generator(environment, backend)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        token = secrets.token_urlsafe(32)
        self.url = f"http://127.0.0.1:{port}"
        self.session = requests.Session()
        self.session.trust_env = False
        self.session.headers["Authorization"] = "Bearer " + token
        log_path = data_path("cache", "llama.cpp", f"server-{port}.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        prune_server_logs(log_path)
        with log_path.open("w", encoding="utf-8") as log:
            self.process, job = start_process(
                server_command(
                    executable,
                    model,
                    gpu=self.gpu,
                    port=port,
                    token=token,
                    pooling=pooling,
                    max_tokens=self.max_tokens,
                ),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
        LIVE_LOGS[log_path.resolve()] = self.process
        self._cleanup = weakref.finalize(self, _stop, self.process, self.session, job)
        try:
            deadline = time.monotonic() + 120
            while True:
                check()
                if self.process.poll() is not None:
                    raise RuntimeError(
                        exit_reason(log_path)
                        or f"The document search model did not start; see {log_path}."
                    )
                with contextlib.suppress(requests.ConnectionError, requests.Timeout):
                    if self.session.get(self.url + "/health", timeout=2).ok:
                        break
                if time.monotonic() > deadline:
                    raise TimeoutError(f"The document search model did not start; see {log_path}.")
                time.sleep(0.1)
        except BaseException:
            self.close()
            raise
        print(
            f"[Chat] Document search: {Path(model).name} on "
            + ("the graphics card" if self.gpu else "the processor")
        )

    def close(self):
        self._cleanup()

    def _post(self, endpoint, data):
        reply = self.session.post(self.url + endpoint, json=data, timeout=(5, 300))
        if not reply.ok:
            raise RuntimeError(
                f"The document search model refused a text: {reply.status_code}: {reply.text[:300]}"
            )
        return reply.json()

    def _fitted(self, text):
        """The text, or its beginning when the model cannot read all of it at once."""
        room = self.max_tokens - 8  # The model's own start and end tokens.
        if len(text.encode("utf-8")) <= room:
            return text  # A token is at least a byte.
        while (count := len(self._post("/tokenize", {"content": text})["tokens"])) > room:
            text = text[: min(len(text) - 1, int(len(text) * room / count))]
        return text

    def embed(self, texts, check=None):
        """One vector of length 1 per text, all of the same size."""
        vectors = []
        for start in range(0, len(texts), BATCH):
            if check is not None:
                check()
            part = [self._fitted(text) for text in texts[start : start + BATCH]]
            rows = self._post("/v1/embeddings", {"input": part})["data"]
            rows = [row["embedding"] for row in sorted(rows, key=lambda row: row["index"])]
            if len(rows) != len(part) or not all(rows):
                raise RuntimeError("The document search model answered without vectors.")
            vectors += rows
        if any(len(row) != len(vectors[0]) for row in vectors):
            raise RuntimeError("The document search model changed its vector size.")
        if not all(math.isfinite(value) for row in vectors for value in row):
            raise RuntimeError("The document search model answered with invalid numbers.")
        return vectors


def _stop(process, session, job):
    from ruinedfooocus.backends.llama.llama_server import Server

    Server._stop(process, session, job)


_lock = threading.RLock()
_state = {"server": None, "key": None, "timer": None, "held": 0}


@contextlib.contextmanager
def held():
    """Several embed() calls in a row: a server on the graphics card stays until the end."""
    with _lock:
        _state["held"] += 1
    try:
        yield
    finally:
        with _lock:
            _state["held"] -= 1
            _finish()


def stop():
    """End the server, if one runs. Waits for a request it is answering."""
    with _lock:
        timer, server = _state["timer"], _state["server"]
        _state.update(server=None, key=None, timer=None)
        if timer is not None:
            timer.cancel()
        if server is not None:
            server.close()


def _finish():
    """After work: free the card at once, the processor's memory after a while."""
    server = _state["server"]
    if server is None or _state["held"]:
        return
    if server.gpu:
        stop()  # Its memory belongs to the chat or image model.
        return
    if _state["timer"] is not None:
        _state["timer"].cancel()
    timer = threading.Timer(IDLE_SECONDS, lambda: _stop_idle(timer))
    timer.daemon = True
    _state["timer"] = timer
    timer.start()


def running():
    server = _state["server"]
    return server is not None and server.process.poll() is None


def _stop_idle(timer):
    with _lock:
        if _state["timer"] is timer:  # Else it was used again meanwhile.
            stop()


def embed(model, texts, settings, *, gpu, pooling=None, max_tokens=MAX_TOKENS, check=None):
    """Vectors of ``texts`` from ``model``. ``gpu`` allows the graphics card, which is used
    only with room to spare; a failure there is repeated on the processor."""
    stat = Path(model).stat()
    key = (str(Path(model).resolve()), stat.st_size, stat.st_mtime_ns, pooling, max_tokens)
    key += (settings.get("llama_backend"), bool(settings.get("cpu_only_build")))
    with _lock:
        if _state["timer"] is not None:
            _state["timer"].cancel()
            _state["timer"] = None
        if not running() or _state["key"] != key or (_state["server"].gpu and not gpu):
            stop()
        try:
            for card in (True, False) if gpu else (False,):
                try:
                    if _state["server"] is None:
                        # A few texts are not worth a second start on the card.
                        if card and (len(texts) <= BATCH or not card_has_room(model, settings)):
                            continue
                        _state["server"] = EmbeddingServer(
                            model,
                            settings,
                            gpu=card,
                            pooling=pooling,
                            max_tokens=max_tokens,
                            check=check,
                        )
                        _state["key"] = key
                    return _state["server"].embed(texts, check)
                except (RuntimeError, TimeoutError, OSError) as error:
                    failed_on_card = _state["server"].gpu if _state["server"] else card
                    stop()
                    if check is not None:
                        check()
                    if not failed_on_card:
                        raise
                    print(f"[Chat] Document search goes on on the processor: {error}")
            raise RuntimeError("The document search model did not start.")
        finally:
            _finish()
