"""Run audio.cpp's server for the installed models and call it.

The server starts on first use with every installed model registered (loaded on
first request, one resident at a time) and restarts when the installed set
changes. RF stops it before other GPU work so its memory and ComfyUI's never
compete for VRAM.
"""

import atexit
import base64
import contextlib
import functools
import json
import re
import socket
import subprocess
import threading
import time
import uuid
import wave
from fractions import Fraction
from pathlib import Path

from ruinedfooocus.backends.audiocpp import models, runtime
from ruinedfooocus.core.child_process import start_process

_DATA_URI_RE = re.compile(r"^data:[^;]+;base64,", re.IGNORECASE)
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9._-]+")
_PROGRESS_LINE = re.compile(r"^\[(?:TRACE|TIMING) ts=[^\]]+\] (\S+) (.*)$")
# model_specs/*.json declare task names; audiocpp_server routes by short codes.
SERVER_TASKS = {task: info["route"] for task, info in models.TASKS.items()}

_LOCK = threading.Lock()
_SERVER = {"process": None, "port": None, "signature": None, "log": None, "job": None}
# Session (and load) options per registered model id; a change reloads that model.
_SESSIONS: dict[str, dict] = {}
# Jobs using the server right now; updating the runtime or removing a model waits.
_ACTIVE = {"count": 0, "maintenance": 0}
_ACTIVE_LOCK = threading.Condition(threading.Lock())


@contextlib.contextmanager
def in_use():
    """Mark the server busy while a job prepares and runs a request; a job that
    starts while the runtime is updated or a model removed waits for that."""
    with _ACTIVE_LOCK:
        while _ACTIVE["maintenance"]:
            _ACTIVE_LOCK.wait(0.5)
        _ACTIVE["count"] += 1
    try:
        yield
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE["count"] -= 1
            _ACTIVE_LOCK.notify_all()


@contextlib.contextmanager
def exclusive(*, wait: bool = False, cancelled=lambda: False):
    """Hold off audio.cpp jobs while the runtime or a model is replaced.

    Without ``wait`` a running job raises RuntimeError at once; with it this waits
    for running jobs to finish (new ones wait behind it)."""
    with _ACTIVE_LOCK:
        _ACTIVE["maintenance"] += 1
        try:
            while _ACTIVE["count"]:
                if not wait:
                    raise RuntimeError("An audio.cpp job is running; try when it finishes.")
                if cancelled():
                    raise RuntimeError("Cancelled while waiting for an audio.cpp job.")
                _ACTIVE_LOCK.wait(0.5)
        except BaseException:
            _ACTIVE["maintenance"] -= 1
            _ACTIVE_LOCK.notify_all()
            raise
    try:
        yield
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE["maintenance"] -= 1
            _ACTIVE_LOCK.notify_all()


def busy() -> bool:
    with _ACTIVE_LOCK:
        return _ACTIVE["count"] > 0


START_SECONDS = 120


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def backend() -> str:
    """The installed build's GPU backend, or ``cpu`` when CPU is chosen for everything
    (--cpu or the global CPU setting; every audio.cpp build includes its CPU backend).
    A CPU choice for images alone, including the automatic one on GPUs PyTorch
    cannot use, leaves audio.cpp on its own GPU backend."""
    import sys

    from ruinedfooocus.packaging.backend_preferences import force_cpu_for_auxiliary

    args = getattr(sys.modules.get("ruinedfooocus.app.arguments"), "args", None)
    if args is not None and force_cpu_for_auxiliary(args):
        return "cpu"
    return runtime.installed()["backend"]


def backend_for(model_ref: str | None = None) -> str:
    """The backend a job's model runs on: the server's, or the CPU for a family the
    GPU backend cannot run (models.CPU_ON_BACKEND). The server restarts on that
    backend for the job and returns to the GPU with the next one."""
    chosen = backend()
    if model_ref and chosen != "cpu":
        package_id = models.parse_model_id(model_ref)[0]
        spec, _ = models.find_package(package_id)
        family = (spec or {}).get("family")
        if family in models.ROCM_FAMILIES and runtime.rocm_possible():
            return "hip"
        if (family, chosen) in models.CPU_ON_BACKEND or (family, "*") in models.CPU_ON_BACKEND:
            return "cpu"
    return chosen


def too_large(package_id: str) -> str | None:
    """Why a model cannot run on this GPU, when its VRAM estimate exceeds the GPU's
    memory (audio.cpp cannot spill to system RAM; RF does not fall back to the CPU,
    which takes far too long for these models). None when it fits or is unknown."""
    if backend() == "cpu":
        return None
    estimate, total = models.vram_estimate(package_id), _gpu_memory()
    if estimate and total and estimate > total:
        return (
            f"This model needs about {estimate / 1024**3:.0f} GB of VRAM; "
            f"this GPU has {total / 1024**3:.0f} GB."
        )
    return None


def _gpu_memory() -> int | None:
    """The GPU's total memory as ComfyUI sees it, or None (CPU, or not loaded)."""
    try:
        import comfy.model_management as mm

        device = mm.get_torch_device()
        if getattr(device, "type", str(device)) == "cpu":
            return None
        return int(mm.get_total_memory(device))
    except Exception:
        return None


def _threads() -> int:
    """A thread per core for models on the processor: audio.cpp's default of 4 took 35 %
    longer than 8 on an 8-core Ryzen, and 16 gained little more. Its optional
    ``optimized_v1`` kernels are left alone: only its Linux builds have them, and there
    speech and transcription took the same time with and without them (AVX2)."""
    import psutil

    return max(1, psutil.cpu_count(logical=False) or 4)


def _config(port, entries, chosen=None, keep_loaded=1):
    chosen = chosen or backend()
    return {
        **({"threads": _threads()} if chosen == "cpu" else {}),
        "host": "127.0.0.1",
        "port": port,
        "backend": chosen,
        "device": 0,
        "lazy_load": True,
        # One model at a time, except for Chat's voice: its speech recognizer and its
        # voice (small models) stay loaded together instead of swapping each turn.
        "max_loaded_models": max(1, int(keep_loaded)),
        # Models that can play while they generate are also registered in
        # streaming mode, under their id plus STREAM (loaded only when used).
        "models": [_entry(entry) for entry in entries]
        + [_entry(entry, stream=True) for entry in entries if entry.get("streams")],
    }


STREAM = "+stream"


def _entry(entry, stream=False):
    model = {
        "id": entry["id"] + (STREAM if stream else ""),
        "family": entry["family"],
        "path": entry["path"],
        "task": entry.get("route") or SERVER_TASKS.get(entry["task"], entry["task"]),
        "mode": "streaming" if stream else "offline",
    }
    scopes = _SESSIONS.get(entry["id"]) or {}
    # Per-request adapter switching runs in a streaming session (audio.cpp serves
    # ordinary requests from it too).
    if scopes.get("mode"):
        model["mode"] = scopes["mode"]
    session = {**(entry.get("session") or {}), **(scopes.get("session") or {})}
    if session:
        model["session_options"] = _namespaced(entry["family"], session)
    if scopes.get("load"):
        model["load_options"] = _namespaced(entry["family"], scopes["load"])
    return model


def _namespaced(family, options):
    """Session and load options as the server reads them: keyed ``<family>.<name>``
    (the specs list them without the family; a bare key is silently ignored)."""
    return {(name if "." in name else f"{family}.{name}"): value for name, value in options.items()}


def use_session(
    model_ref: str, session: dict | None = None, load: dict | None = None, mode: str = ""
):
    """Set the session and load options (adapters included) and the run mode the
    model loads with. Omitted or empty clears them, so the next run uses the base
    model again; a change restarts the server, so callers pass the same values to
    keep the loaded model."""
    server_id, _ = resolve_server_id(model_ref)
    scopes = {"session": dict(session or {}), "load": dict(load or {})}
    if mode and mode != "offline":
        scopes["mode"] = mode
    if any(scopes.values()):
        _SESSIONS[server_id] = scopes
    else:
        _SESSIONS.pop(server_id, None)


LOG_LIMIT_BYTES = 20 * 1024 * 1024


def _rotate_log(path: Path, limit: int = LOG_LIMIT_BYTES) -> None:
    """The log is appended across starts: past ``limit`` it becomes server.log.1
    (replacing the previous one), so at most two logs' worth is kept."""
    try:
        if path.stat().st_size > limit:
            path.replace(path.with_name(path.name + ".1"))
    except OSError:  # Missing, or still open by a server that has not exited.
        pass


def _cache() -> Path:
    import ruinedfooocus.app.state as shared

    cache = Path(shared.path_manager.model_paths["cache_path"]) / "audio.cpp"
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def _owner() -> str:
    """This RF process, as the marker names it: its id and when it started (ids are
    used again)."""
    import os

    import psutil

    return f"{os.getpid()} {psutil.Process().create_time():.0f}"


def _runs_elsewhere(owner: list[str]) -> bool:
    """Whether the RF process that started a server is another one, still running."""
    import os

    import psutil

    if len(owner) != 2 or int(owner[0]) == os.getpid():
        return False
    try:
        return f"{psutil.Process(int(owner[0])).create_time():.0f}" == owner[1]
    except psutil.Error:
        return False


def _stop_leftover():
    """Stop a server an earlier RF process started and could not stop (killed). One
    that belongs to a second RF running now is left alone: it was stopped in the
    middle of that one's job."""
    marker = _cache() / "server.pid"
    try:
        found, *owner = marker.read_text(encoding="utf-8").split()
        pid = int(found)
        if _runs_elsewhere(owner):
            return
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


def ffmpeg_dir() -> str | None:
    """A folder with an ``ffmpeg`` command, for audio.cpp models that read video by
    running it: the system one, else imageio-ffmpeg's binary under that name in
    RF's cache. None when neither exists."""
    import shutil

    found = shutil.which("ffmpeg")
    if found:
        return str(Path(found).parent)
    try:
        import imageio_ffmpeg

        source = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # Not installed, or no binary for this platform.
        return None
    from ruinedfooocus.core.cache_contract import configured_cache_root

    folder = configured_cache_root() / "bin"
    target = folder / ("ffmpeg.exe" if source.suffix.lower() == ".exe" else "ffmpeg")
    try:
        if not target.is_file() or target.stat().st_size != source.stat().st_size:
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    except OSError:
        return None
    return str(folder)


def _environment(rocm=False):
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
    if rocm:
        # The ROCm build loads PyTorch ROCm's HIP and BLAS libraries.
        env["PATH"] = os.pathsep.join([*runtime.rocm_library_dirs(), env.get("PATH", "")])
    folder = ffmpeg_dir()
    if folder and folder not in env.get("PATH", ""):
        env["PATH"] = folder + os.pathsep + env.get("PATH", "")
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
        if _SERVER.get("job") is not None:
            _SERVER["job"].close()
        _SERVER.update(process=None, port=None, signature=None, log=None, job=None)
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


def resolve_server_id(model_ref: str) -> tuple[str, str]:
    """Return ``(<package>@<task>, task)`` registered with ``audiocpp_server``."""
    package_id, task = models.parse_model_id(model_ref)
    if task is None:
        spec, package = models.find_package(package_id)
        task = models.default_task(spec, package) if spec else "tts"
    return f"{package_id}@{task}", task


def _raise_for_error(response):
    if response.ok:
        return
    try:
        message = response.json().get("error", {})
        if isinstance(message, dict):
            message = message.get("message") or message.get("detail")
    except ValueError:
        message = response.text[:300]
    raise RuntimeError(f"audio.cpp: {message or response.status_code}")


def _wav_format(path: Path):
    try:
        with wave.open(str(path), "rb") as clip:
            return clip.getframerate(), clip.getnchannels(), clip.getsampwidth()
    except Exception:  # Compressed or float WAV: convert it.
        return None


def to_wav(
    source: Path, cache_dir: Path, rate: int | None = None, mono: bool = False
) -> tuple[Path, bool]:
    """A local 16-bit PCM WAV of ``source`` (converted with PyAV), at ``rate`` and
    mono when asked: speech analysis models and their VAD read 16 kHz mono."""
    source = Path(source)
    if source.suffix.lower() == ".wav":
        found = _wav_format(source)
        if (
            found
            and found[2] == 2
            and (rate is None or found[0] == rate)
            and (not mono or found[1] == 1)
        ):
            return source, False
    import av

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"input-{uuid.uuid4().hex}.wav"
    tmp = target.with_suffix(".tmp")
    resampler = None
    channels = None
    sample_rate = None
    try:
        with av.open(str(source)) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("This file has no audio track.")
            stream = audio_streams[0]
            rate = int(rate or stream.rate or 16000)
            layout = getattr(stream, "layout", None)
            ch = len(layout.channels) if layout and getattr(layout, "channels", None) else 1
            layout_name = "mono" if ch == 1 or mono else "stereo"
            resampler = av.AudioResampler(format="s16", layout=layout_name, rate=rate)
            channels = 1 if layout_name == "mono" else 2
            sample_rate = rate
            with wave.open(str(tmp), "wb") as wav_out:
                wav_out.setnchannels(channels)
                wav_out.setsampwidth(2)
                wav_out.setframerate(sample_rate)
                # The samples alone: a frame's buffer is longer (FFmpeg pads it), and the
                # padding would be a short silence after every frame.
                for frame in container.decode(stream):
                    for out_frame in resampler.resample(frame):
                        wav_out.writeframes(out_frame.to_ndarray().tobytes())
                for out_frame in resampler.resample(None):
                    wav_out.writeframes(out_frame.to_ndarray().tobytes())
        tmp.replace(target)
        return target, True
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _decode_b64_bytes(payload: str) -> bytes:
    cleaned = _DATA_URI_RE.sub("", payload.strip())
    return base64.b64decode(cleaned)


def decode_task_outputs(
    result: dict, cache_dir: Path, prefix: str = "task"
) -> tuple[list[Path], str | None]:
    """Extract WAV output path(s) and optional text from a ``/v1/tasks/run`` result."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    text_val = result.get("text")
    text = text_val.strip() if isinstance(text_val, str) and text_val.strip() else None

    paths: list[Path] = []
    named = result.get("named_audio_outputs")
    if isinstance(named, dict):
        named_items = list(named.items())
    elif isinstance(named, list):
        named_items = [
            (
                str(item.get("name") or item.get("id") or f"stem_{idx}"),
                item.get("audio") or item.get("data") or item.get("payload"),
            )
            for idx, item in enumerate(named)
            if isinstance(item, dict)
        ]
    else:
        named_items = []

    for idx, (stem_name, b64_audio) in enumerate(named_items):
        if not isinstance(b64_audio, str) or not b64_audio.strip():
            continue
        safe_stem = _SAFE_STEM_RE.sub("_", stem_name).strip("._") or f"stem_{idx}"
        out = cache_dir / f"{prefix}-{safe_stem}-{uuid.uuid4().hex[:8]}.wav"
        out.write_bytes(_decode_b64_bytes(b64_audio))
        paths.append(out)

    for idx, artifact in enumerate(result.get("artifacts") or []):
        if not isinstance(artifact, dict):
            continue
        art_name = (
            _SAFE_STEM_RE.sub("_", str(artifact.get("id") or f"stem_{idx}")).strip("._")
            or f"stem_{idx}"
        )
        if isinstance(artifact.get("path"), str) and artifact["path"]:
            src = Path(artifact["path"])
            if src.is_file() and src.suffix.lower() in (
                ".wav",
                ".flac",
                ".mp3",
                ".ogg",
                ".opus",
                ".m4a",
            ):
                out = cache_dir / f"{prefix}-{art_name}-{uuid.uuid4().hex[:8]}{src.suffix.lower()}"
                out.write_bytes(src.read_bytes())
                paths.append(out)
                continue
        payload = artifact.get("payload")
        if isinstance(payload, str) and payload.strip():
            raw = _decode_b64_bytes(payload)
            if raw[:4] == b"RIFF":
                out = cache_dir / f"{prefix}-{art_name}-{uuid.uuid4().hex[:8]}.wav"
                out.write_bytes(raw)
                paths.append(out)

    if not paths and isinstance(result.get("audio"), str) and result["audio"].strip():
        out = cache_dir / f"{prefix}-{uuid.uuid4().hex}.wav"
        out.write_bytes(_decode_b64_bytes(result["audio"]))
        paths.append(out)

    return paths, text


def save_artifacts(result: dict, cache_dir: Path, prefix: str, kinds: dict) -> list[Path]:
    """Write the result's artifacts of the given kinds (``{"midi": ".mid"}``)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, artifact in enumerate(result.get("artifacts") or []):
        if not isinstance(artifact, dict) or artifact.get("kind") not in kinds:
            continue
        payload = artifact.get("payload")
        if not isinstance(payload, str) or not payload.strip():
            continue
        name = _SAFE_STEM_RE.sub("_", str(artifact.get("id") or index)).strip("._") or str(index)
        out = cache_dir / f"{prefix}-{name}-{uuid.uuid4().hex[:8]}{kinds[artifact['kind']]}"
        out.write_bytes(_decode_b64_bytes(payload))
        paths.append(out)
    return paths


def _varlen(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def notes_midi(notes, path: Path, ticks_per_second: int = 960) -> Path:
    """A standard MIDI file (format 1, one track per instrument) from
    ``(start_seconds, end_seconds, pitch, track)`` notes, at 120 BPM so that
    480 ticks per quarter note are 960 ticks per second."""
    import struct

    tracks: dict[int, list] = {}
    for start, end, pitch, track in notes:
        if not 0 <= pitch <= 127 or end <= start:
            continue
        on, off = round(start * ticks_per_second), round(end * ticks_per_second)
        channel = track % 16
        tracks.setdefault(track, []).extend(
            [
                (on, 1, bytes((0x90 | channel, pitch, 96))),
                (off, 0, bytes((0x80 | channel, pitch, 0))),
            ]
        )
    chunks = []
    for events in tracks.values():
        body, last = b"", 0
        for tick, _, message in sorted(events):
            body += _varlen(tick - last) + message
            last = tick
        body += b"\x00\xff\x2f\x00"
        chunks.append(b"MTrk" + struct.pack(">I", len(body)) + body)
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), ticks_per_second // 2)
    Path(path).write_bytes(header + b"".join(chunks))
    return Path(path)


def events_midi(result: dict, cache_dir: Path, prefix: str) -> list[Path]:
    """MIDI from a model's note events where it returns no MIDI of its own:
    SheetSage2 gives an ABC score and per-subbeat notes (sheetsage2-events-json)."""
    paths = []
    for artifact in result.get("artifacts") or []:
        meta = artifact.get("meta") if isinstance(artifact.get("meta"), dict) else {}
        if meta.get("format") != "sheetsage2-events-json" or not artifact.get("payload"):
            continue
        data = json.loads(_decode_b64_bytes(artifact["payload"]))
        notes = [
            (
                float(event.get("time") or 0),
                float(note["end_time"]),
                int(note["pitch"]),
                int(note.get("track") or 0),
            )
            for event in data.get("events") or []
            for note in event.get("notes") or []
            if "pitch" in note and "end_time" in note
        ]
        if notes:
            Path(cache_dir).mkdir(parents=True, exist_ok=True)
            out = Path(cache_dir) / f"{prefix}-notes-{uuid.uuid4().hex[:8]}.mid"
            paths.append(notes_midi(notes, out))
    return paths


_ARTIFACT_SUFFIX = re.compile(r"\.(safetensors|npy|json|bin|txt|csv|mid)$", re.I)


def save_data_artifacts(result: dict, folder: Path, prefix: str) -> list[Path]:
    """Write the result's data artifacts (speaker probabilities, embeddings, voice
    states...) into ``folder``: everything but video frames and MIDI, which have
    their own results. The file type comes from the artifact's meta or id."""
    folder = Path(folder)
    paths = []
    for index, artifact in enumerate(result.get("artifacts") or []):
        if not isinstance(artifact, dict) or not artifact.get("payload"):
            continue
        meta = artifact.get("meta") if isinstance(artifact.get("meta"), dict) else {}
        if meta.get("format") == "rgb24" or artifact.get("kind") == "midi":
            continue
        ident = str(artifact.get("id") or index)
        found = _ARTIFACT_SUFFIX.search(ident)
        suffix = "." + str(meta.get("extension") or (found.group(1) if found else "bin")).lstrip(
            "."
        )
        stem = _SAFE_STEM_RE.sub("_", _ARTIFACT_SUFFIX.sub("", ident)).strip("._") or str(index)
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f"{prefix}-{stem}-{uuid.uuid4().hex[:6]}{suffix.lower()}"
        out.write_bytes(_decode_b64_bytes(artifact["payload"]))
        paths.append(out)
    return paths


def video_frames(result: dict) -> list[dict]:
    """The result's raw video artifacts (``meta.format == "rgb24"``), in chunk order."""
    found = []
    for artifact in result.get("artifacts") or []:
        meta = artifact.get("meta") if isinstance(artifact, dict) else None
        if isinstance(meta, dict) and meta.get("format") == "rgb24" and artifact.get("payload"):
            found.append(artifact)
    return sorted(found, key=lambda item: int(item["meta"].get("chunk_index") or 0))


def save_video(result: dict, out: Path, audio: Path | None = None) -> Path:
    """Encode the result's rgb24 frames (all chunks, in order) as an H.264 MP4 at the
    frame rate audio.cpp reports, with the driving audio when given, cut at the
    video's end. Odd sizes are padded by one pixel (H.264 needs even sizes)."""
    import av
    import numpy as np

    chunks = video_frames(result)
    if not chunks:
        raise RuntimeError("audio.cpp returned no video frames.")
    meta = chunks[0]["meta"]
    width, height = int(meta["width"]), int(meta["height"])
    fps = float(meta.get("fps") or 25)
    clips = []
    for chunk in chunks:
        info = chunk["meta"]
        if (int(info["width"]), int(info["height"])) != (width, height):
            raise RuntimeError("audio.cpp returned video chunks of different sizes.")
        data = np.frombuffer(_decode_b64_bytes(chunk["payload"]), dtype=np.uint8)
        count = int(info.get("frames") or data.size // (width * height * 3))
        if data.size != count * width * height * 3:
            raise RuntimeError(
                f"audio.cpp's video has {data.size} bytes, not {count} frames of "
                f"{width}x{height} RGB."
            )
        clips.append(data.reshape(count, height, width, 3))
    seconds = sum(len(clip) for clip in clips) / fps
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    source = None
    try:
        with av.open(str(out), mode="w") as container:
            # The rate as a fraction: 12.5 or 23.976 rounded would change the length.
            frames_a_second = Fraction(fps).limit_denominator(1001)
            video = container.add_stream("libx264", rate=frames_a_second)
            video.width, video.height = width + width % 2, height + height % 2
            video.pix_fmt = "yuv420p"
            sound = None
            if audio is not None and Path(audio).is_file():
                source = av.open(str(audio))
                incoming = next((s for s in source.streams if s.type == "audio"), None)
                if incoming is not None:
                    rate = incoming.codec_context.sample_rate or 48000
                    sound = (container.add_stream("aac", rate=rate), incoming, rate)
            for pixels in clips:
                if (width % 2) or (height % 2):
                    pixels = np.pad(
                        pixels, ((0, 0), (0, height % 2), (0, width % 2), (0, 0)), mode="edge"
                    )
                for frame in pixels:
                    for packet in video.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                        container.mux(packet)
            for packet in video.encode():
                container.mux(packet)
            if sound is not None:
                _mux_audio(container, source, *sound, seconds)
    except Exception:
        out.unlink(missing_ok=True)
        raise
    finally:
        if source is not None:
            source.close()
    return out


def _mux_audio(container, source, stream, incoming, rate, seconds):
    """Encode the driving audio as AAC, cut at the video's end."""
    import av

    resampler = av.AudioResampler(format="fltp", layout="stereo", rate=rate)
    limit = int(seconds * rate)
    written = 0
    for frame in source.decode(incoming):
        for chunk in resampler.resample(frame):
            if written >= limit:
                break
            if written + chunk.samples > limit:
                array = chunk.to_ndarray()[:, : limit - written]
                chunk = av.AudioFrame.from_ndarray(array, format="fltp", layout="stereo")
                chunk.sample_rate = rate
            chunk.pts = written
            written += chunk.samples
            for packet in stream.encode(chunk):
                container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)


@functools.cache
def _has_load_progress(executable: Path) -> bool:
    try:
        help_text = subprocess.run(
            [str(executable), "--help"],
            cwd=executable.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return False
    return b"--load-progress" in help_text


@contextlib.contextmanager
def watch_progress(on_event):
    """Follow complete native log lines appended during this serial RF job."""
    path = _cache() / "server.log"
    path.touch(exist_ok=True)
    with path.open("rb") as reader:
        reader.seek(0, 2)
        done = threading.Event()

        def read_events():
            while line := reader.readline():
                if not line.endswith(b"\n"):
                    reader.seek(-len(line), 1)
                    break
                match = _PROGRESS_LINE.match(line.decode("utf-8", errors="replace").rstrip())
                if match:
                    on_event(*match.groups())

        def follow():
            while not done.wait(0.15):
                read_events()
            read_events()

        thread = threading.Thread(target=follow, daemon=True, name="audiocpp-progress")
        thread.start()
        try:
            yield
        finally:
            done.set()
            thread.join()


def ensure_running(
    model_ref: str | None = None, *, backend: str | None = None, keep_loaded: int = 1
) -> int:
    """The port of a server that serves every installed model, on the backend
    ``model_ref`` needs (backend_for), or on ``backend`` ("cpu" for Chat's voice
    when the chat model fills the GPU). ``keep_loaded`` models stay loaded at once;
    a running server that keeps at least as many is reused (no restart)."""
    server = runtime.server_path()
    if server is None:
        raise RuntimeError("Install audio.cpp in Models → Audio first.")
    entries = models.installed_models(models.ALL_TASKS)
    if not entries:
        raise RuntimeError("Install an audio.cpp model in Models → Audio first.")
    chosen = backend or backend_for(model_ref)
    if model_ref:
        # A big model comes from RAM then, however audio.cpp reads its file.
        from ruinedfooocus.backends.comfy import file_ahead

        wanted, _ = resolve_server_id(model_ref)
        for path in {entry["path"] for entry in entries if entry["id"] == wanted}:
            if Path(path).is_file():
                file_ahead.start(path)
    if chosen == "hip":
        # audio.cpp's ROCm build, installed beside the Vulkan one when first needed.
        server = runtime.rocm_server() or runtime.install_rocm()
    signature = json.dumps(
        [
            str(server),
            chosen,
            entries,
            {entry["id"]: _SESSIONS.get(entry["id"]) for entry in entries},
        ],
        sort_keys=True,
    )
    if (
        running()
        and _SERVER["signature"] == signature
        and _SERVER.get("keep_loaded", 1) >= keep_loaded
    ):
        return _SERVER["port"]
    stop()
    _stop_leftover()
    with _LOCK:
        port = _free_port()
        cache = _cache()
        config = cache / "server.json"
        config.write_text(
            json.dumps(_config(port, entries, chosen, keep_loaded), indent=2), encoding="utf-8"
        )
        # Without its own web page, which RF does not use and which leaves a folder behind.
        command = [str(server), "--config", str(config), "--no-ui", "--log"]
        if _has_load_progress(server):
            command.extend(("--load-progress", "1"))
        _rotate_log(cache / "server.log")
        log = (cache / "server.log").open("ab")
        try:
            # Tied to RF like llama-server: a killed or crashed RF takes the server
            # (and the VRAM its model holds) with it.
            process, job = start_process(
                command,
                cwd=str(server.parent),
                env=_environment(rocm=chosen == "hip"),
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError:
            log.close()
            raise
        _SERVER.update(
            process=process,
            port=port,
            signature=signature,
            log=log,
            job=job,
            keep_loaded=keep_loaded,
        )
        (cache / "server.pid").write_text(f"{process.pid} {_owner()}", encoding="utf-8")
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


_SERVER_LOST = (
    "audio.cpp stopped while running this model, most often because the GPU ran "
    "out of memory: try smaller settings or another version of the model."
)


def _post(url: str, body: dict, cancelled=None):
    """POST to the server; with ``cancelled``, the request waits on a side thread
    and Stop shuts the server down (ending the request and freeing its memory)
    instead of waiting up to half an hour for the model to finish."""
    import requests

    if cancelled is None:
        try:
            return requests.post(url, json=body, timeout=1800)
        except requests.ConnectionError as error:
            raise RuntimeError(_SERVER_LOST) from error
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(requests.post, url, json=body, timeout=1800)
        while True:
            try:
                return future.result(timeout=0.5)
            except requests.ConnectionError as error:
                raise RuntimeError(_SERVER_LOST) from error
            except concurrent.futures.TimeoutError:
                if cancelled():
                    stop()
                    try:
                        future.result(timeout=20)
                    except Exception:  # The stopped server's closed connection.
                        pass
                    raise InterruptedError("Cancelled while audio.cpp was working.") from None


def speech(
    model_id: str,
    text: str,
    *,
    options=None,
    seed=None,
    voice=None,
    language=None,
    cancelled=None,
    backend=None,
    keep_loaded=1,
) -> bytes:
    """WAV bytes for ``text`` spoken by an installed text-to-speech model."""
    port = ensure_running(model_id, backend=backend, keep_loaded=keep_loaded)
    server_id, _ = resolve_server_id(model_id)
    body = {"model": server_id, "input": text}
    if options:
        body["options"] = options
    if voice:
        body["voice"] = voice
    if language:
        body["language"] = language
    if seed is not None:
        body["seed"] = str(seed)
    response = _post(f"http://127.0.0.1:{port}/v1/audio/speech", body, cancelled)
    _raise_for_error(response)
    return response.content


@contextlib.contextmanager
def _stopped_with(cancelled, ended: threading.Event):
    """Shut the server down once ``cancelled()``, and set ``ended``: until its first piece
    of audio a stream sends nothing that a Stop could be checked at."""
    done = threading.Event()

    def watch():
        while not done.wait(0.5):
            if cancelled():
                ended.set()
                stop()
                return

    watcher = threading.Thread(target=watch, daemon=True, name="audiocpp-stop")
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join()


def stream_task(model_id: str, request: dict, on_audio, cancelled=lambda: False) -> dict:
    """Run a request through the model's streaming entry and return the final
    result. ``on_audio(index, wav_bytes)`` gets each chunk as audio.cpp produces
    it; ``cancelled()`` between chunks closes the stream, and while none comes it stops
    the server."""
    import requests

    port = ensure_running(model_id)
    server_id, _ = resolve_server_id(model_id)
    body = {"model": server_id + STREAM, "request": request, "stream_format": "sse"}
    url, ended = f"http://127.0.0.1:{port}/v1/tasks/stream", threading.Event()
    try:
        with _stopped_with(cancelled, ended):
            return _read_stream(url, body, on_audio, cancelled)
    except (requests.RequestException, RuntimeError) as error:
        if ended.is_set():
            raise InterruptedError("Cancelled while streaming.") from error
        if isinstance(error, requests.RequestException):
            raise RuntimeError(_SERVER_LOST) from error
        raise


def _read_stream(url, body, on_audio, cancelled) -> dict:
    import requests

    with requests.post(url, json=body, stream=True, timeout=1800) as response:
        _raise_for_error(response)
        index = 0
        for line in response.iter_lines(decode_unicode=True):
            if cancelled():
                raise InterruptedError("Cancelled while streaming.")
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            message = json.loads(data)
            if message.get("type") == "task.stream.event":
                audio = (message.get("event") or {}).get("audio")
                if audio:
                    on_audio(index, _decode_b64_bytes(audio))
                    index += 1
            elif message.get("type") == "task.stream.done":
                return message.get("result") or {}
            elif message.get("type") in ("error", "task.stream.error") or "error" in message:
                raise RuntimeError(f"audio.cpp: {message.get('error') or message}")
    raise RuntimeError("audio.cpp's stream ended without a result.")


def run_task(model_id: str, request: dict, cancelled=None, *, backend=None, keep_loaded=1) -> dict:
    """Run any task on ``POST /v1/tasks/run`` and return its result dict."""
    port = ensure_running(model_id, backend=backend, keep_loaded=keep_loaded)
    server_id, _ = resolve_server_id(model_id)
    body = {"model": server_id, "request": request}
    response = _post(f"http://127.0.0.1:{port}/v1/tasks/run", body, cancelled)
    _raise_for_error(response)
    payload = response.json()
    result = payload.get("result")
    return result if isinstance(result, dict) else payload


def details(result: dict, sample_rate: int | None = None) -> dict:
    """The structured parts of a task result: words, segments, speaker turns (times
    in seconds), labels and other model-specific output."""
    rate = result.get("sample_rate") or sample_rate or 16000

    def seconds(item):
        timed = dict(item)
        for key in ("start_sample", "end_sample"):
            if isinstance(item.get(key), (int, float)):
                timed[key.replace("_sample", "")] = round(item[key] / rate, 3)
        return timed

    out = {}
    for key in ("words", "segments", "speaker_turns"):
        items = result.get(key)
        if isinstance(items, list) and items:
            out[key] = [seconds(item) for item in items if isinstance(item, dict)]
    if result.get("custom_schema_output"):
        out["output"] = result["custom_schema_output"]
    if result.get("language"):
        out["language"] = result["language"]
    return out


def voice_embedding(result: dict) -> list[float]:
    """The voice's fingerprint in a speaker encoder's result (float32, length 1)."""
    import array

    for artifact in result.get("artifacts") or []:
        if artifact.get("kind") == "speaker_embedding" and artifact.get("payload"):
            return array.array("f", _decode_b64_bytes(artifact["payload"])).tolist()
    raise RuntimeError("audio.cpp returned no voice to compare: the recording may be too short.")


def similarity(first: list[float], second: list[float]) -> float:
    """The cosine similarity of two voices' fingerprints (from one encoder)."""
    return sum(a * b for a, b in zip(first, second, strict=True))


def same_voice(first: list[float], second: list[float], limits) -> str:
    """Whether two fingerprints of one encoder are the same voice, from their cosine
    similarity: ``limits`` are (different below, same from)."""
    score = similarity(first, second)
    different, same = limits
    answer = (
        "Probably the same voice."
        if score >= same
        else "Probably different voices."
        if score < different
        else "Not certain: the voices are similar."
    )
    return f"{answer} Similarity: {max(0.0, score) * 100:.0f}%."


def first_seconds(path: Path, seconds: int, cache_dir: Path) -> Path | None:
    """A copy of a WAV's first ``seconds``, or None when it is not longer."""
    with wave.open(str(path), "rb") as clip:
        frames = clip.getframerate() * seconds
        if clip.getnframes() <= frames:
            return None
        target = Path(cache_dir) / f"input-{uuid.uuid4().hex}.wav"
        with wave.open(str(target), "wb") as out:
            out.setparams(clip.getparams())
            out.writeframes(clip.readframes(frames))
    return target


def stamp(value) -> str:
    minutes, rest = divmod(float(value or 0), 60)
    return f"{int(minutes):02d}:{rest:05.2f}"


def readable(text: str | None, found: dict) -> str:
    """Plain text for the result panel: the text, then timed segments or turns."""
    lines = [text.strip()] if text and text.strip() else []
    turns = found.get("speaker_turns") or []
    segments = found.get("segments") or []
    if turns:
        lines.append("")
        lines += [
            f"[{stamp(t.get('start'))}–{stamp(t.get('end'))}] {t.get('speaker_id', '?')}: "
            f"{(t.get('text') or '').strip()}".rstrip(": ").rstrip()
            for t in turns
        ]
    elif segments:
        lines.append("")
        lines += [
            f"[{stamp(seg.get('start'))}–{stamp(seg.get('end'))}] {(seg.get('text') or '').strip()}".rstrip()
            for seg in segments
        ]
    elif found.get("words"):
        # Word timestamps, a line of up to 8 words at a time.
        words = found["words"]
        lines.append("")
        for start in range(0, len(words), 8):
            group = words[start : start + 8]
            text_line = " ".join(word.get("word", "") for word in group)
            lines.append(
                f"[{stamp(group[0].get('start'))}–{stamp(group[-1].get('end'))}] {text_line}"
            )
    if found.get("output") and not lines:
        lines.append(json.dumps(found["output"], ensure_ascii=False, indent=2))
    return _structured("\n".join(lines).strip())


# Fish ATD's decision for each 0.32 s of a recording; silence is not listed.
_TURN_STEPS = {
    "<|background_user_speak|>": "Speech",
    "<|background_third_party|>": "Someone else speaks",
    "<|user_turn_taken|>": "The speaker takes the turn",
    "<|user_backchannel|>": "A short reaction, not a turn",
    "<|user_turn_end_eager|>": "The turn probably ends",
    "<|user_turn_resumed|>": "The speaker goes on",
    "<|user_turn_end|>": "The turn ends",
}


def _turn_steps(chunks: list) -> str:
    """What happens when, neighbouring steps with the same decision as one line."""
    spans: list[list] = []
    for chunk in chunks:
        what, end = _TURN_STEPS.get(chunk.get("decoded")), float(chunk.get("t_end_s") or 0)
        if spans and spans[-1][2] == what:
            spans[-1][1] = end
        else:
            spans.append([max(0.0, end - 0.32), end, what])
    return "\n".join(f"[{stamp(a)}–{stamp(b)}] {what}" for a, b, what in spans if what)


def _beats(beats: list, downbeats: list) -> str:
    """The tempo and the beats' times in seconds, a line per bar."""
    if len(beats) < 2:
        return ""
    gaps = sorted(b - a for a, b in zip(beats, beats[1:], strict=False))
    lines = [f"Tempo: about {60 / gaps[len(gaps) // 2]:.0f} BPM. A line per bar, in seconds:"]
    bar: list[str] = []
    for beat in beats:
        if bar and any(abs(beat - first) < 0.02 for first in downbeats):
            lines.append("  ".join(bar))
            bar = []
        bar.append(f"{beat:.2f}")
    return "\n".join([*lines, "  ".join(bar)])


def _structured(text: str) -> str:
    """Model-specific JSON results (classification scores, turn detection) as
    sentences; anything else is returned as it is."""
    try:
        parsed = json.loads(text)
    except ValueError:
        return text
    data = parsed.get("data") if isinstance(parsed, dict) else None
    if not isinstance(data, dict):
        return text
    if isinstance(data.get("beats"), list):
        return _beats(data["beats"], data.get("downbeats") or [])
    if isinstance(data.get("chunks"), list):
        return _turn_steps(data["chunks"])
    scores = data.get("scores")
    if isinstance(scores, list) and scores and all(isinstance(s, dict) for s in scores):
        ranked = sorted(scores, key=lambda s: -float(s.get("score") or 0))[:10]
        return "\n".join(
            f"{s.get('label') or s.get('index')} — {100 * float(s.get('score') or 0):.1f}%"
            for s in ranked
        )
    if "complete" in data and "probability" in data:
        done = "yes" if data.get("complete") else "no"
        return f"End of turn: {done} ({100 * float(data.get('probability') or 0):.1f}%)"
    return text
