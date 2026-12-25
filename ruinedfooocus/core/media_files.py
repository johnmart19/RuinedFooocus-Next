"""Video, audio and 3D result files: their kind, size and saved settings.

ComfyUI's save nodes write the container (MP4, WebM, FLAC, GLB...). RF keeps a
result's settings beside it in ``<file>.json``, the same JSON a PNG carries in its
``parameters`` text, so the Library and Reuse setup read both the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import itertools
import json
import os
from pathlib import Path

VIDEO_SUFFIXES = frozenset({".mp4", ".webm", ".mov", ".mkv"})
AUDIO_SUFFIXES = frozenset({".flac", ".mp3", ".opus", ".ogg", ".wav", ".m4a"})
MODEL_3D_SUFFIXES = frozenset(
    {".glb", ".gltf", ".obj", ".ply", ".stl", ".fbx", ".usdz", ".spz", ".splat", ".ksplat", ".sog"}
    # CAD and 3D-printing exports (Sculta): STEP has no in-app viewer.
    | {".3mf", ".step", ".stp"}
)
# MIDI from audio.cpp's audio-to-MIDI models.
MIDI_SUFFIXES = frozenset({".mid", ".midi"})
# Video, audio, MIDI and 3D results are indexed in the Library with a <file>.json sidecar.
LIBRARY_SUFFIXES = VIDEO_SUFFIXES | AUDIO_SUFFIXES | MIDI_SUFFIXES | MODEL_3D_SUFFIXES
SIDECAR = ".json"


def suffix_kind(path) -> str:
    """image, video, audio or 3d from the suffix alone (no file read)."""
    suffix = Path(path).suffix.lower()
    if suffix in MIDI_SUFFIXES:
        return "midi"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    if suffix in AUDIO_SUFFIXES:
        return "audio"
    if suffix in MODEL_3D_SUFFIXES:
        return "3d"
    return "image"


def kind(path) -> str:
    """image, video, audio or 3d, from the file's suffix. Animated WebP and PNG are
    video when their file holds several frames."""
    suffix = Path(path).suffix.lower()
    if suffix in MIDI_SUFFIXES:
        return "midi"
    if suffix in VIDEO_SUFFIXES:
        return "video"
    if suffix in AUDIO_SUFFIXES:
        return "audio"
    if suffix in MODEL_3D_SUFFIXES:
        return "3d"
    if suffix in (".webp", ".png", ".gif"):
        try:
            from PIL import Image

            with Image.open(path) as image:
                if getattr(image, "is_animated", False):
                    return "video"
        except OSError:
            pass
    return "image"


@dataclass
class MediaResult:
    """A video, audio or 3D file a ComfyUI workflow wrote."""

    path: Path
    kind: str
    info: dict = field(default_factory=dict)


def sidecar(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + SIDECAR)


def write_parameters(path, parameters: dict) -> Path:
    """Store a result's settings beside it, atomically."""
    target = sidecar(path)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(parameters, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, target)
    return target


def read_parameters(path) -> dict | None:
    """A result's settings from its sidecar, or None."""
    try:
        value = json.loads(sidecar(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _turns(frame) -> int:
    """Quarter turns to the left that stand a frame upright: phones film sideways and note
    how to turn the picture, which players do."""
    return round((getattr(frame, "rotation", 0) or 0) / 90) % 4


def upright(frame):
    """A video frame turned as a player shows it."""
    turns = _turns(frame)
    if not turns:
        return frame
    import av
    import numpy as np

    pixels = np.rot90(frame.to_ndarray(format="rgb24"), turns)
    return av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels), format="rgb24")


def upright_image(frame):
    """The same as a PIL image."""
    return upright(frame).to_image()


def video_info(path) -> dict:
    """{width, height, frames, frame_rate, duration} of a video, read with PyAV
    (installed with ComfyUI); empty when the file cannot be read. The size is the one a
    player shows: a phone's upright video is stored sideways."""
    try:
        import av

        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            rate = float(stream.average_rate or stream.base_rate or 0)
            duration = (
                float(stream.duration * stream.time_base)
                if stream.duration is not None and stream.time_base is not None
                else (container.duration or 0) / 1_000_000
            )
            frames = int(stream.frames or round(duration * rate))
            size = int(stream.codec_context.width), int(stream.codec_context.height)
            if any(_turns(frame) % 2 for frame in itertools.islice(container.decode(stream), 1)):
                size = size[::-1]
            return {
                "width": size[0],
                "height": size[1],
                "frames": frames,
                "frame_rate": round(rate, 3),
                "duration": round(duration, 3),
            }
    except Exception:
        return {}


def poster(path):
    """The first frame of a video as a PIL image, or None."""
    try:
        import av

        with av.open(str(path)) as container:
            for frame in container.decode(video=0):
                return upright_image(frame)
    except Exception:
        return None
    return None


def model3d_poster_path(path, cache_root) -> Path | None:
    """Where the still picture of a 3D model is kept in RF's cache (one per file
    version). The window renders it once with its 3D viewer and sends it."""
    import hashlib

    path = Path(path)
    try:
        status = path.stat()
    except OSError:
        return None
    key = hashlib.sha256(
        f"{path.resolve()}|{status.st_size}|{status.st_mtime_ns}".encode()
    ).hexdigest()[:32]
    return Path(cache_root) / "3d-posters" / f"{key}.webp"


def poster_file(path, cache_root) -> Path | None:
    """The video's first frame as a PNG in RF's cache (made once per file version),
    for thumbnails; None when the file cannot be decoded."""
    import hashlib

    path = Path(path)
    try:
        status = path.stat()
    except OSError:
        return None
    key = hashlib.sha256(
        f"{path.resolve()}|{status.st_size}|{status.st_mtime_ns}".encode()
    ).hexdigest()[:32]
    target = Path(cache_root) / "video-posters" / f"{key}.png"
    if target.is_file():
        return target
    image = poster(path)
    if image is None:
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp.png")
    image.save(temporary)
    os.replace(temporary, target)
    return target


def audio_info(path) -> dict:
    """{duration, sample_rate, channels} of an audio file read with PyAV; empty if unreadable."""
    try:
        import av

        with av.open(str(path)) as container:
            stream = next((s for s in container.streams if s.type == "audio"), None)
            if stream is None:
                return {}
            duration = (
                float(stream.duration * stream.time_base)
                if stream.duration is not None and stream.time_base is not None
                else (container.duration or 0) / 1_000_000
            )
            info = {"duration": round(duration, 3)}
            if getattr(stream, "sample_rate", None):
                info["sample_rate"] = int(stream.sample_rate)
            channels = getattr(stream, "channels", None) or getattr(
                getattr(stream, "codec_context", None), "channels", None
            )
            if channels:
                info["channels"] = int(channels)
            return info
    except Exception:
        return {}


def _vlq(data, at):
    value = 0
    while at < len(data):
        byte = data[at]
        at += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            break
    return value, at


def midi_info(path) -> dict:
    """{tracks, notes, duration} of a Standard MIDI File; empty when unreadable.
    Reads the tempo map, so the length is in seconds as a player would play it. A file cut
    off in the middle (a power cut) gives its number of tracks only."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return {}
    if data[:4] != b"MThd" or len(data) < 14:
        return {}
    tracks, division = int.from_bytes(data[10:12], "big"), int.from_bytes(data[12:14], "big")
    if division & 0x8000 or not division:
        return {"tracks": tracks}  # SMPTE time: no tempo map to read.
    try:
        return _midi_length(data, tracks, division)
    except IndexError:
        return {"tracks": tracks}


def _midi_length(data, tracks, division) -> dict:
    at, tempos, notes, end_tick = 8 + int.from_bytes(data[4:8], "big"), [], 0, 0
    for _ in range(tracks):
        if data[at : at + 4] != b"MTrk":
            break
        length = int.from_bytes(data[at + 4 : at + 8], "big")
        at, stop, tick, status = at + 8, at + 8 + length, 0, 0
        while at < stop:
            delta, at = _vlq(data, at)
            tick += delta
            byte = data[at]
            if byte == 0xFF:
                kind, at = data[at + 1], at + 2
                size, at = _vlq(data, at)
                if kind == 0x51 and size == 3:
                    tempos.append((tick, int.from_bytes(data[at : at + 3], "big")))
                at += size
            elif byte in (0xF0, 0xF7):
                size, at = _vlq(data, at + 1)
                at += size
            else:
                if byte & 0x80:
                    status, at = byte, at + 1
                command = status & 0xF0
                if command == 0x90 and at + 1 < len(data) and data[at + 1] > 0:
                    notes += 1
                at += 1 if command in (0xC0, 0xD0) else 2
        end_tick = max(end_tick, tick)
        at = stop
    seconds, last_tick, tempo = 0.0, 0, 500000
    for tempo_tick, value in sorted(tempos):
        if tempo_tick >= end_tick:
            break
        seconds += (tempo_tick - last_tick) * tempo / division / 1e6
        last_tick, tempo = tempo_tick, value
    seconds += (end_tick - last_tick) * tempo / division / 1e6
    return {"tracks": tracks, "notes": notes, "duration": round(seconds, 3)}


def mesh_info(path) -> dict:
    """{file_size} for a 3D mesh/splat output file."""
    try:
        return {"file_size": int(Path(path).stat().st_size)}
    except OSError:
        return {}
