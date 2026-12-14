"""Video, audio and 3D result files: their kind, size and saved settings.

ComfyUI's save nodes write the container (MP4, WebM, FLAC, GLB...). RF keeps a
result's settings beside it in ``<file>.json``, the same JSON a PNG carries in its
``parameters`` text, so the Library and Reuse setup read both the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path

VIDEO_SUFFIXES = frozenset({".mp4", ".webm", ".mov", ".mkv"})
AUDIO_SUFFIXES = frozenset({".flac", ".mp3", ".opus", ".ogg", ".wav", ".m4a"})
MODEL_3D_SUFFIXES = frozenset(
    {".glb", ".gltf", ".obj", ".ply", ".stl", ".fbx", ".usdz", ".spz", ".splat", ".ksplat"}
)
# MIDI from audio.cpp's audio-to-MIDI models: a job result, not (yet) in the Library.
MIDI_SUFFIXES = frozenset({".mid", ".midi"})
# Video, audio and 3D results are indexed in the Library with a <file>.json sidecar.
LIBRARY_SUFFIXES = VIDEO_SUFFIXES | AUDIO_SUFFIXES | MODEL_3D_SUFFIXES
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


def video_info(path) -> dict:
    """{width, height, frames, frame_rate, duration} of a video, read with PyAV
    (installed with ComfyUI); empty when the file cannot be read."""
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
            return {
                "width": int(stream.codec_context.width),
                "height": int(stream.codec_context.height),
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
                return frame.to_image()
    except Exception:
        return None
    return None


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


def mesh_info(path) -> dict:
    """{file_size} for a 3D mesh/splat output file."""
    try:
        return {"file_size": int(Path(path).stat().st_size)}
    except OSError:
        return {}
