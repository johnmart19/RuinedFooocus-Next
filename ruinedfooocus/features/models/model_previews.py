"""Decode model artwork before publishing a bounded static thumbnail."""

import io
import json
import os
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from ruinedfooocus.core.paths import asset_path

SUFFIXES = (".gif", ".jpeg", ".jpg", ".png", ".webp")
VIDEO_SUFFIXES = (".mp4", ".webm")
VERSION = 3
MAX_PIXELS = 16 * 1024 * 1024
_CIVITAI_IMAGE_HOSTS = ("image.civitai.com", "imagecache.civitai.com")


def civitai_still_url(url, width=512, *, video=None):
    """Ask Civitai's image host for one small static JPEG of listed media.

    A model shown only by videos still gets a card, and a multi-megabyte
    original is never downloaded for a thumbnail. The host needs a different
    transform per kind: "transcode=true" renders a video's frame, but for a
    picture it makes the host return the full original instead. `video` is
    the listing's own media type; without it the file suffix decides.
    """
    from urllib.parse import urlsplit, urlunsplit

    if not isinstance(url, str):
        return None
    parts = urlsplit(url)
    if parts.scheme != "https" or (parts.hostname or "") not in _CIVITAI_IMAGE_HOSTS:
        return None
    segments = parts.path.strip("/").split("/")
    if len(segments) < 3:
        return None
    if video is None:
        video = Path(segments[-1]).suffix.lower() in VIDEO_SUFFIXES + (".mov",)
    transform = (
        f"anim=false,transcode=true,width={int(width)}"
        if video
        else f"anim=false,width={int(width)}"
    )
    name = Path(segments[-1]).stem or "preview"
    if len(segments) >= 4 and "=" in segments[-2]:
        segments[-2] = transform
    else:
        segments.insert(len(segments) - 1, transform)
    segments[-1] = name + ".jpeg"
    return urlunsplit(parts._replace(path="/" + "/".join(segments), query="", fragment=""))


def is_video(data):
    """MP4/MOV (ISO base media) or WebM/Matroska bytes."""
    head = bytes(data[:12])
    return head[4:8] == b"ftyp" or head.startswith(bytes.fromhex("1a45dfa3"))


def video_still(data, *, position=0.3, max_frames=48):
    """One representative frame, decoded with the bundled PyAV.

    Showcase clips often fade in from black, so the frame comes from about a
    third of the way in; without a known duration, the first frame that is not
    nearly black is used.
    """
    import av
    from PIL import ImageStat

    def bright(image):
        return max(ImageStat.Stat(image.convert("L")).mean) > 16

    with av.open(io.BytesIO(bytes(data)), mode="r") as container:
        if not container.streams.video:
            raise ValueError("The video has no picture stream")
        stream = container.streams.video[0]
        if not 0 < (stream.width or 0) * (stream.height or 0) <= MAX_PIXELS:
            raise ValueError("Publisher artwork dimensions exceed size limit")
        if container.duration and container.duration > 0:
            try:
                # Container time base (microseconds); lands on the keyframe
                # before, so decode forward to the wanted time.
                target = container.duration * position / 1_000_000
                container.seek(int(container.duration * position))
                for index, frame in enumerate(container.decode(stream)):
                    if (frame.time is None or frame.time < target) and index < 600:
                        continue
                    image = frame.to_image()
                    if bright(image):
                        return image
                    break
            except (av.error.FFmpegError, ValueError):
                pass
            container.seek(0)
        chosen = None
        for index, frame in enumerate(container.decode(stream)):
            image = frame.to_image()
            chosen = chosen or image
            if bright(image) or index + 1 >= max_frames:
                return image
    if chosen is None:
        raise ValueError("The video has no decodable frame")
    return chosen


def valid_preview(path):
    try:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                return False
            image.verify()
        return True
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


def local_preview(path, *, ambiguous=False):
    """Exact author sidecars precede compatible, nonambiguous legacy names."""
    path = Path(path)
    candidates = [path.with_name(path.name + ".preview" + suffix) for suffix in SUFFIXES]
    if not ambiguous:
        for suffix in SUFFIXES:
            candidates.extend((path.with_suffix(".preview" + suffix), path.with_suffix(suffix)))
    return next(
        (
            str(candidate)
            for candidate in candidates
            if candidate.is_file() and valid_preview(candidate) and not is_warning(candidate)
        ),
        None,
    )


def is_warning(path):
    path = Path(path)
    for warning in (asset_path("warning.jpeg"), asset_path("warning.png")):
        if (
            warning.is_file()
            and path.is_file()
            and path.stat().st_size == warning.stat().st_size
            and path.read_bytes() == warning.read_bytes()
        ):
            return True
    return False


def write_preview(data, cache_path, caption=""):
    cache_path = Path(cache_path)
    if is_video(data):
        if valid_preview(cache_path.with_suffix(".jpeg")):
            raise ValueError("Publisher artwork must be a static image")
        try:
            still = video_still(data)
        except ValueError:
            raise
        except Exception as error:  # PyAV decode errors are not all OSError.
            raise ValueError(f"Could not decode the preview video: {error}") from error
        image = ImageOps.exif_transpose(still).convert("RGB")
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        return _publish(image, cache_path, caption)
    with Image.open(io.BytesIO(data)) as source:
        if getattr(source, "n_frames", 1) != 1:
            # An animation fills an empty card with its first frame but never
            # replaces artwork that is already published.
            if valid_preview(cache_path.with_suffix(".jpeg")):
                raise ValueError("Publisher artwork must be a static image")
            source.seek(0)
        if source.format == "JPEG" and MAX_PIXELS < source.width * source.height <= 16 * MAX_PIXELS:
            # JPEG decodes at 1/2 to 1/8 scale directly, without the full-size memory.
            source.draft("RGB", (2048, 2048))
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("Publisher artwork dimensions exceed size limit")
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    return _publish(image, cache_path, caption)


def _publish(image, cache_path, caption=""):
    if caption:
        ImageDraw.Draw(image).text(
            (3, 3), caption, fill="white", stroke_width=1, stroke_fill="black"
        )
    destination = cache_path.with_suffix(".jpeg")
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=destination.parent, suffix=destination.suffix)
    os.close(descriptor)
    try:
        image.save(temporary, format="JPEG", quality=95, subsampling=0)
        os.replace(temporary, destination)
        # Publish first, then remove obsolete formats so the gallery cannot select
        # an older animation instead of the static thumbnail.
        for suffix in SUFFIXES:
            old = cache_path.with_suffix(suffix)
            if old != destination:
                old.unlink(missing_ok=True)
        cache_path.with_suffix(".preview.json").write_text(
            json.dumps({"version": VERSION}), encoding="utf-8"
        )
        return destination
    finally:
        Path(temporary).unlink(missing_ok=True)
