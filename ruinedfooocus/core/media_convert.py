"""Convert a video or audio result to another container and codec with PyAV.

The app ships PyAV (FFmpeg) for ComfyUI's video nodes; it encodes H.264, H.265,
VP9, AV1, AAC, MP3, FLAC, Opus and PCM. A converted copy goes to the cache's
`conversions` folder and is then saved where the user chooses; the result itself
is never changed.
"""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


@dataclass(frozen=True)
class Target:
    suffix: str
    container: str
    video: str | None = None
    audio: str | None = None
    pix_fmt: str = "yuv420p"


VIDEO_TARGETS = {
    "mp4": Target(".mp4", "mp4", "libx264", "aac"),
    "mkv": Target(".mkv", "matroska", "libx264", "aac"),
    "mov": Target(".mov", "mov", "libx264", "aac"),
    "webm": Target(".webm", "webm", "libvpx-vp9", "libopus"),
}
AUDIO_TARGETS = {
    "wav": Target(".wav", "wav", audio="pcm_s16le"),
    "mp3": Target(".mp3", "mp3", audio="libmp3lame"),
    "flac": Target(".flac", "flac", audio="flac"),
    "ogg": Target(".ogg", "ogg", audio="libopus"),
    "opus": Target(".opus", "opus", audio="libopus"),
    "m4a": Target(".m4a", "ipod", audio="aac"),
}
TARGETS = {**VIDEO_TARGETS, **AUDIO_TARGETS}
# Opus encodes only these rates; anything else is resampled to 48 kHz.
_OPUS_RATES = {8000, 12000, 16000, 24000, 48000}

IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".avif"})


def formats_for(path) -> list[str]:
    """The formats a file can become: a video any video format, and its soundtrack
    any audio format; audio any audio format. Its own format is left out."""
    import av

    suffix = Path(path).suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        return []  # FFmpeg reads a picture as a video of one frame.
    try:
        with av.open(str(path)) as source:
            has_video = bool(source.streams.video)
            has_audio = bool(source.streams.audio)
    except Exception:
        return []
    names = (list(VIDEO_TARGETS) if has_video else []) + (list(AUDIO_TARGETS) if has_audio else [])
    return [name for name in names if TARGETS[name].suffix != suffix]


def has_audio(path) -> bool:
    """Whether a video or audio file has a soundtrack."""
    import av

    try:
        with av.open(str(path)) as source:
            return bool(source.streams.audio)
    except Exception:
        return False


def extract_audio(source_path, dest_dir, fmt="wav") -> Path:
    """A video's soundtrack as an audio file (WAV by default: what Audio -> Process
    and audio.cpp read without another decode)."""
    if fmt not in AUDIO_TARGETS:
        raise ValueError(f"{str(fmt).upper()} is not an audio format.")
    if not has_audio(source_path):
        raise ValueError("This file has no soundtrack to extract.")
    return convert(source_path, fmt, dest_dir)


def convert(source_path, fmt, dest_dir) -> Path:
    """Write `source_path` as `fmt` in `dest_dir`; return the new file."""
    import av

    target = TARGETS.get(fmt)
    if target is None:
        raise ValueError(f"Unknown format: {fmt}")
    source_path = Path(source_path)
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / f"{source_path.stem}{target.suffix}"
    tmp = out_path.with_name(f".{out_path.stem}.part{target.suffix}")
    try:
        with (
            av.open(str(source_path)) as source,
            av.open(str(tmp), "w", format=target.container) as out,
        ):
            v_in = source.streams.video[0] if target.video and source.streams.video else None
            a_in = source.streams.audio[0] if target.audio and source.streams.audio else None
            if target.video and v_in is None:
                raise ValueError(f"{fmt.upper()} is a video format; this file has no video.")
            if v_in is None and a_in is None:
                raise ValueError(f"This file has nothing a {fmt.upper()} file can hold.")
            v_out = a_out = resampler = None
            if v_in is not None:
                rate = v_in.average_rate or v_in.guessed_rate or Fraction(24)
                v_out = out.add_stream(target.video, rate=rate)
                # Frames numbered in the encoder's own time base: without timestamps
                # the MP4 and MOV muxers refuse the packets (error 22).
                v_out.codec_context.time_base = Fraction(1, 1) / Fraction(rate)
                # 4:2:0 video needs even sizes.
                v_out.width = (v_in.codec_context.width // 2) * 2
                v_out.height = (v_in.codec_context.height // 2) * 2
                v_out.pix_fmt = target.pix_fmt
            if a_in is not None:
                rate = a_in.rate or 44100
                if target.audio == "libopus" and rate not in _OPUS_RATES:
                    rate = 48000
                a_out = out.add_stream(target.audio, rate=rate)
                a_out.layout = "stereo" if (a_in.channels or 2) > 1 else "mono"
                sample_format = a_out.codec_context.codec.audio_formats[0].name
                resampler = av.AudioResampler(format=sample_format, layout=a_out.layout, rate=rate)
            fifo = av.AudioFifo() if a_out is not None else None
            frames = 0
            streams = [s for s in (v_in, a_in) if s is not None]
            for packet in source.demux(*streams):
                for frame in packet.decode():
                    if packet.stream is v_in:
                        frame = frame.reformat(
                            width=v_out.width, height=v_out.height, format=target.pix_fmt
                        )
                        frame.pts = frames
                        frame.time_base = v_out.codec_context.time_base
                        frames += 1
                        out.mux(v_out.encode(frame))
                    else:
                        for piece in resampler.resample(frame):
                            piece.pts = None
                            fifo.write(piece)
                        _drain(fifo, a_out, out, final=False)
            if fifo is not None:
                for piece in resampler.resample(None):
                    piece.pts = None
                    fifo.write(piece)
                _drain(fifo, a_out, out, final=True)
                out.mux(a_out.encode(None))
            if v_out is not None:
                out.mux(v_out.encode(None))
        tmp.replace(out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return out_path


def _drain(fifo, stream, out, *, final):
    """Encode whole encoder frames (MP3 and AAC take fixed sizes); the rest waits."""
    size = stream.codec_context.frame_size or 1024
    while fifo.samples >= size or (final and fifo.samples):
        frame = fifo.read(min(size, fifo.samples) if final else size)
        if frame is None:
            break
        frame.pts = None
        out.mux(stream.encode(frame))
