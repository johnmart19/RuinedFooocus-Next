"""The outline and the facts of a sound file, for the player.

The browser would load and decode the whole file for them: 70 MB for a song of six minutes."""

from functools import lru_cache
from pathlib import Path

BARS = 1600


def read(path):
    """{"duration", "rate", "channels", "format", "bits", "peaks"}: ``peaks`` from 0 to 1."""
    import av
    import numpy as np

    with av.open(str(path)) as container:
        stream = container.streams.audio[0]
        codec = stream.codec_context
        rate, channels = codec.sample_rate, codec.channels
        length = float((stream.duration or 0) * stream.time_base) or (container.duration or 0) / 1e6
        step = max(1, int(max(length, 1) * rate / (BARS * 4)))
        resampler = av.AudioResampler(format="fltp", layout=codec.layout, rate=rate)
        heights, rest, samples = [], np.zeros(0, np.float32), 0
        for frame in container.decode(stream):
            for part in resampler.resample(frame):
                sound = np.abs(part.to_ndarray()).max(axis=0)
                samples += sound.size
                rest = np.concatenate([rest, sound])
                whole = rest.size // step * step
                if whole:
                    heights.append(rest[:whole].reshape(-1, step).max(axis=1))
                    rest = rest[whole:]
        if rest.size:
            heights.append(rest.max(keepdims=True))
        bits = codec.format.bits if codec.name.startswith(("pcm", "flac", "alac")) else None
        if codec.name == "flac":
            bits = getattr(stream.codec_context, "bits_per_raw_sample", 0) or _flac_bits(path)
        name = codec.name
    if not samples:
        raise ValueError("no sound in this file")
    found = np.concatenate(heights)
    edges = np.linspace(0, found.size, min(BARS, found.size) + 1).astype(int)
    peaks = np.maximum.reduceat(found, edges[:-1])
    return {
        "duration": samples / rate,
        "rate": rate,
        "channels": channels,
        "format": "wav" if name.startswith("pcm") else name.removesuffix("float"),
        "bits": bits,
        "peaks": [round(float(min(1.0, height)), 3) for height in peaks],
    }


def _flac_bits(path):
    """The bits per sample in a FLAC file's first block, or None."""
    with open(path, "rb") as file:
        head = file.read(26)
    if head[:4] != b"fLaC":
        return None
    return ((head[20] & 1) << 4 | head[21] >> 4) + 1


def of(path):
    """``read``, remembered while the file stays as it is."""
    path = Path(path)
    stat = path.stat()
    return _of(str(path), stat.st_size, stat.st_mtime_ns)


@lru_cache(maxsize=64)
def _of(path, _size, _changed):
    return read(path)
