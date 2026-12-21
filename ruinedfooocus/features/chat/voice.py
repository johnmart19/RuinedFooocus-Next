"""Voice chat: speech to text for the message box and spoken replies.

Both run on audio.cpp with installed models (Models → Audio): a speech recognition
model (Whisper large-v3-turbo first) and a text-to-speech model (Kokoro first, which
has a voice for each of its languages). They run on the GPU when the free VRAM holds
them beside the chat model, else on the CPU: Qwen4 alone fills about 20 of 24 GB,
and a voice model must not push it into shared memory.
"""

import re
import tempfile
import threading
import time
from pathlib import Path

# The models voice chat prefers when installed, best first.
ASR_PREFERENCE = ("whisper_large_v3_turbo", "thewhisper_large_v3_turbo", "crisperwhisper")
TTS_PREFERENCE = ("kokoro_82m", "pocket_tts", "kitten_tts", "moss_tts_nano")
# A Kokoro voice for each of its languages (the first letter names the accent).
KOKORO_VOICES = {
    "a": "af_heart",
    "b": "bf_emma",
    "e": "ef_dora",
    "f": "ff_siwis",
    "h": "hf_alpha",
    "i": "if_sara",
    "j": "jf_alpha",
    "p": "pf_dora",
    "z": "zf_xiaobei",
}
# Head room beside a voice model's own estimate before it may use the GPU.
GPU_MARGIN = 1024**3
MAX_SPEAK_CHARS = 1200
_LOCK = threading.Lock()


class VoiceUnavailable(RuntimeError):
    """No model or runtime for this part of voice chat; the message says what to do."""


def _pick(task, preference):
    from ruinedfooocus.backends.audiocpp import models

    try:
        entries = models.installed_models((task,))
    except Exception:
        return None
    entries = [e for e in entries if e["task"] == task]
    for prefix in preference:
        for entry in entries:
            if entry["package_id"].startswith(prefix):
                return entry
    return entries[0] if entries else None


def status():
    """What voice chat can do now: {"asr": name or None, "tts": name or None, ...}."""
    from ruinedfooocus.backends.audiocpp import runtime

    installed = runtime.server_path() is not None
    asr = _pick("asr", ASR_PREFERENCE) if installed else None
    tts = _pick("tts", TTS_PREFERENCE) if installed else None
    return {
        "runtime": installed,
        "asr": asr and asr["name"],
        "tts": tts and tts["name"],
        "tts_languages": (tts or {}).get("languages") or [],
        "hint": None
        if asr and tts
        else "Install a speech recognition model and a text-to-speech model in "
        "Models → Audio (Whisper large-v3-turbo and Kokoro 82M are small and work well).",
    }


def _backend(package_id):
    """ "cpu" when the free VRAM cannot hold the model with a margin, else None (the
    server's own GPU backend)."""
    from ruinedfooocus.app import resource_monitor
    from ruinedfooocus.backends.audiocpp import models, server

    if server.backend() == "cpu":
        return None
    estimate = models.vram_estimate(package_id) or 0
    try:
        vram = resource_monitor.sample().get("vram") or {}
    except Exception:
        return "cpu"
    free = vram.get("free")
    # audio.cpp's own server memory is reused when it already runs on the GPU.
    free = None if free is None else free + vram.get("rf_by_role", {}).get("audio", 0)
    return None if free is not None and free >= estimate + GPU_MARGIN else "cpu"


def _run(work):
    from ruinedfooocus.backends.audiocpp import server

    if server.busy() and not _LOCK.locked():
        # A job's model is loaded and running: switching the server's backend would
        # stop it.
        raise VoiceUnavailable("audio.cpp is busy with a job; try again when it finishes.")
    with _LOCK, server.in_use():
        return work()


def transcribe(path, language=None):
    """{"text", "language", "seconds", "backend"} for a recorded clip (any format
    PyAV reads; the browser sends WAV)."""
    from ruinedfooocus.backends.audiocpp import server

    entry = _pick("asr", ASR_PREFERENCE)
    if entry is None:
        raise VoiceUnavailable(status()["hint"])
    chosen = _backend(entry["package_id"])
    cache = Path(tempfile.gettempdir()) / "rf-voice"

    def work():
        wav, created = server.to_wav(Path(path), cache, rate=16000, mono=True)
        try:
            request = {"audio": str(wav.resolve())}
            if language:
                request["options"] = {"language": language}
            started = time.monotonic()
            result = server.run_task(entry["id"], request, backend=chosen)
            return {
                "text": str(result.get("text") or "").strip(),
                "language": result.get("language"),
                "seconds": round(time.monotonic() - started, 2),
                "backend": chosen or server.backend(),
                "model": entry["name"],
            }
        finally:
            if created:
                wav.unlink(missing_ok=True)

    return _run(work)


def speakable(text):
    """The words of a reply to read aloud: no thinking, code, images, links' targets,
    job markers or Markdown symbols."""
    text = re.sub(r"<think>.*?</think>", " ", str(text or ""), flags=re.S)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    # The prompt shown in italics above an image is not read: the picture is.
    text = re.sub(r"\*[^*\n]+\*\s*(?=\n\s*!\[)", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    text = re.sub(r"\[\[rf-job:\d+\]\]", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"^\s{0,3}(#{1,6}|[-*+]|\d+\.)\s+", "", text, flags=re.M)
    text = re.sub(r"[*_~>|]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _language(entry, language):
    """(language, voice) for the TTS model: Kokoro gets a voice of the language."""
    from ruinedfooocus.backends.audiocpp import models

    code = str(language or "en").lower()
    if entry["family"] != "kokoro_tts":
        return code, None
    letter = models.KOKORO_LANG_LETTERS.get(code) or models.KOKORO_LANG_LETTERS.get(
        code.split("-")[0]
    )
    if letter is None:
        return "en-us", KOKORO_VOICES["a"]
    names = [k for k, v in models.KOKORO_LANG_LETTERS.items() if v == letter]
    return (code if code in names else names[0]), KOKORO_VOICES[letter]


def speak(text, language=None):
    """(WAV bytes, facts) of ``text`` read aloud; at most MAX_SPEAK_CHARS per call
    (the page sends a reply sentence group by sentence group)."""
    from ruinedfooocus.backends.audiocpp import server

    words = speakable(text)[:MAX_SPEAK_CHARS]
    if not words:
        raise ValueError("Nothing to read aloud.")
    entry = _pick("tts", TTS_PREFERENCE)
    if entry is None:
        raise VoiceUnavailable(status()["hint"])
    chosen = _backend(entry["package_id"])
    code, voice = _language(entry, language)

    def work():
        started = time.monotonic()
        options = {"language": code}
        if voice:
            options["voice_id"] = voice
        wav = server.speech(entry["id"], words, options=options, backend=chosen)
        return wav, {
            "seconds": round(time.monotonic() - started, 2),
            "backend": chosen or server.backend(),
            "model": entry["name"],
            "voice": voice,
        }

    return _run(work)
