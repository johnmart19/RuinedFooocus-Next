"""Preset speaker voices for dialogue models, spoken by the installed Kokoro.

A dialogue model (VibeVoice, MOSS-TTSD, Fish Audio S2, Fish Drama 3) needs a
recording of each speaker: without one VibeVoice repeats lines and Fish speaks
every tag in one voice. A speaker slot may name a preset instead
(``preset:af_heart``): Kokoro says a fixed sentence in that voice once, the clip is
cached, and the sentence is its transcript (the Fish models need one).
"""

from pathlib import Path

PREFIX = "preset:"
SENTENCE = "Hello, it is nice to meet you. This is how my voice sounds when I talk."
# Each voice speaks its own language (Kokoro ids start with it: a/b English, e
# Spanish, f French, h Hindi, i Italian, j Japanese, p Portuguese, z Chinese), so a
# preset carries no foreign accent into the dialogue.
SENTENCES = {
    "e": ("es", "Hola, encantado de conocerte. Así suena mi voz cuando hablo."),
    "f": ("fr-fr", "Bonjour, ravi de vous rencontrer. Voici comment sonne ma voix."),
    "h": ("hi", "नमस्ते, आपसे मिलकर खुशी हुई। मेरी आवाज़ ऐसी सुनाई देती है।"),
    "i": ("it", "Ciao, piacere di conoscerti. Ecco come suona la mia voce."),
    "j": ("ja", "こんにちは、はじめまして。これが私の声です。"),
    "p": ("pt-br", "Olá, prazer em conhecer você. É assim que a minha voz soa."),
    "z": ("zh", "你好，很高兴认识你。这就是我说话的声音。"),
}
FAMILY = "kokoro_tts"


def kokoro() -> str | None:
    """The installed Kokoro package's text-to-speech id, or None."""
    from ruinedfooocus.backends.audiocpp import models

    for entry in models.installed_models(("tts",)):
        if entry["family"] == FAMILY:
            return entry["id"]
    return None


def choices() -> list[dict]:
    """[{value: "preset:af_heart", label: "Heart · American English, female"}], or []
    when Kokoro is not installed."""
    from ruinedfooocus.backends.audiocpp import models, runtime

    installed = kokoro()
    if installed is None:
        return []
    for spec in runtime.specs():
        if spec["family"] == FAMILY:
            # Only what the installed package speaks (Q8_0 has no Japanese dictionary).
            voices = models.kokoro_voices(
                installed, (spec.get("ui") or {}).get("builtin_voices") or []
            )
            return [
                {"value": PREFIX + voice, "label": models.voice_label(FAMILY, voice)}
                for voice in voices
            ]
    return []


def is_preset(value) -> bool:
    return isinstance(value, str) and value.startswith(PREFIX)


def check(value) -> str:
    """The preset's voice id; ValueError for an unknown one or without Kokoro."""
    voice = value[len(PREFIX) :]
    known = {choice["value"] for choice in choices()}
    if not known:
        raise ValueError("Preset voices need Kokoro 82M: install it from Models → audio.cpp.")
    if value not in known:
        raise ValueError(f"Unknown preset voice: {voice}")
    return voice


def _folder() -> Path:
    from ruinedfooocus.core.paths import data_path

    return Path(data_path("cache", "audio.cpp", "preset-voices"))


def clip(value) -> tuple[Path, str]:
    """(WAV path, transcript) for a preset, made with Kokoro on first use."""
    from ruinedfooocus.backends.audiocpp import server
    from ruinedfooocus.core.preparation import _flush_to_disk

    voice = check(value)
    path = _folder() / f"{voice}.wav"
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        language, said = SENTENCES.get(voice[:1], (None, SENTENCE))
        options = {"voice_id": voice, **({"language": language} if language else {})}
        wav = server.speech(kokoro(), said, options=options, seed=1)
        part = path.with_suffix(".part")
        part.write_bytes(wav)
        _flush_to_disk(part)
        part.replace(path)
    return path, SENTENCES.get(voice[:1], (None, SENTENCE))[1]
