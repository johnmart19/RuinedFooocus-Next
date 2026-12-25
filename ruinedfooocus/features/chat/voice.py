"""Voice chat: speech to text for the message box and spoken replies, in any of the
app's languages and in several at once ("сделай картинку with neon lights, і
додай дощу").

Both run on audio.cpp with installed models (Models → Audio, or the voice panel's
pickers). Speech recognition: a model that finds the language itself (MOSS
Transcribe Diarize) is preferred; audio.cpp's Whisper needs the language named and
silently translated other speech into English without one. Spoken replies: the
reply is split into runs of one language, each read by an installed voice model
that speaks it (Supertonic: 31 languages, Kokoro: Chinese and Japanese too), and
the parts are joined into one clip. Everything runs on the GPU (audio.cpp's
Vulkan, ROCm or CUDA build) when the free VRAM holds the model beside the chat
model, else on the CPU, where a light recognition model is preferred.
"""

import re
import tempfile
import threading
import time
import wave
from pathlib import Path

# Offered in the pickers when not installed, best first.
RECOMMENDED_ASR = ("moss_transcribe_diarize_q8_0", "whisper_large_v3_turbo_q8_0")
RECOMMENDED_TTS = ("supertonic_3_f16", "kokoro_82m_q8_0")
# Recognition families that find the spoken language themselves (mixed speech too).
# SenseVoice-Small (audio.cpp port) is not one: English came out right, Russian as
# English-sounding nonsense on GPU and CPU, with or without the language named.
# Speech recognition plus up to two voices (a mixed-language reply can use Kokoro
# and Supertonic) stay loaded together: with one at a time audio.cpp unloaded the
# recognizer to speak and reloaded it for the next turn. They are small models.
VOICE_MODELS = 3

AUTO_LANGUAGE_ASR = {"moss_transcribe_diarize", "qwen3_asr", "vibevoice_asr"}
# Small enough to recognise speech quickly on a CPU; used there for the languages
# they list. None of them recognises the app's languages well yet, so on a CPU Auto
# usually keeps MOSS (correct, about 10 s for an 8 s clip on a desktop CPU).
LIGHT_ASR = {"moonshine_asr", "citrinet_asr", "kroko_asr"}
# Voice models tried for a language, best first, when Auto chooses.
TTS_ORDER = ("supertonic", "kokoro_tts")
# The app's languages as the speech models name them.
APP_LANGUAGES = (
    "en", "de", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "ru", "sv", "tr", "uk", "zh",
)  # fmt: skip
KOKORO_VOICES = {
    "a": ("af_heart", "am_michael"),
    "b": ("bf_emma", "bm_george"),
    "e": ("ef_dora", "em_alex"),
    "f": ("ff_siwis", "ff_siwis"),
    "h": ("hf_alpha", "hm_omega"),
    "i": ("if_sara", "im_nicola"),
    "j": ("jf_alpha", "jm_kumo"),
    "p": ("pf_dora", "pm_alex"),
    "z": ("zf_xiaobei", "zm_yunxi"),
}
SUPERTONIC_VOICES = ("F1", "M1")
MAX_SPEAK_CHARS = 1200
PAUSE_SECONDS = 0.15
_LOCK = threading.Lock()


class VoiceUnavailable(RuntimeError):
    """No model or runtime for this part of voice chat; the message says what to do."""


def _base(code):
    return str(code or "").lower().replace("_", "-").split("-")[0]


def _speaks(entry, language):
    """Whether a model lists ``language``: by its own list (SenseVoice lists "auto"
    beside the languages it has), or any for "600+ languages" style entries."""
    names = [str(item).lower() for item in entry.get("languages") or []]
    base = _base(language)
    if any("languages" in name for name in names):
        return True
    codes = [name for name in names if name not in ("auto", "nospeech")]
    return any(_base(name) == base for name in codes) if codes else "auto" in names


def _voices(package_id):
    """The model's own voice ids (its voice_id / voice option), or []."""
    from ruinedfooocus.backends.audiocpp import models

    spec, _ = models.find_package(package_id)
    for option in ((spec or {}).get("options") or {}).get("request") or []:
        if option.get("name") in ("voice_id", "voice") and option.get("values"):
            return [str(value) for value in option["values"]]
    return []


def _installed(task):
    from ruinedfooocus.backends.audiocpp import models

    try:
        return [e for e in models.installed_models((task,)) if e["task"] == task]
    except Exception:
        return []


def catalogue():
    """{"asr": [...], "tts": [...]}: installed models first, then recommended ones to
    download, each with what the pickers show (languages, size, VRAM, voices)."""
    from ruinedfooocus.backends.audiocpp import models

    rows = {"asr": [], "tts": []}
    try:
        families = models.catalogue()
    except Exception:
        families = []
    for family in families:
        for package in family["packages"]:
            for task in ("asr", "tts"):
                if task not in (package.get("tasks") or ()):
                    continue
                recommended = RECOMMENDED_ASR if task == "asr" else RECOMMENDED_TTS
                if not package.get("installed") and package["id"] not in recommended:
                    continue
                languages = family.get("languages") or []
                rows[task].append(
                    {
                        "id": package["id"],
                        "name": package.get("name") or package["id"],
                        "family": family["family"],
                        "description": family.get("description") or "",
                        "languages": languages,
                        "app_languages": [
                            code
                            for code in APP_LANGUAGES
                            if _speaks({"languages": languages}, code)
                        ],
                        "installed": bool(package.get("installed")),
                        "size_bytes": package.get("total_bytes") or 0,
                        "vram_bytes": package.get("vram_bytes") or 0,
                        "auto_language": family["family"] in AUTO_LANGUAGE_ASR
                        or family["family"] in models.LANGUAGE_FINDERS,
                        "light": family["family"] in LIGHT_ASR,
                        "voices": _voices(package["id"]) if task == "tts" else [],
                    }
                )
    for task, order in (("asr", RECOMMENDED_ASR), ("tts", RECOMMENDED_TTS)):
        rank = {pid: i for i, pid in enumerate(order)}
        rows[task].sort(key=lambda r: (not r["installed"], rank.get(r["id"], 99), r["name"]))
    return rows


def status():
    """What voice chat can do now, and the models the pickers offer."""
    from ruinedfooocus.backends.audiocpp import runtime

    installed = runtime.server_path() is not None
    asr = _installed("asr") if installed else []
    tts = _installed("tts") if installed else []
    return {
        "runtime": installed,
        "asr": asr[0]["name"] if asr else None,
        "tts": tts[0]["name"] if tts else None,
        "languages": list(APP_LANGUAGES),
        "models": catalogue() if installed else {"asr": [], "tts": []},
        "hint": None
        if asr and tts
        else "Install a speech recognition model and a text-to-speech model in "
        "Models → Audio, or pick one in the voice panel to download it.",
    }


# The voice models a conversation uses: when last, the largest one's VRAM, and how many
# stay loaded together.
_USED = {"at": None, "bytes": 0, "keep": VOICE_MODELS}
KEEP_ROOM_SECONDS = 600
SPARE = 128 * 1024**2


def _needs():
    """(VRAM for speech recognition and a voice together, for the larger alone).
    Working, MOSS and Supertonic took 2.3 GB (estimated 2.34), MOSS alone 1.85 (1.55)."""
    from ruinedfooocus.backends.audiocpp import models

    sizes = []
    for task, order in (("asr", RECOMMENDED_ASR), ("tts", RECOMMENDED_TTS)):
        ids = [entry["package_id"] for entry in _installed(task)]
        best = next((pid for pid in order if pid in ids), ids[0] if ids else None)
        sizes.append((models.vram_estimate(best) or 0) if best else 0)
    largest = max(*sizes, _USED["bytes"])
    return max(sum(sizes), largest) + SPARE, int(largest * 1.2) + SPARE


def _backend(package_id):
    """Where the voice models run, from the VRAM free now: None is the server's own GPU
    backend (Vulkan, ROCm or CUDA), both models loaded or, when only one fits,
    taking turns (``_USED["keep"]``); "cpu" when not even one fits."""
    from ruinedfooocus.app import resource_monitor
    from ruinedfooocus.backends.audiocpp import models, server

    if server.backend() == "cpu":
        return "cpu"
    _USED.update(
        at=time.monotonic(), bytes=max(_USED["bytes"], models.vram_estimate(package_id) or 0)
    )
    both, one = _needs()

    def loaded_together():
        try:
            vram = resource_monitor.sample().get("vram") or {}
        except Exception:
            return 0
        if vram.get("free") is None:
            return 0
        # audio.cpp's own server memory is reused when it already runs on the GPU.
        free = vram["free"] + vram.get("rf_by_role", {}).get("audio", 0)
        return VOICE_MODELS if free >= both else 1 if free >= one else 0

    keep = loaded_together() or (_free_chat() and loaded_together())
    _USED["keep"] = keep or VOICE_MODELS
    if keep == 1 and server._SERVER.get("keep_loaded", 1) > 1 and server.running():
        server.stop()  # It would keep both loaded, more than fits now.
    return None if keep else "cpu"


def room_bytes():
    """(VRAM Auto context leaves for both voice models, for one at a time) while a voice
    conversation is on; (0, 0) when voice was not used lately."""
    if _USED["at"] is None or time.monotonic() - _USED["at"] > KEEP_ROOM_SECONDS:
        return 0, 0
    return _needs()


def _free_chat():
    """Unload an idle chat model whose Auto context took the voice models' room; the next
    message loads it with that room. Once: not when it was already loaded with it."""
    from ruinedfooocus.app import resource_lifecycle as lifecycle

    chat = lifecycle.service_pipeline("chat")
    llm = getattr(chat, "llm", None)
    facts = getattr(getattr(llm, "client", None) or llm, "auto_context", None)
    if not facts or facts.get("voice_room_wanted_mib"):
        return False
    try:
        freed = lifecycle.release_idle_chat()
    except lifecycle.ComputeBusy:
        return False
    if freed:
        print("[Chat] Voice: the chat model loads again with room for the voice models.")
    return freed


def _pick_asr(choice, language):
    """(entry, backend) for recognition: the chosen model, else Auto: on the GPU a
    model that finds the language itself, then Whisper; on the CPU a light one."""
    entries = _installed("asr")
    if not entries:
        raise VoiceUnavailable(status()["hint"])
    chosen = next((e for e in entries if e["package_id"] == choice), None)
    if chosen is not None:
        return chosen, _backend(chosen["package_id"])
    rank = {pid: i for i, pid in enumerate(RECOMMENDED_ASR)}
    entries.sort(key=lambda e: rank.get(e["package_id"], 99))
    usable = [e for e in entries if language is None or _speaks(e, language)] or entries
    best = usable[0]
    backend = _backend(best["package_id"])
    if backend == "cpu" and language is not None:
        # Only for a named language it has: with Auto the speech may be any language.
        light = next((e for e in usable if e["family"] in LIGHT_ASR), None)
        if light is not None:
            return light, _backend(light["package_id"])
    return best, backend


def _language_request(entry, language):
    """({options}, {request fields}) that name the language: a request option where the
    model lists one, else the request's own field (Supertonic, Parakeet: they refuse or
    ignore an option their spec does not list)."""
    from ruinedfooocus.backends.audiocpp import models

    spec, _ = models.find_package(entry["package_id"])
    named = {"language": language}
    return (named, {}) if models.reads_language_option(spec) else ({}, named)


def clean_transcript(text):
    """Words only: MOSS marks times and speakers ("[0.00][S01] Hi.[1.56]")."""
    text = re.sub(r"\[\d+(?:\.\d+)?\]|\[S\d+\]", " ", str(text or ""))
    text = re.sub(r"<\|[^|>]*\|>", " ", text)  # SenseVoice's language/emotion tags.
    return re.sub(r"\s+", " ", text).strip()


def _run(work):
    from ruinedfooocus.backends.audiocpp import server

    if server.busy() and not _LOCK.locked():
        # A job's model is loaded and running: switching the server's backend would
        # stop it.
        raise VoiceUnavailable("audio.cpp is busy with a job; try again when it finishes.")
    with _LOCK, server.in_use():
        return work()


def transcribe(path, language=None, fallback=None, model=None):
    """{"text", "seconds", "backend", "model", "language"} for a recorded clip.
    ``language``: the main language, or "auto"/None to find it (mixed speech too);
    ``fallback``: the app's language, named to a model that cannot find it."""
    from ruinedfooocus.backends.audiocpp import server

    language = None if language in (None, "", "auto", "Auto") else _base(language)
    entry, chosen = _pick_asr(model, language)
    cache = Path(tempfile.gettempdir()) / "rf-voice"
    from ruinedfooocus.backends.audiocpp import models

    finders = {**dict.fromkeys(AUTO_LANGUAGE_ASR), **models.LANGUAGE_FINDERS}
    family = entry["family"]
    named = language or (finders[family] if family in finders else _base(fallback) or "en")

    def work():
        wav, created = server.to_wav(Path(path), cache, rate=16000, mono=True)
        try:
            request = {"audio": str(wav.resolve())}
            if named and entry["family"] != "moss_transcribe_diarize":
                # MOSS takes no language: it reads it from the speech.
                options, fields = _language_request(entry, named)
                request.update(fields)
                if options:
                    request["options"] = options
            started = time.monotonic()
            result = server.run_task(
                entry["id"], request, backend=chosen, keep_loaded=_USED["keep"]
            )
            return {
                "text": clean_transcript(result.get("text")),
                "language": named or "auto",
                "seconds": round(time.monotonic() - started, 2),
                "backend": chosen or server.backend(),
                "model": entry["name"],
            }
        finally:
            if created:
                wav.unlink(missing_ok=True)

    return _run(work)


def speakable(text):
    """The words of a reply to read aloud: no thinking, code, images, the prompt
    above an image, links' targets, job markers or Markdown symbols."""
    from ruinedfooocus.features.chat.context_usage import strip_thinking

    text = strip_thinking(text)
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


# Latin-script languages by their letters and most common words.
_LATIN_MARKS = {
    "de": "ßäöü",
    "es": "ñ¿¡",
    "fr": "çèêëàâîïôœù",
    "pl": "łąęśżźćń",
    "pt": "ãõç",
    "sv": "åäö",
    "tr": "ğşıİ",
    "it": "àèìòù",
}
_LATIN_WORDS = {
    "en": "the and is are you to of in it with for this that on what please make an at "
    "add then can be my your from by",
    "de": "der die das und ist nicht ich du mit ein eine bitte mach auf zu",
    "es": "el la los las y es que de por favor un una con para en haz",
    "fr": "le la les et est que de des un une avec pour vous fais dans",
    "it": "il lo la gli le e è che di per favore un una con fai nel",
    "nl": "de het een en is niet ik je met maak alsjeblieft van op",
    "pl": "i w z na nie jest to się proszę zrób jak co",
    "pt": "o a os as e é que de um uma com por favor faça para em",
    "sv": "och är att det en ett med för inte jag du gör snälla på",
    "tr": "ve bir bu da de ile için lütfen yap ne değil",
}
# Common words that tell Russian from Ukrainian when no letter does.
_CYRILLIC_WORDS = {
    "ru": set(
        "и мне меня это как что сделай сделать пожалуйста привет да нет он она они мы "
        "вы ты я его её был была будет можно нужно очень ещё еще тоже только где когда "
        "почему картинку фото добавь".split()
    ),
    "uk": set(
        "і й мені мене це як що зроби зробити будь ласка привіт так ні він вона вони ми "
        "ви ти його її був була буде можна потрібно дуже ще теж тільки де коли чому "
        "картинку фото додай".split()
    ),
}
_RUNS = re.compile(
    r"(?P<cyr>[\u0400-\u04ff]+)|(?P<kana>[\u3040-\u30ff]+)|(?P<han>[\u4e00-\u9fff]+)"
    r"|(?P<hangul>[\uac00-\ud7af]+)|(?P<latin>[A-Za-z\u00c0-\u024f]+)"
)


def _latin_language(words, main):
    text = " ".join(words).lower()
    scores = {code: 2 * sum(text.count(m) for m in marks) for code, marks in _LATIN_MARKS.items()}
    tokens = re.findall(r"[a-z\u00c0-\u024f']+", text)
    for code, common in _LATIN_WORDS.items():
        listed = set(common.split())
        scores[code] = scores.get(code, 0) + sum(token in listed for token in tokens)
    top = max(scores.values())
    if top > 0:
        # A tie goes to the main language, then English, then the first listed.
        tied = [code for code, score in scores.items() if score == top]
        return main if main in tied else "en" if "en" in tied else tied[0]
    # Words with no clue (a name, "prompt"): the main language when it is written in
    # Latin letters, else English (an English word inside Russian or Japanese).
    return main if main in _LATIN_WORDS else "en"


# A sentence ends at a mark with a space or nothing after it: the dots of 3.50, of a version
# and of an address belong to their words. Chinese and Japanese marks need no space.
_SENTENCE = re.compile(r".+?(?:[.!?]+[\"”»')\]]*(?=\s|$)|[。！？]+|$)\s*", re.S)


def language_runs(text, main="en"):
    """[(language, text)] of a reply: per sentence, runs of one script, Latin runs
    told apart by letters and common words, Cyrillic Ukrainian by і ї є ґ.
    Punctuation, digits and spaces stay with the run they follow, or begin the first one."""
    main = _base(main) or "en"
    # A Cyrillic sentence with no letter of its own ("Привет!") takes the language
    # the rest of the text shows, else the main one.
    lower = text.lower()
    russian, ukrainian = bool(re.search(r"[ыэъё]", lower)), bool(re.search(r"[іїєґ]", lower))
    cyrillic = "ru" if russian and not ukrainian else "uk" if ukrainian and not russian else None
    runs = []
    for sentence in _SENTENCE.findall(text) or [text]:
        for code, chunk in _sentence_runs(sentence, main, cyrillic):
            if runs and runs[-1][0] == code:
                runs[-1] = (code, runs[-1][1] + " " + chunk)
            else:
                runs.append((code, chunk))
    return runs


def _sentence_runs(text, main, cyrillic=None):
    pieces = []  # [kind, words, text]
    last = 0
    for match in _RUNS.finditer(text):
        kind = match.lastgroup
        between = text[last : match.start()]
        if pieces and pieces[-1][0] == kind:
            pieces[-1][1].append(match.group())
            pieces[-1][2] += between + match.group()
        else:
            if pieces:
                pieces[-1][2] += between
                between = ""
            pieces.append([kind, [match.group()], between + match.group()])
        last = match.end()
    if pieces:
        pieces[-1][2] += text[last:]
    elif text.strip():
        pieces.append(["other", [], text])
    has_kana = bool(re.search(r"[\u3040-\u30ff]", text))
    runs = []
    for kind, words, chunk in pieces:
        if kind == "cyr":
            joined = "".join(words).lower()
            tokens = [word.lower() for word in words]
            russian = sum(t in _CYRILLIC_WORDS["ru"] for t in tokens)
            ukrainian = sum(t in _CYRILLIC_WORDS["uk"] for t in tokens)
            if re.search(r"[іїєґ]", joined):
                code = "uk"
            elif re.search(r"[ыэъё]", joined):
                code = "ru"
            elif russian != ukrainian:
                code = "ru" if russian > ukrainian else "uk"
            else:
                code = cyrillic or (main if main in ("uk", "ru") else "ru")
        elif kind == "kana" or (kind == "han" and has_kana):
            code = "ja"
        elif kind == "han":
            code = "zh"
        elif kind == "hangul":
            code = "ko"
        elif kind == "latin":
            code = _latin_language(words, main)
        else:
            code = main
        if runs and runs[-1][0] == code:
            runs[-1] = (code, runs[-1][1] + chunk)
        else:
            runs.append((code, chunk))
    return [(code, chunk.strip()) for code, chunk in runs if chunk.strip()]


def _tts_models(language, choice):
    """The installed voice models that speak ``language``, best first: the chosen one,
    then TTS_ORDER, then the rest. A later one reads it when an earlier one fails
    (Kokoro's GGUF here has no Japanese dictionary)."""
    rank = {family: i for i, family in enumerate(TTS_ORDER)}
    entries = [e for e in _installed("tts") if _speaks(e, language)]
    entries.sort(key=lambda e: (e["package_id"] != choice, rank.get(e["family"], 99)))
    return entries


def _voice_for(entry, language, voice):
    """(language code the model takes, voice id or None). ``voice`` is "female",
    "male" or one of the model's own voice ids."""
    from ruinedfooocus.backends.audiocpp import models

    gender = 1 if voice == "male" else 0
    own = voice if voice not in (None, "", "female", "male", "auto", "Auto") else None
    code = _base(language)
    if entry["family"] == "kokoro_tts":
        letter = models.KOKORO_LANG_LETTERS.get(code, "a")
        names = [k for k, v in models.KOKORO_LANG_LETTERS.items() if v == letter]
        chosen = own if own and own[:1] == letter else KOKORO_VOICES[letter][gender]
        return (code if code in names else names[0]), chosen
    voices = _voices(entry["package_id"])
    if own and own in voices:
        return code, own
    if entry["family"] == "supertonic":
        return code, SUPERTONIC_VOICES[gender]
    return code, None


def _trim(pcm, rate, level=0.01, keep=0.04):
    """16-bit PCM without the silence a voice model puts before and after a part
    (Supertonic: about 0.6 s each side, 1.4 s between two languages)."""
    import numpy as np

    samples = np.frombuffer(pcm, dtype=np.int16)
    if not len(samples):
        return pcm
    loud = np.flatnonzero(np.abs(samples.astype(np.float32)) / 32768 > level)
    if not len(loud):
        return pcm
    margin = int(rate * keep)
    start, end = max(0, loud[0] - margin), min(len(samples), loud[-1] + margin + 1)
    return samples[start:end].tobytes()


def _join(parts, rate=24000):
    """One WAV of several, resampled to one rate with a short pause between them."""
    from ruinedfooocus.backends.audiocpp import server

    cache = Path(tempfile.gettempdir()) / "rf-voice"
    cache.mkdir(parents=True, exist_ok=True)
    frames = []
    silence = b"\x00\x00" * int(rate * PAUSE_SECONDS)
    token = f"{threading.get_ident()}-{time.monotonic_ns()}"
    for index, data in enumerate(parts):
        raw = cache / f"part-{token}-{index}.wav"
        raw.write_bytes(data)
        wav, created = server.to_wav(raw, cache, rate=rate, mono=True)
        with wave.open(str(wav)) as clip:
            frames.append(_trim(clip.readframes(clip.getnframes()), rate))
        raw.unlink(missing_ok=True)
        if created:
            wav.unlink(missing_ok=True)
    out = cache / f"joined-{token}.wav"
    with wave.open(str(out), "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(rate)
        clip.writeframes(silence.join(frames))
    data = out.read_bytes()
    out.unlink(missing_ok=True)
    return data


def speak(text, language=None, *, model=None, voice=None):
    """(WAV bytes, facts) of ``text`` read aloud, each language run by a model that
    speaks it. ``language`` is the main language (for words with no clue of theirs);
    ``model`` a chosen voice model; ``voice`` "female", "male" or a voice id."""
    from ruinedfooocus.backends.audiocpp import server

    words = speakable(text)[:MAX_SPEAK_CHARS]
    if not words:
        raise ValueError("Nothing to read aloud.")
    if not _installed("tts"):
        raise VoiceUnavailable(status()["hint"])
    main = None if language in (None, "", "auto", "Auto") else _base(language)
    plan = []
    for code, chunk in language_runs(words, main or "en"):
        if not _tts_models(code, model):
            if not _tts_models("en", model):
                raise VoiceUnavailable(f"No installed voice model speaks {code}.")
            code = "en"  # No voice for this language: read rather than skip it.
        if plan and plan[-1][0] == code:
            plan[-1][1] += " " + chunk
        else:
            plan.append([code, chunk])

    def say(entry, code, chunk):
        request_language, voice_id = _voice_for(entry, code, voice)
        options = {"voice_id": voice_id} if voice_id else {}
        backend = _backend(entry["package_id"])
        language_options, fields = _language_request(entry, request_language)
        wav = server.speech(
            entry["id"],
            chunk,
            options={**options, **language_options},
            backend=backend,
            keep_loaded=_USED["keep"],
            **fields,
        )
        return wav, {
            "model": entry["name"],
            "language": request_language,
            "voice": voice_id,
            "backend": backend or server.backend(),
        }

    def work():
        started = time.monotonic()
        parts, used = [], []
        for code, chunk in plan:
            error = None
            for entry in _tts_models(code, model):
                try:
                    wav, facts = say(entry, code, chunk)
                    break
                except RuntimeError as failed:
                    error = failed
            else:
                raise error or VoiceUnavailable(f"No installed voice model speaks {code}.")
            parts.append(wav)
            used.append(facts)
        data = parts[0] if len(parts) == 1 else _join(parts)
        return data, {"seconds": round(time.monotonic() - started, 2), "parts": used}

    return _run(work)
