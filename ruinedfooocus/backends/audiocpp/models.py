"""audio.cpp's model packages, read from its own specs, and their downloads.

Each spec (``model_specs/<family>.json`` in the release) names its packages, the
Hugging Face repository and files each downloads, its tasks, its request, session
and load options and its adapter slots; RF lists, installs and runs them from that
data, so models audio.cpp adds come with its next release.

What RF adds is where each task runs (Create or the Editor), what it takes and
returns, and the few facts a spec cannot express: which tasks a package variant
runs (audio.cpp decides that from the weights' own config), and which families
return video RF cannot encode yet.
"""

import json
import math
import re
import shutil
import threading
from functools import lru_cache
from pathlib import Path

from ruinedfooocus.backends.audiocpp import runtime

# Every task a spec can declare, keyed by its spec name. ``route`` is the server's
# task code (audio.cpp's task_vocabulary.cpp); ``place`` where RF runs it; ``source``
# the input media the Editor passes (``voice`` is the clip whose voice is cloned);
# ``text`` what the prompt box is for; ``output`` what the result is.
TASKS = {
    "tts": dict(label="Text to Speech", route="tts", place="create", text="prompt", output="audio"),
    "design": dict(
        label="Voice Design", route="vdes", place="create", text="prompt", output="audio"
    ),
    "music": dict(label="Music", route="gen", place="create", text="prompt", output="audio"),
    "sfx": dict(label="Sound Effects", route="gen", place="create", text="prompt", output="audio"),
    "clone": dict(
        label="Voice Cloning",
        route="clon",
        place="editor",
        source="voice",
        text="prompt",
        output="audio",
    ),
    "edit": dict(
        label="Audio Editing",
        route="gen",
        place="editor",
        source="audio",
        text="prompt",
        output="audio",
    ),
    "sep": dict(
        label="Audio Separation", route="sep", place="editor", source="audio", output="audio"
    ),
    "vc": dict(
        label="Voice Conversion",
        route="vc",
        place="editor",
        source="audio",
        voice_ref=True,
        output="audio",
    ),
    "svc": dict(
        label="Singing Voice Conversion",
        route="svc",
        place="editor",
        source="audio",
        voice_ref=True,
        output="audio",
    ),
    "s2s": dict(
        label="Audio Enhancement", route="s2s", place="editor", source="audio", output="audio"
    ),
    "asr": dict(
        label="Speech Recognition", route="asr", place="editor", source="audio", output="text"
    ),
    "align": dict(
        label="Transcript Alignment",
        route="align",
        place="editor",
        source="audio",
        text="transcript",
        output="text",
    ),
    "diar": dict(
        label="Speaker Diarization", route="diar", place="editor", source="audio", output="text"
    ),
    "vad": dict(label="Voice Activity", route="vad", place="editor", source="audio", output="text"),
    "classify": dict(
        label="Audio Classification", route="cls", place="editor", source="audio", output="text"
    ),
    "wake_word": dict(
        label="Wake Word Detection", route="wake", place="editor", source="audio", output="text"
    ),
    "turn": dict(
        label="Turn Detection", route="turn", place="editor", source="audio", output="text"
    ),
    # A speaker encoder gives one voice's fingerprint; RF runs it on two recordings and
    # says whether they match (pipeline).
    "speaker": dict(
        label="Compare Voices",
        route="spk",
        place="editor",
        source="audio",
        voice_ref=True,
        output="text",
    ),
    "midi": dict(
        label="Audio to MIDI", route="midi", place="editor", source="audio", output="midi"
    ),
    # Fish Realtime declares it as "asr", but it answers what is said, in text.
    "reply": dict(
        label="Voice Conversation", route="asr", place="editor", source="audio", output="text"
    ),
    # The family below declares it as "midi" but returns the times of the beats.
    "beats": dict(
        label="Beat Tracking", route="midi", place="editor", source="audio", output="text"
    ),
    # A face animated by speech: the families below declare it as "sfx" (audio.cpp's
    # gen route), but it takes driving audio plus a portrait and returns video.
    "talking": dict(
        label="Talking Video", route="gen", place="editor", source="audio", output="video"
    ),
}
# Families whose task is something else than its usual label: speech to speech is a
# spoken reply in the conversation models, and SAM Audio takes out a described sound.
FAMILY_TASK_LABELS = {
    ("personaplex", "s2s"): "Voice Conversation",
    ("haru", "s2s"): "Voice Conversation",
    ("lfm2_audio", "s2s"): "Voice Conversation",
    ("lfm3_audio", "s2s"): "Voice Conversation",
    ("ming3_audio", "s2s"): "Voice Conversation",
    ("sam_audio", "s2s"): "Extract a Sound",
}
CREATE_TASKS = tuple(task for task, info in TASKS.items() if info["place"] == "create")
# Speech tasks RF can play while they generate, for families whose spec lists a
# streaming mode: the job runs through audio.cpp's streaming interface.
STREAM_TASKS = frozenset({"tts", "design", "clone"})


# Families whose streaming mode gives no usable speech on audio.cpp
# (VoxCPM 1: a word or two where offline speaks the whole text): offline only.
NO_STREAMING = {"voxcpm1", "voxcpm2", "zonos3"}
# Request options a family's streaming mode needs (VoxCPM2: "streaming generation
# requires retry_badcase=false").
STREAM_OPTIONS = {"voxcpm2": {"retry_badcase": False}}


def streams(spec, task) -> bool:
    return (
        task in STREAM_TASKS
        and "streaming" in (spec.get("modes") or ())
        and spec.get("family") not in NO_STREAMING
    )


EDITOR_TASKS = tuple(task for task, info in TASKS.items() if info["place"] == "editor")
ALL_TASKS = tuple(TASKS)
TASK_LABELS = {task: info["label"] for task, info in TASKS.items()}


def task_label(family: str, task: str) -> str:
    return FAMILY_TASK_LABELS.get((family, task)) or TASK_LABELS.get(task, task)


# Speech analysis tasks read 16 kHz mono (as do the VAD models they chunk with).
ANALYSIS_RATE = 16000
ANALYSIS_TASKS = frozenset(
    {"asr", "align", "diar", "vad", "classify", "wake_word", "turn", "speaker", "reply"}
)
# Speaker encoders take up to 30 s of a recording.
SPEAKER_SECONDS = 30
# (different below, same from) in cosine similarity: two recordings of one voice gave 0.68
# or more (synthetic and LibriSpeech speakers), two different voices 0.44 or less.
SAME_VOICE = {"redimnet": (0.45, 0.6), "wespeaker": (0.45, 0.6)}
# The tasks whose Editor source is a video's sound as well as an audio clip.
VIDEO_SOURCE_TASKS = frozenset({"asr", "diar", "vad", "classify"})

# Tasks a package variant runs, where audio.cpp restricts them by the weights' own
# config (read from each family's loader/session in the release source). The first
# matching marker in the package id wins.
VARIANT_TASKS = {
    # Base always needs reference audio (its tts and clon routes are one path).
    "qwen3_tts": (("customvoice", ("tts",)), ("voicedesign", ("design",)), ("base", ("clone",))),
    # VoiceClone requires reference audio; CustomVoice a preset speaker.
    "m5_tts": (("customvoice", ("tts",)), ("voiceclone", ("clone",))),
    # Base only clones. Instruct clones, designs voices and edits; its speech always
    # needs a reference ("Instruct clone requires reference audio"), so no plain tts.
    "fireredtts3": (("instruct", ("clone", "design", "edit")), ("base", ("clone",))),
    # Separate upstream checkpoints: SVS sings from a score (task gen), SVC converts vocals.
    "soulx_singer": (("_svs_", ("music",)), ("_svc_", ("svc",))),
    # MossFormer2: the _ss_ checkpoints only separate sources ("supports offline
    # source separation"); _se_ and _sr_ enhance or upsample.
    "mossformer2": (("_ss_", ("sep",)), ("_se_", ("s2s",)), ("_sr_", ("s2s",))),
    # Vevo2 "supports tts, vc, s2s, and svc tasks"; its s2s needs a target text.
    "vevo2": (("vevo2", ("tts", "vc", "svc")),),
    # audio.cpp's KugelAudio packages (Q4_K and Q8_0 tested) "omit the reference
    # encoder" cloning needs: speech only.
    "kugelaudio": (("kugelaudio", ("tts",)),),
    # AuK Flash's text to speech (run as Q8_0) reads out words of the voice description,
    # whatever its wording; its cloning and editing are exact.
    "auk": (("auk_flash_", ("clone", "edit")),),
    # 500M v3 has no caption weights: speech and cloning only (v4 and VoiceDesign design).
    "irodori_tts": (("_500m_", ("tts", "clone")),),
}
# Tasks a family runs that its spec does not list as tasks, through another server
# route, with the prompt sent as a request option. FireRedTTS3 Instruct edits an
# input clip through its tts route with an edit template (template_name: acoustic_edit
# by default with input audio, or semantic_edit) and the instruction as "instruct".
EXTRA_TASKS = {
    # MiniMax-H3's speech runs as audio generation ("supports offline audio
    # generation sessions").
    "minimax_h3": {"tts": dict(route="gen")},
    # FireRedAudio's edits read the instruction from "instruct" ("edit requires
    # instruction"); the prompt box gives it.
    "firered_audio": {"edit": dict(route="gen", prompt_option="instruct")},
    "yue2": {
        "music": dict(
            route="gen",
            prompt_hint="Describe the music: language or Instrumental, genre, instruments, voice and mood. Put the words to sing in Lyrics.",
        )
    },
    # HeartMuLa "requires non-empty tags": the prompt box gives them (lyrics stay an
    # option).
    "heartmula": {
        "music": dict(
            route="gen",
            prompt_option="tags",
            prompt_hint="Music tags, comma-separated: piano, calm, ambient, female vocals.",
        )
    },
    "fireredtts3": {
        "edit": dict(
            route="tts",
            prompt_option="instruct",
            # The forms the official examples use (audio.cpp's CLI path cases).
            prompt_hint=(
                "How it should sound (whisper, slower, happier), or with Template set to "
                "semantic_edit: Replace 'old words' with 'new words'."
            ),
        )
    },
}


# Speech that needs a voice: audio.cpp refuses these models' text to speech without a
# reference clip ("requires reference voice audio"), found by running each one. They
# are offered as Voice Cloning (the Editor, with a voice clip) instead; the markers
# narrow it to the packages without the family's default voice (PocketTTS: only English).
TTS_NEEDS_VOICE = {
    "zipvoice": (),
    "sopro_tts": (),
    "f5_tts": (),
    "chatterbox": (),
    "xtts_v2": (),
    "vieneu_v3_turbo": (),
    "pocket_tts": ("_french_", "_german_", "_italian_", "_portuguese_", "_spanish_", "_greek_"),
    "echo_tts": (),
    "index_tts2": (),
    "glm_tts": (),
    "vevo2": (),
    "cosyvoice3": (),
    "miotts": (),
    "confucius4_tts": (),
    "firered_audio": (),
}
# Families (or packages, by marker) with no clone route of their own: Voice Cloning
# runs on their tts route with the clip as voice_ref (XTTS v2; VieNeu's base model
# "only supports the Tts task").
CLONE_VIA_TTS = {"xtts_v2": (), "vieneu_v3_turbo": ("vietneu_tts",), "vevo2": ()}
# Tasks that need inputs Create cannot give: a voice clip (and for YingMusic a melody
# clip), so they run in the Editor.
TASK_INPUTS = {
    # SoulX-Singer's singing reads aligned phoneme/note scores that audio.cpp does
    # not make ("Required for SVS"): both files are asked for.
    ("soulx_singer", "music"): dict(
        voice_ref=True, required=("reference_metadata_file", "target_metadata_file")
    ),
    ("yingmusic_singer_plus", "music"): dict(voice_ref=True, source="audio"),
    ("miocodec", "s2s"): dict(voice_ref=True),
    # SAM Audio separates the source a text describes ("requires audio and a text
    # description"): the prompt box takes it.
    ("sam_audio", "s2s"): dict(text="prompt"),
    # Qwen-Audio-Jev answers a question about the clip ("requires text_input or a
    # question option"): the prompt box asks it.
    ("qwen_audio_jev", "classify"): dict(text="prompt"),
    # MuLaCover covers a song ("requires reference audio or melody_file and
    # chord_file"): the source clip, with the style in the prompt.
    ("mulacover", "music"): dict(source="audio"),
    # LiveAvatar animates from a prompt as well as the speech ("requires a
    # non-empty prompt").
    ("liveavatar", "talking"): dict(text="prompt"),
    # AuK edits from an instruction in its cookbook's wording (tested: Replace,
    # volume).
    ("auk", "edit"): dict(
        text="prompt",
        prompt_hint=(
            "An edit in AuK's wording, e.g. Replace 'plants' with 'flowers'. / "
            "Change the emotion to happy. / Remove only the background noise, preserve "
            "everything else, and output audio of the same length."
        ),
    ),
    # LFM D1 answers questions about a clip: the prompt gives yes/no questions, one a
    # line (its questions JSON stays for choice, score and number questions).
    ("lfm_d1_omni", "classify"): dict(
        text="prompt",
        prompt_hint="One yes/no question about the clip per line, e.g. Does someone speak?",
    ),
}
# Families whose preset speaker list has no default but whose speech needs one.
SPEAKER_DEFAULT = {"qwen3_tts"}
# Kokoro's voices name their language by their first letter (af_heart: American
# English); a request in another language needs a voice of that language.
KOKORO_LANG_LETTERS = {
    "en": "a",
    "en-us": "a",
    "en-gb": "b",
    "ja": "j",
    "zh": "z",
    "es": "e",
    "fr": "f",
    "fr-fr": "f",
    "hi": "h",
    "it": "i",
    "pt": "p",
    "pt-br": "p",
}
# Families whose text must tag each line with its speaker ("Speaker 1: ..."):
# plain text gets the first speaker (VibeVoice: "prompt has no valid Speaker N:
# lines").
SPEAKER_LINES = {"vibevoice": "Speaker 1: "}
# OmniVoice (VoiceTut) designs a voice only from these words, comma separated
# (audio.cpp's prompt_builder vocabulary); other phrases are refused.
OMNIVOICE_DESIGN_WORDS = (
    "male",
    "female",
    "child",
    "teenager",
    "young adult",
    "middle-aged",
    "elderly",
    "very low pitch",
    "low pitch",
    "moderate pitch",
    "high pitch",
    "very high pitch",
    "whisper",
    "american accent",
    "british accent",
    "australian accent",
    "chinese accent",
    "canadian accent",
    "indian accent",
    "korean accent",
    "portuguese accent",
    "russian accent",
    "japanese accent",
)
# Request options a task cannot run without though the spec marks them optional.
TASK_REQUIRED = {
    ("heartmula", "music"): ("lyrics",),
    # FireRedAudio voice design "requires instruction".
    ("firered_audio", "design"): ("instruct",),
}
# Languages a package speaks where its family lists more (package id prefixes):
# VieNeu's base talker is Vietnamese only, SanoTTS voices speak their own language.
PACKAGE_LANGUAGES = {
    "vietneu_tts_v3_turbo": ("vi",),
    "sanotts_heart": ("en",),
    "sanotts_amy": ("en",),
    "sanotts_hfc": ("en",),
    "sanotts_kristin": ("en",),
    # The others are named by their language ("this sanoTTS voice supports language 'de' only").
    **{f"sanotts_{code}_": (code,) for code in "vi id cs de es fr it pt ro ru tr ne hi".split()},
    # Kokoro Q8_0 has every language's voices but not Japanese's dictionary ("UniDic
    # resources are not bundled in this GGUF"); the others spoke correctly.
    "kokoro_82m_q8_0": ("en", "en-gb", "es", "fr-fr", "hi", "it", "pt-br", "zh"),
}
# Speech recognition that finds the spoken language itself, with what asks for it:
# nothing sent ("Omit to detect language automatically"), or the word "auto" where the
# family assumes one language without it (OWSM: English).
LANGUAGE_FINDERS = {
    "qwen3_asr": None,
    "confucius4_r2t2": None,
    "whistle_asr": None,
    "granite_speech5": None,
    "gigaam_asr": None,
    "vibevoice_asr": None,
    "vibevoice_asr_streaming": None,
    "nemotron_asr": "auto",
    "owsm": "auto",
    "owsm_ctc": "auto",
}
# Families without a language option that read the request's own language field
# (text_input.language in their sources), besides the aligners. The others would
# ignore it, so they show no Language.
LANGUAGE_READERS = frozenset(
    {"chatterbox", "moss_tts_local", "outetts", "sanotts", "supertonic", "vieneu_v3_turbo"}
)
# Families told the language by its English name ("the model does not understand codes
# like 'en'").
LANGUAGE_NAMES = {
    "moss_ttsd": ("English", "Chinese"),
    "moss_tts_v15": ("English", "Chinese"),
    "moss_voicegen": ("English", "Chinese"),
}
# Languages an option takes beyond the family's list (its description names them).
EXTRA_LANGUAGES = {("granite_speech5", "target_language"): ("it", "zh")}
# Voice cloning that refuses a recording without its transcript, though the specs mark
# reference_text optional ("clone requires reference_text").
NEEDS_REFERENCE_TEXT = frozenset(
    {
        "audio8_tts",
        "breeze_tts",
        "fish_audio",
        "fish_drama3",
        "kitten_tts2",
        "longcat_audiodit2",
        "m5_tts",
        "omnivoice",
        "outetts",
        "qwen3_tts",
        "reverb",
        "voxmel_tts",
    }
)
# The option that clones from the voice alone, without the transcript.
WITHOUT_REFERENCE_TEXT = {"qwen3_tts": "x_vector_only_mode"}
# eSpeak-ng's names for language codes the specs use (ZipVoice: "no voice matching zh").
ESPEAK_LANGUAGES = {"zh": "cmn", "zh-cn": "cmn"}
# A length audio.cpp needs that RF estimates from the text when none is given
# (AuK: "no-reference synthesis requires an explicit duration").
DURATION_FROM_TEXT = {("auk", "tts"): "duration_sec", ("auk", "clone"): "duration_sec"}
# Packages left out of the catalogue, with why: they run but return no usable result.
BROKEN_PACKAGES = {
    # "Kitten TTS 2 sampler has no finite logits" on the GPU; its Q8 packages work.
    "kitten_tts2_q4",
}
# Session options naming a model of another family, filled from the installed one
# (MioTTS speaks through MioCodec: "model path does not exist" without it).
SESSION_MODELS = {"codec_model_path": ("miocodec",)}
# Input sample rates a family accepts, where audio.cpp refuses others (UniverSR
# upsamples from 8, 12, 16 or 24 kHz).
INPUT_RATES = {"universr": 16000, "beat_this": 22050}


def _marked(table, spec, package_id) -> bool:
    markers = table.get((spec or {}).get("family"))
    return markers is not None and (not markers or any(m in package_id for m in markers))


# Request options a family needs for a task, which RF sets itself: FireRedTTS3 picks
# its job from template_name, not from the route, and without one runs instruct_tts
# (a clone), also for voice design.
TASK_OPTIONS = {"fireredtts3": {"design": {"template_name": "voice_design"}}}
# The request option voice design reads the voice description from (most families).
DESIGN_OPTION = "instruct"


def task_route(family: str, task: str, package_id: str = "") -> str:
    """The audio.cpp server route a family runs a task on."""
    extra = EXTRA_TASKS.get(family, {}).get(task)
    if extra:
        return extra["route"]
    if task == "clone" and _marked(CLONE_VIA_TTS, {"family": family}, package_id.lower()):
        return "tts"
    return TASKS[task]["route"]


# Packages that are parts other packages of the family load (a VAE, a text model,
# a vocoder), not models of their own: marker in the package id, by family.
COMPONENTS = {"auk": ("_vae_", "_qwen_"), "f5_tts": ("vocos",), "yue2": ("_vae_",)}
# Families whose "sfx" task animates a portrait from speech and returns raw RGB
# frames (with size and frame rate) that RF encodes into an MP4 with the audio.
VIDEO_OUTPUT_FAMILIES = frozenset(
    {"latentsync", "liveavatar", "soulx_flashhead", "talkinghead", "ditto"}
)
# Options RF sets itself, or that only streaming and the CLI use.
_RF_OPTIONS = {"seed", "stream_chunk_policy", "stream_frames_per_event", "phonemes"}
# RF runs each model in offline mode (one request, one result), so options that only
# streaming reads are left out rather than shown with no effect.
_STREAMING_ONLY = re.compile(
    r"^streaming(?:\s+only)?[:\s]|^zapformer streaming|streaming only|used by streaming|"
    r"before streaming emission|progressively emitted streaming|stream-vad start|"
    r"request a streaming run|provisional transcript snapshots",
    re.I,
)
# Adapters chosen per request by a descriptor (a lora root plus an id) switch while
# a session streams; RF loads fixed adapters only (see adapter_slots).
_DYNAMIC_ADAPTER = re.compile(r"(?:^|_)lora_(?:root|id|ids|descriptor|max_rank)s?$")
DYNAMIC_ADAPTER_NOTE = (
    "This audio.cpp release declares per-request adapter options without the adapter "
    "slot they belong to; RF loads fixed adapters only for this family."
)
# The adapter-group key that turns on per-request switching for a slot.
SWITCHING = "{slot}_switching"


# Options the spec says the runtime always ignores ("Deprecated compatibility option;
# ignored", "Accepted and ignored."): a control for one would have no effect.
_ALWAYS_IGNORED = re.compile(
    r"^\s*(?:deprecated\b[^.]*\bignored|accepted and ignored|accepted for\b[^.]*\bcompatibility|"
    r"compatibility(?:-only|/advisory| option;))|validated but not applied",
    re.I,
)


# A fallback for the text RF always sends, and settings for input audio: moot for a
# task with a text box, and for one with no input audio.
_TEXT_FALLBACK = re.compile(r"when text_input is absent", re.I)
_AUDIO_INPUT = re.compile(r"^(?:inpaint_|init_)|\baudio_input\b|audio-conditioned", re.I)


# Options of a family that do nothing for one of its tasks (None: for all of them), or
# whose result RF has no use for. Qwen3-TTS reads its voices and voice description only in
# the packages for them, and its cloning settings only when cloning; DotTTS's Edit needs a
# source recording these tasks do not have; notes are always wanted as MIDI.
_QWEN3_CLONING = frozenset({"reference_text", "x_vector_only_mode", "text_conditioning_mode"})
HIDDEN_OPTIONS = {
    # AuK refuses a voice description when editing, and with one its cloning repeats the
    # recording's words: both take their instruction from the prompt.
    ("auk", "edit"): frozenset({"instruct"}),
    ("auk", "clone"): frozenset({"instruct"}),
    # "Cannot be combined with reference audio."
    ("irodori_tts_v5", "clone"): frozenset({"instruct"}),
    ("qwen3_tts", "clone"): frozenset({"voice_id", "instruct"}),
    ("qwen3_tts", "design"): _QWEN3_CLONING | {"voice_id"},
    ("qwen3_tts", "tts"): _QWEN3_CLONING,
    ("dots_tts", None): frozenset({"source_audio", "source_text", "target_text", "use_xvector"}),
    ("minimax_h3", None): frozenset({"return_video"}),
    ("muscriptor", "midi"): frozenset({"output_format"}),
    ("rosvot", "midi"): frozenset({"output_format"}),
    ("dettato", "midi"): frozenset({"output_format"}),
    ("beat_this", "beats"): frozenset({"output_format"}),
    # The language these generate; their speech recognition does not read it.
    ("firered_audio", "asr"): frozenset({"language"}),
    ("ming3_audio", "asr"): frozenset({"language"}),
}
# Choices of an option a task cannot run: ACE-Step's routes that need a source recording
# in Create, and the one that ignores it in the Editor.
HIDDEN_CHOICES = {
    ("dots_tts", "tts", "template_name"): frozenset({"edit"}),
    ("dots_tts", "clone", "template_name"): frozenset({"edit"}),
    ("ace_step", "music", "route"): frozenset(
        {"lego", "extract", "cover", "cover-nofsq", "repaint"}
    ),
    ("ace_step", "edit", "route"): frozenset({"text2music"}),
}


def hidden_options(family, task) -> frozenset:
    return HIDDEN_OPTIONS.get((family, task), frozenset()) | HIDDEN_OPTIONS.get(
        (family, None), frozenset()
    )


# Plain words for options whose spec text only a developer understands: (family, option)
# -> the fields to replace.
OPTION_TEXT = {
    ("m5_tts", "instruct"): dict(info="Describe how the voice should sound."),
    ("dots_tts", "instruct"): dict(info="How the speech should sound."),
    ("kokoro_tts", "return_timestamps"): dict(info="Also show when each sound is spoken."),
    ("soulx_singer", "reference_metadata_file"): dict(
        info="Score file of the reference singing (JSON)."
    ),
    ("soulx_singer", "target_metadata_file"): dict(info="Score file of the song to sing (JSON)."),
    ("yue2", "cot"): dict(
        label="Melody plan",
        info="",
        advanced=False,
        choice_labels={"full": "Melody and chords", "melody": "Melody only", "off": "No plan"},
    ),
    ("yue2", "semantic_max_tokens"): dict(
        label="Longest song in tokens", info="25 tokens are one second of music."
    ),
    ("mulacover", "tags"): dict(info="Music style, comma-separated."),
    ("sense_asr", "enable_itn"): dict(label="Write numbers as digits", info=""),
    ("fun_asr_nano", "enable_itn"): dict(label="Write numbers as digits", info=""),
    ("samsone", "instruct"): dict(
        info="What to ask about the clip. Left empty, the model describes the sound."
    ),
    ("ming3_tts", "speed"): dict(
        info="Speaking speed.",
        choice_labels={"慢速": "Slow", "中速": "Medium", "快速": "Fast"},
    ),
    ("ming3_tts", "pitch"): dict(
        info="Voice pitch.", choice_labels={"低": "Low", "中": "Medium", "高": "High"}
    ),
    ("ming3_tts", "volume"): dict(
        info="Loudness.", choice_labels={"低": "Low", "中": "Medium", "高": "High"}
    ),
}


def always_ignored(entry) -> bool:
    return bool(_ALWAYS_IGNORED.search(entry.get("description") or ""))


def streaming_only(entry) -> bool:
    name = entry.get("name") or ""
    return name.startswith("stream") or bool(_STREAMING_ONLY.search(entry.get("description") or ""))


# Session settings that tune memory layout and kernels rather than the result; they
# are left to audio.cpp's defaults (see docs/comfyui-native-design.md).
_TECHNICAL_SESSION = re.compile(
    r"arena|context_mb|graph|exec_plan|profile|cache_dir|cache_slots|_path$|_file$|"
    r"^espeak|parity|prefill_cache|expert|mmap|read_threads|alignment$|batch_frames|"
    r"window_frames|chunk_samples|accumulation|compute$|fused|packed|cudnn|kv_cache|"
    r"weight_type$|_weight_type$|perf_mode|attention|activation"
)
_PRIMARY_OPTIONS = frozenset(
    {
        "voice_id",
        "language",
        "speed",
        "instruction",
        "instruct",
        "lyrics",
        "tags",
        "duration_sec",
        "negative_prompt",
        "reference_text",
        "style",
        "questions",
        "return_timestamps",
    }
)
_MULTILINE_OPTIONS = frozenset(
    {"instruction", "instruct", "reference_text", "lyrics", "tags", "negative_prompt", "style"}
)
_OPTION_KINDS = {
    "enum": "COMBO",
    "int": "INT",
    "float": "FLOAT",
    "bool": "BOOLEAN",
    "string": "STRING",
    # Files the server reads from its own disk: RF uploads them and passes the path.
    "path": "FILE",
    "audio_path": "FILE",
    # Lists: one entry per line.
    "string_list": "STRING",
    "path_list": "FILE",
}
_OPTION_PRESETS = {
    "weight_type_full": ("native", "f32", "f16", "bf16", "q8_0"),
    "weight_type_conv": ("native", "f32", "f16"),
    "weight_type_codec_q8": ("native", "f32", "f16", "q8_0"),
    "text_chunk_mode_full": ("word_budget", "tag_aware", "japanese", "endline"),
    "perf_mode_flash_attention": ("off", "flash_attention"),
    "best_of_n_language": ("auto", "en", "ja"),
}
# Session options that name another audio.cpp model, by the task that model runs:
# Qwen3-ASR's word timestamps need a forced aligner, VAD chunking a VAD model.
DEPENDENCY_OPTIONS = {
    "forced_aligner_path": ("align", "Forced aligner", "aligner"),
    "vad_model_path": ("vad", "Voice activity model", "VAD"),
}
NO_MODEL = "None"
# An adapter picker's "no adapter" choice: the base model runs.
NO_ADAPTER = "None"
# A request option whose description says it "requires <session path option>".
_REQUIRES = re.compile(r"requires (\w+_path)")
# Adapter slots: a path option and its strength, e.g. lora/lora_scale or YuE2's
# separate ar_lora and nar_lora.
_ADAPTER = re.compile(r"^(?:(?P<part>[a-z0-9]+)_)?lora$")
_DOWNLOADS = {}
_LOCK = threading.Lock()


_ROOT_CACHE: list = [None, 0.0, None]  # path manager, time, root


def models_root() -> Path:
    """The audio.cpp models folder. Resolving the profile's paths takes about a
    millisecond and a listing asks for it per package (1,600 times), so it is
    reused for a second for the same path manager."""
    import time

    import ruinedfooocus.app.state as shared

    manager, stamp, root = _ROOT_CACHE
    now = time.monotonic()
    if manager is not shared.path_manager or root is None or now - stamp > 1.0:
        root = Path(shared.path_manager.model_paths["audio_cpp_path"])
        _ROOT_CACHE[:] = [shared.path_manager, now, root]
    return root


def adapters_root(family: str) -> Path:
    """Where a family's audio.cpp adapters live, apart from image LoRAs."""
    return models_root() / "loras" / family


def adapters_folder_label(family: str) -> str:
    """The adapters folder as people see it: relative to the app folder when inside."""
    folder = adapters_root(family)
    try:
        return folder.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return str(folder)


def _download_source(spec, package):
    return package.get("download") or (spec.get("package_defaults") or {}).get("download") or {}


def package_directory(package) -> Path:
    return models_root() / package["target_directory"]


def _local_name(package, name):
    prefix = package.get("strip_prefix")
    relative = Path(name)
    if prefix and relative.parts[: len(Path(prefix).parts)] == Path(prefix).parts:
        relative = relative.relative_to(prefix)
    return relative


def package_files(package) -> list[Path]:
    """The package's files where they are installed."""
    directory = package_directory(package)
    return [directory / _local_name(package, name) for name in package.get("files") or []]


def _names_model_file(spec) -> bool:
    """Whether the family loads its folder and names the model GGUF in a session
    option (AuK, YuE2, LFM2): its components sit beside the model file."""
    return any(
        entry.get("name") == "model_gguf"
        for entry in (spec or {}).get("options", {}).get("session") or []
    )


def _uses_model_file(spec, ggufs) -> bool:
    if len(ggufs) != 1:
        return False
    # audio.cpp's YuE2 profile loads RS-FTW directly and uses the embedded
    # weights. A model_gguf override would resolve against the extracted sidecars.
    if (spec or {}).get("family") == "yue2" and ggufs[0].name.startswith("yue2-rs-ftw-4.6b-"):
        return True
    return not _names_model_file(spec)


def model_path(package, spec=None) -> Path:
    """What the server loads: the package's own GGUF when it has exactly one (a folder
    holding several precisions is ambiguous to audio.cpp), else its folder. A family
    that selects a separate main component (``model_gguf``) gets the folder."""
    ggufs = [path for path in package_files(package) if path.suffix.lower() == ".gguf"]
    if _uses_model_file(spec, ggufs):
        return ggufs[0]
    # These loaders accept the backbone directly and resolve companions beside it.
    prefixes = {
        "lfm3_audio": ("LFM3-Audio-",),
        "nemotron_transcribe": ("nemotron-transcribe-",),
        "minimax_h3": ("dit.gguf", "dit_int8.gguf"),
        "zonos2": ("zonos2-",),
        "zonos3": ("backbone-ptq.gguf",),
        # VibeVoice-ASR BitNet ships its language model and VAE encoder side by side.
        "vibeasr": ("vibeasr-lm-",),
    }.get((spec or {}).get("family"), ())
    backbones = [path for path in ggufs if path.name.startswith(prefixes)]
    if len(backbones) == 1:
        return backbones[0]
    return package_directory(package)


_GGUF_PRECISION = re.compile(r"_(?:bf16|f16|f32|q[2-8]_[a-z0-9_]+)$", re.IGNORECASE)


def espeak_session(spec) -> dict:
    """eSpeak-ng's library and data for a family that phonemizes with it (Piper,
    SanoTTS, Kitten, ZipVoice...): their sessions take the paths as options, which
    RF fills from espeakng-loader. Kokoro reads the server's environment instead."""
    names = {
        entry.get("name") for entry in ((spec or {}).get("options") or {}).get("session") or []
    }
    if "espeak_library_path" not in names:
        return {}
    try:
        import espeakng_loader
    except ImportError:  # Those models then report that eSpeak-ng is missing.
        return {}
    bindings = {"espeak_library_path": str(espeakng_loader.get_library_path())}
    if "espeak_data_path" in names:
        bindings["espeak_data_path"] = str(espeakng_loader.get_data_path())
    return bindings


def _vad_families() -> list[str]:
    """Families audio.cpp's VAD loader takes for vad_model_path: every one with the
    task. RF's own pick (VAD_PART) goes first, then the others by name."""
    found = sorted(spec["family"] for spec in runtime.specs() if "vad" in (spec.get("tasks") or ()))
    return sorted(found, key=lambda family: family != VAD_PART[0])


# Packages audio.cpp's own converter must fix once after download: VibeVoice-ASR
# BitNet is published with its fork's tensor type ids ("still use VibeASR fork type
# ids"), which the runtime cannot read until tools/gguf/vibeasr_convert.py remaps
# them in place (same size, so the package stays installed).
CONVERT_AFTER_DOWNLOAD = {"vibeasr": "vibeasr_convert.py"}
_CONVERTED = ".rf-converted"


def _converted_files(package) -> str:
    """What the marker says of a package's files: a file downloaded again is another one."""
    found = [
        (path, path.stat()) for path in package_files(package) if path.suffix.lower() == ".gguf"
    ]
    return "".join(f"{path.name} {info.st_size} {info.st_mtime_ns}\n" for path, info in found)


def convert_downloaded(package_id: str, report=print) -> None:
    """Run audio.cpp's converter on a package that needs it, once."""
    import subprocess
    import sys

    spec, package = find_package(package_id)
    tool_name = CONVERT_AFTER_DOWNLOAD.get((spec or {}).get("family"))
    if tool_name is None or not is_installed(package):
        return
    marker = package_directory(package) / _CONVERTED
    if marker.is_file() and marker.read_text(encoding="utf-8") == _converted_files(package):
        return
    directory = (runtime.installed() or {}).get("directory")
    tool = Path(directory or "") / "tools" / "gguf" / tool_name
    if not tool.is_file():
        raise RuntimeError(f"audio.cpp's {tool_name} is missing; reinstall audio.cpp.")
    for path in package_files(package):
        if path.suffix.lower() != ".gguf":
            continue
        check = subprocess.run(
            [sys.executable, str(tool), "--input", str(path), "--check"],
            capture_output=True,
            text=True,
        )
        if check.returncode == 0 and "already" in check.stdout + check.stderr:
            continue
        report(f"Converting {path.name} for audio.cpp (once)...")
        done = subprocess.run(
            [sys.executable, str(tool), "--input", str(path), "--in-place"],
            capture_output=True,
            text=True,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"Converting {path.name} failed: {(done.stderr or done.stdout)[-300:]}"
            )
    marker.write_text(_converted_files(package), encoding="utf-8")


def companion_session(spec) -> dict:
    """Paths of installed companion models a family's session names (SESSION_MODELS)."""
    names = {
        entry.get("name") for entry in ((spec or {}).get("options") or {}).get("session") or []
    }
    found = {}
    for name, families in SESSION_MODELS.items():
        if name not in names:
            continue
        for other in runtime.specs():
            if other.get("family") not in families:
                continue
            package = next((p for p in other.get("packages", []) if is_installed(p)), None)
            if package is not None:
                found[name] = str(model_path(package, other))
                break
    return found


def vad_session(spec) -> dict:
    """An installed VAD model for families whose automatic chunking loads one
    (vad_model_path): audio.cpp's default points at a Silero file its releases do
    not ship, so SenseVoice and others failed without it."""
    names = {
        entry.get("name") for entry in ((spec or {}).get("options") or {}).get("session") or []
    }
    if "vad_model_path" not in names:
        return {}
    by_family = {vad_spec.get("family"): vad_spec for vad_spec in runtime.specs()}
    for family in _vad_families():
        for package in by_family[family].get("packages", []):
            if is_installed(package):
                return {"vad_model_path": str(model_path(package, by_family[family]))}
    return {}


def model_file_option(spec, package) -> dict:
    """Bind filenames to the selected package, including split GGUF components."""
    root = package_directory(package)
    ggufs = [
        path.relative_to(root) for path in package_files(package) if path.suffix.lower() == ".gguf"
    ]
    family = (spec or {}).get("family")
    if family == "lfm2_audio":
        components = {
            "mmproj": "mmproj_gguf",
            "vocoder": "vocoder_gguf",
            "tokenizer": "detokenizer_gguf",
        }
        return {
            components.get(path.name.split("-", 1)[0], "model_gguf"): path.as_posix()
            for path in ggufs
        }
    if len(ggufs) == 1:
        if _uses_model_file(spec, ggufs):
            return {}
        bindings = {"model_gguf": ggufs[0].as_posix()}
        if family == "auk" and ggufs[0].name.startswith("auk-flash-"):
            bindings["variant"] = "flash"
        return bindings
    if not ggufs:
        return {}

    def component(path):
        return path.parent, _GGUF_PRECISION.sub("", path.stem).casefold()

    bindings = {}
    for option in ((spec or {}).get("options") or {}).get("session") or []:
        name, default = option.get("name", ""), option.get("default")
        if not name.endswith("_gguf") or not isinstance(default, str):
            continue
        path = Path(default)
        if path.suffix.lower() != ".gguf" or path in ggufs:
            continue
        matches = [candidate for candidate in ggufs if component(candidate) == component(path)]
        if len(matches) == 1:
            bindings[name] = matches[0].as_posix()
    return bindings


def is_installed(package) -> bool:
    files = package_files(package)
    return bool(files) and all(path.is_file() for path in files)


# Models of other families a family loads (codec_model_path), and the VAD model the
# ASR families chunk with (vad_model_path; audio.cpp's default Silero file is not
# shipped): downloaded with the model unless one of that family is installed.
CROSS_PARTS = {"miotts": ("miocodec", "miocodec_q8_0")}
VAD_PART = ("firered_vad", "firered_vad_f32")


def _cross_parts(spec) -> list[dict]:
    wanted = []
    if spec["family"] in CROSS_PARTS:
        wanted.append(CROSS_PARTS[spec["family"]])
    session = ((spec.get("options") or {}).get("session")) or []
    if any(entry.get("name") == "vad_model_path" for entry in session):
        wanted.append(VAD_PART)
    parts = []
    for family, package_id in wanted:
        families = _vad_families() if (family, package_id) == VAD_PART else (family,)
        installed = any(
            is_installed(package)
            for other in runtime.specs()
            if other.get("family") in families
            for package in other.get("packages", [])
        )
        if installed:
            continue
        _, part = find_package(package_id)
        if part is not None:
            parts.append(part)
    return parts


def _required_components(spec, package):
    """Packages for the runtime's default weights that are published separately,
    and the other families' models it loads (CROSS_PARTS, a VAD model)."""
    dependencies = ()
    if spec["family"] == "yue2" and package["id"].startswith("yue2_main_"):
        dependencies = ("yue2_vae_f16",)
    elif spec["family"] == "auk" and package["id"].startswith(("auk_base_", "auk_flash_")):
        dependencies = ("auk_qwen_bf16", "auk_vae_f32")
    own = [part for part in spec.get("packages", []) if part["id"] in dependencies]
    return own + _cross_parts(spec)


def required_parts(package_id: str) -> list[dict]:
    """The parts a model needs that are published as packages of their own."""
    spec, package = find_package(package_id)
    return [] if spec is None else _required_components(spec, package)


def _downloadable(spec, package) -> bool:
    source = _download_source(spec, package)
    return (
        source.get("kind") == "huggingface_snapshot"
        and bool(source.get("repo"))
        and bool(package.get("files"))
        and package.get("format") in ("gguf", "safetensors", None)
        and package.get("id") not in BROKEN_PACKAGES
    )


def is_component(spec, package) -> bool:
    package_id = f"_{str(package.get('id') or '').lower()}_"
    return any(marker in package_id for marker in COMPONENTS.get(spec.get("family"), ()))


def package_tasks(spec, package) -> list[str]:
    """The spec tasks this package runs: its variant's, where audio.cpp restricts them."""
    if is_component(spec, package):
        return []
    tasks = [rf_task(spec, task) for task in spec.get("tasks") or []]
    tasks += [task for task in EXTRA_TASKS.get(spec.get("family"), {}) if task not in tasks]
    tasks = [task for task in tasks if task in TASKS]
    package_id = str(package.get("id") or "").lower()
    for marker, allowed in VARIANT_TASKS.get(spec.get("family"), ()):
        if marker in package_id:
            tasks = [task for task in tasks if task in allowed]
            break
    if "tts" in tasks and _marked(TTS_NEEDS_VOICE, spec, package_id):
        tasks = [task for task in tasks if task != "tts"]
        if "clone" not in tasks:
            tasks.append("clone")
    if (
        "clone" in tasks
        and _marked(CLONE_VIA_TTS, spec, package_id)
        and not _marked(TTS_NEEDS_VOICE, spec, package_id)
    ):
        tasks = [task for task in tasks if task != "tts"]
    return tasks


def rf_task(spec, task: str) -> str:
    """RF's name for a spec task: a video family's "sfx" is a talking video."""
    if task == "sfx" and spec.get("family") in VIDEO_OUTPUT_FAMILIES:
        return "talking"
    if task == "midi" and spec.get("family") == "beat_this":
        return "beats"
    if task == "asr" and spec.get("family") == "fish_realtime":
        return "reply"
    return task


# Families the Vulkan build cannot run that audio.cpp's ROCm build runs on AMD GPUs
# (RX 7900 XTX: AuK speaks instead of noise; Ditto, SoulX FlashHead and LiveAvatar
# have IM2COL_3D and their buffers there; SheetSage2 runs on the GPU in 16 s instead
# of 2.5 minutes on the CPU). LatentSync stays on Vulkan, which is faster for it.
ROCM_FAMILIES = {"auk", "deformer", "ditto", "soulx_flashhead", "liveavatar", "sheetsage2"}
# Families that run only on the CPU with a given GPU backend, as audio.cpp's builds
# stand: SheetSage2's encoder reserves one 4.1 GB buffer, above Vulkan's largest
# single allocation, whatever its tiling options (on the CPU it runs).
# VibeVoice-ASR BitNet's ternary I2_S and INT8 I8_S operations exist only on the CPU
# ("Offline, CPU only" in audio.cpp's catalogue): "*" means every GPU backend.
# Chotu: "currently supports the CPU backend only".
CPU_ON_BACKEND = {("sheetsage2", "vulkan"), ("vibeasr", "*"), ("chotu_tts", "*")}
# Request options a task needs unless the job sets them. AuK speaks the text only
# with a voice description in "instruct"; without one it reads the text as its full
# upstream instruction and returns noise (audio.cpp's AuK docs).
AUK_VOICE = "A clear, natural voice speaking at a calm, even pace."
REQUEST_DEFAULTS = {
    ("auk", "tts"): {"instruct": AUK_VOICE},
    # Timing a text is what the times are for; the family leaves them out by default.
    ("crisperwhisper", "align"): {"return_timestamps": True},
    # Editing without these ignores the recording: ACE-Step's own default route is
    # text2music ("Source audio is ignored by this route"), and Stable Audio's default
    # level replaces all of it with noise (audio.cpp's example uses 0.45). ACE-Step's
    # plain "cover" lost the tune and beat of a rhythmic source in every try; without
    # the FSQ tokenizer it kept both.
    ("ace_step", "edit"): {"route": "cover-nofsq"},
    ("stable_audio", "edit"): {"init_noise_level": 0.45},
}
# RS-FTW ships the settings file of YuE2 3B, but its makers give it values of its own
# (INFERENCE.md, "Our preset"); audio.cpp reads the file. Steps are midpoint steps.
YUE2_STEPS = 32
FTW_DEFAULTS = {
    "num_inference_steps": 48,
    "guidance_scale": 1.6,
    "abc_temperature": 0.98,
    "abc_top_p": 0.95,
    "abc_top_k": 50,
    "abc_max_tokens": 6144,
    "semantic_temperature": 0.92,
    "semantic_repetition_penalty": 1.3,
    "semantic_penalty_window": 100,
    "semantic_min_tokens": 750,
    "semantic_max_tokens": 12000,
}
# A length that follows the source recording when none is given (Stable Audio: 120 s
# whatever the clip's length).
DURATION_FROM_SOURCE = {("stable_audio", "edit"): "duration_sec"}
# The upstream instruction a task's text goes into, for families that read the text
# as their full instruction: AuK's zero-shot cloning (the AuK cookbook, section 1.1).
# With a voice description instead, AuK repeats the reference clip's words.
PROMPT_TEMPLATES = {("auk", "clone"): 'Say the following with the same voice: "{text}"'}
# Request options a family needs on a GPU backend, unless the job sets them:
# LatentSync's U-Net fits Vulkan only one frame at a time (4 crashed the server).
BACKEND_DEFAULTS = {("latentsync", "vulkan"): {"frames_per_chunk": 1}}
# Families a GPU backend lacks an operation for, with the reason shown (on the CPU a
# five-second clip of SoulX FlashHead takes over ten minutes).
BACKEND_LIMITS = {
    # Every AuK output on Vulkan is clipped full-scale noise (RMS 32767): Q8 and F16
    # models, BF16 and Q8 Qwen, with or without guidance, audio.cpp's own example
    # included; AuK has no CPU path.
    ("auk", "vulkan"): "audio.cpp's Vulkan backend returns only noise for AuK; "
    "it runs with audio.cpp's CUDA build.",
    ("deformer", "vulkan"): "audio.cpp's Vulkan backend lacks an operation this model "
    "needs (CONCAT).",
    ("ditto", "vulkan"): "audio.cpp's Vulkan backend lacks an operation this model's "
    "renderer needs (IM2COL_3D); it runs with audio.cpp's CUDA build.",
    ("liveavatar", "vulkan"): "This package's NVFP4 weights and video VAE need audio.cpp's "
    "CUDA build: on Vulkan its VAE buffer cannot be allocated.",
    ("soulx_flashhead", "vulkan"): "audio.cpp's Vulkan backend lacks an operation this "
    "model's video decoder needs (IM2COL_3D); it runs with audio.cpp's CUDA build.",
}


# Families audio.cpp's own builds cannot run on a platform, with the reason shown.
# F5-TTS calls ggml_graph_compute_with_ctx, which its loader finds only in static
# builds and on Linux; the Windows release loads the CPU backend as a DLL, so every
# F5 job fails with "CPU backend not loaded".
PLATFORM_LIMITS = {
    ("f5_tts", "Windows"): "audio.cpp's Windows build cannot run F5-TTS yet: its CPU "
    "graph step is not found when the CPU backend is a separate DLL.",
}


def unrouted(spec) -> str | None:
    """Why RF does not run the family's tasks on this computer, or None."""
    import platform

    family = (spec or {}).get("family")
    reason = PLATFORM_LIMITS.get((family, platform.system()))
    if reason is None and family in ROCM_FAMILIES and runtime.rocm_possible():
        return None  # It runs on the ROCm build instead.
    if reason is None and any(limited == family for limited, _ in BACKEND_LIMITS):
        installed = runtime.installed() or {}
        reason = BACKEND_LIMITS.get((family, installed.get("backend")))
    return reason


# Limits the specs state only in prose ("Must be finite and positive."). A rule that
# applies only in some cases ("positive when sampling") is left to the server.
_POSITIVE = re.compile(
    r"must be (?:finite and )?(?:strictly )?(?:positive|> ?0)"
    r"(?![^.;]*\b(?:when|if|unless|including)\b)",
    re.I,
)
_NONNEGATIVE = re.compile(
    r"must be (?:finite and )?non-?negative(?![^.;]*\b(?:when|if|unless|and)\b)", re.I
)
_UNIT_INTERVAL = re.compile(r"must be in \(0, ?1\](?![^.;]*\bwhen\b)", re.I)


def _limits(entry):
    """``(min, max, exclusive_min)`` from the spec's fields and its stated rules."""
    low, high, exclusive = entry.get("min"), entry.get("max"), False
    text = entry.get("description") or ""
    if _UNIT_INTERVAL.search(text):
        low, exclusive = 0, True
        high = 1 if high is None else min(high, 1)
    elif _POSITIVE.search(text) and (low is None or low <= 0):
        if entry.get("type") == "int":
            low = 1
        else:
            low, exclusive = 0, True
    elif _NONNEGATIVE.search(text) and (low is None or low < 0):
        low = 0
    return low, high, exclusive


# Files a path option names, by what the spec's own description says about them.
# A media file goes through RF's media uploads; a data file through the audio.cpp
# data upload, which checks its type; an export is a file the model writes, so RF
# picks the destination and offers a switch instead of a picker.
# Formats a description names outright win over what the option's name suggests
# (RVC's voice_model_path is a .pth checkpoint, not a voice recording).
DATA_FILE_TYPES = (
    (re.compile(r"\.npy\b", re.I), (".npy",)),
    (re.compile(r"safetensors", re.I), (".safetensors",)),
    (re.compile(r"\.pth\b|\.pt\b", re.I), (".pth", ".pt")),
    (re.compile(r"\.index\b|faiss", re.I), (".index",)),
    (re.compile(r"\bmidi file\b", re.I), (".mid", ".midi")),
    (re.compile(r"\babc score file\b", re.I), (".abc", ".txt")),
    (re.compile(r"\bcsv\b", re.I), (".csv",)),
    (re.compile(r"\bjson\b", re.I), (".json",)),
)
# Weaker hints, read only for options that are not media by name.
DATA_FILE_HINTS = (
    (re.compile(r"comma-separated|one frame per line|\btext\b", re.I), (".txt", ".csv")),
    (re.compile(r"raw (?:f32|float32)|\bf32\b|float32", re.I), (".bin", ".raw", ".f32")),
)
# Data files with no stated format: voice states and noise schedules the model
# wrote earlier.
DATA_FILE_FALLBACK = (".safetensors", ".npy", ".bin")
MAX_DATA_FILE_BYTES = 2 * 1024 * 1024 * 1024
_EXPORT = re.compile(r"^export_")


def file_purpose(entry) -> dict:
    """What a path option's file is: ``{"purpose": "media"|"data"|"export",
    "accept": ...}``. Media accepts a MIME family; data a list of extensions."""
    name = (entry.get("name") or "").lower()
    text = entry.get("description") or ""
    if _EXPORT.match(name) or text.lower().startswith("export"):
        suffix = ".safetensors" if re.search("safetensors", text, re.I) else ".bin"
        return {"purpose": "export", "accept": "", "suffix": suffix}
    if entry.get("type") == "audio_path":
        return {"purpose": "media", "accept": "audio/*"}
    for pattern, suffixes in DATA_FILE_TYPES:
        if pattern.search(text):
            return {"purpose": "data", "accept": ",".join(suffixes)}
    if not name.endswith(("embedding_file", "state_file")):
        for marker, accept in (
            ("audio", "audio/*"),
            ("voice", "audio/*"),
            ("video", "video/*"),
            ("image", "image/*"),
        ):
            if marker in name:
                return {"purpose": "media", "accept": accept}
    for pattern, suffixes in DATA_FILE_HINTS:
        if pattern.search(text):
            return {"purpose": "data", "accept": ",".join(suffixes)}
    return {"purpose": "data", "accept": ",".join(DATA_FILE_FALLBACK)}


def data_file_problem(path: Path, accept: str) -> str | None:
    """Why ``path`` is not a file of one of the ``accept`` types, or None. Checks the
    extension and the start of the file, so a renamed file is caught."""
    suffix = path.suffix.lower()
    allowed = [item for item in accept.split(",") if item]
    if suffix not in allowed:
        return f"Expected a {', '.join(allowed)} file, not {suffix or 'a file with no extension'}."
    size = path.stat().st_size
    if not size:
        return "The file is empty."
    if size > MAX_DATA_FILE_BYTES:
        return f"The file is larger than {MAX_DATA_FILE_BYTES // 2**30} GiB."
    with path.open("rb") as handle:
        head = handle.read(4096)
    if suffix == ".npy" and not head.startswith(b"\x93NUMPY"):
        return "This is not a NumPy .npy file."
    if suffix == ".safetensors":
        length = int.from_bytes(head[:8], "little") if len(head) >= 8 else 0
        if not (0 < length < size and head[8:9] == b"{"):
            return "This is not a .safetensors file."
    if suffix in (".mid", ".midi") and not head.startswith(b"MThd"):
        return "This is not a MIDI file."
    if suffix in (".pth", ".pt") and not (head.startswith(b"PK") or head[:1] == b"\x80"):
        return "This is not a PyTorch checkpoint."
    if suffix in (".bin", ".raw", ".f32") and size % 4:
        return "A raw float32 file's size must be a multiple of 4 bytes."
    if suffix in (".csv", ".txt", ".json", ".abc"):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            return "The file is not UTF-8 text."
        if suffix == ".json":
            try:
                json.loads(text)
            except ValueError:
                return "The file is not valid JSON."
    return None


# Some specs type a file's path as plain text.
_MEDIA_TEXT_FILE = re.compile(r"_file$|^reference_audio$")


# Labels for option names the specs share, instead of their raw names.
_LABELS = {
    "max_tokens": "Maximum tokens",
    "min_tokens": "Minimum tokens",
    "top_k": "Top-k",
    "top_p": "Top-p",
    "min_p": "Min-p",
    "text_top_k": "Text top-k",
    "num_inference_steps": "Steps",
    "num_beams": "Beams",
    "voice_id": "Voice",
    "instruct": "Instruction",
    "reference_text": "Reference transcript",
    "do_sample": "Sample (instead of greedy decoding)",
    "text_chunk_mode": "Text chunking",
    "audio_chunk_mode": "Audio chunking",
    "template_name": "Template",
    "punc": "Punctuation",
    "enable_thinking": "Thinking",
    "reference_image_file": "Reference image",
    "reference_video_file": "Reference video",
    "speaker_embedding_file": "Speaker embedding",
    "export_voice_state_file": "Voice state",
}
_UNIT_SUFFIXES = (("_sec", " (s)"), ("_ms", " (ms)"), ("_mb", " (MB)"), ("_hz", " (Hz)"))
_WORDS = {
    "len": "length",
    "id": "ID",
    "cfg": "CFG",
    "vad": "VAD",
    "asr": "ASR",
    "tts": "TTS",
    "lora": "LoRA",
}
# Language options: free text in the specs (a code or a label), offered with the
# family's listed language codes as suggestions.
LANGUAGE_OPTIONS = frozenset({"language", "target_language", "source_language", "style_language"})
_LANGUAGE_CODE = re.compile(r"^[a-z]{2,3}(?:-[A-Za-z]{2,8})?$")
# FireRedTTS3 lists names instead, dialects as ZH_Sichuan.
_LANGUAGE_NAME = re.compile(r"^(?:[A-Z][a-z]+|ZH_[A-Z][a-z]+)$")


def listed_languages(spec) -> list[str]:
    """The languages a spec lists as choices: codes, or names where it lists only names.
    Markers (auto, multilingual, language_agnostic, music) are not choices."""
    listed = [str(item) for item in spec.get("languages") or []]
    return [item for item in listed if _LANGUAGE_CODE.match(item) and item != "nospeech"] or [
        item for item in listed if _LANGUAGE_NAME.match(item)
    ]


def _name_labels(names) -> dict:
    return {name: f"Chinese ({name[3:]})" for name in names if name.startswith("ZH_")}


def option_label(name: str) -> str:
    """A readable label for a spec option name."""
    if name in _LABELS:
        return _LABELS[name]
    base, unit = name, ""
    for suffix, text in _UNIT_SUFFIXES:
        if base.endswith(suffix):
            base, unit = base[: -len(suffix)], text
            break
    words = [_WORDS.get(word, word) for word in base.split("_") if word]
    if words and words[0] == "num":
        words[0] = "number of"
    elif words and words[0] in ("max", "min"):
        words[0] = "maximum" if words[0] == "max" else "minimum"
    text = " ".join(words)
    return (text[:1].upper() + text[1:] + unit) if text else name


# Kokoro's voice ids: language letter, gender letter, name (af_heart).
_KOKORO_LANGUAGES = {
    "a": "American English",
    "b": "British English",
    "e": "Spanish",
    "f": "French",
    "h": "Hindi",
    "i": "Italian",
    "j": "Japanese",
    "p": "Brazilian Portuguese",
    "z": "Mandarin Chinese",
}


def voice_label(family: str, voice: str) -> str:
    """A readable name for a built-in voice id, keeping the id itself."""
    match = re.match(r"^([a-z])([fm])_([a-z0-9]+)$", voice)
    if family.startswith("kokoro") and match and match.group(1) in _KOKORO_LANGUAGES:
        gender = "female" if match.group(2) == "f" else "male"
        name = match.group(3).capitalize()
        return f"{name} · {_KOKORO_LANGUAGES[match.group(1)]}, {gender} ({voice})"
    return voice


def _option(entry, scope="request"):
    if entry.get("type") == "string" and _MEDIA_TEXT_FILE.search(entry.get("name") or ""):
        entry = {**entry, "type": "path"}
    kind = _OPTION_KINDS.get(entry.get("type"))
    name = entry.get("name") or ""
    if kind is None or name in _RF_OPTIONS or streaming_only(entry) or always_ignored(entry):
        return None
    if _DYNAMIC_ADAPTER.search(name):
        return None
    raw_choices = entry.get("values") or _OPTION_PRESETS.get(entry.get("preset") or "") or ()
    option = {
        "name": name,
        "label": option_label(name),
        "kind": kind,
        "scope": scope,
        "spec_type": entry.get("type"),
        "default": entry.get("default"),
        "info": entry.get("description") or "",
        "required": bool(entry.get("required")),
        "advanced": scope != "request" or not (name in _PRIMARY_OPTIONS or entry.get("required")),
        "min": None,
        "max": None,
        "exclusive_min": False,
        "step": None,
        "choices": [str(value) for value in raw_choices],
        "multiline": kind == "STRING"
        and (name in _MULTILINE_OPTIONS or entry.get("type") in ("string_list", "path_list")),
    }
    if kind in ("INT", "FLOAT"):
        option["min"], option["max"], option["exclusive_min"] = _limits(entry)
    if entry.get("type") in ("string_list", "path_list"):
        option["list"] = True
        if kind == "STRING":
            option["info"] = (option["info"] + " One entry per line.").strip()
    if kind == "FILE":
        purpose = file_purpose(entry)
        option["purpose"] = purpose["purpose"]
        option["accept"] = purpose["accept"]
        if purpose["purpose"] == "export":
            # RF picks where the model writes it; the user only turns it on.
            option.update(
                kind="BOOLEAN",
                default=False,
                label=name.removeprefix("export_").replace("_", " ").capitalize(),
                info=(option["info"] + " Saved next to the result in outputs.").strip(),
                export_suffix=purpose["suffix"],
                multiline=False,
            )
            option.pop("list", None)
    return option


def adapter_slots(spec) -> list[dict]:
    """The spec's adapter slots: ``{name, scale, scope, part, scale_default, ...}``.
    Session slots are preferred (a change reloads the session, not the weights).

    A slot whose family also declares ``<slot>_root`` (session) and ``<slot>_id``
    (request) can switch adapters per request (Fish Drama 3's tower adapters): the
    session holds a root of adapters named by their descriptor's SHA-256 and each
    request names one, so switching does not reload the model. ``<slot>_max_rank``
    caps the rank (and sizes the switching buffers)."""
    options = spec.get("options") or {}
    request_names = {entry.get("name") for entry in options.get("request") or []}
    slots = {}
    for scope in ("load", "session"):
        entries = {entry["name"]: entry for entry in options.get(scope) or []}
        for name, entry in entries.items():
            match = _ADAPTER.match(name)
            if not match or entry.get("type") not in ("path", "string"):
                continue
            scale = entries.get(f"{name}_scale") or {}
            # A strength below zero inverts an adapter; the specs that state a rule
            # ("strictly positive") make zero invalid too.
            low, high, exclusive = (
                _limits({**scale, "type": "float"}) if scale else (0, None, False)
            )
            slots[name] = dict(
                name=name,
                part=(match.group("part") or "").upper(),
                scope=scope,
                info=entry.get("description") or "",
                scale=scale.get("name"),
                scale_default=scale.get("default", 1.0),
                scale_min=0 if low is None else low,
                scale_max=high,
                scale_exclusive=exclusive,
                layout=adapter_layout(spec.get("family")),
            )
            rank = entries.get(f"{name}_max_rank")
            if rank:
                slots[name].update(
                    max_rank=rank["name"],
                    max_rank_min=rank.get("min", 1),
                    max_rank_max=rank.get("max"),
                    max_rank_default=rank.get("default"),
                )
            root = entries.get(f"{name}_root")
            if scope == "session" and root and f"{name}_id" in request_names:
                slots[name].update(switch_root=root["name"], switch_id=f"{name}_id")
    return list(slots.values())


# Adapter layouts the families' loaders read (audio.cpp docs/lora.md). Drama 3's
# tower reads a folder holding adapter.json (its descriptor) and
# adapter.safetensors; the others read tensor files (safetensors or PyTorch
# checkpoints) or a folder holding them with their configuration.
TOWER_FAMILIES = frozenset({"fish_drama3"})
TOWER_FORMAT = "drama3-tower-qkv-o-v1"
WEIGHT_SUFFIXES = (".safetensors", ".pt", ".pth", ".bin", ".ckpt")
_ADAPTER_INFO: dict[tuple, dict] = {}


def adapter_layout(family) -> str:
    return "tower" if family in TOWER_FAMILIES else "weights"


def adapter_info(family: str, name: str) -> dict:
    """``{"rank", "digest", "problem"}`` for an installed adapter. ``digest`` is the
    SHA-256 of a tower descriptor's exact bytes (the id per-request switching
    uses); ``problem`` says why the loader would refuse it, or is None."""
    import hashlib

    path = adapters_root(family) / name
    try:
        stamp = tuple(
            (item.name, item.stat().st_mtime_ns, item.stat().st_size)
            for item in (sorted(path.iterdir()) if path.is_dir() else [path])
        )
    except OSError:
        return {"rank": None, "digest": None, "problem": "The adapter is gone."}
    key = (family, name, stamp)
    if key in _ADAPTER_INFO:
        return _ADAPTER_INFO[key]
    info = {"rank": None, "digest": None, "problem": None}
    if adapter_layout(family) == "tower":
        descriptor, weights = path / "adapter.json", path / "adapter.safetensors"
        if not (descriptor.is_file() and weights.is_file()):
            info["problem"] = "A tower adapter folder needs adapter.json and adapter.safetensors."
        else:
            raw = descriptor.read_bytes()
            info["digest"] = hashlib.sha256(raw).hexdigest()
            try:
                meta = json.loads(raw)
            except ValueError:
                meta = None
            rank = meta.get("rank") if isinstance(meta, dict) else None
            alpha = meta.get("alpha") if isinstance(meta, dict) else None
            if not isinstance(meta, dict) or meta.get("format") != TOWER_FORMAT:
                info["problem"] = f"adapter.json is not a {TOWER_FORMAT} descriptor."
            elif not isinstance(rank, int) or isinstance(rank, bool) or not 1 <= rank <= 64:
                info["problem"] = "adapter.json's rank must be a whole number from 1 to 64."
            elif not isinstance(alpha, (int, float)) or not 0 < alpha <= 256:
                info["problem"] = "adapter.json's alpha must be above 0 and at most 256."
            else:
                info["rank"] = rank
                digest = hashlib.sha256()
                with weights.open("rb") as handle:
                    for block in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(block)
                if str(meta.get("sha256") or "").lower() != digest.hexdigest():
                    info["problem"] = "adapter.safetensors does not match adapter.json's sha256."
    _ADAPTER_INFO[key] = info
    return info


def switch_root(family: str) -> Path:
    """The trusted root RF prepares for per-request switching: one folder per
    adapter, named by its descriptor's SHA-256, holding its two files."""
    return adapters_root(family) / ".by-digest"


def prepare_switch_root(family: str) -> Path:
    """Fill the switching root from the family's installed, valid tower adapters.
    Published folders are kept as they are (audio.cpp expects them immutable)."""
    root = switch_root(family)
    root.mkdir(parents=True, exist_ok=True)
    for name in adapters(family):
        info = adapter_info(family, name)
        if info["problem"] or not info["digest"]:
            continue
        target = root / info["digest"]
        if target.is_dir():
            continue
        staging = root / f".{info['digest']}.part"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
        for part in ("adapter.json", "adapter.safetensors"):
            shutil.copy2(adapters_root(family) / name / part, staging / part)
        staging.replace(target)
    return root


def adapters(family: str) -> list[str]:
    """Adapters installed for the family, in the layout its loader reads: tower
    folders (adapter.json + adapter.safetensors) for Drama 3, otherwise tensor
    files and folders holding them (PEFT, native lora_weights, prepared Fish)."""
    root = adapters_root(family)
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.iterdir()):
        if path.name.startswith("."):
            continue  # RF's own switching root and staging folders.
        if adapter_layout(family) == "tower":
            if path.is_dir() and (path / "adapter.json").is_file():
                found.append(path.name)
        elif path.is_file() and path.suffix.lower() in WEIGHT_SUFFIXES:
            found.append(path.name)
        elif path.is_dir() and any(
            item.suffix.lower() in WEIGHT_SUFFIXES for item in path.iterdir() if item.is_file()
        ):
            found.append(path.name)
    return found


def _note(spec) -> str | None:
    """What a family offers that RF leaves out, said before downloading."""
    options = spec.get("options") or {}
    names = [e.get("name") or "" for scope in options.values() for e in scope or []]
    dynamic = any(re.search(r"(?:^|_)lora_(?:root|id)$", name) for name in names)
    if dynamic and not any(slot.get("switch_root") for slot in adapter_slots(spec)):
        return DYNAMIC_ADAPTER_NOTE
    return None


@lru_cache(maxsize=1)
def _catalogue_file_sizes():
    from ruinedfooocus.core.paths import resource_path

    # Hugging Face file metadata keyed by repository, revision and relative path.
    try:
        return json.loads(resource_path("audiocpp-file-sizes.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def package_sizes(spec, package):
    source = _download_source(spec, package)
    sizes = _catalogue_file_sizes().get(
        f"{source.get('repo')}@{source.get('revision') or 'main'}", {}
    )
    total = remaining = weights = 0
    complete = missing_known = weights_known = True
    for name, local in zip(package["files"], package_files(package), strict=True):
        try:
            size = local.stat().st_size
            present = size > 0
        except OSError:
            present = False
        if not present:
            size = sizes.get(name)
            remaining += size or 0
            missing_known &= size is not None
        complete &= size is not None
        total += size or 0
        if Path(name).suffix.lower() in {".gguf", ".safetensors"}:
            weights_known &= size is not None
            weights += size or 0
    return dict(
        total_bytes=total if complete else None,
        missing_bytes=remaining if missing_known else None,
        weight_bytes=weights if weights_known and weights else None,
    )


def vram_estimate(package_id: str) -> int | None:
    """A package's estimated VRAM (as the catalogue shows it), or None."""
    spec, package = find_package(package_id)
    if spec is None:
        return None
    spec_packages = [p for p in spec.get("packages", []) if _downloadable(spec, p)]
    sizes = {p["id"]: package_sizes(spec, p) for p in spec_packages}
    return _estimated_vram_bytes(spec, package, spec_packages, sizes)


def _estimated_vram_bytes(spec, package, spec_packages, sizes_by_id):
    """Conservative VRAM estimate for a non-component audio.cpp package."""
    if is_component(spec, package):
        return None
    weight_bytes = sizes_by_id.get(package["id"], {}).get("weight_bytes")
    if weight_bytes is None:
        return None

    def weights(parts):
        found = [sizes_by_id.get(p["id"], {}).get("weight_bytes") for p in parts]
        return [size for size in found if size]

    # The parts it always loads count together (AuK: a 7 GB text model and its VAE);
    # where one of several versions is chosen, the smallest.
    needed = [p for p in _required_components(spec, package) if is_component(spec, p)]
    parts = weights(needed) or weights(p for p in spec_packages if is_component(spec, p))
    companion = sum(parts) if needed else min(parts, default=0)
    overhead = max(512 * 1024**2, int(weight_bytes * 0.2))
    return weight_bytes + companion + overhead


@lru_cache(maxsize=1)
def _verification() -> dict:
    """RF's record of which families it verified and how (resources)."""
    try:
        from ruinedfooocus.core.paths import resource_path

        return json.loads(Path(resource_path("audiocpp-verification.json")).read_text("utf-8"))
    except (OSError, ValueError, ImportError):
        return {}


def _gpu_total() -> int | None:
    """The GPU's total memory as ComfyUI sees it, or None (CPU, or not loaded)."""
    try:
        import comfy.model_management as mm

        device = mm.get_torch_device()
        if getattr(device, "type", str(device)) == "cpu":
            return None
        return int(mm.get_total_memory(device))
    except Exception:
        return None


def support(spec, packages, reason) -> tuple[str, str]:
    """(status, why) for the page's tabs: "supported" (verified, all its functions),
    "experimental" (works in part) or "unsupported" (cannot run here)."""
    if reason:
        return "unsupported", reason
    gpu = _gpu_total()
    sizes = [p["vram_bytes"] for p in packages if not p["component"] and p.get("vram_bytes")]
    if gpu and sizes and min(sizes) > gpu:
        return "unsupported", (
            f"Its smallest version needs about {min(sizes) / 1024**3:.0f} GB of VRAM; "
            f"this GPU has {gpu / 1024**3:.0f} GB."
        )
    record = _verification()
    family = spec["family"]
    if family in (record.get("experimental") or {}):
        return "experimental", record["experimental"][family]
    return "supported", (record.get("notes") or {}).get(family, "")


def verified(spec) -> bool:
    """Whether RF ran this family on this kind of GPU: the record's GPU maker and
    builds, and the families it covers."""
    record = _verification()
    family = spec.get("family")
    if family not in (record.get("families") or ()):
        return False
    if runtime.gpu_vendor() != record.get("gpu_vendor"):
        return False
    return runs_on(spec) in (record.get("backends") or ()) or (
        (family, "*") in CPU_ON_BACKEND and runs_on(spec) == "cpu"
    )


def runs_on(spec) -> str:
    """The backend the family runs on here: the installed build's, or the CPU."""
    chosen = (runtime.installed() or {}).get("backend") or "cpu"
    family = spec.get("family")
    if family in ROCM_FAMILIES and runtime.rocm_possible():
        return "hip"
    if (family, chosen) in CPU_ON_BACKEND or (family, "*") in CPU_ON_BACKEND:
        return "cpu"
    return chosen


def catalogue(category: str | None = None) -> list[dict]:
    """Every audio.cpp model family and its downloadable packages, with what each
    package does in RF (or why it does nothing yet) before it is downloaded."""
    rows = []
    for spec in runtime.specs():
        if category and spec.get("category") != category:
            continue
        reason = unrouted(spec)
        spec_packages = [p for p in spec.get("packages", []) if _downloadable(spec, p)]
        sizes_by_id = {p["id"]: package_sizes(spec, p) for p in spec_packages}
        packages = []
        for package in spec_packages:
            tasks = package_tasks(spec, package)
            if not tasks and not is_component(spec, package):
                continue  # A task RF does not run: nothing to offer.
            pkg_sizes = sizes_by_id[package["id"]]
            packages.append(
                dict(
                    id=package["id"],
                    name=package.get("display_name") or package["id"],
                    precision=package.get("precision") or "",
                    default=bool(package.get("default")),
                    installed=is_installed(package),
                    **pkg_sizes,
                    vram_bytes=_estimated_vram_bytes(spec, package, spec_packages, sizes_by_id),
                    gated=bool(_download_source(spec, package).get("gated")),
                    tasks=[] if reason else tasks,
                    uses=[] if reason else [_use(task, spec["family"]) for task in tasks],
                    component=is_component(spec, package),
                    # The parts it needs, which its download brings along.
                    parts=[
                        dict(
                            id=part["id"],
                            name=part.get("display_name") or part["id"],
                            installed=is_installed(part),
                            downloading=download_status(part["id"]).get("phase") == "downloading",
                            missing_bytes=sizes_by_id.get(part["id"], {}).get("missing_bytes"),
                        )
                        for part in _required_components(spec, package)
                    ],
                    # A running or finished download, so the page shows it after
                    # navigating away and back.
                    download=download_status(package["id"]),
                    available=availability(package["id"], spec=spec, package=package),
                )
            )
        if not packages:
            continue
        # The package audio.cpp suggests for the family, else its default.
        ids = {package["id"] for package in packages}
        suggested = ((spec.get("ui") or {}).get("recommended_package")) or next(
            (package["id"] for package in packages if package["default"]), None
        )
        status, note = support(spec, packages, reason)
        rows.append(
            dict(
                family=spec["family"],
                name=spec.get("display_name") or spec["family"],
                description=spec.get("description") or "",
                category=spec.get("category") or "",
                status=spec.get("status") or "",
                tasks=list(spec.get("tasks") or []),
                languages=list(spec.get("languages") or []),
                backends=[
                    tag
                    for tag in (spec.get("runtime") or {}).get("tags") or []
                    if tag in ("cpu", "cuda", "vulkan", "rocm", "hip")
                ],
                adapters=bool(adapter_slots(spec)),
                limitation=reason or _note(spec),
                recommended=suggested if suggested in ids else None,
                support=status,
                support_note=note,
                verified=verified(spec),
                runs_on=runs_on(spec),
                packages=packages,
            )
        )
    rows.sort(key=lambda row: (row["category"], row["name"].lower()))
    return rows


def _use(task, family=""):
    """Where RF runs the task: its label and Create or the Editor."""
    return {"task": task, "label": task_label(family, task), "place": TASKS[task]["place"]}


def parse_model_id(value: str) -> tuple[str, str | None]:
    """Split ``<package>@<task>`` into ``(package, task)``, or ``(value, None)``."""
    raw = str(value or "")
    if "@" in raw:
        package_id, task = raw.rsplit("@", 1)
        return package_id, task or None
    return raw, None


def find_package(package_id: str):
    """(spec, package) for a package id (or ``<package>@<task>``), or (None, None)."""
    clean_id, _ = parse_model_id(package_id)
    for spec in runtime.specs():
        for package in spec.get("packages", []):
            if package.get("id") == clean_id:
                return spec, package
    return None, None


def installed_models(tasks=CREATE_TASKS, *, include_partial=False) -> list[dict]:
    """Packages listed per task. Online UI pickers can also show a package that
    has its own weights on disk and can be repaired before it runs."""
    allowed = tuple(tasks)
    result = []
    for spec in runtime.specs():
        if unrouted(spec):
            continue
        for package in spec.get("packages", []):
            if not _downloadable(spec, package):
                continue
            if not is_installed(package):
                if not include_partial:
                    continue
                shared = {
                    path
                    for sibling in spec.get("packages", [])
                    if sibling is not package
                    for path in package_files(sibling)
                }
                if not any(
                    path not in shared
                    and path.suffix.lower() in (".gguf", ".safetensors")
                    and path.is_file()
                    for path in package_files(package)
                ):
                    continue
            name = package.get("display_name") or spec.get("display_name") or spec["family"]
            for task in package_tasks(spec, package):
                if (spec["family"], task) in TASK_INPUTS:
                    # Needs a clip Create cannot give: listed with the Editor's tasks.
                    if not any(TASKS[t]["place"] == "editor" for t in allowed if t in TASKS):
                        continue
                elif task not in allowed:
                    continue
                result.append(
                    dict(
                        id=f"{package['id']}@{task}",
                        package_id=package["id"],
                        family=spec["family"],
                        name=name,
                        description=spec.get("description") or "",
                        # Codes and markers as the spec lists them (auto: any language).
                        languages=list(spec.get("languages") or []),
                        task=task,
                        task_label=task_label(spec["family"], task),
                        route=task_route(spec["family"], task, package["id"]),
                        path=str(model_path(package, spec)),
                        session={
                            **model_file_option(spec, package),
                            **espeak_session(spec),
                            **vad_session(spec),
                            **companion_session(spec),
                        },
                        streams=streams(spec, task),
                    )
                )
    return result


# Speakers a dialogue model takes when its spec names no limit.
MAX_SPEAKERS = 4


def max_speakers(spec) -> int:
    """From the spec's own words: Fish Drama 3 "Speaker tags 0..15" (16), VibeVoice
    "as many as four speakers"; else MAX_SPEAKERS."""
    text = json.dumps(spec)
    found = re.search(r"tags? 0\.\.(\d+)", text)
    if found:
        return int(found.group(1)) + 1
    words = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "eight": 8}
    found = re.search(r"(?:up to|as many as) (\w+) speakers", text)
    if found:
        word = found.group(1).lower()
        return words.get(word) or (int(word) if word.isdigit() else MAX_SPEAKERS)
    return MAX_SPEAKERS


def _speaker_presets() -> list[dict]:
    from ruinedfooocus.backends.audiocpp import preset_voices

    try:
        return preset_voices.choices()
    except Exception:
        return []


def speaker_tag(spec) -> str:
    """How a multi-speaker family's text names speaker {n}: MOSS-TTSD tags turns
    [S1], [S2]; VibeVoice writes "Speaker 1:" lines (audio.cpp docs)."""
    text = json.dumps(spec.get("options") or {})
    if "multi_reference_cond" in text:
        return "<|speaker:{i}|>"  # Fish Audio S2: counted from 0.
    return "[S{n}]" if "[S1]" in text else "Speaker {n}:"


def dialogue_example(spec) -> str | None:
    """A sample of the speaker-tagged text a multi-speaker model reads, or None."""
    capabilities = spec.get("capabilities") or {}
    tagged = "multi_reference_cond" in json.dumps(spec.get("options") or {})
    if not tagged and not any("multi_speaker" in (items or []) for items in capabilities.values()):
        return None
    tag = speaker_tag(spec)
    first, second = tag.format(n=1, i=0), tag.format(n=2, i=1)
    joiner = "\n" if tag.startswith("Speaker") else " "
    return f"{first} Did you see the launch? {joiner}{second} I did, it was incredible!"


# Options RF adds and carries out itself (the pipeline takes them out of the request).
RENDER_WITH = "render_with"
KEEP_CLOSEST = "keep_closest"
KEEP_CHOICES = ("Off", "Best of 2", "Best of 3", "Best of 5")


def _own_options(spec, task) -> list[dict]:
    """What RF can do with a second installed model: YuE2 renders the song ACE Music
    composed (audio.cpp's ace_music_yue2 pipeline), and a speaker encoder picks the
    cloned recording closest to the voice (its verified_voice_cloning pipeline)."""
    found = []
    if spec["family"] == "ace_music" and task == "music":
        renderers = installed_packages("music", "yue2")
        if renderers:
            found.append(
                dict(
                    _option(
                        {"name": RENDER_WITH, "type": "enum", "values": [NO_MODEL, *renderers]}
                    ),
                    label="Render with YuE2",
                    default=NO_MODEL,
                    choice_labels={NO_MODEL: "Off"},
                    info="ACE Music writes the song and YuE2 plays it: two models, one after the other.",
                    advanced=False,
                )
            )
    names = {entry.get("name") for entry in (spec.get("options") or {}).get("request") or []}
    if task == "clone" and "seed" in names and installed_for("speaker"):
        found.append(
            dict(
                _option({"name": KEEP_CLOSEST, "type": "enum", "values": list(KEEP_CHOICES)}),
                label="Keep the closest voice",
                default=KEEP_CHOICES[0],
                choice_labels={choice: choice for choice in KEEP_CHOICES},
                info="Speaks the text several times and keeps the recording that sounds most "
                "like the voice. Takes that many times longer.",
                advanced=False,
            )
        )
    return found


def default_task(spec, package) -> str:
    tasks = package_tasks(spec, package)
    for task in ("tts", "design", "music", "sfx"):
        if task in tasks:
            return task
    return tasks[0] if tasks else "tts"


def model_settings(package_id: str) -> dict | None:
    """What Create and Editor show for an audio.cpp model and task, or None."""
    clean_id, task = parse_model_id(package_id)
    spec, package = find_package(clean_id)
    if spec is None:
        return None
    if task is None:
        task = default_task(spec, package)
    info = TASKS.get(task) or TASKS["tts"]
    if (spec["family"], task) in TASK_INPUTS:
        info = {**info, "place": "editor", **TASK_INPUTS[(spec["family"], task)]}
    needed = set(info.get("required") or ()) | set(TASK_REQUIRED.get((spec["family"], task), ()))
    extra = EXTRA_TASKS.get(spec["family"], {}).get(task) or {}
    prompt_option = extra.get("prompt_option")
    fixed = TASK_OPTIONS.get(spec["family"], {}).get(task) or {}
    options = [
        option
        for entry in (spec.get("options") or {}).get("request") or []
        if (option := _option(entry)) is not None
        # The prompt box fills this option, or RF sets it: no field for it.
        and option["name"] != prompt_option
        and option["name"] not in fixed
        and option["name"] not in hidden_options(spec["family"], task)
    ]
    for option in options:
        option.update(OPTION_TEXT.get((spec["family"], option["name"]), {}))
        if spec["family"] == "yue2" and task == "music":
            if option["name"] == "style":
                # Legacy jobs supplied style here and used the main text as lyrics.
                option.update(
                    required=False,
                    advanced=True,
                    label="Style override",
                    info="Leave blank to use the prompt as style. With an override, the prompt supplies any missing lyrics.",
                )
            if option["name"] == "num_inference_steps":
                # audio.cpp itself takes 8, for a quick draft.
                option.update(default=YUE2_STEPS, send_default=True, label="Audio rendering steps")
            if clean_id.startswith("yue2_rs_ftw_") and option["name"] in FTW_DEFAULTS:
                option.update(default=FTW_DEFAULTS[option["name"]], send_default=True)
        unusable = HIDDEN_CHOICES.get((spec["family"], task, option["name"]))
        if unusable:
            option["choices"] = [item for item in option["choices"] if item not in unusable]
        if option["name"] in needed:
            option.update(required=True, advanced=False)
        if (spec["family"], task) in REQUEST_DEFAULTS and option["name"] in REQUEST_DEFAULTS[
            (spec["family"], task)
        ]:
            # A main field with the value RF sends when it is left empty.
            option.update(
                default=REQUEST_DEFAULTS[(spec["family"], task)][option["name"]],
                advanced=False,
                label="Voice description" if option["name"] == "instruct" else option["label"],
            )
        if task == "align" and option["name"] == "language":
            # Aligners read the transcript's language from the request's text input
            # (MMS: "requires transcript text and language"), not from an option.
            option.update(field="language", required=True, advanced=False)
        if spec["family"] == "lfm_d1_omni" and option["name"] == "questions":
            # The prompt's yes/no questions stand in for it.
            option.update(required=False, advanced=True)
        # A preset speaker list without a default where the speech "requires
        # speaker" (Qwen3 CustomVoice): the first voice is chosen. Elsewhere such a
        # list is optional (Ming's voice_id belongs to its ip template only).
        if (
            spec["family"] in SPEAKER_DEFAULT
            and option["name"] in ("voice_id", "speaker", "speaker_id")
            and option.get("choices")
            and option.get("default") in (None, "")
        ):
            first = option["choices"][0]
            option["default"] = first.get("value") if isinstance(first, dict) else first
            # Sent even when nobody changes it: audio.cpp has no default of its own.
            option["send_default"] = True
    if task == "design":
        for option in options:
            # Voice design reads the voice described here: a main field. FireRedTTS3
            # fails without it (its voice_design template needs the instruction).
            if option["name"] == DESIGN_OPTION:
                option.update(label="Voice description", advanced=False)
                if spec["family"] == "omnivoice":
                    option["info"] = "Comma-separated, from: " + ", ".join(OMNIVOICE_DESIGN_WORDS)
                if fixed:
                    option["required"] = True
    # A family that lists its languages but declares no language option takes the
    # language as the request's own field (TaskRequest/SpeechRequest.language);
    # alignment needs it (Qwen3 forced aligner).
    # Only real language codes: specs also list markers (auto, multilingual,
    # language_agnostic, music), which are not choices.
    if info.get("text"):
        options = [o for o in options if not _TEXT_FALLBACK.search(o.get("info") or "")]
    if info.get("source") != "audio":
        options = [
            o
            for o in options
            # A length is not an input's setting (Magenta RealTime 3: "cannot accompany
            # audio_input"): it was always 10 s without it.
            if o["name"] == "duration_sec" or not _AUDIO_INPUT.search(f"{o['name']} {o['info']}")
        ]
    languages = listed_languages(spec)
    # One listed language is no choice, except for alignment, which must send it
    # (MMS lists only "multilingual": a code is typed, e.g. eng).
    if (task == "align" or (len(languages) > 1 and spec["family"] in LANGUAGE_READERS)) and not any(
        option["name"] == "language" for option in options
    ):
        options.insert(
            0,
            dict(
                _option({"name": "language", "type": "enum", "values": languages}),
                label="Language",
                info="The language of the text and speech.",
                required=task == "align",
                advanced=False,
                field="language",
            ),
        )
    for option in options:
        if option["name"] == "language":
            _language_control(option, spec["family"], task, languages)
    spoken = next((v for k, v in PACKAGE_LANGUAGES.items() if clean_id.startswith(k)), None)
    if spoken:
        for option in options:
            if option["name"] == "language":
                option.update(
                    kind="COMBO",
                    choices=list(spoken),
                    # Kokoro speaks its voice's language unless one is named.
                    default=None if spec["family"] == "kokoro_tts" else spoken[0],
                    suggestions=[],
                )
    if spoken and spec["family"] == "kokoro_tts":
        for option in options:
            if option["name"] == "voice_id" and option.get("choices"):
                option["choices"] = kokoro_voices(clean_id, option["choices"])
    if spec["family"] == "ming3_tts" and task == "design":
        # Its built-in voices belong to the ip template, which voice design is not.
        options = [option for option in options if option["name"] != "voice_id"]
    voices = (spec.get("ui") or {}).get("builtin_voices") or []
    if spec["family"] == "kitten_tts" and "mini_0_8" in clean_id:
        # The spec's voice list spans every Kitten package; Mini 0.8 has only its
        # built-in voices ("unknown Kitten voice id" for the others).
        for option in options:
            if option["name"] == "voice_id" and voices:
                option.update(choices=list(voices), default="Leo")
            if option["name"] == "language":
                # "Mini 0.8 remains English only."
                option.update(kind="COMBO", choices=["en-us"], default="en-us", suggestions=[])
    for option in options:
        if option["name"] == "voice_id" and voices and not option["choices"]:
            option["choices"] = list(voices)
        if option["name"] == "voice_id" and option["choices"]:
            option["choice_labels"] = {
                voice: voice_label(spec["family"], voice) for voice in option["choices"]
            }
        if option["name"] in LANGUAGE_OPTIONS and option["kind"] == "STRING" and languages:
            more = EXTRA_LANGUAGES.get((spec["family"], option["name"]), ())
            option["suggestions"] = [*languages, *(code for code in more if code not in languages)]
        if option["name"] == "voice_samples":
            # One recording per speaker, in speaker order, sent comma separated; an
            # empty slot is a speaker the model invents (MOSS-TTSD, VibeVoice).
            option.update(
                kind="SPEAKERS",
                label="Speaker voices",
                info=(
                    "A recording of each speaker, in the order the text tags them. "
                    "Leave one empty to let the model invent that voice."
                ),
                accept="audio/*",
                speaker_tag=speaker_tag(spec),
                max_items=max_speakers(spec),
                presets=_speaker_presets(),
                advanced=False,
            )
        if option["name"] == "multi_reference_cond":
            # The recording's key as the family's spec names it: Fish Drama 3 reads
            # audio_path; Fish Audio S2 and Audio8 read audio.
            spec_info = next(
                (
                    str(entry.get("description") or "")
                    for entry in (spec.get("options") or {}).get("request") or []
                    if entry.get("name") == "multi_reference_cond"
                ),
                "",
            )
            option["audio_key"] = "audio_path" if "audio_path" in spec_info else "audio"
            # Fish Audio S2: a recording and its transcript per speaker, as JSON;
            # the text tags turns <|speaker:0|>, <|speaker:1|> in the same order.
            option.update(
                kind="VOICE_PAIRS",
                label="Speaker voices",
                info=(
                    "A recording of each speaker and what it says, in the order the text "
                    "tags them: <|speaker:0|> is the first. One voice without tags "
                    "conditions a single speaker."
                ),
                accept="audio/*",
                speaker_tag=speaker_tag(spec),
                max_items=max_speakers(spec),
                presets=_speaker_presets(),
                advanced=False,
            )
        if option["name"] == "reference_text" and task == "clone":
            if spec["family"] in NEEDS_REFERENCE_TEXT and not option["required"]:
                option["info"] = "The exact words spoken in the recording. This model needs them."
                # Asked for up front, except where cloning can do without: from a list
                # of speaker voices, or from the voice alone.
                option["required"] = spec["family"] not in WITHOUT_REFERENCE_TEXT and not any(
                    other["name"] == "multi_reference_cond" for other in options
                )
        # The reference transcript belongs with a reference clip: cloning only.
        if option["name"] == "reference_text" and task != "clone" and not option["required"]:
            option["advanced"] = True
    options += _own_options(spec, task)
    slots = adapter_slots(spec)
    adapter_names = {slot["name"] for slot in slots} | {
        slot["scale"] for slot in slots if slot["scale"]
    }
    session = [
        option
        for entry in (spec.get("options") or {}).get("session") or []
        if entry.get("name") not in adapter_names
        and not (spec["family"] == "auk" and entry.get("name") == "variant")
        and not _TECHNICAL_SESSION.search(entry.get("name") or "")
        and entry.get("type") in ("enum", "int", "float", "bool")
        and (option := _option(entry, "session")) is not None
    ]
    # Models this one uses, picked from the installed ones that run their task.
    for entry in (spec.get("options") or {}).get("session") or []:
        dependency = DEPENDENCY_OPTIONS.get(entry.get("name"))
        if dependency is None:
            continue
        # Options that need it (or use it, as VAD chunking does) bring it up front.
        needed_by = [
            option["label"]
            for option in options
            if entry["name"] in _REQUIRES.findall(option.get("info") or "")
            or dependency[2] in (option.get("info") or "")
        ]
        help_text = entry.get("description") or ""
        if needed_by:
            help_text = f"Needed for: {', '.join(needed_by)}. {help_text}"
        session.insert(
            0,
            dict(
                _option({**entry, "type": "enum"}, "session"),
                label=dependency[1],
                kind="COMBO",
                default=NO_MODEL,
                choices=[NO_MODEL, *installed_for(dependency[0])],
                info=help_text.strip(),
                advanced=not needed_by,
                dependency=dependency[0],
            ),
        )
    return dict(
        model=f"{clean_id}@{task}",
        family=spec.get("display_name") or spec["family"],
        family_id=spec["family"],
        description=spec.get("description") or "",
        task=task,
        task_label=task_label(spec["family"], task),
        route=task_route(spec["family"], task, clean_id),
        prompt_option=prompt_option,
        prompt_hint=extra.get("prompt_hint") or info.get("prompt_hint"),
        fixed_options=dict(fixed),
        duration_option=DURATION_FROM_TEXT.get((spec["family"], task)),
        source_duration_option=DURATION_FROM_SOURCE.get((spec["family"], task)),
        source=info.get("source"),
        text=info.get("text"),
        output=info["output"],
        needs_prompt=info.get("text") is not None,
        needs_voice_ref=bool(info.get("voice_ref")),
        streams=streams(spec, task),
        # Some servers refuse a seed the spec does not declare (FireRed VAD).
        # Analysis tasks take none, even where the family's spec lists one for its
        # generation (LFM2-Audio ASR "does not take request option seed").
        takes_seed=task not in ANALYSIS_TASKS
        and any(
            entry.get("name") == "seed"
            for entry in (spec.get("options") or {}).get("request") or []
        ),
        input_rate=INPUT_RATES.get(spec["family"]),
        returns_text=info["output"] == "text",
        # Multi-speaker families read speaker-tagged text: the prompt box shows how.
        dialogue_example=dialogue_example(spec) if info.get("text") else None,
        options=options,
        session_options=session,
        adapters=[
            dict(
                slot,
                files=adapters(spec["family"]),
                details={
                    name: adapter_info(spec["family"], name) for name in adapters(spec["family"])
                }
                if slot.get("layout") == "tower"
                else {},
            )
            for slot in slots
        ],
        required=[option["name"] for option in options if option["required"]],
    )


def _language_control(option, family, task, languages):
    """What a language option offers and starts with. Speech recognition that finds the
    language keeps Auto; the rest needs it named (on English, a Russian recording came
    back from Whisper as "Good evening." and nothing else), so the page's language is
    chosen and, being required, sent as shown."""
    names = LANGUAGE_NAMES.get(family) or [item for item in languages if _LANGUAGE_NAME.match(item)]
    if names:
        option.update(kind="COMBO", choices=list(names), choice_labels=_name_labels(names))
        return
    if task != "asr":
        if option["default"] in languages:
            option["finds_language"] = False  # It speaks that one unless told another.
        return
    if family in LANGUAGE_FINDERS:
        option.update(
            default=LANGUAGE_FINDERS[family],
            send_default=LANGUAGE_FINDERS[family] is not None,
            info="Auto finds the spoken language.",
        )
        return
    known = [*option["choices"], *languages]
    if "auto" in (*known, option["default"]):
        option["default"] = "auto"
        return
    from ruinedfooocus.core.translation_manager import request_locale

    page = str(request_locale() or "en").split("-")[0].lower()
    option["default"] = page if page in known else option["default"] or next(iter(known), None)
    option["finds_language"] = False  # The page offers no "Auto" then.
    option["required"] = option["default"] is not None
    option["info"] = "This model can't find the language itself: choose the one that is spoken."


def reads_language_option(spec) -> bool:
    """Whether the family takes the language as a request option; the others get it in
    the request's own field, since they refuse options their spec does not list."""
    return any(
        entry.get("name") == "language"
        for entry in ((spec or {}).get("options") or {}).get("request") or []
    )


def kokoro_voices(package_id: str, voices) -> list:
    """The voices of the languages a Kokoro package speaks (their ids start with it)."""
    spoken = next((v for k, v in PACKAGE_LANGUAGES.items() if package_id.startswith(k)), None)
    if not spoken:
        return list(voices)
    letters = {KOKORO_LANG_LETTERS[code] for code in spoken if code in KOKORO_LANG_LETTERS}
    return [voice for voice in voices if str(voice)[:1] in letters]


def installed_packages(task: str, family: str | None = None) -> list[str]:
    """Installed package ids that run ``task`` (of one family), in the catalogue's order.
    Only their files are looked at: every model's options ask for some of these."""
    found = []
    for spec in runtime.specs():
        if family and spec["family"] != family:
            continue
        if (spec["family"], task) in TASK_INPUTS and TASKS[task]["place"] != "editor":
            continue  # Needs a clip the task's own page cannot give (installed_models).
        packages = [
            package
            for package in spec.get("packages", [])
            if _downloadable(spec, package) and task in package_tasks(spec, package)
        ]
        if packages and not unrouted(spec):
            found += [package["id"] for package in packages if is_installed(package)]
    return found


def installed_for(task: str) -> list[str]:
    """Installed package ids that run ``task`` (a dependency picker's choices)."""
    return sorted(set(installed_packages(task)))


def dependency_path(package_id: str) -> str:
    """The file the server loads for an installed dependency package."""
    spec, package = find_package(package_id)
    if spec is None or not is_installed(package):
        raise ValueError(f"The audio.cpp model {package_id} is not installed.")
    return str(model_path(package, spec))


def fallback_vad(model_ref, request_options, session_options) -> str | None:
    """Use FireRed when a job needs VAD and the release omitted its default Silero."""
    if (session_options or {}).get("vad_model_path") not in (None, "", NO_MODEL):
        return None
    request_options = request_options or {}
    mode = request_options.get("audio_chunk_mode", "auto")
    if mode != "vad" and not (mode == "auto" and request_options.get("return_timestamps")):
        return None
    spec, _ = find_package(model_ref)
    if spec is None or (mode != "vad" and spec["family"] != "qwen3_asr"):
        return None
    default = "assets/framework/models/silero_vad"
    if not any(
        entry["name"] == "vad_model_path" and entry.get("default") == default
        for entry in spec.get("options", {}).get("session", [])
    ):
        return None
    directory = (runtime.installed() or {}).get("directory")
    if not directory:
        return None
    root = Path(directory)
    if any(
        (parent / default / "silero_vad_16k.safetensors").is_file()
        for parent in (root, *list(root.parents)[:3])
    ):
        return None
    package_id = "firered_vad_f32"
    spec, package = find_package(package_id)
    return package_id if spec is not None and _downloadable(spec, package) else None


def eligibility(package_id: str, *, allow_downloads=False) -> list[str]:
    """Why a package/task cannot run here now (empty when it can): known, routed,
    a task its variant runs, and every file on disk unless online preparation is allowed."""
    if runtime.status().get("phase") in ("checking", "downloading", "unpacking"):
        return ["audio.cpp is being updated; run this again when the update finishes."]
    clean_id, task = parse_model_id(package_id)
    spec, package = find_package(clean_id)
    if spec is None:
        return [f"Unknown audio.cpp model: {clean_id}."]
    name = package.get("display_name") or spec.get("display_name") or spec["family"]
    reason = unrouted(spec)
    if reason:
        return [f"{name} can't run in RF: {reason}"]
    if not _downloadable(spec, package):
        return [f"{name} ({clean_id}) has no download RF can use, so it can't run."]
    tasks = package_tasks(spec, package)
    if not tasks:
        return [f"{clean_id} is a part of another model, not a model RF runs on its own."]
    if task is not None and task not in tasks:
        runs = ", ".join(task_label(spec["family"], item) for item in tasks)
        label = task_label(spec["family"], task)
        return [f"{clean_id} does not run {label}; it runs: {runs}."]
    if not allow_downloads:
        if not is_installed(package):
            missing = [path.name for path in package_files(package) if not path.is_file()]
            detail = f" Missing: {', '.join(missing[:3])}." if missing else ""
            return [f"{name} ({clean_id}) is not installed. Install it in Models → Audio.{detail}"]
        missing_components = [
            part.get("display_name") or part["id"]
            for part in _required_components(spec, package)
            if not is_installed(part)
        ]
        if missing_components:
            components = ", ".join(missing_components)
            return [
                f"{name} needs {components}. Go online to download the missing components "
                "or install them in Models → Audio."
            ]
    return []


def check_value(option, value) -> str | None:
    """Why ``value`` does not fit the option (type, choices, finite, limits), or None."""
    label = f"'{option['name']}'"
    kind = option["kind"]
    if kind == "BOOLEAN":
        return None if isinstance(value, bool) else f"{label} must be true or false."
    if kind in ("INT", "FLOAT"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"{label} must be a number."
        if not math.isfinite(value):
            return f"{label} must be a finite number."
        if kind == "INT" and float(value) != int(value):
            return f"{label} must be a whole number."
        low, high = option.get("min"), option.get("max")
        if low is not None:
            if option.get("exclusive_min") and value <= low:
                return f"{label} must be greater than {low}."
            if value < low:
                return f"{label} must be at least {low}."
        if high is not None and value > high:
            return f"{label} must be at most {high}."
        return None
    if kind == "COMBO":
        choices = option.get("choices") or []
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            return f"{label} must be one of {', '.join(choices)}."
        if choices and str(value) not in choices:
            return f"{label} must be one of {', '.join(choices)}."
        return None
    if option.get("list"):
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            return None
        return None if isinstance(value, str) else f"{label} must be text, one entry per line."
    return None if isinstance(value, str) else f"{label} must be text."


_ONE_OF = re.compile(r"provide this or (\w+)", re.I)
_FFMPEG = re.compile(r"requires ffmpeg", re.I)


def _unknown(names, scope) -> list[str]:
    if not names:
        return []
    listed = ", ".join(f"'{name}'" for name in sorted(names))
    return [
        f"This model has no {scope} option {listed}; it may come from an older preset or "
        "another model. Reset the options and try again."
    ]


def validate(
    package_id: str,
    request_options: dict,
    session_options=None,
    adapter_options=None,
    *,
    check_install=True,
    allow_downloads=False,
) -> list[str]:
    """Every problem with a job's audio.cpp model and options before it is queued
    (and again when it starts): eligibility, unknown names, types, finite numbers,
    limits, required values, adapters and the models an option needs."""
    problems = eligibility(package_id, allow_downloads=allow_downloads) if check_install else []
    if problems:
        return problems
    from ruinedfooocus.backends.audiocpp.server import too_large

    if reason := too_large(parse_model_id(package_id)[0]):
        return [reason]
    settings = model_settings(package_id)
    if settings is None:
        return [f"Unknown audio.cpp model: {package_id}"]
    request_options = {k: v for k, v in (request_options or {}).items() if v is not None}
    session_values = {k: v for k, v in (session_options or {}).items() if v is not None}
    adapter_values = {k: v for k, v in (adapter_options or {}).items() if v is not None}

    known = {option["name"]: option for option in settings["options"]}
    problems += _unknown(set(request_options) - set(known), "request")
    for name, value in request_options.items():
        if name in known and (problem := check_value(known[name], value)):
            problems.append(problem)
    for name in settings["required"]:
        if settings["task"] == "asr" and known[name].get("finds_language") is False:
            continue  # The page names it; a job from elsewhere gets the model's default.
        value = request_options.get(name)
        if value is None or (isinstance(value, str) and not value.strip()):
            problems.append(f"'{name}' is required for this model.")

    session_known = {option["name"]: option for option in settings["session_options"]}
    problems += _unknown(set(session_values) - set(session_known), "model")
    for name, value in session_values.items():
        option = session_known.get(name)
        if option is None:
            continue
        if option.get("dependency"):
            if value == NO_MODEL or value in option["choices"]:
                continue
            if allow_downloads and isinstance(value, str):
                spec, package = find_package(value)
                if (
                    spec is not None
                    and _downloadable(spec, package)
                    and not unrouted(spec)
                    and option["dependency"] in package_tasks(spec, package)
                ):
                    continue
            problems.append(
                f"'{option['label']}' is set to {value}, which is not installed. "
                "Install it in Models → Audio or pick another."
            )
            continue
        if problem := check_value(option, value):
            problems.append(problem)
    dependencies = {name: o for name, o in session_known.items() if o.get("dependency")}
    fallback = fallback_vad(package_id, request_options, session_values)
    if check_install and not allow_downloads and fallback:
        _, vad = find_package(fallback)
        if not is_installed(vad):
            problems.append("Voice activity detection needs FireRed VAD. Go online to download it.")
    for option in settings["options"]:
        if not request_options.get(option["name"]):
            continue
        for needed in _REQUIRES.findall(option.get("info") or ""):
            chosen = session_values.get(needed)
            if needed in dependencies and (not chosen or chosen == NO_MODEL):
                problems.append(
                    f"'{option['label']}' needs a {dependencies[needed]['label'].lower()}: "
                    f"install one in Models → audio.cpp and pick it."
                )

    # "Provide this or reference_video_file": one of the pair is needed.
    for option in settings["options"]:
        other = _ONE_OF.search(option.get("info") or "")
        if other and other.group(1) in known and option["name"] < other.group(1):
            if not (request_options.get(option["name"]) or request_options.get(other.group(1))):
                problems.append(f"Add '{option['name']}' or '{other.group(1)}'.")
    needs_ffmpeg = [
        option["name"]
        for option in settings["options"]
        if _FFMPEG.search(option.get("info") or "")
        and (option["required"] or request_options.get(option["name"]))
    ]
    from ruinedfooocus.backends.audiocpp.server import ffmpeg_dir

    if needs_ffmpeg and ffmpeg_dir() is None:
        problems.append(
            f"'{needs_ffmpeg[0]}' needs FFmpeg on PATH, which audio.cpp uses to read the "
            "video; install FFmpeg and restart RF."
        )

    slots = {slot["name"]: slot for slot in settings["adapters"]}
    scales = {slot["scale"]: slot for slot in settings["adapters"] if slot["scale"]}
    ranks = {slot["max_rank"]: slot for slot in settings["adapters"] if slot.get("max_rank")}
    switching = {
        SWITCHING.format(slot=slot["name"]): slot
        for slot in settings["adapters"]
        if slot.get("switch_root")
    }
    problems += _unknown(
        set(adapter_values) - set(slots) - set(scales) - set(ranks) - set(switching), "adapter"
    )
    for name, slot in slots.items():
        chosen = adapter_values.get(name)
        if not isinstance(chosen, str) or chosen in (NO_ADAPTER, "") or chosen not in slot["files"]:
            continue
        info = (slot.get("details") or {}).get(chosen) or {}
        if info.get("problem"):
            problems.append(f"Adapter '{chosen}': {info['problem']}")
        limit = adapter_values.get(slot.get("max_rank")) or slot.get("max_rank_default")
        if info.get("rank") and limit and info["rank"] > limit:
            problems.append(
                f"Adapter '{chosen}' has rank {info['rank']}, above the maximum rank {limit}."
            )
    for name, value in adapter_values.items():
        if name in switching:
            if not isinstance(value, bool):
                problems.append(f"'{name}' must be true or false.")
            continue
        if name in ranks:
            slot = ranks[name]
            limits = dict(
                name=name,
                kind="INT",
                min=slot.get("max_rank_min"),
                max=slot.get("max_rank_max"),
                exclusive_min=False,
            )
            if problem := check_value(limits, value):
                problems.append(problem)
            continue
        if name in slots:
            if not isinstance(value, str):
                problems.append(f"'{name}' must name an adapter file.")
            elif value not in (NO_ADAPTER, "") and value not in slots[name]["files"]:
                problems.append(
                    f"Adapter '{value}' is not installed for {settings['family']} "
                    f"({adapters_folder_label(settings['family_id'])})."
                )
        elif name in scales:
            slot = scales[name]
            limits = dict(
                name=name,
                kind="FLOAT",
                min=slot["scale_min"],
                max=slot["scale_max"],
                exclusive_min=slot.get("scale_exclusive", False),
            )
            if problem := check_value(limits, value):
                problems.append(problem)
    return problems


def download_status(package_id: str) -> dict:
    with _LOCK:
        return dict(_DOWNLOADS.get(package_id) or {"phase": "idle"})


# Cancel switches for running installs, and one lock for moving files into place
# and removing them, so two packages sharing a file never race on it.
_CANCEL: dict[str, threading.Event] = {}
_FILES_LOCK = threading.Lock()


# Files each Hugging Face repository holds, listed once per repository and revision
# for a while: a spec can name a file the repository does not have.
_REPO_FILES: dict[tuple, tuple[float, frozenset]] = {}
_REPO_FILES_SECONDS = 600
_AVAILABILITY: dict[str, list[str]] = {}


def _repo_files(repo: str, revision: str) -> frozenset:
    import time

    from huggingface_hub import HfApi

    from ruinedfooocus.core.hub_download import _saved_token

    key = (repo, revision)
    cached = _REPO_FILES.get(key)
    if cached and time.monotonic() - cached[0] < _REPO_FILES_SECONDS:
        return cached[1]
    files = frozenset(HfApi().list_repo_files(repo, revision=revision, token=_saved_token()))
    _REPO_FILES[key] = (time.monotonic(), files)
    return files


def missing_files(package_id: str) -> list[str]:
    """The package's files its repository does not have (needs the network)."""
    spec, package = find_package(package_id)
    if spec is None or not _downloadable(spec, package):
        raise ValueError(f"Unknown or unsupported audio.cpp package: {package_id}")
    source = _download_source(spec, package)
    files = _repo_files(source["repo"], source.get("revision") or "main")
    missing = [name for name in package["files"] if name not in files]
    _AVAILABILITY[package_id] = missing
    return missing


_UNPUBLISHED_FILES = {
    ("audio-cpp/audio.cpp-gguf", "main"): {
        "Chatterbox-Turbo-GGUF/chatterbox-turbo-f16.gguf",
    },
    ("audio-cpp/RE-USE-GGUF", "main"): {"reuse-f16.gguf", "reuse-q8_0.gguf"},
}


def availability(package_id: str, *, spec=None, package=None) -> bool | None:
    """A live repository check overrides the known gaps in the release catalogue."""
    missing = _AVAILABILITY.get(package_id)
    if missing is not None:
        return not missing
    if package is not None:
        source = _download_source(spec, package)
        unpublished = _UNPUBLISHED_FILES.get(
            (source.get("repo"), source.get("revision") or "main"), ()
        )
        if any(name in unpublished for name in package["files"]):
            return False
    return None


def claim_install(package_id: str) -> bool:
    """Mark the package as downloading unless it already is (one install at a time)."""
    with _LOCK:
        if (_DOWNLOADS.get(package_id) or {}).get("phase") == "downloading":
            return False
        _DOWNLOADS[package_id] = {"phase": "downloading", "done": 0, "total": 0}
        _CANCEL[package_id] = threading.Event()
        return True


def release_install(package_id: str) -> None:
    """Drop a claim whose install never started (the model before it failed)."""
    with _LOCK:
        if (_DOWNLOADS.get(package_id) or {}).get("phase") == "downloading":
            _DOWNLOADS.pop(package_id, None)
            _CANCEL.pop(package_id, None)


def cancel_install(package_id: str) -> bool:
    """Stop a running install; it removes what it fetched. False when none runs."""
    with _LOCK:
        event = _CANCEL.get(package_id)
        running = (_DOWNLOADS.get(package_id) or {}).get("phase") == "downloading"
    if event is None or not running:
        return False
    event.set()
    return True


def missing_job_packages(model_ref, session_options, request_options=None) -> list[str]:
    """Selected model, required components and chosen task packages with missing files."""
    package_id, _ = parse_model_id(model_ref)
    selected = [package_id]
    spec, package = find_package(package_id)
    if spec is not None:
        selected.extend(part["id"] for part in _required_components(spec, package))
    if fallback := fallback_vad(model_ref, request_options, session_options):
        selected.append(fallback)
    for name, value in (session_options or {}).items():
        if name in DEPENDENCY_OPTIONS and isinstance(value, str) and value != NO_MODEL:
            selected.append(value)
    missing = []
    for key in dict.fromkeys(selected):
        spec, package = find_package(key)
        if spec is not None and _downloadable(spec, package) and not is_installed(package):
            missing.append(key)
    return missing


def prepare_package(package_id, *, check_cancelled, cancelled, progress=None):
    """Fill missing files or wait for an existing install. Cancelling a waiter
    leaves the other caller's install alone."""
    import time

    check_cancelled()
    spec, package = find_package(package_id)
    if spec is None or not _downloadable(spec, package):
        raise ValueError(f"Unknown or unsupported audio.cpp package: {package_id}")
    if is_installed(package):
        return
    if claim_install(package_id):
        install(package_id, cancelled=cancelled, on_progress=progress)
    else:
        while True:
            check_cancelled()
            status = download_status(package_id)
            if status["phase"] != "downloading":
                break
            if progress:
                progress(status)
            time.sleep(0.2)
        if not is_installed(package):
            raise RuntimeError(status.get("error") or f"Installing {package_id} did not complete.")
    check_cancelled()


class _InstallCancellation:
    """Check cancellation from the Packages page or the job that started the install."""

    def __init__(self, event, cancelled):
        self.event = event
        self.cancelled = cancelled

    def is_set(self):
        return self.event.is_set() or bool(self.cancelled and self.cancelled())


def install(package_id: str, cancelled=None, *, on_progress=None) -> Path:
    """Download a package's files from Hugging Face into its folder.

    Every file is streamed into a staging folder first (with byte progress, and a
    cancel that stops mid-file) and moved into place only when all of them arrived,
    so a cancelled download leaves nothing behind; a failed one keeps what it fetched
    in the staging folder, and the next try goes on from there. A file a sibling
    package already installed is reused, never overwritten; if moving files into
    place fails, the files this install moved are taken back out."""
    from ruinedfooocus.core.hub_download import _transfer_hub_file
    from ruinedfooocus.core.preparation import CancelledError, _flush_to_disk, plain_error

    spec, package = find_package(package_id)
    if spec is None or not _downloadable(spec, package):
        raise ValueError(f"Unknown or unsupported audio.cpp package: {package_id}")
    with _LOCK:
        if (
            package_id not in _CANCEL
            or (_DOWNLOADS.get(package_id) or {}).get("phase") != "downloading"
        ):
            _DOWNLOADS[package_id] = {"phase": "downloading", "done": 0, "total": 0}
            _CANCEL[package_id] = threading.Event()
        event = _CANCEL[package_id]
    if cancelled is not None:
        event = _InstallCancellation(event, cancelled)
    source = _download_source(spec, package)
    directory = package_directory(package)
    staging = models_root() / f".staging-{package_id}"
    names = list(package["files"])
    revision = source.get("revision") or "main"

    def progress(received, size, _rate):
        with _LOCK:
            _DOWNLOADS[package_id].update(bytes=received, size=size)
        if on_progress:
            on_progress(download_status(package_id))

    moved: list[Path] = []
    absent = []
    keep = False
    try:
        if event.is_set():
            raise CancelledError()
        # What an interrupted download (a power cut, a lost connection) left is used again.
        staging.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            _DOWNLOADS[package_id].update(total=len(names), done=0, bytes=0, size=0)
        try:
            absent = [
                name
                for name in missing_files(package_id)
                if not (directory / _local_name(package, name)).is_file()
            ]
        except Exception:  # A failed listing leaves the transfer to report why.
            pass
        if event.is_set():
            raise CancelledError()
        if absent:
            raise FileNotFoundError(
                f"Hugging Face has no {', '.join(Path(name).name for name in absent)} in "
                f"{source['repo']}; audio.cpp's spec names a file that was not published."
            )

        fetched = []
        for index, name in enumerate(names):
            if event.is_set():
                raise CancelledError()
            target = directory / _local_name(package, name)
            if target.is_file():
                # Shared with an installed sibling (tokenizer, codec, config).
                fetched.append((None, target))
            else:
                with _LOCK:
                    _DOWNLOADS[package_id].update(file=Path(name).name, bytes=0, size=0)
                if on_progress:
                    on_progress(download_status(package_id))
                url = f"https://huggingface.co/{source['repo']}/resolve/{revision}/{name}"
                # A folder per file: a transfer clears finished files of others from its
                # own (Gradium Phonon's voice deleted its weights before both moved).
                own = staging / str(index)
                own.mkdir(exist_ok=True)
                path = _transfer_hub_file(url, own, progress, event)
                fetched.append((Path(path), target))
            with _LOCK:
                _DOWNLOADS[package_id]["done"] = index + 1
        if event.is_set():
            raise CancelledError()
        with _FILES_LOCK:
            for path, target in fetched:
                if path is None or target.is_file():
                    continue  # A sibling put the same file there meanwhile.
                target.parent.mkdir(parents=True, exist_ok=True)
                # On the disk before it is a model: a crash right after a download
                # left a published S2 Pro whose last 77 MB were zeros.
                _flush_to_disk(path)
                path.replace(target)
                moved.append(target)
        with _LOCK:
            _DOWNLOADS[package_id] = {"phase": "ready", "done": len(names), "total": len(names)}
        return directory
    except CancelledError:
        _take_back(moved)
        with _LOCK:
            _DOWNLOADS[package_id] = {"phase": "cancelled"}
        raise
    except Exception as error:
        _take_back(moved)
        keep = not absent and any(
            path.is_file() and path.stat().st_size for path in staging.rglob("*")
        )
        reason = str(plain_error(error))
        with _LOCK:
            _DOWNLOADS[package_id] = {"phase": "failed", "error": reason}
            if absent:
                _DOWNLOADS[package_id]["unavailable"] = True
        raise
    finally:
        with _LOCK:
            _CANCEL.pop(package_id, None)
        if not keep:
            shutil.rmtree(staging, ignore_errors=True)


def _drop_empty(folder):
    """Remove an empty folder of the audio.cpp models, and those it leaves empty; never
    the models folder itself or one outside it."""
    root = Path(models_root()).resolve()
    folder = Path(folder).resolve()
    while root in folder.parents and folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
        folder = folder.parent


def _take_back(moved):
    """Remove files this install moved into place, and folders it left empty."""
    with _FILES_LOCK:
        for target in moved:
            target.unlink(missing_ok=True)
            folder = target.parent
            _drop_empty(folder)


def _files_in_use(except_id: str) -> set[Path]:
    """Installed files that other installed packages also need."""
    used = set()
    for spec in runtime.specs():
        for package in spec.get("packages", []):
            if package.get("id") != except_id and is_installed(package):
                used.update(path.resolve() for path in package_files(package))
    return used


def remove(package_id: str):
    """Delete the package's files that no other installed package uses."""
    spec, package = find_package(package_id)
    if spec is None:
        raise ValueError(f"Unknown audio.cpp package: {package_id}")
    if download_status(package["id"]).get("phase") == "downloading":
        raise RuntimeError("This package is downloading; cancel the download first.")
    with _FILES_LOCK:
        shared = _files_in_use(package["id"])
        for path in package_files(package):
            if path.resolve() not in shared:
                path.unlink(missing_ok=True)
        if spec["family"] in CONVERT_AFTER_DOWNLOAD and not is_installed(package):
            (package_directory(package) / _CONVERTED).unlink(missing_ok=True)
        # Drop folders the package left empty.
        for folder in sorted({path.parent for path in package_files(package)}, reverse=True):
            _drop_empty(folder)
