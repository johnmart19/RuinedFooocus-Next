"""Create and the Editor's audio.cpp pipeline: every task an installed audio.cpp
package runs (speech, voice design, music, sound effects, cloning, editing,
separation, conversion, enhancement, transcription, alignment, diarization, voice
activity, classification, wake words, turns and MIDI)."""

import base64
import json
import re
import time
import uuid
from pathlib import Path

# The job field naming the audio.cpp model (`<package>` or `<package>@<task>`).
MODEL_KEY = "audiocpp_model"
PREFIX = "audiocpp:"
# Option groups in the job's template options: request options, session options,
# and adapters (slot name -> file, scale name -> strength).
REQUEST_GROUP = "audiocpp"
SESSION_GROUP = "audiocpp_session"
ADAPTER_GROUP = "audiocpp_adapters"


def model_id(name) -> str | None:
    """The model ref of a Create/Editor value such as ``audiocpp:kokoro_82m_q8_0`` or
    ``audiocpp:ace_music_v1@music``."""
    name = str(name or "")
    return name.removeprefix(PREFIX) if name.startswith(PREFIX) else None


def _unload_comfy():
    try:
        # audio.cpp holds its own VRAM: free ComfyUI's models first.
        import comfy.model_management

        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()
    except ImportError:
        pass


def _group(gen_data, name) -> dict:
    """A template-option group's values; explicit False and 0 are kept, unset dropped."""
    raw = (gen_data.get("comfy_template_options") or {}).get(name) or {}
    return {key: value for key, value in raw.items() if value is not None and value != ""}


def missing_packages(gen_data):
    from ruinedfooocus.backends.audiocpp import models

    model_ref = gen_data.get(MODEL_KEY)
    if not model_ref:
        return []
    return models.missing_job_packages(
        model_ref, _group(gen_data, SESSION_GROUP), _group(gen_data, REQUEST_GROUP)
    )


def prepare_packages(gen_data, *, offline, check_cancelled, cancelled, report):
    """Restore the selected package and its dependencies before compute admission."""
    from ruinedfooocus.backends.audiocpp import models

    for package_id in missing_packages(gen_data):
        if offline:
            raise ValueError(
                f"Audio.cpp package {package_id} has missing files. Go online to download them."
            )
        check_cancelled()
        report(package_id, {})
        models.prepare_package(
            package_id,
            check_cancelled=check_cancelled,
            cancelled=cancelled,
            progress=lambda status, package_id=package_id: report(package_id, status),
        )


def request_options(gen_data, settings) -> dict:
    """The request options to send, with list options split into lists. Only the
    model's own options are kept; anything else was rejected before queuing."""
    known = {option["name"]: option for option in settings["options"]}
    options = {k: v for k, v in _group(gen_data, REQUEST_GROUP).items() if k in known}
    # Defaults RF chose where audio.cpp has none (a preset speaker) go with every
    # request, also from Chat, MCP and the API, which send no option form.
    for option in settings["options"]:
        if option.get("send_default") and options.get(option["name"]) in (None, ""):
            options[option["name"]] = option["default"]
    # A longest length the user set below RF's own shortest one.
    for name, longest in options.items():
        least = name.replace("_max_", "_min_")
        if least != name and isinstance(longest, int) and options.get(least, 0) > longest:
            options[least] = longest
    # An export switch becomes the path the model writes to (outputs/<date>/...).
    for name, value in list(options.items()):
        option = known[name]
        if not option.get("export_suffix"):
            continue
        if value is True:
            import ruinedfooocus.app.state as shared
            from ruinedfooocus.core.util import generate_temp_filename

            target = generate_temp_filename(
                folder=shared.path_manager.model_paths["temp_outputs_path"],
                extension=option["export_suffix"].lstrip("."),
            )
            target = target.with_name(
                f"{target.stem}-{name.removeprefix('export_')}{target.suffix}"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            options[name] = str(target)
        else:
            del options[name]
    lists = {option["name"] for option in settings["options"] if option.get("list")}
    for name in lists & set(options):
        value = options[name]
        if isinstance(value, str):
            options[name] = [line.strip() for line in value.splitlines() if line.strip()]
    return options


def session_scopes(gen_data, settings) -> tuple[dict, dict]:
    """(session options, load options): the chosen session settings plus adapters.
    Only adapters installed for the model's family are accepted."""
    from ruinedfooocus.backends.audiocpp import models

    allowed = {option["name"]: option for option in settings["session_options"]}
    session = {}
    values = _group(gen_data, SESSION_GROUP)
    for name, value in values.items():
        option = allowed.get(name)
        if option is None:
            continue
        if option.get("dependency"):
            # Another installed model: the server loads it from its file.
            if value != models.NO_MODEL:
                session[name] = models.dependency_path(value)
            continue
        session[name] = value
    if fallback := models.fallback_vad(settings["model"], _group(gen_data, REQUEST_GROUP), values):
        session["vad_model_path"] = models.dependency_path(fallback)
    load = {}
    chosen = _group(gen_data, ADAPTER_GROUP)
    for slot in settings["adapters"]:
        target = session if slot["scope"] == "session" else load
        name = chosen.get(slot["name"])
        scale = chosen.get(slot["scale"]) if slot["scale"] else None
        rank = chosen.get(slot.get("max_rank")) if slot.get("max_rank") else None
        if chosen.get(models.SWITCHING.format(slot=slot["name"])) and slot.get("switch_root"):
            # Per-request switching: the session holds every installed adapter by
            # digest and reserves room for the largest rank; the request picks one
            # (adapter_request), so changing it does not reload the model.
            target[slot["switch_root"]] = str(models.prepare_switch_root(settings["family_id"]))
            largest = max(
                (
                    info["rank"]
                    for info in (slot.get("details") or {}).values()
                    if info.get("rank") and not info.get("problem")
                ),
                default=None,
            )
            if rank or largest:
                target[slot["max_rank"]] = rank or largest
            if scale is not None:
                target[slot["scale"]] = scale
            continue
        if not name or name == "None":  # None runs the base model.
            continue
        if name not in slot["files"]:
            raise ValueError(
                f"Adapter '{name}' is not installed for {settings['family']}; "
                "pick another or clear the adapter."
            )
        target[slot["name"]] = str(models.adapters_root(settings["family_id"]) / name)
        if scale is not None:
            target[slot["scale"]] = scale
        if rank is not None:
            target[slot["max_rank"]] = rank
    return session, load


def _kokoro_voice(options, settings, fields):
    """A Kokoro voice of the request's language when none was picked for it: the
    default af_heart is American English ("voice/language mismatch")."""
    from ruinedfooocus.backends.audiocpp import models

    language = str(options.get("language") or fields.get("language") or "").lower()
    letter = models.KOKORO_LANG_LETTERS.get(language)
    voice_option = next(
        (o for o in settings["options"] if o["name"] in ("voice", "voice_id")), None
    )
    if not letter or voice_option is None:
        return
    chosen = options.get(voice_option["name"]) or voice_option.get("default") or ""
    if str(chosen)[:1] == letter:
        return
    for choice in voice_option.get("choices") or []:
        value = choice.get("value") if isinstance(choice, dict) else choice
        if str(value)[:1] == letter:
            options[voice_option["name"]] = value
            return


def run_mode(gen_data, settings) -> str:
    """ "streaming" when an adapter slot switches per request, else "offline"."""
    from ruinedfooocus.backends.audiocpp import models

    chosen = _group(gen_data, ADAPTER_GROUP)
    for slot in settings["adapters"]:
        if slot.get("switch_root") and chosen.get(models.SWITCHING.format(slot=slot["name"])):
            return "streaming"
    return "offline"


def adapter_request(gen_data, settings) -> dict:
    """Request options that pick a switched adapter (its descriptor digest); none
    runs the base model without reloading."""
    from ruinedfooocus.backends.audiocpp import models

    chosen = _group(gen_data, ADAPTER_GROUP)
    picked = {}
    for slot in settings["adapters"]:
        if not (slot.get("switch_root") and chosen.get(models.SWITCHING.format(slot=slot["name"]))):
            continue
        name = chosen.get(slot["name"])
        if name and name != models.NO_ADAPTER:
            digest = ((slot.get("details") or {}).get(name) or {}).get("digest")
            if not digest:
                raise ValueError(f"Adapter '{name}' has no valid descriptor to switch to.")
            picked[slot["switch_id"]] = digest
    return picked


def _seed(gen_data) -> int:
    seed = gen_data.get("seed")
    if seed is None or int(seed) < 0:
        import random

        seed = random.randint(0, 2**31 - 1)
    # audio.cpp reads seeds as signed 32-bit integers; RF's image seeds are larger.
    # The seed used is the one saved with the result.
    gen_data["seed"] = int(seed) % 2**31
    return gen_data["seed"]


def _closest_take(server_id, request, first, takes, seed, infer, stopped, cache):
    """The recording closest to the cloned voice out of ``takes``, and a line that says
    how close it is. One installed speaker encoder compares them all."""
    from ruinedfooocus.backends.audiocpp import models, server

    results = [first]
    for number in range(1, takes):
        again = {**request, "seed": ((seed or 0) + number) % 2**31}
        results.append(infer(server.run_task, server_id, again, stopped))
    encoder = f"{models.installed_for('speaker')[0]}@speaker"

    def voice(path):
        """The fingerprint of a recording's first seconds."""
        made = []
        try:
            wav, created = server.to_wav(path, cache, rate=models.ANALYSIS_RATE, mono=True)
            if created:
                made.append(wav)
            short = server.first_seconds(wav, models.SPEAKER_SECONDS, cache)
            if short:
                made.append(short)
            one = {"audio": str((short or wav).resolve())}
            return server.voice_embedding(infer(server.run_task, encoder, one, stopped))
        finally:
            for item in made:
                item.unlink(missing_ok=True)

    wanted = voice(Path(request["voice_ref"]))
    scores = []
    for result in results:
        paths, _ = server.decode_task_outputs(result, cache, prefix="take")
        try:
            scores.append(server.similarity(wanted, voice(paths[0])) if paths else -1.0)
        finally:
            for path in paths:
                path.unlink(missing_ok=True)
    best = max(range(len(scores)), key=scores.__getitem__)
    percent = max(0.0, scores[best]) * 100
    return results[best], f"Closest of {takes} recordings. Similarity to the voice: {percent:.0f}%."


def _render_song(renderer, request, composed, infer, stopped, cache):
    """YuE2's recording of the song ACE Music composed, from its semantic codes."""
    from ruinedfooocus.backends.audiocpp import models, server

    paths = server.save_data_artifacts(composed, cache, "song")
    codes = next((path for path in paths if path.suffix == ".json"), None)
    try:
        if codes is None:
            raise RuntimeError("ACE Music returned no song for YuE2 to render.")
        style = request.get("text") or ""
        settings = models.model_settings(renderer)
        song = {
            "options": {
                **(request_options({}, settings) if settings else {}),
                "style": style,
                "lyrics": (request.get("options") or {}).get("lyrics") or "",
                "semantic_codes_file": str(codes.resolve()),
            },
        }
        if "seed" in request:
            song["seed"] = request["seed"]
        return infer(server.run_task, renderer, song, stopped)
    finally:
        for path in paths:
            path.unlink(missing_ok=True)


def _required_rate(error) -> int | None:
    """The input rate an audio.cpp model asked for in its error, or None."""
    found = re.search(r"sample rate mismatch: expected (\d{4,6})", str(error))
    return int(found.group(1)) if found else None


def _wav_rate(path) -> int | None:
    import wave

    try:
        with wave.open(str(path), "rb") as clip:
            return clip.getframerate()
    except Exception:  # Not a plain PCM WAV: the result's own rate is used.
        return None


def _progress_reporter(progress, task_label):
    running = f"Running {task_label} with audio.cpp..."
    yue_options = {}
    current = None

    def report(label):
        nonlocal current
        if label != current:
            current = label
            progress(label)

    def native(key, value):
        if key == "server.model.id":
            report("Loading audio.cpp model...")
        elif key == "runtime.load.phase" and value == "loaded":
            report(running)
        elif key == "yue2.request":
            yue_options.update(field.split("=", 1) for field in value.split() if "=" in field)
            report("Preparing song conditioning...")
        elif key == "yue2.plan_ms":
            if yue_options.get("abc") == "generated":
                report("Generating the musical score...")
            elif yue_options.get("stop_after") != "abc":
                report("Generating music tokens...")
        elif key == "yue2.semantic.abc_generate_ms" and yue_options.get("stop_after") != "abc":
            report("Generating music tokens...")
        elif key == "yue2.semantic_ms" and yue_options.get("stop_after") != "semantic":
            report("Synthesizing audio from music tokens...")
        elif key == "yue2.nar_ms":
            report("Decoding the audio waveform...")

    return report, native


class pipeline:
    pipeline_type = ["audiocpp"]
    model_hash = ""

    def parse_gen_data(self, gen_data):
        return gen_data

    def load_base_model(self, name, hash=None):
        return

    def load_loras(self, loras):
        # Image LoRAs never reach audio.cpp: its adapters are picked per model.
        return

    def process(self, gen_data=None, callback=None):
        from ruinedfooocus.backends.audiocpp import server

        # The runtime can't be updated, nor a model removed, while this runs.
        with server.in_use():
            return self._process(gen_data, callback)

    def _process(self, gen_data, callback):
        import ruinedfooocus.app.async_worker as worker
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.backends.audiocpp import models, server
        from ruinedfooocus.core import media_files

        model_ref = str(gen_data[MODEL_KEY])
        server_id, task = server.resolve_server_id(model_ref)
        # Checked again here: the model, an adapter or a dependency may have been
        # removed while the job waited in the queue.
        problems = models.validate(
            server_id,
            _group(gen_data, REQUEST_GROUP),
            _group(gen_data, SESSION_GROUP),
            _group(gen_data, ADAPTER_GROUP),
        )
        if problems:
            raise ValueError(" ".join(problems))
        settings = models.model_settings(server_id)
        options = request_options(gen_data, settings)
        # Controls RF adds for the request's own fields (language) leave the options.
        fields = {
            option["field"]: options.pop(option["name"])
            for option in settings["options"]
            if option.get("field") and option["name"] in options
        }
        # What RF does itself with a second model never reaches audio.cpp.
        renderer = options.pop(models.RENDER_WITH, models.NO_MODEL)
        renderer = None if renderer == models.NO_MODEL else f"{renderer}@music"
        takes = str(options.pop(models.KEEP_CLOSEST, ""))
        takes = int(takes.rsplit(" ", 1)[1]) if takes.startswith("Best of ") else 1
        if renderer:
            wanted = str(gen_data.get("prompt") or "")
            if problems := models.validate(renderer, {"style": wanted}):
                raise ValueError(" ".join(problems))
            # ACE Music hands over the song as codes; YuE2 makes the sound.
            options["stop_after"] = "semantic"
        session, load = session_scopes(gen_data, settings)
        options.update(adapter_request(gen_data, settings))
        # Options RF sets for this task (FireRedTTS3's voice_design template).
        options.update(settings.get("fixed_options") or {})

        def progress(label):
            worker.add_result(gen_data["task_id"], "preview", (-1, label, None))

        stage, native_progress = _progress_reporter(progress, settings["task_label"])
        stage("Preparing audio.cpp...")
        # A package audio.cpp reads only after its own converter ran (VibeASR BitNet).
        models.convert_downloaded(models.parse_model_id(server_id)[0], report=stage)
        _unload_comfy()
        from ruinedfooocus.app.resource_lifecycle import release_chat_runtime

        # One heavy runtime at a time: a loaded chat model (llama.cpp) goes first.
        release_chat_runtime()
        server.use_session(server_id, session, load, run_mode(gen_data, settings))

        def infer(run, *args, **kwargs):
            # Loading and running follow from audio.cpp's own progress lines.
            stage(
                f"Starting {settings['task_label']} with audio.cpp..."
                if server.running()
                else "Starting audio.cpp..."
            )
            with server.watch_progress(native_progress):
                result = run(*args, **kwargs)
            stage("Preparing the audio.cpp result...")
            return result

        seed = _seed(gen_data) if settings["takes_seed"] else None
        cache = Path(shared.path_manager.model_paths["cache_path"]) / "audio.cpp"
        cache.mkdir(parents=True, exist_ok=True)
        gen_data["image_engine"] = "audio.cpp"
        prompt_text = str(gen_data.get("prompt") or "").strip()

        exports = [
            Path(options[option["name"]])
            for option in settings["options"]
            if option.get("export_suffix") and option["name"] in options
        ]

        def report(text=""):
            # Files the model exported (a voice state, a speaker embedding) are named
            # with the result, so they can be picked as inputs later.
            saved = [f"Saved {path.name} in {path.parent}" for path in exports if path.is_file()]
            combined = "\n\n".join(part for part in (text, "\n".join(saved)) if part)
            if combined:
                worker.add_result(gen_data["task_id"], "text", combined)

        temp_wavs: list[Path] = []

        analysis = task in models.ANALYSIS_TASKS

        def wav_of(source):
            wav, created = server.to_wav(
                Path(source),
                cache,
                rate=models.ANALYSIS_RATE if analysis else settings.get("input_rate"),
                mono=analysis,
            )
            if created:
                temp_wavs.append(wav)
            return wav

        try:
            # Audio files the model reads from disk are converted to WAV first.
            for option in settings["options"]:
                value = options.get(option["name"])
                if value and option["kind"] == "FILE" and option.get("accept") == "audio/*":
                    stage("Preparing audio inputs...")
                    options[option["name"]] = str(wav_of(value).resolve())
                if value and option["kind"] == "VOICE_PAIRS":
                    from ruinedfooocus.backends.audiocpp import preset_voices

                    pairs = json.loads(value) if isinstance(value, str) else list(value)
                    key = option.get("audio_key") or "audio"
                    sent = []
                    for pair in pairs:
                        audio, text = pair["audio"], pair.get("text") or ""
                        if preset_voices.is_preset(audio):
                            # A preset speaker: Kokoro's clip, and the sentence it says.
                            clip, said = preset_voices.clip(audio)
                            audio, text = str(clip), text or said
                        else:
                            audio = str(wav_of(audio).resolve())
                        sent.append({"text": text, key: audio})
                    options[option["name"]] = json.dumps(sent)
                if value and option["kind"] == "SPEAKERS":
                    from ruinedfooocus.backends.audiocpp import preset_voices

                    # Each speaker's recording as WAV, positions kept (empty: invented).
                    options[option["name"]] = ",".join(
                        ""
                        if not slot.strip()
                        else str(preset_voices.clip(slot.strip())[0])
                        if preset_voices.is_preset(slot.strip())
                        else str(wav_of(slot.strip()).resolve())
                        for slot in str(value).split(",")
                    )
            # Played while it generates: through the model's streaming entry, each
            # chunk sent to the page as it comes; the full result is saved as usual.
            streaming = bool(gen_data.get("stream_audio")) and settings["streams"]
            if streaming:
                options.update(models.STREAM_OPTIONS.get(settings["family_id"], {}))

            def play(index, wav):
                worker.add_result(
                    gen_data["task_id"],
                    "audio_chunk",
                    {"index": index, "audio": base64.b64encode(wav).decode("ascii")},
                )

            def stopped():
                try:
                    worker.check_interrupt(gen_data)
                except BaseException:  # ComfyUI's interrupt is no Exception.
                    return True
                return False

            # Fitted to what the family reads, on both the speech and task paths.
            name = settings.get("duration_option")
            if name and prompt_text and options.get(name) in (None, ""):
                # About 14 characters a second of ordinary speech, never under 2 s.
                options[name] = round(max(2.0, len(prompt_text) / 14), 1)
            template = models.PROMPT_TEMPLATES.get((settings["family_id"], settings["task"]))
            if template and prompt_text:
                prompt_text = template.format(text=prompt_text)
            prefix = models.SPEAKER_LINES.get(settings["family_id"])
            if prefix and prompt_text and not re.search(r"^\s*Speaker \d+\s*:", prompt_text, re.M):
                prompt_text = prefix + prompt_text
            if (
                settings["family_id"] == "lfm_d1_omni"
                and prompt_text
                and not options.get("questions")
            ):
                # Each line of the prompt is a yes/no question (type "noul").
                questions = [line.strip() for line in prompt_text.splitlines() if line.strip()]
                options["questions"] = json.dumps(
                    {
                        f"q{index + 1}": {"type": "noul", "instructions": q}
                        for index, q in enumerate(questions)
                    }
                )
                prompt_text = ""
            if (
                settings["family_id"] == "ming3_tts"
                and options.get("voice_id")
                and not options.get("template_name")
            ):
                # Ming's built-in voices belong to its ip template; any other template
                # refuses them ("does not accept structured controls").
                options["template_name"] = "ip"
            if settings["family_id"] == "kokoro_tts":
                _kokoro_voice(options, settings, fields)
            for name, value in models.REQUEST_DEFAULTS.get(
                (settings["family_id"], settings["task"]), {}
            ).items():
                if options.get(name) in (None, ""):
                    options[name] = value
            for name, value in models.BACKEND_DEFAULTS.get(
                (settings["family_id"], server.backend_for(server_id)), {}
            ).items():
                options.setdefault(name, value)
            spec, _ = models.find_package(models.parse_model_id(server_id)[0])
            if models.espeak_session(spec):
                # Families that phonemize with eSpeak-ng take its language names.
                for holder in (options, fields):
                    code = str(holder.get("language") or "").lower()
                    if code in models.ESPEAK_LANGUAGES:
                        holder["language"] = models.ESPEAK_LANGUAGES[code]
            if task == "tts" and not streaming:
                try:
                    wav = infer(
                        server.speech,
                        server_id,
                        prompt_text,
                        options=options,
                        seed=seed,
                        cancelled=stopped,
                        **fields,
                    )
                except InterruptedError:
                    worker.check_interrupt(gen_data)  # reports the job as cancelled
                    raise
                path = cache / f"speech-{uuid.uuid4().hex}.wav"
                path.write_bytes(wav)
                report()
                if callback is not None:
                    callback(1, 0, 0, 1, None)
                return [media_files.MediaResult(path, "audio", media_files.audio_info(path))]
            # Only a task that reads a source gets one: a prompt-only task ignores
            # input media a draft may still carry.
            source_media = settings["source"] and (
                gen_data.get("media_audio_path") or gen_data.get("media_video_path")
            )
            if source_media or (settings["needs_voice_ref"] and gen_data.get("media_voice_path")):
                stage("Preparing audio inputs...")
            wav_source = wav_of(source_media) if source_media else None
            length = settings.get("source_duration_option")
            if length and wav_source and options.get(length) in (None, ""):
                # As long as the recording it edits.
                seconds = media_files.audio_info(wav_source).get("duration")
                if seconds:
                    options[length] = round(seconds, 2)
            speaker_voices = any(
                options.get(option["name"])
                for option in settings["options"]
                if option["kind"] in ("SPEAKERS", "VOICE_PAIRS")
            )
            if settings["source"] and wav_source is None and not speaker_voices:
                raise ValueError(f"{settings['task_label']} needs an audio or video source.")
            request: dict = {} if seed is None else {"seed": seed}
            request.update(fields)
            if settings["family_id"] == "yue2" and task == "music":
                # The native server uses request.text as fallback *lyrics*. Keep a
                # style-only request instrumental, including when singing is optional.
                if not str(options.get("style") or "").strip():
                    if not prompt_text:
                        raise ValueError("Describe the music in the prompt or supply a YuE2 style.")
                    from ruinedfooocus.backends.comfy.song_plan import has_words, instrumental

                    sings = has_words(options.get("lyrics"))
                    options["style"] = prompt_text if sings else instrumental(prompt_text)
                elif prompt_text and "lyrics" not in options:
                    request["text"] = prompt_text
            elif prompt_text and settings.get("prompt_option"):
                # The family reads this task's prompt from a request option
                # (FireRedTTS3's edit instruction).
                options[settings["prompt_option"]] = prompt_text
            elif prompt_text:
                request["text"] = prompt_text
            elif settings["text"] == "transcript":
                raise ValueError("Transcript alignment needs the transcript in the prompt box.")
            if wav_source is not None and not (speaker_voices and settings["source"] == "voice"):
                # A list of speaker voices is the voice to clone: audio.cpp refuses
                # voice_ref beside it (MOSS-TTSD).
                key = "voice_ref" if settings["source"] == "voice" else "audio"
                request[key] = str(wav_source.resolve())
            voice_media = settings["needs_voice_ref"] and gen_data.get("media_voice_path")
            if voice_media:
                request["voice_ref"] = str(wav_of(voice_media).resolve())
            elif settings["needs_voice_ref"]:
                raise ValueError(f"{settings['task_label']} needs a target voice clip.")
            if options:
                request["options"] = options

            if task == "speaker":
                voices = []
                try:
                    for clip in (request["audio"], request["voice_ref"]):
                        short = server.first_seconds(Path(clip), models.SPEAKER_SECONDS, cache)
                        if short:
                            temp_wavs.append(short)
                        one = {"audio": str((short or Path(clip)).resolve())}
                        voices.append(
                            server.voice_embedding(infer(server.run_task, server_id, one, stopped))
                        )
                except InterruptedError:
                    worker.check_interrupt(gen_data)  # reports the job as cancelled
                    raise
                limits = models.SAME_VOICE[settings["family_id"]]
                report(server.same_voice(*voices, limits))
                if callback is not None:
                    callback(1, 0, 0, 1, None)
                return []
            if streaming:
                try:
                    result = infer(server.stream_task, server_id, request, play, stopped)
                except InterruptedError:
                    worker.check_interrupt(gen_data)  # reports the job as cancelled
                    raise
            else:
                try:
                    try:
                        result = infer(server.run_task, server_id, request, stopped)
                    except RuntimeError as error:
                        # Many audio.cpp models take one input rate and refuse others
                        # ("sample rate mismatch: expected 44100"): resample, run again.
                        rate = _required_rate(error)
                        if rate is None or wav_source is None or "audio" not in request:
                            raise
                        wav, created = server.to_wav(Path(source_media), cache, rate=rate)
                        if created:
                            temp_wavs.append(wav)
                        wav_source = wav
                        request["audio"] = str(wav.resolve())
                        result = infer(server.run_task, server_id, request, stopped)
                except InterruptedError:
                    worker.check_interrupt(gen_data)  # reports the job as cancelled
                    raise
            closest = None
            if takes > 1 and not streaming and "voice_ref" in request:
                try:
                    result, closest = _closest_take(
                        server_id, request, result, takes, seed, infer, stopped, cache
                    )
                except InterruptedError:
                    worker.check_interrupt(gen_data)  # reports the job as cancelled
                    raise
            if renderer:
                try:
                    result = _render_song(renderer, request, result, infer, stopped, cache)
                except InterruptedError:
                    worker.check_interrupt(gen_data)  # reports the job as cancelled
                    raise
            # Data the model returns besides its result (speaker probabilities,
            # embeddings): saved in outputs and named with the result.
            outputs = Path(shared.path_manager.model_paths.get("temp_outputs_path") or cache)
            exports.extend(
                server.save_data_artifacts(
                    result,
                    outputs / time.strftime("%Y-%m-%d"),
                    f"{time.strftime('%Y-%m-%d_%H-%M-%S')}-{settings['family_id']}",
                )
            )
            found = server.details(result, _wav_rate(wav_source) if wav_source else None)
            if found:
                worker.add_result(gen_data["task_id"], "details", found)
            if settings["output"] == "text":
                text = server.readable(result.get("text"), found)
                if not text:
                    # A valid outcome for detection tasks (no wake word, no speech).
                    text = "Nothing found in this clip."
                report(text)
                if callback is not None:
                    callback(1, 0, 0, 1, None)
                return []
            if settings["output"] == "video":
                path = server.save_video(
                    result, cache / f"{task}-{uuid.uuid4().hex}.mp4", audio=wav_source
                )
                report()
                if callback is not None:
                    callback(1, 0, 0, 1, None)
                return [media_files.MediaResult(path, "video", media_files.video_info(path))]
            if settings["output"] == "midi":
                files = server.save_artifacts(result, cache, task, {"midi": ".mid"})
                # SheetSage2 returns notes and an ABC score (saved with the data
                # files) instead of MIDI: the notes become a MIDI file.
                files = files or server.events_midi(result, cache, task)
                if not files:
                    raise RuntimeError(
                        "No notes were found in this clip: it needs music with a melody."
                    )
                report()
                if callback is not None:
                    callback(1, 0, 0, 1, None)
                return [
                    media_files.MediaResult(path, "midi", media_files.midi_info(path))
                    for path in files
                ]
            out_paths, out_text = server.decode_task_outputs(result, cache, prefix=task or "task")
            report("\n\n".join(part for part in (out_text, closest) if part))
            # A song's score or codes alone, when that is what was asked for.
            score_only = (
                settings["family_id"] in ("yue2", "ace_music")
                and not renderer
                and options.get("stop_after") in ("abc", "semantic")
                and any(path.is_file() for path in exports)
            )
            if not out_paths and not out_text and not score_only:
                raise RuntimeError("audio.cpp returned no audio or text output.")
            if callback is not None:
                callback(1, 0, 0, 1, None)
            return [
                media_files.MediaResult(p, "audio", media_files.audio_info(p)) for p in out_paths
            ]
        finally:
            for temp in temp_wavs:
                temp.unlink(missing_ok=True)
