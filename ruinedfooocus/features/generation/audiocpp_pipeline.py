"""Create and Editor's audio.cpp pipeline for TTS, music, SFX, editing, separation, VC, and ASR."""

import uuid
from pathlib import Path

# The job field naming the audio.cpp model (`<package>` or `<package>@<task>`), and its option group.
MODEL_KEY = "audiocpp_model"
PREFIX = "audiocpp:"


def model_id(name) -> str | None:
    """The model ref of a Create/Editor value such as ``audiocpp:kokoro_82m_q8_0`` or ``audiocpp:ace_music_v1@music``."""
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


def _request_options(gen_data, model_ref: str) -> dict:
    groups = gen_data.get("comfy_template_options") or {}
    raw = (
        groups.get("audiocpp") or groups.get(f"{PREFIX}{model_ref}") or groups.get(model_ref) or {}
    )
    return {key: value for key, value in raw.items() if value not in (None, "")}


def _seed(gen_data) -> int:
    seed = gen_data.get("seed")
    if seed is None or int(seed) < 0:
        import random

        seed = random.randint(0, 2**31)
    gen_data["seed"] = int(seed)
    return gen_data["seed"]


class pipeline:
    pipeline_type = ["audiocpp"]
    model_hash = ""

    def load_base_model(self, name, hash=None):
        return

    def load_loras(self, loras):
        return

    def process(self, gen_data=None, callback=None):
        import ruinedfooocus.app.async_worker as worker
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.backends.audiocpp import models, server
        from ruinedfooocus.core import media_files

        _unload_comfy()
        model_ref = str(gen_data[MODEL_KEY])
        _, task = server.resolve_server_id(model_ref)
        settings = models.model_settings(model_ref) or {}
        label = settings.get("task_label") or "audio.cpp"
        worker.add_result(
            gen_data["task_id"], "preview", (-1, f"Running {label} with audio.cpp ...", None)
        )

        options = _request_options(gen_data, model_ref)
        seed = _seed(gen_data)
        cache = Path(shared.path_manager.model_paths["cache_path"]) / "audio.cpp"
        cache.mkdir(parents=True, exist_ok=True)
        gen_data["image_engine"] = "audio.cpp"

        if task == "tts":
            wav = server.speech(
                model_ref,
                str(gen_data.get("prompt") or ""),
                options=options,
                seed=seed,
            )
            path = cache / f"speech-{uuid.uuid4().hex}.wav"
            path.write_bytes(wav)
            if callback is not None:
                callback(1, 0, 0, 1, None)
            return [media_files.MediaResult(path, "audio", media_files.audio_info(path))]

        temp_wavs: list[Path] = []
        try:
            source_media = gen_data.get("media_audio_path") or gen_data.get("media_video_path")
            wav_source: Path | None = None
            if source_media:
                wav_source, created = server.to_wav(Path(source_media), cache)
                if created:
                    temp_wavs.append(wav_source)

            if task == "asr":
                if wav_source is None:
                    raise ValueError("Speech recognition needs an audio or video source.")
                language = options.get("language")
                text = server.transcribe(
                    model_ref,
                    wav_source,
                    language=str(language) if language else None,
                )
                worker.add_result(gen_data["task_id"], "text", text)
                if callback is not None:
                    callback(1, 0, 0, 1, None)
                return []

            request: dict = {}
            prompt_text = str(gen_data.get("prompt") or "").strip()
            if prompt_text:
                request["text"] = prompt_text
            if wav_source is not None:
                if task == "clone":
                    request["voice_ref"] = str(wav_source.resolve())
                else:
                    request["audio"] = str(wav_source.resolve())
            voice_media = gen_data.get("media_voice_path")
            if voice_media:
                voice_wav, created = server.to_wav(Path(voice_media), cache)
                if created:
                    temp_wavs.append(voice_wav)
                request["voice_ref"] = str(voice_wav.resolve())
            request["seed"] = seed
            if options:
                request["options"] = options

            result = server.run_task(model_ref, request)
            out_paths, out_text = server.decode_task_outputs(result, cache, prefix=task or "task")
            if out_text:
                worker.add_result(gen_data["task_id"], "text", out_text)
            if not out_paths and not out_text:
                raise RuntimeError("audio.cpp returned no audio or text output.")
            if callback is not None:
                callback(1, 0, 0, 1, None)
            return [
                media_files.MediaResult(p, "audio", media_files.audio_info(p)) for p in out_paths
            ]
        finally:
            for temp in temp_wavs:
                temp.unlink(missing_ok=True)
