"""Create's audio.cpp pipeline: text to speech with an installed audio.cpp model."""

import uuid
from pathlib import Path

# The job field naming the audio.cpp package Create runs, and its option group.
MODEL_KEY = "audiocpp_model"
PREFIX = "audiocpp:"


def model_id(name) -> str | None:
    """The package id of a Create model value such as ``audiocpp:kokoro_82m_q8_0``."""
    name = str(name or "")
    return name.removeprefix(PREFIX) if name.startswith(PREFIX) else None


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
        from ruinedfooocus.backends.audiocpp import server
        from ruinedfooocus.core import media_files

        try:
            # audio.cpp holds its own VRAM: free ComfyUI's models first.
            import comfy.model_management

            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
        except ImportError:
            pass
        package = gen_data[MODEL_KEY]
        worker.add_result(gen_data["task_id"], "preview", (-1, "Speaking with audio.cpp ...", None))
        options = dict((gen_data.get("comfy_template_options") or {}).get("audiocpp") or {})
        options = {key: value for key, value in options.items() if value not in (None, "")}
        seed = gen_data.get("seed")
        if seed is None or int(seed) < 0:
            import random

            seed = random.randint(0, 2**31)
        gen_data["seed"] = int(seed)
        wav = server.speech(package, str(gen_data.get("prompt") or ""), options=options, seed=seed)
        cache = Path(shared.path_manager.model_paths["cache_path"]) / "audio.cpp"
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"speech-{uuid.uuid4().hex}.wav"
        path.write_bytes(wav)
        gen_data["image_engine"] = "audio.cpp"
        if callback is not None:
            callback(1, 0, 0, 1, None)
        return [media_files.MediaResult(path, "audio", media_files.audio_info(path))]
