"""Execute a ComfyUI prompt with ComfyUI's own executor inside RF's process.

The executor keeps its node cache between runs, so repeated generations with the
same model reuse loaded weights exactly as ComfyUI does. Progress, cancellation and
image outputs are adapted to RF's callers; ComfyUI itself is not modified.
"""

import asyncio
import functools
import logging
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import uuid


def safetensors_damaged(path) -> bool:
    """A safetensors file whose header is unreadable, whose tensors run past its end,
    or whose last MiB is all zeros (data lost from the write cache in a crash)."""
    import json
    import struct

    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            head = handle.read(8)
            if len(head) < 8:
                return True
            length = struct.unpack("<Q", head)[0]
            if length <= 1 or 8 + length > size or length > 100 * 1024 * 1024:
                return True
            header = json.loads(handle.read(length).decode("utf-8"))
            ends = [
                entry["data_offsets"][1]
                for key, entry in header.items()
                if key != "__metadata__" and isinstance(entry, dict) and entry.get("data_offsets")
            ]
            if ends and 8 + length + max(ends) > size:
                return True
            tail = min(1024 * 1024, size - 8 - length)
            handle.seek(size - tail)
            return tail > 4096 and not any(handle.read(tail))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return True


def installed_model_files(prompt) -> dict[Path, str]:
    """The model files a prompt names that are installed, each with its name there."""
    try:
        import folder_paths
    except ImportError:
        return {}
    names = {
        value
        for node in (prompt or {}).values()
        for value in (node.get("inputs") or {}).values()
        if isinstance(value, str) and value.lower().endswith((".safetensors", ".sft", ".gguf"))
    }
    found = {}
    for name in sorted(names):
        for folder in list(getattr(folder_paths, "folder_names_and_paths", {})):
            try:
                full = folder_paths.get_full_path(folder, name)
            except Exception:
                full = None
            if full:
                found[Path(full)] = name
                break
    return found


def damaged_model_files(prompt) -> list[str]:
    """Names of the .safetensors files a failed prompt used that look damaged."""
    return [
        name
        for path, name in installed_model_files(prompt).items()
        if path.suffix.lower() != ".gguf" and safetensors_damaged(path)
    ]


class WorkflowError(RuntimeError):
    """The prompt failed validation or execution; the message is readable."""

    readable = True  # Shown as it is (core/task_errors.py).

    def __init__(self, message, node_type=None):
        super().__init__(message)
        self.node_type = node_type  # The class of the node that failed, when one did.


class _RouteTable:
    """No-op fallback when aiohttp is unavailable in minimal test environments."""

    def _decorator(self, *_args, **_kwargs):
        return lambda handler: handler

    get = post = put = delete = patch = head = options = route = static = view = _decorator


def _make_route_table():
    try:
        from aiohttp import web

        return web.RouteTableDef()
    except Exception:
        return _RouteTable()


class _Server:
    """The part of ComfyUI's PromptServer the executor uses."""

    def __init__(self):
        self._node_replace_manager = None
        self.client_id = None
        self.last_node_id = None
        self.last_prompt_id = None
        self.events = None
        self.asset_manager = SimpleNamespace(enabled=False)
        # Nodes before which every loaded model is freed (see ``run``), and the prompt
        # they belong to.
        self.free_before = frozenset()

    @functools.cached_property
    def routes(self):
        """Only ComfyUI's extensions add to it; made for them, since aiohttp loads slowly."""
        return _make_route_table()

    @property
    def node_replace_manager(self):
        """ComfyUI's registry of retired node ids and the nodes that replace them."""
        if self._node_replace_manager is None:
            from app.node_replace_manager import NodeReplaceManager

            self._node_replace_manager = NodeReplaceManager()
        return self._node_replace_manager

    def queue_updated(self):
        pass

    def send_sync(self, event, data, sid=None):
        if event == "executing" and isinstance(data, dict) and data.get("node") in self.free_before:
            import comfy.model_management

            comfy.model_management.unload_all_models()
            comfy.model_management.soft_empty_cache()
        if self.events is not None:
            self.events(event, data)

    def send_progress_text(self, text, node_id, sid=None):
        """Nodes report status text (GetImageSize, text generation); RF shows none."""


def _install_server():
    """Nodes call ``PromptServer.instance`` directly; without ComfyUI's web server RF's
    stand-in takes that place."""
    import server

    if getattr(server.PromptServer, "instance", None) is None:
        server.PromptServer.instance = _server


_lock = threading.Lock()
_executor = None
_server = _Server()
_nodes_ready = threading.Event()


def nodes_ready() -> bool:
    """Whether ComfyUI's nodes are loaded: from then on a workflow that fails stays so."""
    return _nodes_ready.is_set()


def ensure_builtin_nodes():
    """Register all of ComfyUI's built-in nodes once (RF imports only some itself)."""
    if _nodes_ready.is_set():
        return
    with _lock:
        if _nodes_ready.is_set():
            return
        import inspect
        import os

        import nodes
        import torch

        if torch.version.hip:
            from ruinedfooocus.backends.comfy import fast_attention, file_ahead
            from ruinedfooocus.backends.comfy.comfy_compat import (
                keep_weights_in_ram,
                slice_large_layers,
            )

            slice_large_layers()
            keep_weights_in_ram()
            fast_attention.install()
            file_ahead.install()

        # ComfyUI's loader imports comfy_config from beside nodes.py; without that
        # folder on the path every extension logs a pyproject.toml warning.
        root = os.path.dirname(os.path.abspath(nodes.__file__))
        if root not in sys.path:
            sys.path.append(root)
        # Extensions register with PromptServer.instance while loading.
        _install_server()
        result = nodes.init_builtin_extra_nodes()
        if inspect.isawaitable(result):
            asyncio.run(result)
        from ruinedfooocus.backends.comfy import captions, rf_nodes, schedules, uv_raster

        captions.install(nodes.NODE_CLASS_MAPPINGS)
        uv_raster.install()
        schedules.ksampler()
        rf_nodes.register(nodes)
        rf_nodes.register_gguf(nodes)
        _nodes_ready.set()


def _get_executor():
    global _executor
    if _executor is None:
        import execution

        _install_server()

        _executor = execution.PromptExecutor(
            _server,
            cache_type=execution.CacheType.CLASSIC,
            cache_args={"lru": 0, "ram": 0.0, "ram_inactive": 0.0},
        )
    return _executor


def release():
    """Drop cached node outputs and unload models (another kind of job needs the memory)."""
    import comfy.model_management

    with _lock:
        if _executor is not None:
            _executor.reset()
        comfy.model_management.unload_all_models()
        comfy.model_management.soft_empty_cache()


def _saved(result, outputs):
    """What the ``outputs`` nodes reported: ComfyUI's save nodes put images and videos under
    "images", audio under "audio" and 3D models under "3d"."""
    if not getattr(result, "success", False):
        return
    for node_id in outputs:
        saved = result.history_result.get("outputs", {}).get(node_id, {}) or {}
        for item in (*saved.get("images", []), *saved.get("audio", []), *saved.get("3d", [])):
            if isinstance(item, dict) and "filename" in item:
                yield item


def _clear_previews(folder, wanted):
    """Delete the pictures a graph's preview nodes wrote: nobody looks at them in RF."""
    for file in Path(folder).rglob("*"):
        if file.is_file() and file.name not in wanted:
            try:
                file.unlink()
            except OSError:  # Still open: the next run or start takes it.
                continue


def validation_errors(prompt, outputs):
    """Readable validation problems; an empty list means the prompt can run."""
    import execution
    import nodes
    from ruinedfooocus.backends.comfy import workflow_templates

    workflow_templates.complete(prompt, nodes.NODE_CLASS_MAPPINGS)
    valid, error, _good, node_errors = asyncio.run(
        execution.validate_prompt(str(uuid.uuid4()), prompt, list(outputs))
    )
    if valid:
        return []
    problems = []
    for node_id, detail in (node_errors or {}).items():
        kind = detail.get("class_type", "?")
        for item in detail.get("errors", []):
            problems.append(
                f"{kind} ({node_id}): {item.get('message')} {item.get('details', '')}".strip()
            )
    if not problems and error:
        problems.append(f"{error.get('message', '')} {error.get('details', '')}".strip())
    return problems


def _running_node(node_id=None):
    if node_id is None:
        from comfy_execution.utils import get_executing_context

        context = get_executing_context()
        node_id = context.node_id if context is not None else None
    return str(node_id)


def writes_text(prompt, node_id=None):
    """Whether the node reporting progress only produces text (a caption or prompt
    written by a language model), so its count is tokens against a length limit,
    not sampling steps."""
    class_type = str(prompt.get(_running_node(node_id), {}).get("class_type") or "")
    if class_type.startswith("TextGenerate"):  # Its newer version also hands on its state.
        return True
    import nodes

    node = nodes.NODE_CLASS_MAPPINGS.get(class_type)
    try:
        types = tuple(getattr(node, "RETURN_TYPES", None) or ())
    except Exception:
        return False
    return bool(types) and all(kind == "STRING" for kind in types)


# With less of the card than this left to a run, its text encoders go before it samples.
ROOM_FOR_ENCODERS = 0.5


def _encoder_choice():
    try:
        import ruinedfooocus.app.state as shared

        return shared.settings.default_settings.get("image_text_encoder_residency") or "Auto"
    except Exception:  # Without the app (a test, a tool).
        return "Auto"


def _clear_encoders(management):
    """Take the text encoders off the card before sampling starts.

    ComfyUI pushes them out piece by piece while the image model fills the card. On Windows
    the AMD driver then sometimes parks data every step needs in system RAM, with gigabytes
    of the card free: 18 s per step instead of 2, and the whole desktop froze for up to half
    a second at a time. The setting "Text encoder after encoding" can keep them, or always
    take them off."""
    choice = _encoder_choice()
    if choice == "Keep on GPU":
        return False
    models = [m for m in management.current_loaded_models if m.model is not None]
    encoders = [m for m in models if hasattr(m.model.model, "encode_token_weights")]
    if not encoders:
        return False
    device = management.get_torch_device()
    total = management.get_total_memory(device)
    free = management.get_free_memory(device) - management.extra_reserved_memory()
    if choice == "Auto" and total and free / total > ROOM_FOR_ENCODERS:
        return False
    management.free_memory(1e30, device, keep_loaded=[m for m in models if m not in encoders])
    management.soft_empty_cache()
    return True


def _return_memory(management):
    """Give memory a run no longer uses back to the card, as ComfyUI's own server does
    after each prompt. Without it FLUX.2 Klein's picture cache stayed with PyTorch, and from
    the third edit in a row the driver paged into system RAM: 18 s per step instead of 2."""
    import gc

    gc.collect()
    try:
        management.soft_empty_cache()
    except Exception as error:  # Never fail a finished run over its cleanup.
        logging.debug("GPU memory was not returned: %s", error)


def _synchronize(management):
    try:
        device = management.get_torch_device()
        import torch

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device.type == "xpu" and hasattr(torch, "xpu"):
            torch.xpu.synchronize(device)
    except Exception:  # Progress is approximate rather than failing the run.
        pass


def run(
    prompt,
    outputs,
    *,
    progress=None,
    check_cancelled=None,
    free_before=(),
    openvino=None,
    stage=None,
):
    """Run ``prompt`` and return the files (images, videos, audio, 3D models) its
    ``outputs`` nodes wrote.

    ``progress(step, total, preview, text)`` receives sampler progress, ComfyUI's step
    preview image (or None) and whether a text-writing node (a magic prompt) sent it; ``check_cancelled()`` returning True interrupts the run,
    which then raises ``WorkflowError``. Images are written to RF's cache, not to
    ComfyUI's output folder. Every loaded model is freed when a node in
    ``free_before`` starts (a video decode: see ``comfy_templates.free_before``).
    ``openvino`` (default: the OpenVINO image backend chosen in Hardware & Runtime)
    compiles every sampled model for an Intel GPU, retrying on CPU if that fails.
    ``stage(words, sampler, samplers)`` hears each node as it starts: what it does
    (``stage_labels.describe``) and, for a sampler, its number among the graph's
    samplers (0 for other nodes), so several samplers share one progress bar.
    """
    import comfy.model_management
    import comfy.utils
    import folder_paths

    from ruinedfooocus.backends.comfy import captions, stage_labels
    from ruinedfooocus.backends.comfy.model_paths import use_rf_folders

    ensure_builtin_nodes()
    # As ComfyUI's server does: retired node ids become their replacements first.
    _server.node_replace_manager.apply_replacements(prompt)
    if sys.platform == "win32" and comfy.model_management.is_amd():
        from ruinedfooocus.backends.comfy.rf_nodes import bound_video_vae

        bound_video_vae(prompt)
    # RF removes the files it reads. A unique prefix makes the save nodes run again
    # when everything else comes from ComfyUI's cache (the same request twice).
    run_id = uuid.uuid4().hex[:12]
    for node_id in outputs:
        inputs = prompt.get(node_id, {}).get("inputs", {})
        if "filename_prefix" in inputs:
            inputs["filename_prefix"] = f"rf-{run_id}"
    problems = validation_errors(prompt, outputs)
    if problems:
        raise WorkflowError("; ".join(problems[:5]))
    accelerated = None
    if openvino is None:
        from ruinedfooocus.app.arguments import args

        openvino = getattr(args, "openvino_image", False)
    if openvino:
        from ruinedfooocus.backends.comfy import openvino_image

        # Automatic on an Intel iGPU ("auto") accelerates only the saved Anima denoiser.
        accelerated = openvino_image.accelerated_prompt(prompt, general=openvino != "auto")

    def hook(value, total, preview=None, node_id=None):
        if check_cancelled is not None and check_cancelled():
            comfy.model_management.interrupt_current_processing(True)
        if progress is not None:
            # The GPU runs queued work behind the Python thread: without waiting, the
            # bar reaches the last step at once (at a made-up speed) and then sits
            # while the GPU catches up. One wait per step keeps steps and speed real.
            kind = str(prompt.get(_running_node(node_id), {}).get("class_type") or "")
            if share := stage_labels.song_tokens(kind):
                # Thousands of tokens, 70 a second: waiting for each made songs slower.
                if value % 16 and value < total:
                    return
                progress(value * share, total * share, None, False)
                return
            _synchronize(comfy.model_management)
            image = preview[1] if isinstance(preview, tuple) and len(preview) > 1 else None
            progress(value, total, image, writes_text(prompt, node_id))
            # Stop, or a run that slipped into system RAM: not one more step of it.
            if check_cancelled is not None and check_cancelled():
                comfy.model_management.interrupt_current_processing(True)

    with _lock:
        folder = use_rf_folders()
        from ruinedfooocus.backends.comfy import pacing, vram_budget

        # Other applications' VRAM, measured now and while it runs: ComfyUI keeps out of it
        # instead of the driver paging the overflow into shared system RAM.
        watch = vram_budget.Watch()
        executor = _get_executor()
        captions.writer(prompt)
        previous = comfy.utils.PROGRESS_BAR_HOOK
        comfy.utils.set_progress_bar_global_hook(hook)
        previous_events = _server.events
        if stage is not None:
            samplers = [
                node_id
                for node_id, node in prompt.items()
                if stage_labels.is_sampler(str(node.get("class_type", "")))
            ]

            started = []

            def on_event(event, data, forward=previous_events):
                if event == "executing" and isinstance(data, dict) and data.get("node"):
                    node_id = str(data["node"])
                    kind = str(prompt.get(node_id, {}).get("class_type", ""))
                    # Samplers are numbered in the order they run, not graph order.
                    if node_id in samplers and node_id not in started:
                        started.append(node_id)
                        try:
                            _clear_encoders(comfy.model_management)
                        except Exception as error:  # Sampling makes its own room.
                            logging.debug("Text encoders were not unloaded: %s", error)
                    number = started.index(node_id) + 1 if node_id in samplers else 0
                    if not number and stage_labels.is_quiet(kind):
                        if forward is not None:
                            forward(event, data)
                        return
                    try:
                        stage(stage_labels.describe(kind), number, len(samplers))
                    except Exception:  # The bar's text never stops a run.
                        pass
                if forward is not None:
                    forward(event, data)

            _server.events = on_event
        paced = None
        try:
            watch.__enter__()
            paced = pacing.start()
            # A client id makes the executor announce each node it starts.
            _server.free_before = frozenset(str(node) for node in free_before)
            extra = {"client_id": "rf"} if free_before or stage is not None else {}
            graph = accelerated[0] if accelerated else prompt
            result = executor.execute(graph, str(uuid.uuid4()), extra, list(outputs))
            if (
                accelerated
                and openvino_image.retry_on_cpu(result, accelerated[1])
                and not (check_cancelled and check_cancelled())
            ):
                if openvino_image.cpu_retry_fits(accelerated[0]):
                    openvino_image.LOGGER.warning(
                        "OpenVINO image execution failed. Retrying on CPU."
                    )
                    comfy.model_management.interrupt_current_processing(False)
                    result = executor.execute(prompt, str(uuid.uuid4()), extra, list(outputs))
                else:
                    openvino_image.LOGGER.warning(
                        "OpenVINO image execution failed; too little free RAM to redo it on CPU."
                    )
        finally:
            if paced is not None:
                paced.remove()
            watch.__exit__()
            _server.free_before = frozenset()
            _server.events = previous_events
            comfy.utils.set_progress_bar_global_hook(previous)
            comfy.model_management.interrupt_current_processing(False)
            _return_memory(comfy.model_management)
        _clear_previews(
            folder_paths.get_temp_directory(),
            {item["filename"] for item in _saved(result, outputs)},
        )
    if not getattr(result, "success", False):
        for unfinished in folder.glob(f"rf-{run_id}*"):  # Nobody reads what it wrote so far.
            unfinished.unlink(missing_ok=True)
        messages = [
            data.get("exception_message") or data.get("message") or event
            for event, data in getattr(result, "status_messages", [])
            if event in ("execution_error", "execution_interrupted")
        ]
        message = messages[0] if messages else "ComfyUI execution failed"
        failed = [
            data.get("node_type")
            for event, data in getattr(result, "status_messages", [])
            if event == "execution_error"
        ]
        damaged = damaged_model_files(prompt)
        if damaged:
            from ruinedfooocus.core.translation_manager import localize

            text = localize(
                "A model file is incomplete or damaged, often from a power cut or an interrupted "
                "download. Delete it, then download it again."
            )
            message = f"{text}\n{', '.join(damaged)}\n{message}"
        raise WorkflowError(message, failed[0] if failed else None)
    files = []
    for item in _saved(result, outputs):
        directory = folder_paths.get_directory_by_type(item.get("type", "output"))
        files.append(Path(directory) / item.get("subfolder", "") / item["filename"])
    return files
