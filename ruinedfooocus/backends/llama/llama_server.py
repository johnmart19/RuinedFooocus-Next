"""Managed local llama-server with the completion API used by Chat bots."""

import contextlib
import http.client
import json
import os
from pathlib import Path
import secrets
import re
import shlex
import socket
import subprocess
import sys
import threading
import time
import weakref
from concurrent.futures import CancelledError
from urllib.parse import urlsplit

import requests
from ruinedfooocus.backends.llama.llama_installer import (
    server_path,
    runtime_environment,
    canonical_backend,
    CUDA_BACKEND,
    VERSION,
)
from ruinedfooocus.core.child_process import start_process
from ruinedfooocus.core.device_fallback import warn_cpu_fallback
from ruinedfooocus.core.paths import data_path
from ruinedfooocus.backends.llama.runtime_probe import (
    probe_runtime as _probe_runtime,
    RuntimeUnavailable,
    RuntimeVerificationError,
)
from ruinedfooocus.backends.llama.runtime_events import (
    RuntimeLoad,
    file_identity,
    native_request,
    model_header_evidence,
    runtime_identity,
    startup_evidence,
)
from ruinedfooocus.backends.llama.runtime_policy import preferred_backend
from ruinedfooocus.backends.llama.moe_cache import (
    moe_cache_cpu_share_capability,
    public_moe_cache_state,
    warn_unsupported,
)
from ruinedfooocus.features.chat.llama_vision import projector_path


def resolve_runtime(gpu, backend, *, check_cancelled=None, progress_callback=None):
    """Try cached vendor builds, Vulkan, and uncached vendor builds before CPU."""
    system = {"win32": "Windows", "linux": "Linux"}.get(sys.platform, sys.platform)
    automatic = gpu and backend == "Auto"
    if automatic and not os.environ.get("LLAMA_SERVER"):
        from ruinedfooocus.packaging.hardware_inventory import detect_gpus
        from ruinedfooocus.packaging.integrated_gpu import chat_prefers_cpu

        if chat_prefers_cpu(detect_gpus()):
            print(
                "Chat Auto uses the CPU build: it generates faster than Vulkan on this Intel iGPU."
            )
            automatic, gpu = False, False
    preferred = preferred_backend(system, backend, gpu=gpu)
    failures = []
    uncached = []
    callbacks = {}
    if check_cancelled is not None:
        callbacks["check_cancelled"] = check_cancelled
    if progress_callback is not None:
        callbacks["progress_callback"] = progress_callback

    def attempt(choice, acquire, *, executable=None):
        if check_cancelled:
            check_cancelled()
        use_gpu = choice != "CPU"
        try:
            if executable is None:
                executable = server_path(use_gpu, backend=choice, acquire=acquire, **callbacks)
            environment = runtime_environment(use_gpu, backend=choice, acquire=acquire, **callbacks)
        except RuntimeError as error:
            if not automatic:
                raise
            failures.append(f"{choice}: {error}")
            return None
        try:
            label = (
                "CPU"
                if not use_gpu
                else _probe_runtime(
                    executable,
                    environment,
                    None
                    if os.environ.get("LLAMA_SERVER") or choice == "Auto"
                    else choice.split()[0],
                    **callbacks,
                )
            )
        except RuntimeUnavailable as error:
            if not automatic:
                raise
            failures.append(f"{choice}: {error}")
            return None
        if check_cancelled:
            check_cancelled()
        return executable, environment, use_gpu, label

    managed = not os.environ.get("LLAMA_SERVER")
    if managed and (automatic or preferred == "SYCL"):
        from ruinedfooocus.packaging.hardware_inventory import detect_gpus, llama_installed
        from ruinedfooocus.packaging.vendor_admission import xpu_device_family_supported

        gpus = detect_gpus()
        intel = [item for item in gpus if item.get("vendor") == "intel"]
        sycl = any(xpu_device_family_supported(item.get("name", "")) for item in intel)
        # Profiles saved before the hardware filter can still explicitly select SYCL.
        if preferred == "SYCL" and intel and not sycl:
            raise RuntimeUnavailable(
                "SYCL requires Intel Arc or Core Ultra. Choose Auto or Vulkan in Hardware & Runtime."
            )

    if automatic and managed:
        vendors = {item.get("vendor") for item in gpus}
        cached = set(llama_installed())
        alternatives = []
        if "nvidia" in vendors:
            alternatives += [CUDA_BACKEND, "CUDA 12.4" if system == "Windows" else "CUDA 12.8"]
        # SYCL only for Arc / Core Ultra: on an older Iris Xe it crashes listing devices.
        if sycl:
            alternatives += ["SYCL"]
        if "amd" in vendors:
            alternatives += ["ROCm"]
        uncached = [choice for choice in alternatives if choice not in cached]
        for choice in alternatives:
            if choice not in cached:
                continue
            result = attempt(choice, False)
            if result and result[3]:
                reason = "; ".join(failures)
                if reason:
                    print(f"Chat Auto selected {result[3]} after {reason}.")
                return (*result, reason)
            if result:
                failures.append(f"{choice}: no visible GPU")
            else:
                # A cached binary can still lack its SDK/WSL bridge. Give its
                # dependency acquisition one online attempt before CPU fallback.
                uncached.append(choice)
    from ruinedfooocus.backends.llama import llama_update

    if preferred in llama_update.MANAGED_BACKENDS and not os.environ.get("LLAMA_SERVER"):
        if llama_update.automatic_update_enabled():
            llama_update.ensure_latest_build(preferred, **callbacks)
        tag, updated = llama_update.selected_build(preferred, **callbacks)
        if updated is not None:
            try:
                result = attempt(preferred, False, executable=updated)
                if result and result[3]:
                    reason = "; ".join(failures)
                    if reason:
                        print(f"Chat Auto selected {result[3]} after {reason}.")
                    return (*result, reason)
            except RuntimeUnavailable:
                pass
            print(
                f"Chat could not initialize llama.cpp {tag} ({preferred}); using the pinned build."
            )

    first = attempt(preferred, True)
    if first and first[3]:
        reason = "; ".join(failures)
        if reason:
            print(f"Chat Auto selected {first[3]} after {reason}.")
        return (*first, reason)
    if not automatic:
        raise RuntimeError(
            f"llama.cpp has no usable {preferred} GPU; check its driver or select CPU explicitly"
        )
    if first:
        failures.append(f"{preferred}: no visible GPU")
    for choice in uncached:
        result = attempt(choice, True)
        if result and result[3]:
            reason = "; ".join(failures)
            print(f"Chat Auto selected {result[3]} after {reason}.")
            return (*result, reason)
        if result:
            failures.append(f"{choice}: no visible GPU")
    reason = "; ".join(failures)
    if first:
        warn_cpu_fallback("Chat (llama.cpp)", reason)
        return first[0], first[1], False, "CPU", reason
    cpu = attempt("CPU", True)
    if cpu:
        warn_cpu_fallback("Chat (llama.cpp)", reason)
        return (*cpu, reason)
    raise RuntimeError("No verified cached Chat runtime is usable: " + "; ".join(failures))


LOG_RETENTION_SECONDS = 7 * 24 * 3600
# Each running llama-server's log, with its process: Maintenance keeps these.
LIVE_LOGS: dict = {}


def live_logs():
    """The logs a llama-server still writes."""
    for path, process in list(LIVE_LOGS.items()):
        if process.poll() is not None:
            LIVE_LOGS.pop(path, None)
    return set(LIVE_LOGS)


def prune_server_logs(current, now=None):
    """Each load picks a new port, so its log gets a new name. Keep a week of them."""
    live_logs()  # Lets go of the servers that ended, each with a handle of its own.
    expired = (time.time() if now is None else now) - LOG_RETENTION_SECONDS
    for old in Path(current).parent.glob("server-*.log"):
        try:
            if old != Path(current) and old.stat().st_mtime < expired:
                old.unlink()
        except OSError:
            pass  # Still open by a running server, or already gone.


def exit_reason(log_path):
    """A known load failure in llama-server's log, said so a user can act on it."""
    try:
        text = Path(log_path).read_text(encoding="utf-8", errors="replace")[-200_000:]
    except OSError:
        return None
    match = re.search(r"unknown projector type: ([\w.\-]+)", text)
    if match:
        return (
            f"This llama.cpp build can't read the vision projector type {match.group(1)}: "
            "the model needs a newer llama.cpp for pictures. Text chat works without it: "
            "choose No vision projector, or update llama.cpp in Settings > Hardware & Runtime."
        )
    match = re.search(r"unknown model architecture: '?([\w.\-]+)", text)
    if match:
        return (
            f"This llama.cpp build doesn't support the model architecture {match.group(1)} yet; "
            "update llama.cpp in Settings > Hardware & Runtime."
        )
    return None


# Text is read in packets of tokens, each one piece of work for the card. Late in a long
# chat a packet of 512 took it for up to 80 ms: a 60 fps video lost 18% of its frames while
# 107,000 tokens were read, with 256 it lost 0.4% (90 s instead of 64 for all of them).
LONG_CONTEXT = 16384
SMALL_PACKET = 256


def vram_margin_mb(settings, total=None):
    """The graphics memory a chat model leaves free: the user's setting, else enough for a
    smooth desktop on this card. 768 MB was too little on a 24 GB card."""
    chosen = settings.get("llm_vram_margin_mb")
    if chosen is not None:
        return int(chosen)
    if not total or sys.platform != "win32":
        return 768
    from ruinedfooocus.backends.comfy.vram_budget import ceiling_margin

    return max(768, ceiling_margin(int(total)) // 1024**2)


def _print_usage(timings):
    """One console line per request: what the prompt cost (and what the cache saved)."""
    if not isinstance(timings, dict) or "prompt_n" not in timings:
        return
    cached = int(timings.get("cache_n") or 0)
    prompt = int(timings.get("prompt_n") or 0) + cached
    print(
        f"[llama.cpp] Prompt {prompt} tokens ({cached} reused, {prompt - cached} read in "
        f"{(timings.get('prompt_ms') or 0) / 1000:.1f} s), reply "
        f"{int(timings.get('predicted_n') or 0)} tokens at "
        f"{timings.get('predicted_per_second') or 0:.0f}/s"
    )


def without_shader_generator(environment, backend):
    """The engine's environment for the AMD driver on Windows, which does not keep the shaders
    that llama.cpp's Vulkan code generator writes: every start compiled them again. On an
    RX 7900 XTX gpt-oss loads in 7 s without it instead of 10-12, its first answer takes 0.8 s
    instead of 2.6, a vision model's 1 s instead of 7; reading and writing are as fast."""
    from ruinedfooocus.packaging.hardware_inventory import detect_gpus, has_vendor

    name = "GGML_VK_DISABLE_CODEGEN"
    if sys.platform != "win32" or "Vulkan" not in str(backend) or name in environment:
        return environment
    return {**environment, name: "1"} if has_vendor(detect_gpus(), "amd") else environment


@contextlib.contextmanager
def _closed_by_stop(connection, job):
    """Close ``connection`` (a socket) as soon as ``job`` is stopped."""
    if job is None:
        yield
        return
    done = threading.Event()

    def watch():
        while not done.wait(0.1):
            if job.cancelled.is_set():
                with contextlib.suppress(OSError):  # The engine closed it first.
                    connection.shutdown(socket.SHUT_RDWR)
                    # Windows leaves a waiting read asleep until the socket is really gone.
                    socket.close(connection.detach())
                return

    watcher = threading.Thread(target=watch, daemon=True, name="chat-stop")
    watcher.start()
    try:
        yield
    finally:
        done.set()
        watcher.join()


class RefusedRequest(RuntimeError, ValueError):
    """The engine found the request itself wrong (a bad grammar or JSON schema, a chat too
    long for the context): the caller's to change, no fault of the engine."""


def _without_refused_options(endpoint, status, text, data):
    """The request again without what this model's template refused, or None."""
    template_kwargs = data.get("chat_template_kwargs") or {}
    if (
        endpoint == "/v1/chat/completions"
        and status == 400
        and data.get("tools")
        and "tools_in_user_message" not in template_kwargs
        and "Unable to generate parser" in text
        and "Cannot put tools in the first user message" in text
    ):
        # Some Llama templates fail during the parser's empty-history probe.
        # Keep tools enabled, but render their definitions in the system message.
        return {**data, "chat_template_kwargs": {**template_kwargs, "tools_in_user_message": False}}
    if (
        "enable_thinking" in template_kwargs
        and "reasoning_effort" in template_kwargs
        and "Conflicting thinking settings" in text
    ):
        # Templates with both switches (Qwen4) refuse a pair that others read one key
        # of: keep enable_thinking, which they all understand.
        kept = {key: value for key, value in template_kwargs.items() if key != "reasoning_effort"}
        return {**data, "chat_template_kwargs": kept}
    return None


def _flags(arguments):
    """The option names among llama-server arguments ("--ctx-size=4096" is --ctx-size)."""
    return {str(item).partition("=")[0] for item in arguments}


def _without(arguments, part):
    """The arguments without ``part``, a run of them."""
    arguments, size = list(arguments), len(part)
    for at in range(len(arguments) - size + 1):
        if arguments[at : at + size] == list(part):
            return arguments[:at] + arguments[at + size :]
    return arguments


def _after(arguments, flag):
    """The value given to ``flag``, or None."""
    return arguments[arguments.index(flag) + 1] if flag in arguments else None


LOOKUP_TABLE_IN_RAM = "per_layer_token_embd=CPU"  # draft_models.lookup_table_arguments


def _read_ahead(model):
    """Fill the system's file cache with the model while the engine starts."""
    from ruinedfooocus.backends.comfy import file_ahead
    from ruinedfooocus.features.chat import gguf_split
    from ruinedfooocus.features.chat.draft_models import lookup_table_arguments

    model = Path(model)
    parts = gguf_split.part_names(model.name)
    if len(parts) > 1 and lookup_table_arguments(model):
        parts = parts[:1]  # The lookup table's part is read row by row.
    for part in parts:
        file_ahead.start(model.parent / part)


class GameNeedsTheCard(ValueError):
    """Beside a game no model is split: an answer of 19 characters took 81 s."""


def _give_way():
    """Stop loading for a game that started meanwhile and fills the card: both wanted the
    same memory, and 3.7 GB of the model ended up in system RAM within 10 seconds."""
    from ruinedfooocus.app import game_watch, resource_monitor
    from ruinedfooocus.core.translation_manager import localize

    game = game_watch.running()
    if not game:
        return
    vram = resource_monitor.status().get("vram") or {}
    total, free = vram.get("total"), vram.get("free")
    if total and free is not None and free < max(1024**3, total * 0.06):
        raise GameNeedsTheCard(
            localize(
                "{name} started and needs the graphics card, so the chat model was not "
                "loaded. Choose a smaller model or close the game.",
                name=game.removesuffix(".exe"),
            )
        )


class Server:
    drafter = ()  # The arguments that load RF's choice of a drafter beside the model.

    def __init__(
        self,
        model,
        settings,
        gpu=True,
        *,
        model_defaults=(),
        check_cancelled=None,
        load_id=None,
        progress_callback=None,
    ):
        self.load = RuntimeLoad(load_id, progress_callback, check_cancelled)
        extra = shlex.split(settings.get("llama_server_args", ""))
        # Reject malformed values before runtime resolution can probe/acquire.
        moe_cache_cpu_share_capability(settings, arguments=extra)
        if not Path(model).is_file():
            raise FileNotFoundError(f"LLM model not found: {model}")
        self.process = None
        self.session = requests.Session()
        self.session.trust_env = False
        token = secrets.token_urlsafe(32)
        self.session.headers["Authorization"] = "Bearer " + token
        with socket.socket() as socket_:
            socket_.bind(("127.0.0.1", 0))
            port = socket_.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        backend = canonical_backend(settings.get("llama_backend", "Auto"))
        try:
            self.load.emit(phase="resolving_runtime", runtime={"backend": backend})
            executable, environment, gpu, self.backend, self.fallback_reason = resolve_runtime(
                gpu, backend, check_cancelled=self.load.check, progress_callback=self.load.emit
            )
            environment = without_shader_generator(environment, self.backend)
            identity = runtime_identity(
                executable,
                self.backend,
                check_cancelled=self.load.check,
                custom=bool(os.environ.get("LLAMA_SERVER")),
            )
            model_identity = file_identity(model)
            header = model_header_evidence(model, check_cancelled=self.load.check)
        except BaseException:
            self.session.close()
            raise
        try:
            moe_share = moe_cache_cpu_share_capability(
                {**settings, "llm_n_gpu_layers": settings.get("llm_n_gpu_layers", -1)},
                executable,
                gpu=gpu,
                arguments=extra,
                environment=environment,
                model_is_moe=header.get("moe") if header is not None else None,
            )
        except Exception:
            self.session.close()
            raise
        self.moe_cache_cpu_share = public_moe_cache_state(moe_share)
        warn_unsupported(moe_share, executable)
        extra = list(moe_share["extra_arguments"])
        projector = projector_path(settings)
        if projector:
            extra += ["--mmproj", str(projector)]
        # Speculative decoding: the model's MTP head or a drafter shipped for it.
        from ruinedfooocus.features.chat.draft_models import (
            drafter_arguments,
            lookup_table_arguments,
        )

        self.drafter = drafter_arguments(model, gpu=gpu, backend=self.backend, settings=settings)
        extra += self.drafter
        extra += lookup_table_arguments(model)
        if not gpu:
            extra += [
                "--no-mmproj-offload",
                "--device",
                "none",
                "--n-gpu-layers",
                "0",
                "--no-kv-offload",
                "--no-op-offload",
            ]
        layers = int(settings.get("llm_n_gpu_layers", -1)) if gpu else 0
        gpu_layers = "auto" if layers == -1 else "all" if layers < -1 else str(layers)
        predict = settings.get("llm_n_predict", -1)
        existing_flags = _flags((*model_defaults, *extra))
        perf_options = []
        kv_type = str(settings.get("llm_kv_cache_type", "Auto") or "Auto")
        flash_attn = str(settings.get("llm_flash_attn", "Auto") or "Auto")
        if kv_type != "Auto":
            if "LLAMA_ARG_CACHE_TYPE_K" not in environment and not existing_flags.intersection(
                {"--cache-type-k", "-ctk"}
            ):
                perf_options += ["--cache-type-k", kv_type]
            if "LLAMA_ARG_CACHE_TYPE_V" not in environment and not existing_flags.intersection(
                {"--cache-type-v", "-ctv"}
            ):
                perf_options += ["--cache-type-v", kv_type]
            if flash_attn == "Auto" and kv_type != "f16" and gpu:
                flash_attn = "On"
        if (
            flash_attn in ("On", "Off")
            and "LLAMA_ARG_FLASH_ATTN" not in environment
            and not existing_flags.intersection({"--flash-attn", "-fa"})
        ):
            perf_options += ["--flash-attn", flash_attn.lower()]
        batch_size = int(settings.get("llm_batch_size") or 0)
        if (
            batch_size > 0
            and "LLAMA_ARG_BATCH" not in environment
            and not existing_flags.intersection({"--batch-size", "-b"})
        ):
            perf_options += ["--batch-size", str(batch_size)]
        mmap_mode = str(settings.get("llm_mmap", "Auto") or "Auto")
        if (
            mmap_mode in ("Enabled", "Disabled")
            and "LLAMA_ARG_LOAD_MODE" not in environment
            and not existing_flags.intersection({"--mmap", "--no-mmap", "--load-mode", "-lm"})
        ):
            perf_options += ["--load-mode", "mmap" if mmap_mode == "Enabled" else "none"]
        log_options = []
        if identity.get("manifest_verified"):
            if "LLAMA_ARG_LOG_JSONL" not in environment:
                log_options.append("--log-jsonl")
            if "LLAMA_ARG_LOG_VERBOSITY" not in environment and not existing_flags.intersection(
                {"-lv", "--verbosity", "--log-verbosity", "-v", "--verbose", "--log-disable"}
            ):
                # Native model/buffer information uses trace level, not debug.
                log_options += ["--verbosity", "4"]
        jinja_options = [] if "--no-jinja" in existing_flags else ["--jinja"]
        context = int(settings.get("llm_n_ctx", 8192))
        self.cpu_expert_bytes = 0
        if gpu:
            free = self._make_room(model, settings, extra, context or 8192)
            try:
                extra = self._experts_to_cpu(model, settings, extra, context, free)
            except GameNeedsTheCard:
                self.session.close()
                raise
            if (
                mmap_mode == "Auto"
                and identity.get("manifest_verified")
                and "LLAMA_ARG_LOAD_MODE" not in environment
                and not moe_share["arguments"]
                and self._whole_on_card(
                    model, settings, extra, free, lazy_table=identity.get("tag") == VERSION
                )
            ):
                # Read into its buffers instead of mapped: gpt-oss 20B loads in 5.5 s
                # instead of 11.5 (RX 7900 XTX) and leaves no 11 GB of it in RAM.
                perf_options += ["--load-mode", "none"]
        if context == 0:
            context = self._auto_context(model, settings, gpu, extra)
        if (
            gpu
            and context >= LONG_CONTEXT
            and sys.platform == "win32"
            and not self.cpu_expert_bytes  # On the CPU larger packets are much faster.
            and "LLAMA_ARG_UBATCH" not in environment
            and not {"--ubatch-size", "-ub"}.intersection(existing_flags)
        ):
            perf_options += ["--ubatch-size", str(SMALL_PACKET)]
        command = [
            str(executable),
            "--model",
            str(Path(model).resolve()),
            "--ctx-size",
            str(context),
            "--n-predict",
            str(int(-1 if predict is None else predict)),
            "--n-gpu-layers",
            gpu_layers,
            "--parallel",
            "1",
            *jinja_options,
            *log_options,
            *perf_options,
            *moe_share["arguments"],
            *model_defaults,
            *extra,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key",
            token,
            "--no-webui",
        ]
        requested = native_request(
            settings, [*perf_options, *model_defaults, *extra], gpu=gpu, environment=environment
        )
        # Extra arguments follow the defaults, so account for a GPU-layer override.
        layer_flags = re.findall(
            r"(?:--n-gpu-layers|--gpu-layers|-ngl)(?:=|\s+)(\S+)", " ".join(extra)
        )
        if gpu and layer_flags:
            layers = layer_flags[-1]
        self.runtime_label = self.backend
        if str(layers) == "0" and self.backend != "CPU":
            self.runtime_label += "; CPU weights"
        log_path = data_path("cache", "llama.cpp", f"server-{port}.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        prune_server_logs(log_path)
        try:
            # This input-layer rule is reviewed for these exact native sources.
            # Custom binaries/tensor overrides cannot inherit that attribution.
            host_input = (
                header
                if (
                    identity.get("manifest_verified")
                    # The pinned sources keep the input layer on the CPU; review
                    # llama_model::load_tensors again on every pin update.
                    and identity.get("tag") == VERSION
                    and header is not None
                    and header.get("architecture") in ("gpt-oss", "lfm3")
                    and not requested.get("tensor_overrides")
                )
                else None
            )
            self.load.emit(phase="loading_model", runtime=identity)
            self.load.check()
            _read_ahead(model)
            with log_path.open("w", encoding="utf-8") as log:
                self.process, job = start_process(
                    command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                LIVE_LOGS[log_path.resolve()] = self.process
            self._cleanup = weakref.finalize(self, self._stop, self.process, self.session, job)
            deadline = time.monotonic() + 300
            from ruinedfooocus.app import game_watch

            game_before = game_watch.running()
            while time.monotonic() < deadline:
                self.load.check()
                if gpu and game_before is None:
                    _give_way()
                if self.process.poll() is not None:
                    raise RuntimeError(
                        exit_reason(log_path)
                        or f"llama-server exited with code {self.process.returncode}; see {log_path}."
                    )
                try:
                    if self.session.get(self.url + "/health", timeout=2).ok:
                        self.load.check()
                        if model_identity["signature"] != file_identity(model)["signature"]:
                            raise RuntimeVerificationError(
                                "Model changed while loading; retry when its files are stable."
                            )
                        if (
                            identity.get("signature") is not None
                            and identity["signature"] != file_identity(executable)["signature"]
                        ):
                            raise RuntimeVerificationError(
                                "Native runtime changed while loading; retry when its files are stable."
                            )
                        placement = startup_evidence(log_path, host_input=host_input)
                        model_identity.update(
                            quantization=placement["quantization"],
                            architecture=placement["architecture"],
                        )
                        self.moe_cache_cpu_share.update(
                            applied=bool(moe_share["arguments"])
                            or (moe_share["supported"] and moe_share["source"] != "app_setting"),
                            observed=None,
                            active=False,
                            initialized=bool(placement["moe_cache_buffers"]),
                            initialized_buffers=placement["moe_cache_buffers"],
                            host_experts=placement["host_experts"],
                        )
                        if self.moe_cache_cpu_share["applied"]:
                            self.moe_cache_cpu_share["reason"] = (
                                "The share option was passed; full-cache CPU miss execution has not been observed."
                            )
                        if placement["state"] == "full":
                            self.moe_cache_cpu_share.update(
                                active=False,
                                observed=False,
                                reason="Dormant: initialized offloadable weights are on the GPU.",
                            )
                        self.runtime_snapshot = {
                            "load_id": self.load.load_id,
                            "model_identity": model_identity,
                            "runtime_identity": identity,
                            "requested": requested,
                            "effective": {"context": placement["context"], "backend": self.backend},
                            "placement": placement,
                            "moe_cache": self.moe_cache_cpu_share.copy(),
                            "fallback_reason": self.fallback_reason,
                        }
                        if placement["state"] == "mixed":
                            manual = (
                                requested["gpu_layers"] not in ("auto", "-1")
                                or requested.get("cpu_experts")
                                or int(requested.get("cpu_expert_layers", 0)) > 0
                                or requested.get("tensor_overrides")
                            )
                            self.runtime_snapshot["allocation_reason"] = (
                                "Explicit native allocation controls are present."
                                if manual
                                else "Native automatic fit selected mixed placement within the available model/context/compute memory budget."
                                if requested["fit"] not in ("off", "0", "false")
                                else "Mixed placement was observed; automatic fit is disabled."
                            )
                        self.load.emit(phase="ready", result=self.runtime_snapshot)
                        return
                except (requests.ConnectionError, requests.Timeout):
                    pass
                time.sleep(0.2)
            raise TimeoutError(f"llama-server did not finish loading; see {log_path}.")
        except CancelledError:
            self.close()
            self.load.emit(phase="cancelled", message="Model loading was cancelled.")
            raise
        except GameNeedsTheCard as error:
            self.close()
            self.load.emit(phase="failed", message=str(error))
            raise
        except Exception:
            self.close()
            self.load.emit(phase="failed", message="The selected runtime could not load the model.")
            raise
        except BaseException:  # Stop during a load: ComfyUI's interrupt is no Exception.
            self.close()
            self.load.emit(phase="cancelled", message="Model loading was cancelled.")
            raise

    @staticmethod
    def _stop(process, session, job=None):
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        finally:
            if job:
                job.close()
            session.close()

    def close(self):
        if hasattr(self, "_cleanup"):
            self._cleanup()
        else:
            self.session.close()

    def _make_room(self, model, settings, extra, context):
        """Free ComfyUI's cached image models when this chat model would not fit beside
        them. After Chat made an image, Anima's 3.8 GB stayed in VRAM and Qwen4's 19.5
        GB went partly to shared memory (paged to RAM, much slower). They reload with
        the next image job; a running job keeps its models (release refuses)."""
        from ruinedfooocus.backends.llama.context_fit import gpu_weight_bytes, needed_bytes

        try:
            from ruinedfooocus.app import resource_monitor, resource_lifecycle

            vram = resource_monitor.sample().get("vram") or {}
            if vram.get("free") is None:
                return
            from ruinedfooocus.app import game_watch

            extra_room = game_watch.room(vram.get("total"))
            free = vram["free"] + vram.get("rf_by_role", {}).get("chat", 0) - extra_room
            kv_type = settings.get("llm_kv_cache_type", "Auto")
            need = needed_bytes(
                model,
                gpu_weight_bytes(
                    model, (_after(extra, "--mmproj"), _after(extra, "--model-draft"))
                ),
                context,
                "f16" if kv_type == "Auto" else kv_type,
                vram_margin_mb(settings, vram.get("total")),
            )
            if free >= need:
                return free
            if resource_lifecycle._release_image_models():
                print(
                    f"Chat: freed ComfyUI's image models for the chat model "
                    f"({need / 1024**3:.1f} GiB needed, {free / 1024**3:.1f} GiB was free)"
                )
                vram = resource_monitor.sample().get("vram") or {}
                if vram.get("free") is not None:
                    free = vram["free"] + vram.get("rf_by_role", {}).get("chat", 0) - extra_room
            return free
        except Exception as error:  # Never block a load on the estimate.
            print(f"Chat: could not check free VRAM ({type(error).__name__}: {error})")
            return None

    def _whole_on_card(self, model, settings, extra, free, lazy_table=False) -> bool:
        """Whether every weight goes to the card. A part that stays in RAM is better left
        to the mapped file, which the system can drop and read again."""
        from ruinedfooocus.backends.llama.context_fit import gpu_weight_bytes

        extra = list(extra)
        for at, item in enumerate(extra[:-1]):
            # Qwen4's lookup table: this build reads its rows from the file either way.
            if item == "-ot" and extra[at + 1] == LOOKUP_TABLE_IN_RAM and lazy_table:
                del extra[at : at + 2]
                break
        placing = ("-ngl", "--n-gpu-layers", "--gpu-layers", "-ot", "--override-tensor")
        placing += ("-ncmoe", "--n-cpu-moe", "-cmoe", "--cpu-moe", "--moe-cache")
        loading = ("--mmap", "--no-mmap", "--load-mode", "-lm", "--mlock")
        if (
            free is None
            or self.cpu_expert_bytes
            or int(settings.get("llm_n_gpu_layers", -1)) != -1
            or any(flag.startswith((*placing, *loading)) for flag in _flags(extra))
        ):
            return False
        try:
            return gpu_weight_bytes(model, (None, None)) < free
        except Exception:  # Unknown size: the engine's own way.
            return False

    def _experts_to_cpu(self, model, settings, extra, context, free):
        """When the model still does not fit the free VRAM, keep the experts of its
        first layers in RAM (--n-cpu-moe). On Windows the driver would otherwise page
        part of the model to shared memory, which is far slower. Other programs (a game,
        a browser) or RF's own image models in use can leave less VRAM than the model
        needs. Never with the user's own GPU-layer or MoE options. Experts in RAM cost speed
        (one layer's halved Qwen4's tokens per second), so only what the model needs at the
        smallest Auto context with half the VRAM margin moves; a smaller shortfall shrinks
        the Auto context instead. A drafter only adds speed, less than what a model partly
        in RAM loses: it is left out first."""
        from ruinedfooocus.app import game_watch
        from ruinedfooocus.core.translation_manager import localize
        from ruinedfooocus.backends.llama.context_fit import (
            MIN_CONTEXT,
            cpu_expert_layers,
            gpu_weight_bytes,
            needed_bytes,
        )

        own = {"--n-cpu-moe", "-ncmoe", "--cpu-moe", "-cmoe"}
        own |= {"-ngl", "--gpu-layers", "--n-gpu-layers"}
        # RF's own -ot keeps a lookup table in RAM; one naming experts is the user's.
        if free is None or own & _flags(extra) or any("exps" in str(a) for a in extra):
            return extra
        if int(settings.get("llm_n_gpu_layers", -1)) != -1:
            return extra

        kv_type = settings.get("llm_kv_cache_type", "Auto")

        def needed():
            return needed_bytes(
                model,
                gpu_weight_bytes(
                    model, (_after(extra, "--mmproj"), _after(extra, "--model-draft"))
                ),
                context or MIN_CONTEXT,
                "f16" if kv_type == "Auto" else kv_type,
                vram_margin_mb(settings) // 2,
            )

        try:
            need = needed()
            if need > free and _after(self.drafter, "--model-draft"):
                extra = _without(extra, self.drafter)
                print(
                    f"Chat: loading without the drafter, which does not fit beside the model "
                    f"({need / 1024**3:.1f} GiB needed, {free / 1024**3:.1f} GiB free)"
                )
                need = needed()
            game = game_watch.running()
            if game and need > free:
                raise GameNeedsTheCard(
                    localize(
                        "{name} is running and leaves {free} GB of the graphics card, but this "
                        "model needs {need} GB. Choose a smaller model or close the game.",
                        name=game.removesuffix(".exe"),
                        free=f"{max(0, free) / 1024**3:.1f}",
                        need=f"{need / 1024**3:.1f}",
                    )
                )
            layers, moved = cpu_expert_layers(model, need - free)
        except GameNeedsTheCard:
            raise
        except Exception as error:
            print(f"Chat: could not size expert offload ({type(error).__name__}: {error})")
            return extra
        if not layers:
            return extra
        self.cpu_expert_bytes = moved
        print(
            f"Chat: keeping the experts of the first {layers} layers in RAM "
            f"({moved / 1024**3:.1f} GiB) so the model fits the free VRAM "
            f"({need / 1024**3:.1f} GiB needed, {free / 1024**3:.1f} GiB free)"
        )
        return [*extra, "--n-cpu-moe", str(layers)]

    @staticmethod
    def _image_room():
        """(VRAM to leave for one of Chat's image jobs, the context to keep)."""
        try:
            from ruinedfooocus.app.api_runtime import image_room

            return image_room()
        except Exception as error:
            print(f"Chat context: no room kept for images ({type(error).__name__}: {error})")
            return 0, 0

    @staticmethod
    def _voice_room():
        """VRAM to leave for the voice models (both, or one) while a conversation is on."""
        try:
            from ruinedfooocus.features.chat.voice import room_bytes

            return room_bytes()
        except Exception as error:
            print(f"Chat context: no room kept for voice ({type(error).__name__}: {error})")
            return ()

    def _auto_context(self, model, settings, gpu, extra):
        """Context window 0 is Auto: the largest that fits the free VRAM (context_fit),
        never llama.cpp's -c 0, which asks for the whole trained context (1M tokens)."""
        from ruinedfooocus.backends.llama.context_fit import (
            MIN_CONTEXT,
            auto_context,
            gpu_weight_bytes,
        )

        if not gpu:
            # RAM holds the cache on CPU: a generous but bounded window.
            context, facts = 32768, {"reason": "CPU"}
        else:
            from ruinedfooocus.app import resource_monitor

            try:
                vram = resource_monitor.sample().get("vram") or {}
                # This model replaces the chat model loaded now: its memory frees.
                free = vram.get("free")
                free = None if free is None else free + vram.get("rf_by_role", {}).get("chat", 0)
            except Exception:
                vram, free = {}, None
            kv_type = settings.get("llm_kv_cache_type", "Auto")
            image_bytes, keep_context = self._image_room()
            context, facts = auto_context(
                model,
                free_bytes=free,
                weight_bytes=gpu_weight_bytes(
                    model, (_after(extra, "--mmproj"), _after(extra, "--model-draft"))
                )
                - getattr(self, "cpu_expert_bytes", 0),
                kv_type="f16" if kv_type == "Auto" else kv_type,
                margin_mb=vram_margin_mb(settings, vram.get("total")),
                image_bytes=image_bytes,
                keep_context=keep_context,
                voice_bytes=self._voice_room(),
            )
            context = context or 8192
        self.auto_context = {"context": context, **facts}
        print(f"Chat context: Auto, {context} tokens {facts}")
        return max(MIN_CONTEXT, context)

    def _request(self, endpoint, data, callback=None):
        """One request to the engine. Stop closes the connection, which ends the engine's
        work as well: while it reads a long chat (over a minute) no reply comes that could
        be checked for a Stop."""
        from ruinedfooocus.app.resource_lifecycle import current_job

        address = urlsplit(self.url)
        connection = http.client.HTTPConnection(address.hostname, address.port, timeout=10)
        try:
            connection.connect()
            connection.sock.settimeout(600)
            with _closed_by_stop(connection.sock, current_job()):
                connection.request(
                    "POST",
                    endpoint,
                    json.dumps(data).encode("utf-8"),
                    {
                        "Content-Type": "application/json",
                        "Authorization": self.session.headers["Authorization"],
                    },
                )
                response = connection.getresponse()
                if response.status == 200:
                    return self._read_reply(response, callback)
                status, text = response.status, response.read().decode("utf-8", "replace")
        except (OSError, http.client.HTTPException) as error:
            if (job := current_job()) is not None:
                job.check()
            raise RuntimeError(
                f"llama-server ended the connection ({type(error).__name__}: {error})"
            ) from error
        finally:
            connection.close()
        retry = _without_refused_options(endpoint, status, text, data)
        if retry is not None:
            return self._request(endpoint, retry, callback)
        problem = RefusedRequest if status == 400 else RuntimeError
        raise problem(f"llama-server: {status}: {text[:1000]}")

    @staticmethod
    def _read_reply(response, callback):
        if callback is None:
            result = json.loads(response.read())
            _print_usage(result.get("timings"))
            return result
        while line := response.readline():
            if not line.startswith(b"data: "):
                continue
            payload = line[6:].strip()
            if payload == b"[DONE]":
                return None
            chunk = json.loads(payload)
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            choices = chunk.get("choices")
            if choices and choices[0].get("finish_reason"):
                _print_usage(chunk.get("timings"))
            callback(chunk)
        raise http.client.IncompleteRead(b"")  # Closed in the middle of the reply.

    def handle_chat_completions(self, data, callback=None):
        return self._request("/v1/chat/completions", data, callback)

    def count_tokens(self, text):
        """Tokens ``text`` takes in this model (llama-server's own tokenizer)."""
        response = self.session.post(
            self.url + "/tokenize", json={"content": str(text)}, timeout=(5, 30)
        )
        response.raise_for_status()
        return len(response.json().get("tokens") or ())
