"""Compatibility with the pinned ComfyUI backend."""

import atexit
import os
import platform
import logging
import math
import subprocess
import sys
import json
import functools
from functools import lru_cache
import threading

from ruinedfooocus.core.device_fallback import warn_cpu_fallback


_runtime_platform = None
_aimdo_log_detach_registered = False


def _preload_wsl_rocm_dxg():
    """Preload wheel-owned librocdxg.so.1 on WSL before ROCm/Torch initializes.

    ROCm 10.2 wheels bundle _rocm_sdk_core/lib/librocdxg.so.1 without an
    unversioned librocdxg.so symlink. On WSL hosts with an older system
    /opt/rocm/lib/librocdxg.so (e.g. ROCm 10.0), dlopen("librocdxg.so") can
    resolve the older library and fail with missing hsaKmt* symbols unless the
    wheel's librocdxg.so.1 is preloaded with RTLD_GLOBAL first.
    """
    from pathlib import Path
    import ctypes
    import sysconfig
    from ruinedfooocus.packaging.hardware_inventory import is_wsl

    if not is_wsl():
        return
    for key in ("platlib", "purelib"):
        root = sysconfig.get_path(key)
        if not root:
            continue
        candidate = Path(root) / "_rocm_sdk_core" / "lib" / "librocdxg.so.1"
        if candidate.is_file():
            # rocprofiler-sdk opens the unversioned name itself; without it every
            # start logged that no GPU agents could be enumerated.
            unversioned = candidate.with_name("librocdxg.so")
            if not unversioned.exists():
                try:
                    unversioned.symlink_to(candidate.name)
                except OSError:
                    pass
            try:
                ctypes.CDLL(str(candidate), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass
            return


def initialize_backend(launch_args):
    """Configure once before metadata scanning can import backend/GPU modules."""
    global _runtime_platform
    if _runtime_platform is not None:
        return _runtime_platform
    os_platform = platform.system()
    if launch_args.cpu:
        torch_platform = "cpu"
    else:
        import torchruntime
        from ruinedfooocus.packaging.runtime_support import (
            inspect_installed_rocm,
            inspect_installed_cuda,
            select_torch_platform,
        )

        torch_platform = select_torch_platform(
            torchruntime,
            inspect_installed_rocm(os_platform),
            inspect_installed_cuda(os_platform),
        )
        if torch_platform == "cpu":
            warn_cpu_fallback(
                "ComfyUI image processing", "no compatible PyTorch GPU backend was detected"
            )
    if torch_platform.startswith("rocm"):
        # AIMDO reserves a large virtual address space; match native startup
        # before Torch or the controller loads the ROCm runtime.
        os.environ["OCL_SET_SVM_SIZE"] = "4194304"
        _preload_wsl_rocm_dxg()
    configure_rocm_blas(torch_platform, os_platform)
    import comfy.cli_args

    from ruinedfooocus.backends.comfy.image_compute import finalize_compute

    finalize_compute(launch_args, cpu=torch_platform == "cpu")
    configure_comfy_runtime(launch_args, comfy.cli_args.args)
    if torch_platform == "cpu":
        comfy.cli_args.args.cpu = True
    configure_torch_allocator(torch_platform, os_platform, launch_args, native=True)
    if reason := unavailable_accelerator(torch_platform):
        warn_cpu_fallback("ComfyUI image processing", reason)
        torch_platform = "cpu"
        finalize_compute(launch_args, cpu=True)
        configure_comfy_runtime(launch_args, comfy.cli_args.args)
    configure_torch_compatibility()
    if torch_platform == "cpu":
        from ruinedfooocus.backends.comfy.cpu_startup import initialize_cpu_model_management

        initialize_cpu_model_management()
    initialize_comfy_memory()
    # Only now: imported before the memory controller starts, ComfyUI's module keeps an
    # empty controller and every job fails.
    import comfy.model_management

    guard_loaded_models(comfy.model_management)
    comfy.model_management.cuda_version_warning()
    _runtime_platform = (torch_platform, os_platform)
    return _runtime_platform


def unavailable_accelerator(torch_platform):
    """Check the installed backend after applying the launcher's device masks."""
    if torch_platform.startswith(("cu", "rocm")):
        import torch

        native = torch.version.hip if torch_platform.startswith("rocm") else torch.version.cuda
        if not native:
            return f"the installed PyTorch build does not provide {torch_platform}"
        if not torch.cuda.is_available():
            return f"the installed {torch_platform} runtime reports no visible GPU"
    elif torch_platform in ("xpu", "mps"):
        import torch

        runtime = getattr(torch, "xpu", None) if torch_platform == "xpu" else torch.backends.mps
        if runtime is None or not runtime.is_available():
            return f"the installed {torch_platform} runtime reports no visible GPU"
    return None


VISIBILITY_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
    "ASCEND_RT_VISIBLE_DEVICES",
    "ONEAPI_DEVICE_SELECTOR",
    "ZE_AFFINITY_MASK",
    "GGML_VK_VISIBLE_DEVICES",
)


def _native_mask_backend(args):
    from ruinedfooocus.packaging.hardware_inventory import installed_torch_kind

    requested = os.environ.get("TORCH_PLATFORM", "")
    if getattr(args, "rocm10", False) or requested.startswith("rocm"):
        return "hip"
    if (
        getattr(args, "legacy", False)
        or getattr(args, "cuda_nightly", False)
        or requested.startswith("cu")
    ):
        return "cuda"
    kind = installed_torch_kind()
    return {"rocm": "hip", "cuda": "cuda"}.get(kind)


def _physical_device_count(backend):
    """Bounded child enumeration; the live parent's inherited masks never change."""
    environment = dict(os.environ)
    native_keys = ("CUDA_VISIBLE_DEVICES",)
    if backend == "hip":
        native_keys += ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL")
    for key in native_keys:
        environment.pop(key, None)
    script = (
        "import json,sys; backend=sys.argv[1]; caps=(); "
        "\nif backend == 'cuda':\n from ruinedfooocus.packaging.cuda_selection import nvidia_devices\n caps,_=nvidia_devices()"
        "\nif caps:\n print(json.dumps({'count':len(caps),'backend':'cuda'}))"
        "\nelse:\n import torch\n print(json.dumps({'count':torch.cuda.device_count(),'backend':'hip' if torch.version.hip else 'cuda'}))"
    )
    try:
        output = subprocess.check_output(
            [sys.executable, "-c", script, backend],
            env=environment,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        result = json.loads(output.strip().splitlines()[-1])
        count = result["count"]
        if result["backend"] != backend or type(count) is not int or count < 0:
            raise ValueError("Child enumeration differs from the selected native backend")
        if backend == "cuda" and count > 1 and os.environ.get("CUDA_DEVICE_ORDER") != "PCI_BUS_ID":
            raise ValueError(
                "--default-device on multiple NVIDIA GPUs requires CUDA_DEVICE_ORDER=PCI_BUS_ID."
            )
        return count
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, IndexError) as error:
        raise ValueError(
            "Cannot enumerate physical GPUs for the selected native backend; preserve inherited masks and select an explicit compatible runtime/device before startup. "
            + str(error)
        ) from error


def configure_device_environment(args):
    """Apply GPU visibility before importing Torch, matching backend startup."""
    for name in ("reserve_vram", "vram_headroom", "async_offload"):
        value = getattr(args, name, None)
        if value is not None and (not math.isfinite(value) or value < 0):
            raise ValueError(f"--{name.replace('_', '-')} must be finite and non-negative.")
    inherited = {key: os.environ[key] for key in VISIBILITY_KEYS if key in os.environ}
    report = {"inherited": inherited, "requested": {}, "effective": dict(inherited)}
    args._device_environment_status = report
    status = getattr(args, "_compute_status", None)
    if status is not None:
        status.setdefault("backend", {})["device_environment"] = report
    if getattr(args, "cpu", False) or os.environ.get("TORCH_PLATFORM") == "cpu":
        # The image backend's CPU choice must not enumerate adapters or rewrite
        # visibility inherited by independent Chat/ONNX services.
        return
    devices = args.cuda_device
    if devices is not None and devices != "all":
        if not all(part.isdecimal() for part in devices.split(",")):
            raise ValueError("--cuda-device expects comma-separated GPU indices or all")
    if args.default_device is not None and not 0 <= args.default_device < 32:
        raise ValueError("--default-device expects an index from 0 to 31")
    selecting = (
        devices not in (None, "all")
        or args.gpu_device_id is not None
        or args.default_device is not None
    )
    backend = _native_mask_backend(args) if selecting else None
    if selecting and backend is None:
        raise ValueError(
            "Select an installed/requested CUDA or ROCm runtime before using its numeric GPU selectors"
        )
    if (selecting or args.oneapi_device_selector is not None) and (
        _runtime_platform is not None
        or hasattr(sys.modules.get("comfy.model_management"), "cpu_state")
    ):
        raise RuntimeError(
            "Native device visibility is already initialized; restart to apply a different selection"
        )
    if devices is None and args.gpu_device_id is None and args.default_device is not None:
        count = _physical_device_count(backend)
        if args.default_device >= count:
            raise ValueError(
                f"--default-device {args.default_device} is unavailable; found {count} GPU(s)."
            )
        order = list(range(count))
        order.remove(args.default_device)
        devices = ",".join(map(str, [args.default_device, *order]))
    if args.gpu_device_id is not None:
        if args.gpu_device_id < 0:
            raise ValueError("--gpu-device-id expects a non-negative index")
        devices = str(args.gpu_device_id)
    if devices is not None and devices != "all":
        report["requested"][
            "HIP_VISIBLE_DEVICES" if backend == "hip" else "CUDA_VISIBLE_DEVICES"
        ] = devices
    if args.oneapi_device_selector is not None:
        report["requested"]["ONEAPI_DEVICE_SELECTOR"] = args.oneapi_device_selector
    conflicts = [
        key
        for key, value in report["requested"].items()
        if key in inherited and inherited[key] != value
    ]
    if backend == "hip":
        for key in ("ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL"):
            if (
                key in inherited
                and report["requested"].get("HIP_VISIBLE_DEVICES") != inherited[key]
            ):
                conflicts.append(key)
    if conflicts:
        report["conflicts"] = tuple(conflicts)
        raise ValueError(
            "Inherited device-mask conflict: "
            + ", ".join(conflicts)
            + ". Resolve it before startup; no live masks were changed."
        )
    os.environ.update(report["requested"])
    report["effective"].update(report["requested"])
    # Match native startup defaults only after request/conflict validation.
    os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    if platform.system() == "Windows":
        os.environ.setdefault("MIMALLOC_PURGE_DELAY", "0")
    elif "microsoft" in platform.release().lower():
        os.environ.setdefault("HSA_ENABLE_DXG_DETECTION", "1")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def child_device_environment(environment=None, *, service):
    """Undo only proven RF image-startup masks in an independent child copy."""
    environment = dict(os.environ if environment is None else environment)
    arguments = sys.modules.get("ruinedfooocus.app.arguments")
    args = getattr(arguments, "args", None)
    report = getattr(args, "_device_environment_status", {})
    inherited = report.get("inherited", {})
    for key, generated in report.get("requested", {}).items():
        if environment.get(key) != generated:
            raise RuntimeError(
                f"{service}: device mask {key} changed after native startup; explicitly restart/verify its process policy"
            )
        if key in inherited:
            environment[key] = inherited[key]
        else:
            environment.pop(key, None)
    report.setdefault("children", {})[service] = {
        key: environment[key] for key in VISIBILITY_KEYS if key in environment
    }
    return environment


def configure_comfy_runtime(launch_args, comfy_args):
    """Apply embedded-backend flags before model management is imported."""
    comfy_args.offline = launch_args.offline or os.environ.get("RF_OFFLINE") == "1"
    if comfy_args.offline:
        comfy_args.disable_partner_nodes = True
    from ruinedfooocus.backends.comfy.comfy_args import COMFY_DESTINATIONS
    from comfy.cli_args import PerformanceFeature, LatentPreviewMethod

    # The embedded backend defaults to no previews; the app displays them.
    comfy_args.preview_method = LatentPreviewMethod.from_string(
        getattr(launch_args, "preview_method", "auto")
    )

    for name in COMFY_DESTINATIONS:
        setattr(comfy_args, name, getattr(launch_args, name))
    # The installed PyTorch decides: a start that skips the installation names no platform.
    if platform.system() == "Windows" and _native_mask_backend(launch_args) == "hip":
        # Pinned RAM counts as shared GPU memory there: 17 GB for MiniMax H3, kept after the
        # job, and small stalls of the desktop. Steps take just as long without it.
        comfy_args.disable_pinned_memory = True
    if launch_args.normalvram:
        comfy_args.disable_dynamic_vram = True
        comfy_args.enable_dynamic_vram = False
    if comfy_args.force_fp16:
        comfy_args.fp16_unet = True
    if comfy_args.high_ram:
        comfy_args.cache_classic = True
    if comfy_args.disable_comfy_compiler:
        comfy_args.disable_cuda_graphs = True
    features = launch_args.fast
    comfy_args.fast = (
        set()
        if features is None
        else set(PerformanceFeature)
        if not features
        else {PerformanceFeature(x.value) for x in features}
    )


def guard_loaded_models(management):
    """Let one thread at a time change ComfyUI's list of loaded models.

    ComfyUI walks that list by index and assumes nobody else touches it. RF also unloads
    from other threads (idle and pressure release), and a picture then failed with "list
    index out of range" just before it was decoded. A list that still changed (a model
    freed by the garbage collector) is walked once more."""
    lock = threading.RLock()

    def guarded(call):
        @functools.wraps(call)
        def run(*args, **kwargs):
            with lock:
                try:
                    return call(*args, **kwargs)
                except IndexError:
                    return call(*args, **kwargs)

        run.rf_guarded = True
        return run

    for name in ("free_memory", "load_models_gpu", "unload_all_models", "cleanup_models"):
        call = getattr(management, name, None)
        if call is not None and not getattr(call, "rf_guarded", False):
            setattr(management, name, guarded(call))


def initialize_comfy_memory():
    """Initialize the pinned DynamicVRAM controller without starting its server."""
    from comfy.cli_args import args, enables_dynamic_vram

    if args.cpu or not enables_dynamic_vram():
        return False
    import comfy_aimdo.control as control

    headroom = None if args.reserve_vram is None else int(args.reserve_vram * 1024**3)
    try:
        if not control.init(
            simple_vram_headroom=headroom, nvml_pressure=not args.disable_nvml_pressure
        ):
            logging.warning("DynamicVRAM controller unavailable; using legacy model loading.")
            return False
    except Exception as error:
        logging.warning("DynamicVRAM controller unavailable; using legacy model loading: %s", error)
        return False

    import comfy.model_management as management
    import comfy.memory_management as memory
    import comfy.model_patcher as patcher

    supported = not args.cpu and (
        management.is_nvidia() or (management.is_amd() and management.rocm_version >= (7, 14))
    )
    if not supported or management.torch_version_numeric < (2, 8):
        logging.warning(
            "DynamicVRAM requires NVIDIA or ROCm HIP 7.14+, and Torch 2.8+; using legacy model loading."
        )
        return False
    try:
        devices = [
            (device.index, int(args.vram_headroom * 1024**3))
            for device in management.get_all_torch_devices()
        ]
        if not devices:
            logging.warning(
                "DynamicVRAM found no visible devices in PyTorch. Check the selected GPU "
                "and device visibility settings. Using legacy model loading."
            )
            return False
        initialized = control.init_devices(devices)
    except Exception as error:
        logging.warning(
            "DynamicVRAM device initialization failed; using legacy model loading: %s", error
        )
        return False
    if not initialized:
        logging.warning(
            "The DynamicVRAM controller rejected PyTorch device indices %s. "
            "Check the preceding comfy-aimdo messages. Using legacy model loading.",
            ", ".join(str(index) for index, _ in devices),
        )
        return False
    set_aimdo_log_level(control, getattr(args, "verbose", []))
    patcher.CoreModelPatcher = patcher.ModelPatcherDynamic
    memory.aimdo_enabled = True
    register_aimdo_log_shutdown(control, platform.system(), management.is_amd())
    logging.info("DynamicVRAM support detected and enabled")
    return True


def set_aimdo_log_level(control, verbose):
    """Match the controller's native log level to the backend console level, as native startup does."""
    import comfy.cli_args

    levels = getattr(comfy.cli_args, "get_console_log_level", lambda outputs: "INFO")
    setter = {
        "DEBUG": "set_log_debug",
        "DETAIL": "set_log_detail",
        "CRITICAL": "set_log_critical",
        "ERROR": "set_log_error",
        "WARNING": "set_log_warning",
    }.get(levels(verbose), "set_log_info")
    # Older controllers lack DETAIL; native startup falls back to INFO as well.
    setter = getattr(control, setter, None) or getattr(control, "set_log_info", None)
    if setter is not None:
        setter()


def register_aimdo_log_shutdown(control, os_platform, is_amd):
    """Detach Windows ROCm's Python log callback before late solver teardown.

    rocBLAS/hipSOLVER handles can release memory during native Py_Exit, after
    Python module globals (including control._log_callback) have been cleared.
    Keep the callback alive until atexit and clear only the native callback
    pointer; AIMDO device and memory owners must retain their normal lifetimes.
    """
    global _aimdo_log_detach_registered
    if _aimdo_log_detach_registered or os_platform != "Windows" or not is_amd:
        return False
    library = getattr(control, "lib", None)
    callback_type = getattr(control, "_LOG_CALLBACK", None)
    active_callback = getattr(control, "_log_callback", None)
    if library is None or callback_type is None or active_callback is None:
        return False
    import ctypes

    setter = library.set_log_callback
    null_callback = ctypes.cast(None, callback_type)

    # Capture dependencies now: late native logging must never enter a freed
    # CFUNCTYPE thunk, even if control's module globals are cleared afterwards.
    def detach(setter=setter, null_callback=null_callback, keepalive=active_callback):
        setter(null_callback)

    atexit.register(detach)
    _aimdo_log_detach_registered = True
    return True


def configure_torch_allocator(torch_platform, os_platform, launch_args=None, *, native=False):
    if torch_platform == "cpu" and launch_args is not None:
        from ruinedfooocus.backends.comfy.image_compute import finalize_compute

        # Bootstrap can resolve CPU after the saved preferences were applied.
        # Suppress those flags before they alter the allocator environment.
        finalize_compute(launch_args, cpu=True)
    if launch_args is not None and (launch_args.cuda_malloc or launch_args.disable_cuda_malloc):
        backend = "cudaMallocAsync" if launch_args.cuda_malloc else "native"
        config = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", os.environ.get("PYTORCH_ALLOC_CONF", ""))
        parts = [
            part
            for part in config.split(",")
            if part and not part.startswith(("backend:", "expandable_segments:"))
        ]
        parts.extend([f"backend:{backend}", "expandable_segments:False"])
        os.environ["PYTORCH_ALLOC_CONF"] = ",".join(parts)
        if "PYTORCH_CUDA_ALLOC_CONF" in os.environ:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = os.environ["PYTORCH_ALLOC_CONF"]
        return
    if torch_platform.startswith("cu"):
        if "PYTORCH_CUDA_ALLOC_CONF" in os.environ or "PYTORCH_ALLOC_CONF" in os.environ:
            return
        if not native:
            # Bootstrap has not configured Comfy's arguments/source path yet.
            return
        import runpy
        from ruinedfooocus.core.paths import APP_ROOT

        # Reuse the pinned policy: CUDA >=13 defaults, legacy GPU blacklist,
        # autotune conflicts and explicit disable handling all stay upstream.
        runpy.run_path(str(APP_ROOT / "repositories/ComfyUI/cuda_malloc.py"))
        generated = os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        # expandable_segments:True uses VMM mappings that bypass aimdo's malloc hooks.
        os.environ["PYTORCH_ALLOC_CONF"] = generated or "expandable_segments:False"
        return
    if torch_platform.startswith("rocm") and os_platform == "Windows":
        # The Windows HIP runtime keeps freed device memory in its own resource cache
        # instead of returning it: after an image job RF's process held 3.8 GB that
        # neither PyTorch (its own cache already holds what it reuses) nor ComfyUI
        # could free, and the chat model then spilled to shared memory. 0 returns it.
        os.environ.setdefault("GPU_MAX_RESOURCE_CACHE_SIZE", "0")
    # expandable_segments:True allocates via hipMemCreate/hipMemMap, bypassing aimdo_rocm's
    # hipMalloc hooks (and breaking ROCDXG transfers on WSL), so keep it off for ROCm.
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ.setdefault(
            "PYTORCH_ALLOC_CONF",
            "expandable_segments:False"
            if torch_platform.startswith("rocm")
            else "expandable_segments:True",
        )


# Strided k/v at least this large (bytes for one head's k and v) are copied first.
STRIDED_KV_COPY_BYTES = 2 * 1024 * 1024


def contiguous_strided_kv(key, value):
    """``key`` and ``value``, copied when they are strided views big enough for
    AMD's attention kernels to slow down on them."""
    if (
        key.ndim == 4
        and not (key.is_contiguous() and value.is_contiguous())
        and key.shape[-2] * key.shape[-1] * key.element_size() * 2 >= STRIDED_KV_COPY_BYTES
    ):
        return key.contiguous(), value.contiguous()
    return key, value


# One attention call on an RX 7900 XTX (96 compute units) handles about 8.5e12 products
# a second; a part of this size takes it about 12 ms, three frames of a 240 Hz desktop.
ATTENTION_PART = 1.0e11
FULL_UNITS = 96


def attention_parts(query, key, units=FULL_UNITS):
    """In how many parts to run one attention call, so that a GPU which also draws the
    desktop gets to draw in between: 720p video attention is one operation of 0.3-0.6 s
    (longer on smaller cards), and Windows froze for as long."""
    products = query.shape[0] * query.shape[1] * query.shape[2] * key.shape[2] * query.shape[3]
    share = ATTENTION_PART * max(1, units) / FULL_UNITS
    return max(1, min(query.shape[2], round(products / share)))


def attention_in_parts(attention, parts, query, key, value, *args, **kwargs):
    """The same result as one call: every query row is computed on its own."""
    import torch

    return torch.cat([attention(q, key, value, *args, **kwargs) for q in query.chunk(parts, 2)], 2)


# A 3D convolution unfolded into more than this is computed as 2D ones instead.
CONV3D_WORKSPACE = 1024**3


def conv3d_as_2d(conv2d, x, weight, bias, padding):
    """A 3D convolution without time padding or stride, as one 2D convolution per time
    step of the kernel, added up: the same result with a fraction of the memory."""
    _batch, channels, frames, height, width = x.shape
    steps = weight.shape[2]
    frames -= steps - 1
    # A 2D convolution unfolds too: as many frames at a time as stay in the workspace.
    pixels = weight.shape[3] * weight.shape[4] * height * width
    group = max(1, CONV3D_WORKSPACE // (channels * pixels * x.element_size() * x.shape[0]))
    total = None
    for step in range(steps):
        for start in range(0, frames, group):
            count = min(group, frames - start)
            part = x[:, :, step + start : step + start + count].transpose(1, 2).flatten(0, 1)
            part = conv2d(part, weight[:, :, step], None, 1, tuple(padding[1:]))
            part = part.unflatten(0, (x.shape[0], count)).transpose(1, 2)
            if total is None:
                total = part.new_zeros(*part.shape[:2], frames, *part.shape[3:])
            total[:, :, start : start + count] += part
    return total if bias is None else total + bias.reshape(1, -1, 1, 1, 1)


def unfolds_too_much(x, weight, stride, padding, dilation, groups):
    """A plain spatio-temporal convolution whose unfolded input passes CONV3D_WORKSPACE."""
    plain = (
        x.ndim == 5
        and weight.shape[2] > 1
        and groups == 1
        and all(value == 1 for value in (*stride, *dilation))
        and padding[0] == 0
    )
    if not plain:
        return False
    frames = x.shape[2] - weight.shape[2] + 1
    kernel = weight.shape[2] * weight.shape[3] * weight.shape[4]
    pixels = frames * x.shape[3] * x.shape[4]
    return frames > 0 and x.shape[1] * kernel * pixels * x.element_size() > CONV3D_WORKSPACE


# One matrix layer on 96 compute units handles about 3.7e13 products a second; this share
# takes about 10 ms. Pictures of 16 megapixels have layers of 0.3 s in one piece: no other
# program gets the card meanwhile, and a 60 fps video loses 20 frames.
LINEAR_PART = 3.7e11
# A layer inside a transformer's MLP that would need more memory than this in one block.
MLP_BLOCK = 512 * 1024 * 1024


def linear_parts(x, weight, units=FULL_UNITS):
    """In how many slices of its tokens to run one matrix layer."""
    if x.ndim < 2 or x.shape[-2] < 2:
        return 1
    share = LINEAR_PART * max(1, units) / FULL_UNITS
    products = x.numel() * weight.shape[0]
    return max(1, min(x.shape[-2], round(products / share)))


def linear_in_parts(linear, parts, x, weight, bias=None):
    """The same result as one call: every token is computed on its own."""
    result = x.new_empty((*x.shape[:-1], weight.shape[0]))
    step = -(-x.shape[-2] // parts)
    for start in range(0, x.shape[-2], step):
        part = slice(start, start + step)
        result[..., part, :] = linear(x[..., part, :], weight, bias)
    return result


def configure_rocm_linear():
    """Matrix layers in slices, so that other programs get the card in between."""
    import torch
    import torch.nn.functional as functional

    if not torch.version.hip or getattr(functional.linear, "_rf_rocm", False):
        return False
    original = functional.linear
    plain = (torch.Tensor, torch.nn.Parameter)

    @lru_cache(maxsize=32)
    def units(device):
        properties = torch.cuda.get_device_properties(device)
        return int(getattr(properties, "multi_processor_count", 0) or FULL_UNITS)

    def linear(input, weight, bias=None):
        if (
            input.is_cuda
            and type(weight) in plain
            and type(input) in plain
            and not torch.is_grad_enabled()
        ):
            parts = linear_parts(input, weight, units(input.device))
            if parts > 1:
                return linear_in_parts(original, parts, input, weight, bias)
        return original(input, weight, bias)

    linear._rf_rocm = True
    functional.linear = linear
    return True


# rocBLAS refuses a matrix with this many rows ("internal error"), hipBLASLt does not.
ROCBLAS_ROWS = 2**24


def weighted_sum_axis(equation, tensor, weights):
    """The axis an einsum sums with one weight per layer ("blht,l->bht"), or None."""
    if not isinstance(equation, str) or weights.ndim != 1:
        return None
    given, arrow, result = equation.replace(" ", "").partition("->")
    left, comma, right = given.partition(",")
    if not (arrow and comma and len(right) == 1 and left.isalpha() and left.count(right) == 1):
        return None
    return left.index(right) if result == left.replace(right, "") else None


def weighted_sum(tensor, weights, axis):
    """That einsum layer by layer: no matrix, so no limit to its size."""
    layers = tensor.unbind(axis)
    result = layers[0] * weights[0]
    for layer, weight in zip(layers[1:], weights[1:], strict=True):
        result += layer * weight
    return result


def configure_rocm_einsum():
    """Long songs: MiniMax Music sums its layers over the whole song in one matrix, which
    passed rocBLAS's limit after 82 seconds and ended every longer song with an error."""
    import torch

    if not torch.version.hip or getattr(torch.einsum, "_rf_rocm", False):
        return False
    original = torch.einsum

    def einsum(equation, *operands):
        if len(operands) == 2 and all(isinstance(one, torch.Tensor) for one in operands):
            tensor, weights = operands
            if (
                tensor.is_cuda
                and weights.ndim == 1
                and tensor.numel() >= ROCBLAS_ROWS * len(weights)
                and not torch.is_grad_enabled()
            ):
                axis = weighted_sum_axis(equation, tensor, weights)
                if axis is not None:
                    return weighted_sum(tensor, weights, axis)
        return original(equation, *operands)

    einsum._rf_rocm = True
    torch.einsum = einsum
    return True


def through_file_cache(read, into_ram=False):
    """Weights that are not on the card come from the system's file cache.

    Without pinned RAM ComfyUI reads them straight from the disk again at every step, past
    the cache: 400 MB from the SSD every few seconds with 100 GB of RAM free, and minutes
    per step from a slow disk. Declining here makes it copy from the mapped file, which
    stays in RAM for as long as nothing else needs the memory. ``into_ram``: also for the
    pinned RAM it fills first (Linux), which it gives back after the prompt is encoded."""
    from functools import wraps

    from ruinedfooocus.backends.comfy import file_ahead

    @wraps(read)
    def cached(tensor, destination, stream=None, destination2=None):
        packed = hasattr(tensor, "_qdata")  # ComfyUI calls back here for its contents.
        fills_ram = destination is not None and destination.device.type == "cpu"
        only_on_disk = getattr(tensor, "is_meta", False)  # No mapped copy to take it from.
        targets = [place for place in (destination, destination2) if place is not None]
        if not packed and len(targets) == 1 and targets[0].device.type == "cuda":
            if file_ahead.to_card(tensor, targets[0]):
                return True
        if packed or only_on_disk or (fills_ram and not into_ram):
            return read(tensor, destination, stream=stream, destination2=destination2)
        return False

    cached._rf_cached = True
    return cached


# With less RAM than this, models are read from the disk instead of being kept.
RAM_FOR_MODELS = 24 * 1024**3


def keep_weights_in_ram(total_ram=None):
    """On AMD cards. The "Fast disk" setting decides; Auto keeps models in RAM on a PC that
    has enough of it. Windows pins no RAM (see configure_comfy_runtime); Linux does, and
    read an 8 GB text encoder from the disk again for every new prompt."""
    import comfy.memory_management as memory
    import comfy.model_management as management
    from comfy.cli_args import args

    read = memory.read_tensor_file_slice_into
    linux = not management.WINDOWS
    if getattr(read, "_rf_cached", False) or not (linux or management.DISABLE_PINNED_MEMORY):
        return False
    if total_ram is None:
        import psutil

        total_ram = psutil.virtual_memory().total
    if args.fast_disk or (not args.disable_fast_disk and total_ram < RAM_FOR_MODELS):
        return False
    memory.read_tensor_file_slice_into = through_file_cache(read, into_ram=linux)
    return True


def in_slices(forward, growth):
    """``forward`` of a layer that treats every token on its own, run on slices when its
    widest inner result would be a block larger than MLP_BLOCK. The driver needs one free
    piece for each block; without one it takes system RAM, with gigabytes of the card free."""
    from functools import wraps

    @wraps(forward)
    def run(self, x):
        import torch

        if not isinstance(x, torch.Tensor) or x.ndim < 3 or torch.is_grad_enabled():
            return forward(self, x)
        parts = -(-int(x.numel() * x.element_size() * growth) // MLP_BLOCK)
        dim = max(range(x.ndim - 1), key=lambda i: x.shape[i])
        parts = min(parts, x.shape[dim])
        if parts < 2:
            return forward(self, x)
        return torch.cat([forward(self, part) for part in x.chunk(parts, dim)], dim)

    run._rf_slices = True
    return run


def slice_large_layers():
    """The wide inner layers of the models that draw large pictures."""
    import importlib

    done = []
    for module, name, growth in (
        ("comfy.ldm.krea2.model", "SwiGLU", 4),
        ("comfy.ldm.cosmos.predict2", "GPT2FeedForward", 4),
    ):
        try:
            layer = getattr(importlib.import_module(module), name)
        except (ImportError, AttributeError):  # A later ComfyUI may move it.
            continue
        if not getattr(layer.forward, "_rf_slices", False):
            layer.forward = in_slices(layer.forward, growth)
        done.append(name)
    return done


def one_step(x, weight, padding, dilation, groups):
    """A 3D convolution whose kernel is as large as its input: one result per item."""
    return (
        x.ndim == 5
        and groups == 1
        and x.shape[2:] == weight.shape[2:]
        and all(value == 0 for value in padding)
        and all(value == 1 for value in dilation)
    )


def conv3d_as_product(x, weight, bias):
    """That convolution as one matrix product. Vision models (Qwen 3.5, Qwen VL) cut a
    picture into thousands of patches this way; PyTorch computes them one by one on AMD,
    which took minutes before MiniMax H3's prompt writer wrote its first word."""
    import torch.nn.functional as functional

    return functional.linear(x.flatten(1), weight.flatten(1), bias)[:, :, None, None, None]


def configure_rocm_conv3d():
    """Decode video in one piece on AMD: PyTorch unfolds a 3D convolution there. Wan 2.2's
    decoder asked for 11.6-23.2 GB at 1280x704 and fell back to small tiles; as 2D
    convolutions the whole clip takes 11.7 GB."""
    import torch
    import torch.nn.functional as functional

    if not torch.version.hip or getattr(functional.conv3d, "_rf_rocm", False):
        return False
    original = functional.conv3d

    def triple(value):
        return tuple(value) if isinstance(value, tuple | list) else (value,) * 3

    def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if input.is_cuda and not isinstance(padding, str):
            shape = triple(stride), triple(padding), triple(dilation), groups
            if one_step(input, weight, *shape[1:]):
                return conv3d_as_product(input, weight, bias)
            if unfolds_too_much(input, weight, *shape):
                return conv3d_as_2d(functional.conv2d, input, weight, bias, shape[1])
        return original(input, weight, bias, stride, padding, dilation, groups)

    conv3d._rf_rocm = True
    functional.conv3d = conv3d
    return True


# A 2D filter that lays out more than this at once goes over the picture in strips.
STRIP_BYTES = 1536 * 1024**2


def conv2d_strips(input, weight, stride, padding, dilation, groups):
    """Into how many strips a filter is cut; 1 for one that fits, or a kind left alone."""
    if input.ndim != 4 or groups != 1 or stride != (1, 1) or dilation != (1, 1):
        return 1
    high, wide = weight.shape[2:]
    if high == wide == 1:
        return 1
    places = input.shape[0] * input.shape[2] * input.shape[3]
    laid_out = places * input.shape[1] * high * wide * input.element_size()
    return min(max(1, -(-laid_out // STRIP_BYTES)), max(1, input.shape[2] // high))


def conv2d_in_strips(conv2d, strips, input, weight, bias, padding):
    """The same filter strip by strip, each with the rows its edges need: same result."""
    import torch
    from torch.nn.functional import pad

    kernel, rows, above = weight.shape[2], input.shape[2], padding[0]
    total = rows + 2 * above - kernel + 1
    size = -(-total // strips)
    done = []
    for start in range(0, total, size):
        stop = min(start + size, total)
        top, bottom = start - above, stop + kernel - 1 - above
        part = input[:, :, max(0, top) : min(rows, bottom)]
        if top < 0 or bottom > rows:
            part = pad(part, (0, 0, max(0, -top), max(0, bottom - rows)))
        done.append(conv2d(part, weight, bias, 1, (0, padding[1])))
    return torch.cat(done, 2)


def configure_rocm_conv2d():
    """Without MIOpen PyTorch lays out a whole filter in memory: the last one of ACE Music's
    decoder asked for 12 GB for any song and failed on every AMD card with less free."""
    import torch
    import torch.nn.functional as functional

    if not torch.version.hip or getattr(functional.conv2d, "_rf_rocm", False):
        return False
    original = functional.conv2d

    def pair(value):
        return tuple(value) if isinstance(value, tuple | list) else (value, value)

    def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if (
            input.is_cuda
            and not isinstance(padding, str)
            and not torch.backends.cudnn.enabled
            and not torch.is_grad_enabled()
        ):
            shape = pair(stride), pair(padding), pair(dilation), groups
            strips = conv2d_strips(input, weight, *shape)
            if strips > 1:
                return conv2d_in_strips(original, strips, input, weight, bias, shape[1])
        return original(input, weight, bias, stride, padding, dilation, groups)

    conv2d._rf_rocm = True
    functional.conv2d = conv2d
    return True


def configure_rocm_attention():
    """ROCm fixes around Torch's SDPA, for every caller (ComfyUI models, encoders).

    - Wide heads on gfx11: Torch 2.14/2.15 + ROCm 10 dispatches Flash/efficient
      kernels for heads over 256, which then fail to launch
      (hipErrorProfilerNotInitialized). Gemma 4's 512-wide global attention (LTX
      2.5's text encoder) hits this; CUDA already falls back to math.
    - Strided k/v: ComfyUI hands attention transposed views (B,S,H,D -> B,H,S,D).
      AOTriton reads those far slower once one head no longer fits in L2: on an
      RX 7900 XTX one Cosmos Predict2 video step (38K tokens) took 111 s instead
      of about 25 s. Copying k and v first costs a few milliseconds (ComfyUI does
      the same for gfx1151 only, `SDPA_CONTIGUOUS_KV_L2_SIZE`).
    """
    import torch
    import torch.nn.functional as functional

    if not torch.version.hip or getattr(
        functional.scaled_dot_product_attention, "_rf_rocm_head_dim", False
    ):
        return False
    from torch.nn.attention import sdpa_kernel, SDPBackend

    original = functional.scaled_dot_product_attention

    @lru_cache(maxsize=32)
    def needs_math(device):
        # Like native ComfyUI's VAE guard, key on the tensor's actual device.
        # Encoders also call Torch SDPA directly, outside that VAE policy.
        arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
        return not arch or arch.startswith("gfx11")

    @lru_cache(maxsize=32)
    def compute_units(device):
        properties = torch.cuda.get_device_properties(device)
        return int(getattr(properties, "multi_processor_count", 0) or FULL_UNITS)

    def scaled_dot_product_attention(query, key, value, *args, **kwargs):
        if query.is_cuda:
            key, value = contiguous_strided_kv(key, value)
            # Masks can depend on the query row, so only unmasked calls are split.
            if (
                query.ndim == 4
                and key.ndim == 4
                and not args
                and not (kwargs.get("attn_mask") is not None or kwargs.get("is_causal"))
            ):
                units = compute_units(query.device)
                parts = attention_parts(query, key, units)
                if parts > 1 and query.shape[-1] <= 256:
                    return attention_in_parts(original, parts, query, key, value, **kwargs)
        if query.shape[-1] > 256 and query.is_cuda and needs_math(query.device):
            with sdpa_kernel(SDPBackend.MATH):
                return original(query, key, value, *args, **kwargs)
        return original(query, key, value, *args, **kwargs)

    scaled_dot_product_attention._rf_rocm_head_dim = True
    functional.scaled_dot_product_attention = scaled_dot_product_attention
    return True


def configure_rocm_blas(torch_platform, os_platform):
    """Select hipBLAS for GEMM on native Windows ROCm, before Torch is imported.

    Torch prefers hipBLASLt on gfx11 HIP builds. In the Windows ROCm 10.2 wheels its
    Tensile kernel library can fail to start inside the application ("Could not
    initialize Tensile host"); the half-precision batched matmul that SeedVR2's
    codec issues through conv3d then takes the GPU context with it
    (hipErrorLaunchFailure, shown by Windows as a driver timeout). Torch reads this
    switch once at import; `preferred_blas_library` is ignored on Windows. An
    explicit user value wins. Linux and WSL keep their default.
    """
    if not torch_platform.startswith("rocm") or os_platform != "Windows":
        return False
    os.environ.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "0")
    return True


def configure_torch_compatibility():
    import torch
    import typing

    from ruinedfooocus.backends.comfy import compiler_later

    compiler_later.kernels_without_it()
    configure_rocm_attention()
    configure_rocm_conv3d()
    configure_rocm_conv2d()
    configure_rocm_linear()
    configure_rocm_einsum()
    from ruinedfooocus.backends.comfy import cpu_math

    cpu_math.install()
    if not (2, 4) <= tuple(int(v) for v in torch.__version__.split(".")[:2]) <= (2, 6):
        return
    # Torch 2.4–2.6 understand typing.List but not list[T] in custom-op schemas.
    # Newer comfy-kitchen uses the latter; both describe the same tensor operation.
    from torch._library.infer_schema import (
        SUPPORTED_PARAM_TYPES,
        SUPPORTED_RETURN_TYPES,
    )

    for supported in (SUPPORTED_PARAM_TYPES, SUPPORTED_RETURN_TYPES):
        for annotation, schema in list(supported.items()):
            if typing.get_origin(annotation) is list:
                supported.setdefault(list[typing.get_args(annotation)[0]], schema)
