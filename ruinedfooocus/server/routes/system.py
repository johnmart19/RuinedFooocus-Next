"""System, bootstrap, localization, hardware, and maintenance routes."""

import os
import platform
import shutil
import threading

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request

from ruinedfooocus.server.auth import require_auth, require_owner_mode, session_role
from ruinedfooocus.server.schemas import (
    CacheCleanRequest,
    HardwareTargetRequest,
    OfflineModeRequest,
    TorchReinstallRequest,
)
from ruinedfooocus.server.ws import ws_manager

router = APIRouter(prefix="/api/v1", tags=["system"])

# Set once a window has its first page: the start's background scans wait for it.
first_page = threading.Event()
# This backend run: job numbers start again with each run, so a page that kept a
# chat across a restart knows its job cards are from an earlier run.
SERVER_RUN = os.urandom(8).hex()


def _safe_comfy_revision():
    try:
        from ruinedfooocus.packaging.native_sources import active_revision

        return active_revision("ComfyUI", ())
    except Exception:
        return ""


def _is_guest(request: Request) -> bool:
    """A guest account gets the same generation-only app as a --guest server."""
    return bool(getattr(request.app.state, "guest", False)) or session_role(request) == "guest"


def _offline() -> bool:
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.arguments import args

    return bool(
        args.offline
        or os.environ.get("RF_OFFLINE") == "1"
        or getattr(shared.models, "offline", False)
    )


def _health_payload(request: Request):
    from ruinedfooocus.app.arguments import args
    from ruinedfooocus.packaging.hardware_inventory import installed_runtimes
    import version

    try:
        runtimes = installed_runtimes()
    except Exception:
        runtimes = {"torch": None, "kind": None}
    torch_kind = runtimes.get("kind")
    effective_platform = os.environ.get("TORCH_PLATFORM") or (
        "cpu"
        if args.cpu
        else (torch_kind if torch_kind in ("rocm", "cuda", "xpu", "cpu") else "auto")
    )
    return {
        "status": "ok",
        "version": getattr(version, "version", "unknown"),
        "comfy_revision": _safe_comfy_revision(),
        "torch_platform": effective_platform,
        "installed_torch": runtimes.get("torch"),
        "installed_torch_kind": torch_kind,
        "cpu": bool(args.cpu),
        "offline": _offline(),
        "guest": _is_guest(request),
        "api_enabled": bool(args.api),
    }


@router.get("/health")
def get_health(request: Request):
    return _health_payload(request)


@router.post("/system/offline", dependencies=[Depends(require_owner_mode)])
def set_offline_mode(payload: OfflineModeRequest, request: Request):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.arguments import args

    offline = bool(payload.offline)
    args.offline = offline
    if offline:
        os.environ["RF_OFFLINE"] = "1"
    else:
        os.environ.pop("RF_OFFLINE", None)

    shared.models_offline = offline
    shared.models.offline = offline
    if getattr(shared.performance_settings, "model_recommendations", None) is not None:
        shared.performance_settings.model_recommendations.offline = offline
    shared.settings.default_settings["startup_offline"] = offline
    shared.settings.save_settings()

    if not offline:
        shared.models.start_metadata_updates()

    health = _health_payload(request)
    ws_manager.broadcast_sync("system.offline_changed", {"offline": offline, "health": health})
    return health


@router.get("/i18n")
def list_locales():
    from ruinedfooocus.core.translation_manager import catalogue

    mgr = catalogue()
    return {
        "locales": mgr.manifest.get("locales", {}),
        "default": "en",
    }


@router.get("/i18n/{locale}")
def get_locale_catalogue(locale: str):
    from ruinedfooocus.core.translation_manager import catalogue

    return catalogue().export_catalogue(locale)


@router.get("/prompting/model-availability", dependencies=[Depends(require_auth)])
def prompt_model_availability():
    import ruinedfooocus.app.state as shared

    # Prompt rewrite and Chat need a local chat model: whether one is on disk.
    try:
        from ruinedfooocus.features.chat.llama_models import local_models

        chat_models_installed = len(local_models())
    except Exception:
        chat_models_installed = None
    # Image to prompt needs a local vision model with its projector.
    try:
        from ruinedfooocus.features.prompting.image_to_prompt import resolve_vision_model

        vision_model_installed = bool(resolve_vision_model(manager=shared.path_manager))
    except Exception:
        vision_model_installed = None
    return {
        "chat_models_installed": chat_models_installed,
        "vision_model_installed": vision_model_installed,
    }


@router.get("/bootstrap", dependencies=[Depends(require_auth)])
def get_bootstrap(request: Request, include_prompt_models: bool = True):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.paths import asset_path
    from ruinedfooocus.core.translation_manager import catalogue, request_locale
    from ruinedfooocus.features.models.embedding_browser import is_prompt_embedding
    from ruinedfooocus.features.models.selection import checkpoint_choices
    from ruinedfooocus.features.prompting.sdxl_styles import load_styles
    from ruinedfooocus.integrations.media_paths import media_file_url

    locale = request_locale()
    health = _health_payload(request)

    checkpoints = list(shared.models.get_names("checkpoints"))
    loras = list(shared.models.get_names("loras"))
    embeddings = [
        name
        for name in shared.models.get_names("embeddings")
        if is_prompt_embedding(shared.models.get_file("embeddings", name) or name)
    ]
    try:
        from ruinedfooocus.features.generation.automatic_upscale import choices as upscale_choices

        # Create's automatic upscale: the app's presets (AMD FSR, anime and general
        # models) plus 2x/4x models, downloaded on first use when registered.
        upscalers = [name for name in upscale_choices(advanced=False) if name != "Off"]
        # Which of them enlarge by exactly 2× or 4×, for the factor filter.
        upscaler_factors = {
            str(factor): [name for name in upscale_choices(factor) if name != "Off"]
            for factor in (2, 4)
        }
    except Exception:
        upscalers = list(shared.path_manager.upscaler_filenames)
        upscaler_factors = {}

    defaults = dict(shared.settings.default_settings)
    metadata = {}

    def meta_lookup(name):
        if name not in metadata:
            metadata[name] = (
                shared.models.get_models_by_path("checkpoints", name, fetch=False) or {}
            )
        return metadata[name]

    selected_ckpt = _default_checkpoint(shared, defaults, checkpoints)

    try:
        styles = list(load_styles())
    except Exception:
        styles = []

    try:
        ckpt_choices = [
            {"label": label, "value": value, "installed": value in checkpoints}
            for label, value in checkpoint_choices(
                checkpoints, selected=selected_ckpt, metadata=meta_lookup, locale=locale
            )
        ]
    except Exception:
        ckpt_choices = [{"label": name, "value": name, "installed": True} for name in checkpoints]
    try:
        # What each model makes (image or video), for Create's Image/Video switch,
        # and whether a video, audio or 3D model starts from a prompt, so a workspace
        # opens on a model that can generate rather than on an upscaler.
        from ruinedfooocus.features.generation.comfy_templates import (
            edit_only,
            media_settings,
            model_kind,
        )

        for choice in ckpt_choices:
            path = shared.models.get_file("checkpoints", choice["value"])
            choice["kind"] = model_kind(path) if path else "image"
            if choice["kind"] == "image":
                # Only edits pictures: listed under Edit, not under Generate.
                choice["edit_only"] = bool(path) and edit_only(path)
            else:
                settings = media_settings(path) or {}
                choice["from_prompt"] = bool(settings.get("from_prompt"))
                choice["needs"] = settings.get("needs") or []
                choice["needs_views"] = bool(settings.get("needs_views"))
                choice["accepts"] = settings.get("accepts") or []
                if settings.get("detailed"):
                    choice["detailed"] = True
                choice["ways"] = settings.get("ways") or []
    except Exception:
        pass
    try:
        # Installed audio.cpp Create models (TTS, music, SFX), under Create's Audio.
        from ruinedfooocus.backends.audiocpp import models as audiocpp_models
        from ruinedfooocus.features.generation.audiocpp_pipeline import PREFIX

        ckpt_choices += [
            {
                "label": (
                    f"{entry['name']} (audio.cpp)"
                    if entry["task"] == "tts"
                    else f"{entry['name']} · {entry['task_label']} (audio.cpp)"
                ),
                "value": PREFIX + (entry["package_id"] if entry["task"] == "tts" else entry["id"]),
                "kind": "audio",
                "languages": entry.get("languages") or [],
                "task": entry["task"],  # Speech, or music and sound effects.
            }
            for entry in audiocpp_models.installed_models(
                audiocpp_models.CREATE_TASKS, include_partial=not shared.models.offline
            )
        ]
    except Exception:  # audio.cpp is optional.
        pass

    try:
        from ruinedfooocus.features.generation.hires_fix import hires_upscaler_choices

        hires_upscalers = list(hires_upscaler_choices())
    except Exception:
        hires_upscalers = ["Latent"]

    # Upscalers not on disk download on first use: their size and estimated VRAM.
    try:
        from ruinedfooocus.core.cache_contract import configured_cache_root
        from ruinedfooocus.features.image_processing.tool_downloads import tool_downloads

        upscaler_downloads = {
            row["filename"]: {"bytes": row["bytes"], "vram_bytes": row["vram_bytes"]}
            for row in tool_downloads(
                shared.path_manager,
                configured_cache_root(shared.path_manager) / "popular",
                fetch=False,
            ).get("upscale", [])
        }
        # Create lists presets by name ("2× Anime (Futsuu)"), each naming its file.
        from ruinedfooocus.features.generation.automatic_upscale import PRESETS

        upscaler_downloads |= {
            name: upscaler_downloads[file]
            for name, (file, _factor) in PRESETS.items()
            if file in upscaler_downloads
        }
    except Exception:
        upscaler_downloads = {}

    # Older clients expect both hints here. The desktop reads them only when
    # Prompt Tools opens, so its first page needn't scan GGUF vocabularies.
    hints = prompt_model_availability() if include_prompt_models else {}

    init_img = asset_path("logo.png")
    first_page.set()
    return {
        **hints,
        "upscaler_downloads": upscaler_downloads,
        "health": health,
        "server_run": SERVER_RUN,
        "locale": catalogue().export_catalogue(locale),
        "default_image_url": media_file_url(init_img) if init_img.is_file() else None,
        "defaults": defaults if not _is_guest(request) else {},
        "checkpoints": ckpt_choices,
        "models_by_purpose": _models_by_purpose(ckpt_choices, meta_lookup),
        "selected_checkpoint": selected_ckpt or "",
        "loras": loras,
        "embeddings": embeddings,
        "upscalers": ["Off", *upscalers],
        "upscaler_factors": upscaler_factors,
        "hires_upscalers": hires_upscalers,
        "styles": styles,
        "resolutions": list(shared.resolution_settings.choices_for_model("SDXL")),
    }


def _status_pair(raw_status: str) -> tuple[str, str]:
    """(status, its label) of a row of packaging/support_matrix.py."""
    return {
        "Installed": ("installed", "Installed"),
        "Available": ("available", "Not installed"),
    }.get(raw_status, ("unavailable", "Not available"))


def _choice(kind, option, label, runtime, detail, status="installed", status_label="Ready", **more):
    """One row of Settings > Hardware: a processor a component can use."""
    return {
        "id": f"{kind}:{option}",
        "label": label,
        "runtimeLabel": runtime,
        "detail": detail,
        "status": status,
        "statusLabel": status_label,
        "isMain": False,
        "canSetMain": True,
        "canInstall": False,
        **more,
    }


AUTOMATIC = "Automatic (recommended)"


def _image_choices(adapters, runtimes, chosen, system, os_name, machine, include_unavailable):
    from ruinedfooocus.packaging import hardware_inventory as inventory
    from ruinedfooocus.packaging import support_matrix as matrix
    from ruinedfooocus.packaging.integrated_gpu import automatic_openvino

    runtime, detail, ready = "ComfyUI / PyTorch", "Uses your detected GPU automatically", True
    if system in ("Windows", "Linux") and automatic_openvino(adapters):
        runtime = "ComfyUI / OpenVINO + PyTorch CPU"
        ready = bool(runtimes.get("openvino"))
        detail = (
            "Intel integrated GPU through OpenVINO for Anima, SDXL and PixelDiT; CPU for other models"
            if ready
            else "Intel integrated GPU: OpenVINO installs on the next online start"
        )
    elif all(gpu.get("integrated") for gpu in adapters) and inventory.has_vendor(adapters, "amd"):
        detail = "AMD integrated graphics: ROCm where AMD supports it, otherwise CPU"
    rows = [
        _choice(
            "image",
            "auto",
            AUTOMATIC,
            runtime,
            detail,
            *(("installed", "Ready") if ready else ("available", "Not installed")),
            isMain=chosen == "auto",
        )
    ]
    supported = set(inventory.image_backend_choices(adapters, system, runtimes, machine))
    for value, label in matrix.IMAGE_LABELS.items():
        runtime = "ComfyUI / OpenVINO" if value == "openvino" else "ComfyUI / PyTorch"
        if value not in supported:
            if include_unavailable:
                note = matrix.image_unavailable_note(adapters, value, os_name)
                rows.append(
                    _choice(
                        "image",
                        value,
                        label,
                        runtime,
                        note,
                        "unavailable",
                        "Not available",
                        canSetMain=False,
                    )
                )
            continue
        version = runtimes.get("openvino" if value == "openvino" else "torch") or ""
        installed = bool(version) if value == "openvino" else runtimes.get("kind") == value
        detail = version if installed else ""
        if value == "cpu":
            installed_as = ("installed", "Ready")
            detail = detail or "Any installed build runs on CPU"
        else:
            installed_as = _status_pair("Installed" if installed else "Available")
        if value == "openvino":
            detail = (
                "Anima runs on the Intel GPU; other models compile for it too and can "
                "be slower than CPU on integrated graphics. Restart to apply."
            )
        rows.append(
            _choice(
                "image",
                value,
                label,
                runtime,
                detail,
                *installed_as,
                isMain=chosen == value,
                canInstall=value != "cpu" and not installed,
                installLabel="Install on restart",
            )
        )
    return rows


def _chat_choices(adapters, chosen, system, os_name, machine, include_unavailable):
    from ruinedfooocus.packaging import support_matrix as matrix
    from ruinedfooocus.packaging.integrated_gpu import chat_prefers_cpu

    detail = (
        "CPU build: on this Intel integrated GPU it replies faster than Vulkan"
        if chat_prefers_cpu(adapters)
        else "Uses your detected GPU automatically"
    )
    rows = [_choice("llama", "Auto", AUTOMATIC, "llama.cpp", detail, isMain=chosen == "Auto")]
    try:
        entries = matrix.llama_rows(adapters, system, os_name, machine)
    except Exception:
        entries = []
    for entry in entries:
        status, status_label = _status_pair(entry["status"])
        if status == "unavailable" and not include_unavailable:
            continue
        rows.append(
            _choice(
                "llama",
                entry["option"],
                entry["option"],
                "llama.cpp",
                entry["note"],
                status,
                status_label,
                isMain=chosen == entry["option"],
                canSetMain=status != "unavailable",
                canInstall=status == "available",
                installLabel="Install",
            )
        )
    return rows


def _build_support_matrix(adapters, runtimes, values, *, include_unavailable=True) -> dict:
    """The processor choices of Settings > Hardware, per component."""
    from ruinedfooocus.packaging import hardware_inventory as inventory
    from ruinedfooocus.packaging.backend_preferences import cpu_everywhere, saved_image_backend

    system, machine = platform.system(), platform.machine()
    os_name = "WSL" if inventory.is_wsl() else system
    cpu_forced = cpu_everywhere(values)
    cutout_cpu = cpu_forced or values.get("rembg_backend") == "cpu"
    where = (system, os_name, machine, include_unavailable)
    return {
        "groups": [
            {
                "id": "image",
                "title": "Image generation",
                "rows": _image_choices(adapters, runtimes, saved_image_backend(values), *where),
            },
            {
                "id": "chat",
                "title": "Chat & prompt LLM",
                "rows": _chat_choices(adapters, str(values.get("llama_backend") or "Auto"), *where),
            },
            {
                "id": "rembg",
                "title": "Background removal",
                "rows": [
                    _choice(
                        "rembg",
                        option,
                        label,
                        "ComfyUI · BiRefNet",
                        detail,
                        isMain=cutout_cpu == (option == "cpu"),
                        canSetMain=not cpu_forced,
                    )
                    for option, label, detail in (
                        ("auto", AUTOMATIC, "Uses the active image runtime device"),
                        ("cpu", "CPU", "Runs background removal on CPU"),
                    )
                ],
            },
        ],
        "cpuForced": cpu_forced,
    }


def _hardware_payload(*, include_unavailable: bool = True) -> dict:
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.arguments import args
    from ruinedfooocus.packaging.hardware_inventory import (
        VENDOR_LABELS,
        gpu_inventory,
        image_backend_choices,
        installed_runtimes,
        is_wsl,
    )

    try:
        gpus = gpu_inventory()
    except Exception as error:
        gpus = {"error": str(error), "adapters": []}
    try:
        runtimes = installed_runtimes()
    except Exception:
        runtimes = {}
    try:
        from ruinedfooocus.app import resource_monitor

        vram_info = resource_monitor.status().get("vram") or {}
    except Exception:  # The page still shows the rest.
        vram_info = {}

    raw_adapters = gpus.get("adapters") or gpus.get("gpus") or []
    adapters = [
        {**a, "vendor_label": VENDOR_LABELS.get(a.get("vendor", "other"), "Other")}
        for a in raw_adapters
    ]
    supported_image = set(image_backend_choices(raw_adapters, installed=runtimes))
    installed_kind = runtimes.get("kind")
    selected_image = str(shared.settings.default_settings.get("image_backend", "auto")).lower()
    image_backends = [
        {
            "id": bid,
            "label": label,
            "vendor": vendor,
            "supported": bid in supported_image,
            "installed": bool(runtimes.get("openvino"))
            if bid == "openvino"
            else bid == installed_kind,
            "selected": bid == selected_image,
        }
        for bid, label, vendor in (
            ("auto", "Auto (Best detected)", "Auto"),
            ("rocm", "AMD ROCm", "AMD"),
            ("cuda", "NVIDIA CUDA", "NVIDIA"),
            ("xpu", "Intel Arc (XPU)", "Intel"),
            ("openvino", "Intel OpenVINO", "Intel"),
            ("cpu", "CPU", "CPU"),
        )
    ]

    from ruinedfooocus.core.paths import startup_marker

    os_label = f"{platform.system()} {platform.release()} ({platform.machine()})"
    try:
        if is_wsl():
            os_label += " · WSL"
    except Exception:
        pass

    try:
        from ruinedfooocus.packaging import native_sources

        native_src_status = native_sources.status()
    except Exception:
        native_src_status = {"repos": [], "last_result": ""}

    payload = {
        "os_label": os_label,
        "cpu_everywhere": bool(shared.settings.default_settings.get("cpu_everywhere", False)),
        "native_update_channel": str(
            shared.settings.default_settings.get("native_update_channel", "stable")
        ),
        "native_sources": native_src_status,
        "reinstall_torch_pending": bool(startup_marker("reinstalltorch").exists()),
        "gpus": gpus,
        "adapters": adapters,
        "runtimes": runtimes,
        "image_backends": image_backends,
        "support_matrix": _build_support_matrix(
            raw_adapters,
            runtimes,
            shared.settings.default_settings,
            include_unavailable=include_unavailable,
        ),
        "vram": vram_info,
        "torch_platform": os.environ.get("TORCH_PLATFORM")
        or ("cpu" if args.cpu else (installed_kind or "auto")),
    }
    import version
    from ruinedfooocus.packaging import hardware_report

    backend = (getattr(args, "_compute_status", None) or {}).get("backend") or {}
    payload["report"] = hardware_report.build(
        payload,
        app_version=str(getattr(version, "version", "") or "") or None,
        automatic_cpu=backend.get("cpu_scope") == "image"
        and backend.get("cpu_origin") == "automatic",
    )
    return payload


@router.get("/console", dependencies=[Depends(require_owner_mode)])
def console_lines(after: int = Query(-1)):
    """The backend's recent output, for the Backend Console in a browser (the desktop
    app reads stdout itself). `after` is the `last` of the previous answer."""
    from ruinedfooocus.server import console_buffer

    return console_buffer.lines_after(after)


@router.get("/hardware", dependencies=[Depends(require_owner_mode)])
def get_hardware(include_unavailable: bool = Query(False)):
    return _hardware_payload(include_unavailable=include_unavailable)


def _require_intel_candidate(option):
    if option not in ("xpu", "openvino"):
        return
    from ruinedfooocus.packaging.hardware_inventory import detect_gpus, image_backend_choices
    from ruinedfooocus.packaging.support_matrix import XPU_DEVICE_NOTE

    if option not in image_backend_choices(detect_gpus()):
        note = XPU_DEVICE_NOTE if option == "xpu" else "OpenVINO needs a Windows x64 Intel GPU"
        raise HTTPException(400, note)


def _require_llama_build(option):
    """An unknown name was saved, and then every load of a chat model failed."""
    from ruinedfooocus.backends.llama.llama_installer import backend_choices

    if option not in backend_choices():
        raise HTTPException(400, f"Unknown llama.cpp backend: {option}")


def _target(payload: HardwareTargetRequest) -> tuple[str, str]:
    """(component, option) of a request's "component:option"."""
    target = (payload.target_id or "").strip()
    kind, _, option = target.partition(":")
    if not option:
        raise HTTPException(400, f"Invalid hardware target: {target}")
    return kind, option


@router.post("/hardware/select", dependencies=[Depends(require_owner_mode)])
def select_hardware_target(
    payload: HardwareTargetRequest,
    include_unavailable: bool = Query(False),
):
    import ruinedfooocus.app.state as shared

    kind, option = _target(payload)
    if kind == "image":
        if option not in ("auto", "cuda", "rocm", "xpu", "openvino", "cpu"):
            raise HTTPException(400, f"Unknown image backend: {option}")
        _require_intel_candidate(option)
        shared.settings.default_settings["image_backend"] = option
        message = f"Saved image backend: {option}. Restart if switching GPU runtimes."
    elif kind == "llama":
        _require_llama_build(option)
        shared.settings.default_settings["llama_backend"] = option
        message = f"Saved llama.cpp backend: {option}."
    elif kind == "rembg":
        if option not in ("auto", "cpu"):
            raise HTTPException(400, f"Unknown background removal backend: {option}")
        shared.settings.default_settings["rembg_backend"] = option
        message = f"Saved background removal backend: {option}."
    else:
        raise HTTPException(400, f"Unknown hardware component: {kind}")

    shared.settings.save_settings()
    data = _hardware_payload(include_unavailable=include_unavailable)
    data["message"] = message
    return data


@router.post("/hardware/install", dependencies=[Depends(require_owner_mode)])
def install_hardware_target(
    payload: HardwareTargetRequest,
    include_unavailable: bool = Query(False),
):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.paths import data_path
    from ruinedfooocus.packaging.startup_options import skip_dependency_install

    if _offline() or skip_dependency_install():
        raise HTTPException(
            400,
            "Installation is disabled while offline or with --skip-dependency-install. Restart online to install.",
        )

    kind, option = _target(payload)
    if kind == "image":
        if option not in ("cuda", "rocm", "xpu", "openvino"):
            raise HTTPException(400, f"No installation needed for image backend: {option}")
        _require_intel_candidate(option)
        shared.settings.default_settings["image_backend"] = option
        shared.settings.save_settings()
        if option != "openvino":
            marker = data_path("reinstalltorch")
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.touch()
        data = _hardware_payload(include_unavailable=include_unavailable)
        data["status"] = "scheduled"
        runtime = "OpenVINO" if option == "openvino" else "the selected PyTorch runtime"
        data["message"] = f"Switch to {option} scheduled. Restart online to install {runtime}."
        return data

    if kind == "llama":
        _require_llama_build(option)
        shared.settings.default_settings["llama_backend"] = option
        shared.settings.save_settings()
        data = _hardware_payload(include_unavailable=include_unavailable)
        data["status"] = "selected"
        data["message"] = (
            f"Selected llama.cpp ({option}). It will download automatically when needed or on online startup."
        )
        return data

    raise HTTPException(400, f"Install is not supported for target: {kind}:{option}")


@router.get("/changelog", dependencies=[Depends(require_auth)])
def get_changelog():
    from ruinedfooocus.core.paths import APP_ROOT

    log_path = APP_ROOT / "update_log.md"
    if not log_path.is_file():
        return {"markdown": ""}
    try:
        with log_path.open("r", encoding="utf-8", errors="replace") as handle:
            text = handle.read(32 * 1024)
    except OSError:
        text = ""
    return {"markdown": text}


@router.get("/maintenance/cache-stats", dependencies=[Depends(require_owner_mode)])
def get_cache_stats():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_maintenance import cache_roots, maintenance_categories

    roots = cache_roots(shared.path_manager)
    categories = maintenance_categories(shared.path_manager)
    return {
        "roots": [str(r) for r in roots],
        "categories": categories,
    }


@router.post("/maintenance/reinstall-torch", dependencies=[Depends(require_owner_mode)])
def toggle_reinstall_torch(payload: TorchReinstallRequest):
    from ruinedfooocus.core.paths import data_path, startup_marker

    marker = startup_marker("reinstalltorch")
    writable = data_path("reinstalltorch")
    if payload.pending:
        writable.parent.mkdir(parents=True, exist_ok=True)
        writable.touch()
    else:
        marker.unlink(missing_ok=True)
        writable.unlink(missing_ok=True)
    return {"pending": bool(startup_marker("reinstalltorch").exists())}


@router.post("/maintenance/clean-cache", dependencies=[Depends(require_owner_mode)])
def clean_cache(payload: CacheCleanRequest | None = Body(default=None)):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.core.cache_maintenance import clear_category
    from ruinedfooocus.integrations.media_paths import upload_folder

    if payload is not None and payload.category:
        try:
            result = clear_category(payload.category, shared.path_manager)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        return {"category": payload.category, **result}

    from ruinedfooocus.app import resource_monitor

    if resource_monitor._busy():  # It may still read an uploaded picture.
        raise HTTPException(409, "Wait until the running job is done, then try again.")
    cache_root = configured_cache_root(shared.path_manager)
    removed = []
    for sub in ("uploads", "thumbnails", "library-thumbnails"):
        target = cache_root / sub
        if target.is_dir() and not target.is_symlink():
            try:
                shutil.rmtree(target)
                removed.append(sub)
            except OSError as error:
                raise HTTPException(500, f"Could not clean {sub}: {error}") from error
    upload_folder(shared.path_manager)
    return {"cleaned": removed}


@router.get("/system/resources", dependencies=[Depends(require_auth)])
def system_resources():
    """RAM and VRAM held by RF (by runtime) and by other programs, how long RF has
    been idle, its idle-unload setting and the last time it freed its models."""
    from ruinedfooocus.app import resource_monitor

    return resource_monitor.status()


@router.post("/maintenance/unload-models", dependencies=[Depends(require_owner_mode)])
def unload_models():
    """Free GPU memory: the chat model (llama.cpp), audio.cpp's server, ComfyUI's
    models and auxiliary models. 409 while a job runs, is paused or is waiting."""
    from ruinedfooocus.app.resource_lifecycle import ComputeBusy, release_all

    try:
        unloaded = release_all()
    except ComputeBusy as error:
        raise HTTPException(409, str(error)) from error
    except RuntimeError as error:  # The driver failed: say to restart, not a bare 500.
        from ruinedfooocus.core.task_errors import describe_error

        raise HTTPException(500, describe_error(error)) from error
    if "chat" in unloaded:
        # Chat's status line and model picker refresh on this event.
        ws_manager.broadcast_sync("chat.model_unloaded", {"task_id": None})
    return {"unloaded": unloaded, "gpu_memory": _gpu_memory()}


def _gpu_memory():
    """What PyTorch still holds after a release (GB), and the device's free memory:
    memory beyond PyTorch's reservation belongs to the driver or other programs."""
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
        gib = 1024**3
        return {
            "torch_allocated": round(torch.cuda.memory_allocated() / gib, 2),
            "torch_reserved": round(torch.cuda.memory_reserved() / gib, 2),
            "device_used": round((total - free) / gib, 2),
            "device_total": round(total / gib, 2),
        }
    except Exception:  # Report what was freed even when the device cannot be asked.
        return None


def _models_by_purpose(choices, metadata):
    """The installed model for a picture with text, a photo, anime, or a quick try."""
    from ruinedfooocus.features.image_editing.edit_tasks import models_by_purpose

    # Create already knows which checkpoints draw from a prompt. Building the
    # Models page here also looked up previews and read every template's files.
    try:
        drawing = []
        for choice in choices:
            if (
                not choice.get("installed")
                or choice.get("kind") != "image"
                or choice.get("edit_only")
            ):
                continue
            name = choice["value"]
            family = str(metadata(name).get("baseModel") or "unknown")
            if "DETR" not in family.upper():
                drawing.append((name, family))
        return models_by_purpose(drawing[:64])
    except Exception:  # Only a suggestion: the list of models stays.
        return {}


def _default_checkpoint(shared, defaults, checkpoints=None):
    """The image model Create starts with: the saved default, else RF's default
    (Anima) when installed, else the first installed."""
    from ruinedfooocus.features.generation.defaults import STARTUP_DEFAULTS
    from ruinedfooocus.features.models.selection import primary_checkpoint_selection

    if checkpoints is None:
        checkpoints = list(shared.models.get_names("checkpoints"))
    lookup = lambda name: (  # noqa: E731
        shared.models.get_models_by_path("checkpoints", name, fetch=False) or {}
    )
    for wanted in (defaults.get("base_model"), STARTUP_DEFAULTS.get("base_model")):
        selected = primary_checkpoint_selection(wanted, lookup, names=checkpoints)
        if selected:
            return selected
    return checkpoints[0] if checkpoints else None
