"""System, bootstrap, localization, hardware, and maintenance routes."""

import os
from pathlib import Path
import shutil

from fastapi import APIRouter, Depends, HTTPException, Request

from ruinedfooocus.server.auth import require_auth, require_owner_mode
from ruinedfooocus.server.schemas import OfflineModeRequest
from ruinedfooocus.server.ws import ws_manager

router = APIRouter(prefix="/api/v1", tags=["system"])


def _safe_comfy_revision():
    try:
        from ruinedfooocus.packaging.native_sources import active_revision

        return active_revision("ComfyUI", ())
    except Exception:
        return "d17e3b67206f516a278a7b4b22bd312cdb0ec2ca"


def _health_payload(request: Request):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.arguments import args
    from ruinedfooocus.packaging.hardware_inventory import installed_runtimes
    import version

    is_offline = bool(
        args.offline
        or os.environ.get("RF_OFFLINE") == "1"
        or getattr(shared.models, "offline", False)
    )
    try:
        runtimes = installed_runtimes()
    except Exception:
        runtimes = {"torch": None, "kind": None}
    torch_kind = runtimes.get("kind")
    effective_platform = os.environ.get("TORCH_PLATFORM") or (
        "cpu" if args.cpu else (torch_kind if torch_kind in ("rocm", "cuda", "xpu", "cpu") else "auto")
    )
    return {
        "status": "ok",
        "version": getattr(version, "version", "unknown"),
        "comfy_revision": _safe_comfy_revision(),
        "torch_platform": effective_platform,
        "installed_torch": runtimes.get("torch"),
        "installed_torch_kind": torch_kind,
        "cpu": bool(args.cpu),
        "offline": is_offline,
        "guest": bool(getattr(request.app.state, "guest", False)),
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


@router.get("/bootstrap", dependencies=[Depends(require_auth)])
def get_bootstrap(request: Request):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.translation_manager import catalogue, request_locale
    from ruinedfooocus.features.models.selection import (
        checkpoint_choices,
        primary_checkpoint_selection,
    )
    from ruinedfooocus.features.prompting.sdxl_styles import load_styles
    from ruinedfooocus.integrations.media_paths import media_file_url

    guest = bool(getattr(request.app.state, "guest", False))
    locale = request_locale()
    health = _health_payload(request)

    checkpoints = list(shared.models.get_names("checkpoints"))
    loras = list(shared.models.get_names("loras"))
    embeddings = list(shared.models.get_names("embeddings"))
    upscalers = list(shared.path_manager.upscaler_filenames)

    defaults = dict(shared.settings.default_settings)
    meta_lookup = lambda name: shared.models.get_models_by_path("checkpoints", name, fetch=False) or {}
    selected_ckpt = primary_checkpoint_selection(
        defaults.get("base_model"),
        meta_lookup,
        names=checkpoints,
    )
    if not selected_ckpt and checkpoints:
        selected_ckpt = checkpoints[0]

    try:
        samplers, schedulers = shared.performance_settings.sampling_choices()
        samplers = list(samplers)
        schedulers = list(schedulers)
    except Exception:
        try:
            from comfy.samplers import KSampler

            samplers = list(KSampler.SAMPLERS)
            schedulers = list(KSampler.SCHEDULERS)
        except Exception:
            samplers = ["euler", "euler_ancestral", "dpmpp_2m", "dpmpp_2m_sde", "uni_pc"]
            schedulers = ["normal", "karras", "exponential", "sgm_uniform", "simple", "beta"]

    try:
        styles = list(load_styles())
    except Exception:
        styles = []

    try:
        ckpt_choices = [
            {"label": label, "value": value}
            for label, value in checkpoint_choices(
                checkpoints, selected=selected_ckpt, metadata=meta_lookup, locale=locale
            )
        ]
    except Exception:
        ckpt_choices = [{"label": name, "value": name} for name in checkpoints]

    from ruinedfooocus.core.paths import asset_path

    try:
        from ruinedfooocus.features.generation.hires_fix import hires_upscaler_choices

        hires_upscalers = list(hires_upscaler_choices())
    except Exception:
        hires_upscalers = ["Latent"]

    try:
        from ruinedfooocus.features.image_editing import controlnet as cn_mod

        cn_presets = list(cn_mod.load_cnsettings().keys())
    except Exception:
        cn_presets = ["None", "Img2Img"]

    init_img = asset_path("init_image.png")
    return {
        "health": health,
        "locale": catalogue().export_catalogue(locale),
        "default_image_url": media_file_url(init_img) if init_img.is_file() else None,
        "defaults": defaults if not guest else {},
        "checkpoints": ckpt_choices,
        "selected_checkpoint": selected_ckpt or "",
        "loras": loras if not guest else [],
        "embeddings": embeddings if not guest else [],
        "upscalers": ["Off", *upscalers],
        "hires_upscalers": hires_upscalers,
        "controlnet_presets": cn_presets if not guest else [],
        "samplers": samplers,
        "schedulers": schedulers,
        "styles": styles,
        "resolutions": list(shared.resolution_settings.choices_for_model("SDXL")),
        "performance_presets": list(shared.performance_settings.performance_options.keys()),
    }


@router.get("/hardware", dependencies=[Depends(require_owner_mode)])
def get_hardware():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.arguments import args
    from ruinedfooocus.packaging.hardware_inventory import (
        VENDOR_LABELS,
        component_status,
        gpu_inventory,
        image_backend_choices,
        installed_runtimes,
        llm_backend_choices,
        xllamacpp_backend_choices,
        xllamacpp_installed,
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
        components = component_status()
    except Exception:
        components = {}

    vram_info = {}
    try:
        from ruinedfooocus.backends.comfy import vram_budget

        if hasattr(vram_budget, "snapshot"):
            vram_info = vram_budget.snapshot()
    except Exception:
        pass

    llama_info = {}
    try:
        from ruinedfooocus.backends.llama.llama_runtime_info import runtime_metadata

        llama_info = runtime_metadata()
    except Exception:
        pass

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
            "installed": bid == installed_kind,
            "selected": bid == selected_image,
        }
        for bid, label, vendor in (
            ("auto", "Auto (Best detected)", "Auto"),
            ("rocm", "AMD ROCm", "AMD"),
            ("cuda", "NVIDIA CUDA", "NVIDIA"),
            ("xpu", "Intel Arc (XPU)", "Intel"),
            ("cpu", "CPU", "CPU"),
        )
    ]

    try:
        llm_choices = list(llm_backend_choices(raw_adapters))
    except Exception:
        llm_choices = ["Auto", "CPU"]
    try:
        xl_choices = list(
            xllamacpp_backend_choices(raw_adapters, torch_version=runtimes.get("torch"))
        )
    except Exception:
        xl_choices = ["Auto", "CPU"]

    llm_backends = {
        "choices": llm_choices,
        "installed": list((components.get("llm") or {}).get("installed") or []),
        "selected": shared.settings.default_settings.get("llama_backend", "Auto"),
        "xllamacpp_choices": xl_choices,
        "xllamacpp_installed": xllamacpp_installed(),
        "xllamacpp_selected": shared.settings.default_settings.get("xllamacpp_backend", "Auto"),
    }

    return {
        "gpus": gpus,
        "adapters": adapters,
        "runtimes": runtimes,
        "components": components,
        "image_backends": image_backends,
        "llm_backends": llm_backends,
        "vram": vram_info,
        "llama": llama_info,
        "torch_platform": os.environ.get("TORCH_PLATFORM")
        or ("cpu" if args.cpu else (installed_kind or "auto")),
    }


@router.post("/maintenance/clean-cache", dependencies=[Depends(require_owner_mode)])
def clean_cache():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.integrations.media_paths import upload_folder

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


@router.post("/maintenance/unload-models", dependencies=[Depends(require_owner_mode)])
def unload_models():
    unloaded = []
    try:
        from ruinedfooocus.backends.comfy import workflow_runner

        workflow_runner.release()
        unloaded.append("comfy")
    except Exception:
        pass
    try:
        from ruinedfooocus.features.chat import llama_pipeline

        if hasattr(llama_pipeline, "unload_chat_model"):
            llama_pipeline.unload_chat_model()
            unloaded.append("llama")
    except Exception:
        pass
    return {"unloaded": unloaded}
