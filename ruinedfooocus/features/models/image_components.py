"""Image component inventory and explicit catalog downloads; no tensor runtime."""

import json
from pathlib import Path

from ruinedfooocus.features.models.resource_defaults import resource_name
from ruinedfooocus.core.model_cache import cache_file, relative_name
from ruinedfooocus.core.model_folders import model_folders
from ruinedfooocus.core.model_formats import image_vae_format_error, is_safetensors
from ruinedfooocus.core.model_formats import NATIVE_TORCH_SUFFIXES
from ruinedfooocus.features.models.model_identity import read_safetensors_header
from ruinedfooocus.features.models.model_registry import (
    RegistryError,
    load_registry,
    unique_payload_bytes,
)
from ruinedfooocus.features.models.image_scope import (
    retired_family,
    runs_media,
    unsupported_tensor_family,
)

# Resource keys mirror the image backend's architecture configurations.
_COMPONENT_KEYS = {
    "Anima": (("clip_qwen3_06b",), "vae_qwen_image"),
    "Boogu": (("clip_qwen3vl_8b_scaled",), "vae_flux"),
    "Chroma": (("clip_t5",), "vae_flux"),
    "ChromaRadiance": (("clip_t5",), "pixel_space"),
    "ErnieImage": (("clip_ministral3",), "vae_flux2"),
    "Fibo2": (("clip_qwen3vl_4b",), "vae_flux2"),
    "Flux": (("clip_l", "clip_t5"), "vae_flux"),
    "Flux2": (("clip_mistral3",), "vae_flux2"),
    "Flux2Klein4B": (("clip_qwen3_4b",), "vae_flux2"),
    "Flux2Klein9B": (("clip_qwen3_8b",), "vae_flux2"),
    "Flux3": (("clip_qwen3vl_4b",), "vae_flux2"),
    "HiDream": (("clip_g", "clip_l", "clip_llama", "clip_t5"), "vae_flux"),
    "HiDreamO1": ((), "pixel_space"),
    "Ideogram4": (("clip_qwen3vl_8b",), "vae_flux2"),
    "Ideogram46": (("clip_qwen3vl_8b",), "vae_flux2"),
    "JoyImage": (("clip_joyimage_8b",), "vae_wan"),
    "Kandinsky5Image": (("clip_qwen25", "clip_l"), "vae_flux"),
    "Krea2": (("clip_qwen3vl_4b_scaled",), "vae_qwen_image"),
    "Lens": (("clip_lens_gpt_oss",), "vae_flux2"),
    "Lumina2": (("clip_gemma",), "vae_lumina2"),
    "LongCatImage": (("clip_qwen25",), "vae_flux"),
    "MageFlow": (("clip_qwen3vl_4b",), "vae_mage_flow"),
    "MOSSImage": (("clip_qwen35_9b",), "vae_flux2"),
    "MingImage": (("clip_ming_image",), "vae_ming_image"),
    "MiniMaxH3Image": (("clip_minimax_h3_image",), "vae_minimax_h3_image"),
    "NewBieImage": (("clip_gemma3", "clip_jina"), "vae_flux"),
    "Omnigen2": (("clip_omnigen2_3b",), "vae_flux"),
    "PixelDiTT2I": (("clip_gemma2_it_elm",), "pixel_space"),
    "QwenImage": (("clip_qwen25",), "vae_qwen_image"),
    "QwenImage21": (("clip_qwen_image21",), "vae_qwen_image21"),
    "SenseNovaU15": ((), "pixel_space"),
    "SD3": (("clip_l", "clip_g", "clip_t5"), "vae_sd3"),
    "SDXL": (("clip_l", "clip_g"), "vae_sdxl"),
    "SDXLRefiner": (("clip_g",), "vae_sdxl"),
    "BerniniImage": (("clip_bernini_umt5",), "vae_bernini"),
    "ZImage": (("clip_qwen3_4b",), "vae_lumina2"),
}
IMAGE_COMPONENTS = {
    name: {"clip_names": list(clips), "vae_name": vae}
    for name, (clips, vae) in _COMPONENT_KEYS.items()
}
ALIASES = {
    "joyimage": "JoyImage",
    "BaseModel": "SD15",
    "SD 1.5": "SD15",
    "FluxSchnell": "Flux",
    "SDXL 1.0": "SDXL",
    "SSD1B": "SDXL",
    "KOALA_700M": "SDXL",
    "KOALA_1B": "SDXL",
    "Segmind_Vega": "SDXL",
    "Pony": "SDXL",
    "Illustrious": "SDXL",
    "NoobAI": "SDXL",
    "Pony XL": "SDXL",
    "Illustrious XL": "SDXL",
    "NoobAI XL": "SDXL",
    "Animagine XL": "SDXL",
    "Animagine XL 3.1": "SDXL",
    "Flux.1 D": "Flux",
    "Flux.1 S": "Flux",
    "FluxInpaint": "Flux",
    "SD 3": "SD3",
    "SD3.5": "SD3",
    "SD 3.5": "SD3",
    "SD 3.5 Large": "SD3",
    "Qwen": "QwenImage",
    "Qwen-Image": "QwenImage",
    "MOSS Image": "MOSSImage",
    "MOSS-Image": "MOSSImage",
    "Qwen Image": "QwenImage",
    "Krea 2": "Krea2",
    "Mage-Flow": "MageFlow",
    "Mage Flow": "MageFlow",
    "Lumina 2": "Lumina2",
    "Z-Image": "ZImage",
    "Z-Image Turbo": "ZImage",
    "HiDream O1": "HiDreamO1",
    "FLUX.1 dev": "Flux",
    "FLUX.1 schnell": "Flux",
    "Flux.2": "Flux2",
    "Flux.3 Klein": "Flux3",
}
# Only unambiguous GGUF tags: e.g. lumina2 and qwen_image cover several
# architectures and need the initialized backend's tensor-shape classifier.
GGUF_ARCHITECTURES = {
    "sdxl": "SDXL",
    "sd3": "SD3",
    "hidream": "HiDream",
    "moss_image": "MOSSImage",
    "fibo2": "Fibo2",
    "ideogram": "Ideogram4",
    "ideogram46": "Ideogram46",
    "krea2": "Krea2",
    "flux3": "Flux3",
    "qwen_image21": "QwenImage21",
}


def known_architecture(architecture) -> bool:
    """Whether `architecture` has ComfyUI templates or legacy RF component slots."""
    from ruinedfooocus.features.generation import comfy_templates

    canonical = ALIASES.get(architecture, architecture)
    return bool(canonical) and (
        comfy_templates.class_has_templates(canonical) or canonical in IMAGE_COMPONENTS
    )


def native_edit_supported(family, name="", moss_format="Disabled"):
    """Whether a checkpoint can edit an image natively; shared by the UI and the API."""
    from ruinedfooocus.features.generation import comfy_templates

    family = family or ""
    canonical = ALIASES.get(family, family)
    if canonical == "MOSSImage":
        # ComfyUI's MOSS-Image edit template (its edit LoRA and TextEncodeMOSSImageEdit)
        # edits by instruction; the format setting is for RF's own older edit path.
        return moss_format != "Disabled" or comfy_templates.class_supports_native_edit(canonical)
    if "kontext" in f"{name} {family}".lower():
        return True
    return comfy_templates.class_supports_native_edit(canonical)


IMG2IMG_DENOISE = 0.25  # Gentle default: keeps the source recognisable.


def edit_control(family, name="", moss_format="Disabled", denoise=IMG2IMG_DENOISE):
    """How to edit a supplied image: natively when possible, else image-to-image."""
    if native_edit_supported(family, name, moss_format):
        return {"type": "edit"}
    return {"type": "img2img", "denoise": denoise}


def _slot_file(roots, filename):
    return next((root / filename for root in roots if (root / filename).is_file()), None)


def _needs_all_encoders(rows):
    """A checkpoint's built-in encoders are one part for ComfyUI (one CLIP output): a model
    that reads several takes either those or a file for each."""
    from ruinedfooocus.features.models.component_candidates import TOGETHER

    clips = [row for row in rows if row["category"] == "clip"]
    built_in = any(row["status"] == "Embedded in checkpoint" for row in clips)
    own = [row for row in clips if row["override"]]
    if not built_in or not own:
        return
    for row in own:
        row["incomplete"] = True
        if row["compatibility"] != "incompatible":
            row["compatibility"] = "incompatible"
            row["compatibility_reason"] = TOGETHER


def inventory(checkpoint, family, settings, paths, component_overrides=None, *, strict=True):
    """Resolve local image dependencies. This function never downloads or hashes.

    ``strict``: a choice for a slot the checkpoint does not have is an error, not left out."""
    from ruinedfooocus.backends.comfy.component_selection import (
        component_settings,
        normalize_component_overrides,
        validate_component_slots,
    )

    from ruinedfooocus.features.models.component_candidates import inspect_local_component
    from ruinedfooocus.features.models.component_slots import encoder_type, fills, slot_for

    choices = normalize_component_overrides(component_overrides, any_name=True)
    settings = component_settings(settings, choices)
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise ValueError("Select an installed image checkpoint")
    tensors = read_safetensors_header(checkpoint) if is_safetensors(checkpoint) else None
    # A video signature is decided by the file's ComfyUI class below (runs_media).
    excluded = unsupported_tensor_family(tensors) if tensors is not None else None
    if retired_family(family):
        raise ValueError("This panel supports image checkpoints only")
    gguf_architecture = None
    is_gguf = checkpoint.suffix.lower() == ".gguf"
    if is_gguf:
        # Read shape metadata before choosing dependencies; cached family can be stale.
        from ruinedfooocus.features.models.gguf_metadata import read_gguf_header

        tensors, arch = read_gguf_header(checkpoint)
        if arch in ("wan", "ltxv", "minimax_h3"):
            excluded = arch
        excluded = excluded or unsupported_tensor_family(tensors)
        gguf_architecture = GGUF_ARCHITECTURES.get(arch)
    detected = None
    verified_source = None
    if tensors is None and checkpoint.suffix.lower() in NATIVE_TORCH_SUFFIXES:
        from ruinedfooocus.features.models.model_identity import verified_native_source

        cache_root = getattr(paths, "model_paths", {}).get("cache_path")
        if cache_root is not None:
            try:
                roots = [
                    root
                    for kind in ("checkpoints", "diffusion_models")
                    for root in model_folders(paths.paths, kind, paths.get_abspath)
                ]
                cached = cache_file(
                    Path(cache_root) / "checkpoints", relative_name(checkpoint, roots)
                ).with_suffix(".json")
                metadata = json.loads(cached.read_text(encoding="utf-8"))
                verified_source = verified_native_source(checkpoint, metadata)
                if verified_source is not None:
                    family = verified_source["native_family"]
                    tensors = {}
            except (OSError, ValueError, TypeError):
                verified_source = None
    # The detector creates meta tensors, but imports backend/device modules.
    # Reuse it only in an initialized app; standalone inventory stays Torch-free.
    native_info = None
    from ruinedfooocus.features.models.model_architecture import native_detector_ready

    if tensors is not None and native_detector_ready():
        from ruinedfooocus.features.models.model_architecture import inspect_tensor_model

        native_info = inspect_tensor_model(tensors)
        detected = native_info["architecture"] if native_info is not None else None
    if (
        retired_family(detected)
        or (excluded and not runs_media(detected))
        or (
            is_gguf
            and arch == "hyvid"
            and detected not in ("HunyuanImage21", "HunyuanImage21Refiner")
            and not runs_media(detected)
        )
    ):
        raise ValueError("This panel supports image checkpoints only")
    canonical = (detected or gguf_architecture) if is_gguf else (detected or family)
    architecture = ALIASES.get(canonical, canonical)
    if not known_architecture(architecture):
        if is_gguf:
            raise ValueError(
                "GGUF architecture cannot be identified safely; component downloads are disabled"
            )
        raise ValueError("Image architecture is unknown; refresh local model metadata first")
    if tensors is None:
        if checkpoint.suffix.lower() in NATIVE_TORCH_SUFFIXES:
            # A pickle checkpoint has no readable header; its family comes from a
            # verified hash, which Inspect records.
            raise ValueError(
                "Inspect this checkpoint first: select it, open the Models tab beside the "
                "image, then Checkpoint tools and Inspect. A pickle checkpoint (.ckpt, .pt, "
                ".pth, .bin) is identified by its verified hash."
            )
        raise ValueError("Component inspection supports safetensors and image GGUF checkpoints")
    names = list(tensors or {})
    embedded_clip = any(
        name.startswith(("cond_stage_model.", "conditioner.embedders.", "text_encoders."))
        for name in names
    )
    embedded_vae = any(name.startswith("first_stage_model.") for name in names)
    if native_info is not None:
        embedded_clip = embedded_clip or any(
            name.startswith(native_info["text_encoder_prefixes"]) for name in names
        )
        embedded_vae = embedded_vae or any(
            name.startswith(native_info["vae_prefixes"]) for name in names
        )
    if verified_source is not None:
        bundled = verified_source.get("bundled_components", ())
        embedded_clip = "clip" in bundled
        embedded_vae = "vae" in bundled

    from ruinedfooocus.features.generation import comfy_templates

    # The model's own template: one class can cover variants with different text
    # encoders (Flux 2 dev with Mistral 24B, Klein 9B with Qwen3 8B).
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.features.models.resource_defaults import RESOURCE_DEFAULTS

    try:
        # A template that ships this very file first (FLUX.2 Klein 9B KV's edit
        # template), else the model's template.
        file_template = template_classes.template_for_file(checkpoint.name)
        own_template = file_template or comfy_templates.template_for(checkpoint)
    except Exception:  # No template data: the class's primary template.
        file_template = own_template = None
    tpl_comp = comfy_templates.class_template_components(architecture, own_template)
    # The class's fixed parts fit its usual variant: FLUX.2 Dev's Mistral 24B. A file
    # whose own template names other encoders (Klein 9B KV: Qwen3 8B) uses those;
    # Dev's encoder failed there (512x15360 vs 12288x4096).
    template_clips = {item["name"] for item in (tpl_comp or {}).get("clips") or ()}
    fixed_clips = {
        RESOURCE_DEFAULTS.get(key, key)
        for key in (IMAGE_COMPONENTS.get(architecture) or {}).get("clip_names", ())
    }
    template_types = {encoder_type(name) for name in template_clips} - {None}
    fixed_types = {encoder_type(name) for name in fixed_clips} - {None}
    use_template = architecture not in IMAGE_COMPONENTS or bool(
        template_clips
        and (
            (file_template and not template_clips & fixed_clips)
            # A renamed file of such a variant has no template of its own.
            or (template_types and fixed_types and not template_types & fixed_types)
        )
    )
    family_slots = IMAGE_COMPONENTS.get(architecture) or {"clip_names": [], "vae_name": ""}
    family_keys = (*family_slots["clip_names"], family_slots["vae_name"])
    if use_template:
        pixel_space = bool(tpl_comp and tpl_comp.get("pixel_space"))
        template_slots = []
        if tpl_comp:
            clips = list(tpl_comp.get("clips") or ())
            # A second encoder that only writes the prompt is no part of the model.
            clips = [
                item for item in clips if any(fills(key, item["name"]) for key in family_keys)
            ] or clips
            for idx, item in enumerate(clips):
                template_slots.append((f"template_clip_{idx}", "clip", item))
            for idx, item in enumerate(tpl_comp.get("vaes") or ()):
                vae_key = "template_vae" if idx == 0 else f"template_vae_{idx}"
                template_slots.append((vae_key, "vae", item))
        # The same slot names as everywhere else (clip_qwen3_8b), where the file has one.
        named, taken = [], set()
        for place, category, item in template_slots:
            key = slot_for(category, item["name"], family_keys)
            key = place if key is None or key in taken else key
            taken.add(key)
            named.append((key, category, item))
        template_slots = named
        # An edit model's own workflow comes first above; a picture from words runs another
        # one, with its own VAE (FLUX.2 Klein's smaller decoder).
        try:
            usual = comfy_templates.class_template_components(
                architecture, comfy_templates.template_for(checkpoint)
            )
        except Exception:  # No template data.
            usual = None
        if strict:
            validate_component_slots(choices, [slot[0] for slot in template_slots])
        rows = []
        for slot_key, category, item in template_slots:
            own = choices.get(slot_key)
            embedded = (embedded_clip if category == "clip" else embedded_vae) and not own
            filename = "Built into checkpoint" if embedded else own or item["name"]
            format_error = (
                image_vae_format_error(filename) if category == "vae" and not embedded else None
            )
            roots = model_folders(paths.paths, category, paths.get_abspath)
            template_path = _slot_file(roots, item["name"])
            if not embedded and not own:
                filename = next(
                    (
                        other["name"]
                        for other in (usual or {}).get(category + "s") or ()
                        if fills(slot_key, other["name"], item["name"])
                        and _slot_file(roots, other["name"])
                    ),
                    filename,
                )
            found = None if embedded else _slot_file(roots, filename)
            if category == "clip" and not embedded and not own and found is None:
                # The run uses the same encoder in another precision; so does this list.
                files = {p.name: p for root in roots if root.is_dir() for p in root.iterdir()}
                same = comfy_templates.same_encoder(filename, files)
                if same:
                    found = min((files[name] for name in same), key=lambda p: p.stat().st_size)
                    filename = found.name
            inspected = (
                inspect_local_component(slot_key, found, template_path or item["name"])
                if own and found and not format_error
                else {}
            )
            download_available = bool(
                not found
                and not embedded
                and not own
                and not format_error
                and item.get("repository")
            )
            rows.append(
                dict(
                    key=slot_key,
                    filename=filename,
                    category=category,
                    override=bool(own),
                    template_file=item["name"],
                    status="Embedded in checkpoint"
                    if embedded
                    else "Installed"
                    if found
                    else "Missing",
                    location=str(
                        checkpoint
                        if embedded
                        else found or (roots[0] / filename if roots else filename)
                    ),
                    source=item.get("url", "") if not embedded else "",
                    bytes=found.stat().st_size if found else None,
                    download_key=None,
                    template_item=dict(item) if download_available else None,
                    download_available=download_available,
                    compatibility="embedded"
                    if embedded
                    else (
                        "incompatible"
                        if format_error
                        else inspected.get("compatibility", "compatible" if found else "unknown")
                    ),
                    compatibility_reason=format_error or inspected.get("reason", ""),
                    scaled_fp8=inspected.get("scaled_fp8", False),
                    published_bytes=None,
                )
            )
        _needs_all_encoders(rows)
        return dict(
            family=family,
            architecture=architecture,
            native_component_layout=None,
            rows=rows,
            missing_payload_bytes=None,
            note=("Pixel-space model: no VAE required. " if pixel_space else "")
            + "Components are read directly from ComfyUI's official workflow template.",
        )

    clips, vae = (
        IMAGE_COMPONENTS[architecture]["clip_names"],
        IMAGE_COMPONENTS[architecture]["vae_name"],
    )
    slots = (*clips, *(() if vae == "pixel_space" else (vae,)))
    if strict:
        validate_component_slots(choices, slots)
    rows = []
    for key in slots:
        category = "clip" if key.startswith("clip_") else "vae"
        # A file chosen for this checkpoint takes the place of its built-in part. A
        # profile-wide override serves other checkpoints and leaves the built-in one.
        embedded = (embedded_clip if category == "clip" else embedded_vae) and not choices.get(key)
        filename = "Built into checkpoint" if embedded else resource_name(key, settings)
        override = bool(settings.get(key)) and not embedded
        roots = model_folders(paths.paths, category, paths.get_abspath)
        template_files = [
            item
            for item in (tpl_comp or {}).get("clips" if category == "clip" else "vaes") or ()
            if fills(key, item["name"])
        ]
        if not embedded and not override:
            # Automatic is the workflow's own file, when it is here.
            filename = next(
                (item["name"] for item in template_files if _slot_file(roots, item["name"])),
                filename,
            )
        format_error = (
            image_vae_format_error(filename) if category == "vae" and not embedded else None
        )
        found = None if embedded else _slot_file(roots, filename)
        catalog = next(
            (
                (name, item)
                for name, item in paths.DOWNLOADABLE_FILES.items()
                if item.get("path") == "path_" + category and item.get("filename") == filename
            ),
            None,
        )
        download_key = None
        if catalog and roots and not format_error and not Path(filename).is_absolute():
            target = (roots[0] / filename).resolve()
            if target.is_relative_to(roots[0]) and not embedded and not override:
                download_key = catalog[0]
        template_item = None
        if tpl_comp and not embedded and not override and not format_error:
            candidates = (
                template_files or tpl_comp.get("clips" if category == "clip" else "vaes") or ()
            )
            template_item = next((c for c in candidates if c.get("name") == filename), None)
            if template_item is None and len(candidates) == 1:
                template_item = candidates[0]
        inspected = (
            {"compatibility": "incompatible", "reason": format_error}
            if format_error
            else inspect_local_component(
                key, found, template_files[0]["name"] if template_files else None
            )
            if found
            else {}
        )
        source_url = ""
        if not embedded:
            source_url = (
                catalog[1].get("url", "")
                if catalog
                else (template_item.get("url", "") if template_item else "")
            )
        download_available = bool(
            not found
            and not embedded
            and not format_error
            and (
                download_key or (template_item and not override and template_item.get("repository"))
            )
        )
        rows.append(
            dict(
                key=key,
                filename=filename,
                category=category,
                override=override,
                template_file=template_files[0]["name"] if template_files else "",
                status="Embedded in checkpoint"
                if embedded
                else "Installed"
                if found
                else "Missing",
                location=str(
                    checkpoint
                    if embedded
                    else found or (roots[0] / filename if roots else filename)
                ),
                source=source_url,
                bytes=found.stat().st_size if found else None,
                download_key=download_key,
                template_item=dict(template_item)
                if (download_available and not download_key and template_item)
                else None,
                download_available=download_available,
                compatibility="embedded" if embedded else inspected.get("compatibility", "unknown"),
                compatibility_reason=inspected.get("reason", ""),
                scaled_fp8=inspected.get("scaled_fp8", False),
            )
        )
    # This image route uses DualCLIPLoaderGGUF for a mixed external encoder set.
    # Its pinned load_data rejects a scaled_fp8 companion before constructing CLIP.
    if any(
        row["category"] == "clip"
        and row["status"] != "Embedded in checkpoint"
        and Path(row["filename"]).suffix.lower() == ".gguf"
        for row in rows
    ):
        for row in rows:
            if row["category"] == "clip" and row["scaled_fp8"]:
                row["compatibility"] = "incompatible"
                row["compatibility_reason"] = (
                    "The native mixed GGUF encoder loader cannot combine GGUF and scaled FP8 "
                    "encoders. Choose an encoder set supported by the same loader."
                )
    _needs_all_encoders(rows)
    missing = []
    try:
        registry = load_registry()
    except RegistryError:
        registry = None
    for row in rows:
        annotation = None
        key = row["download_key"]
        if key and registry is not None:
            try:
                annotation = registry.annotations_for(key, paths.DOWNLOADABLE_FILES[key])
            except RegistryError:
                pass  # Optional metadata never changes native component selection.
        row["published_bytes"] = annotation["artifact"]["bytes"] if annotation else None
        if row["status"] == "Missing":
            missing.append(annotation or {"id": row["key"], "artifact": {"bytes": None}})
    return dict(
        family=family,
        architecture=architecture,
        native_component_layout=None,
        rows=rows,
        missing_payload_bytes=unique_payload_bytes(missing),
        note=("Pixel-space model: no VAE required. " if vae == "pixel_space" else "")
        + "Compatibility uses local architecture metadata. Unverified files are not qualified "
        "alternatives, and local presence does not verify checksums. "
        "Missing custom overrides require a local file, or reset the component to Automatic in Settings.",
    )
