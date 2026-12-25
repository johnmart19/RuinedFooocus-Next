"""Editor session, canvas paint/mask persistence, guided workflows, and image editing routes."""

import base64
import io
import json
import re
from pathlib import Path
import threading
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from ruinedfooocus.server.auth import current_request_owner, require_owner_mode
from ruinedfooocus.server.routes import generation
from ruinedfooocus.server.schemas import (
    EDITOR_ACTIONS,
    EditorPaintRequest,
    EditorRunRequest,
    EditorSessionCreateRequest,
    EditorWorkflowStartRequest,
)
from ruinedfooocus.server.ws import ws_manager

router = APIRouter(prefix="/api/v1/editor", tags=["editor"])

_WORKFLOW_LOCK = threading.RLock()
_WORKFLOWS: dict[str, dict] = {}


def _enrich_snapshot(snapshot) -> dict:
    from ruinedfooocus.integrations.media_paths import media_file_url

    result = dict(snapshot.to_dict(public=False))
    result["can_undo"] = bool(snapshot.can_undo)
    result["can_redo"] = bool(snapshot.can_redo)
    current = result.get("current") or {}
    original = result.get("original") or {}
    if current.get("path"):
        result["current_url"] = media_file_url(current["path"])
    if original.get("path"):
        result["original_url"] = media_file_url(original["path"])
    for step in result.get("steps") or []:
        if isinstance(step, dict):
            step_path = step.get("path") or step.get("result_path")
            if step_path:
                step["path"] = step_path
                step["url"] = media_file_url(step_path)
                step["thumbnail_url"] = media_file_url(step_path, thumb=True)
    with _WORKFLOW_LOCK:
        wf = _WORKFLOWS.get(result.get("session_id", ""))
        result["guided_workflow"] = dict(wf) if wf else None
    return result


def _file_settings(path):
    """The generation settings a picture carries, as text, or None."""
    from ruinedfooocus.features.gallery.imagebrowser import get_media_metadata, get_png_metadata

    path = Path(path)
    try:
        read = get_png_metadata if path.suffix.lower() == ".png" else get_media_metadata
        return read(path).get("parameters") or None
    except (OSError, ValueError):
        return None


def _saved_settings(snap, size):
    """The settings of the picture this edit began with, for a file of this size: painting
    keeps none, so the nearest earlier step that has them is asked."""
    from ruinedfooocus.features.gallery.imagebrowser import saved_parameters

    steps = {step["result_id"]: step for step in snap.steps}
    head, path, seen = snap.head_id, snap.current.path, set()
    while path and head not in seen:
        seen.add(head)
        text = _file_settings(path)
        if text:
            if text.lstrip().startswith("{"):
                values = saved_parameters(text)
                values.update(zip(("width", "height"), size, strict=True))
                text = json.dumps(values)
            return text
        head = steps[head]["parent_id"] if head in steps else None
        if head == snap.original.artifact_id:
            path = snap.original.path
        else:
            path = steps[head].get("result_path") if head in steps else None
    return None


def _save_result(image, target, snap):
    """Write an edited picture into the outputs with its settings, and list it."""
    from PIL.PngImagePlugin import PngInfo

    info, metadata = PngInfo(), {"width": image.width, "height": image.height}
    settings = _saved_settings(snap, image.size)
    if settings:
        info.add_text("parameters", settings)
        metadata["parameters"] = settings
    image.save(target, format="PNG", pnginfo=info)
    _list_result(target, metadata)


def _write_precise(pixels, choice, target, snap):
    """Write 16-bit or floating-point samples with the settings the edit began with."""
    from ruinedfooocus.features.image_processing.native_image_formats import write_image

    settings = _saved_settings(snap, (pixels.shape[1], pixels.shape[0]))
    try:
        values = json.loads(settings or "{}")
    except ValueError:  # The text another program wrote.
        values = {"prompt": settings}
    write_image(target, pixels, choice, values)


def _list_result(target, metadata):
    """Show a new output in the Gallery without a scan."""
    import ruinedfooocus.app.state as shared

    browser = shared.shared_cache.get("browser")
    if browser is not None:
        try:
            browser.add_image(str(target), target.name, metadata, commit=True)
        except Exception as error:  # The file is saved; the next refresh lists it.
            print(f"Could not add {target.name} to the Gallery: {error}")


def _shown_picture(path):
    """A picture file as it is seen: upright, any format and depth, 8-bit RGBA."""
    from ruinedfooocus.features.gallery.editing_workflow import working_image

    return working_image(path)[0]


def _inline_file(path):
    """A picture file for the image job, which reads only ordinary 8-bit sRGB pictures."""
    from PIL import Image

    from ruinedfooocus.features.image_processing.native_image_formats import needs_preview
    from ruinedfooocus.features.image_processing.source_precision import (
        PLAIN_MODES,
        foreign_profile,
    )

    ordinary = not needs_preview(path)
    if ordinary:
        with Image.open(path) as image:
            ordinary = image.mode in PLAIN_MODES and foreign_profile(image) is None
    if ordinary:
        return base64.b64encode(path.read_bytes()).decode("ascii")
    buffer = io.BytesIO()
    _shown_picture(path).save(buffer, format="PNG", compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _use_second_picture(opts):
    """The page names the uploaded second picture of the color tools by its path; the tool
    takes the picture itself, and only where a second picture is part of it."""
    from ruinedfooocus.server.routes.media import _resolve_allowed_file

    given = opts.pop("color_reference", None)
    if not given or opts.get("color_operation") not in ("blend", "transfer"):
        return
    if len(given) < 4096 and not given.startswith("data:"):
        given = base64.b64encode(_resolve_allowed_file(given).read_bytes()).decode("ascii")
    opts["color_reference"] = given


def _decode_png_bytes(data_url: str) -> bytes:
    raw = (
        data_url.split(",", 1)[1] if "," in data_url and data_url.startswith("data:") else data_url
    )
    return base64.b64decode(raw, validate=True)


# "Change only what I describe", in words an edit model follows.
KEEP_REST = (
    "Only this changes. Everything that is not mentioned stays exactly the same: the lighting "
    "and mood of the picture, the people, the objects, the other text and the other colors."
)
# Text to write, in quotes or as a number: one new digit is easily taken for the old one.
REMOVAL = re.compile(r"\s*(remove|erase|delete)\b", re.I)
NEW_TEXT = re.compile(r"[\"“”„«»].+?[\"“”«»]|\d", re.S)
# A new size or place is new content however small it is: mixed in lightly, both would show.
RESHAPED = re.compile(
    r"\b(bigger|larger|smaller|taller|wider|narrower|longer|shorter|thicker|thinner|closer|"
    r"move|rotate|tilt|shift|zoom|resize|"
    r"больше|меньше|выше|ниже|шире|длиннее|короче|крупнее|сдвинь|поверни|подвинь|увеличь|уменьши|"
    r"більше|більшим|менше|вище|нижче|ширше|довше|коротше|посунь|збільш|зменш|"
    r"größer|kleiner|länger|kürzer|breiter|más grande|más pequeñ[oa]|plus grande?|plus petite?|"
    r"maior|menor|większ\w+|mniejsz\w+|più grande|più piccol[oa])\b",
    re.I,
)


def _one_change(prompt):
    """A short request for a change; a longer text describes the whole picture anew."""
    return 0 < len(prompt.strip()) <= 200


def _new_shapes(prompt):
    """Text, numbers, sizes or places: a changed place is then taken as a whole area."""
    return bool(NEW_TEXT.search(prompt) or RESHAPED.search(prompt))


def _slight_change(prompt):
    """ "Slightly", "a little" as the request itself, not one of the many words of a
    description: "shrink the scene a little" once made a whole redraw nearly invisible."""
    return _one_change(prompt) and not _new_shapes(prompt) and bool(SUBTLE.search(prompt))


# Words for a small change, and how strongly it then shows.
SUBTLE = re.compile(
    r"\b(slight(ly)?|subtl[ey]|a (little|bit|touch)|a tiny bit|gently|немного|чуть|слегка|трохи|"
    r"leicht|ein wenig|etwas|un poco|ligeramente|légèrement|un peu|um pouco|lekko|"
    r"leggermente|un po)\b",
    re.I,
)
SUBTLE_STRENGTH = 0.35


def _inline_picture(value):
    """A picture as the image job takes it: inline already, or an uploaded file's path."""
    if value.startswith("data:image/") or not Path(value).suffix:
        return value
    import io

    from ruinedfooocus.server.routes.generation import _load_pil

    buffer = io.BytesIO()
    _load_pil(value).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _session(session_id, owner):
    """(store, snapshot) of an open Editor session; 404 or 403 with the reason otherwise."""
    from ruinedfooocus.features.gallery.editor_session import default_store

    store = default_store()
    try:
        return store, store.snapshot(session_id, owner=owner)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    except PermissionError as error:
        raise HTTPException(403, str(error)) from error


def _result_images(result):
    """Output files of an image job: a list of paths, or a dict with "images"."""
    if isinstance(result, dict):
        result = result.get("images", [])
    return [str(item) for item in result or []] if isinstance(result, (list, tuple)) else []


def _generate_background(session_id, payload, snap, owner):
    """A text-to-image at the current image's size, kept for the workflow's Place step.

    The edited image does not change; the generated picture becomes the background
    the next Compose uses when none is chosen.
    """
    import ruinedfooocus.app.api_runtime as api_runtime
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.integrations.media_paths import media_file_url

    if not (payload.prompt or "").strip():
        raise HTTPException(400, "Describe the background in the prompt first.")
    width, height = snap.current.frame.size
    checkpoint = payload.checkpoint or shared.settings.default_settings.get("base_model")
    try:
        _model_id, selected = api_runtime.resolve_model(f"image/{checkpoint}", "image")
        job = api_runtime.images(
            {
                "prompt": payload.prompt,
                "negative_prompt": payload.negative_prompt,
                "size": f"{width}x{height}",
                "n": 1,
            },
            selected,
            owner=owner,
        )
        result = api_runtime.wait_for_result(job, timeout=1800)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(500, str(error)) from error
    images = _result_images(result)
    if not images:
        raise HTTPException(500, "The background was not generated.")
    with _WORKFLOW_LOCK:
        wf = _WORKFLOWS.get(session_id)
        if wf and wf.get("active"):
            wf["background_path"] = images[0]
            wf["current_step"] = min(wf["current_step"] + 1, len(wf["steps"]) - 1)
    from ruinedfooocus.features.gallery.editor_session import default_store

    enriched = _enrich_snapshot(default_store().snapshot(session_id, owner=owner))
    return {
        "snapshot": enriched,
        "images": [{"path": p, "url": media_file_url(p)} for p in images],
        "background_path": images[0],
    }


def _composition_modes():
    from ruinedfooocus.features.image_processing import composition_native

    modes = list(composition_native.modes())
    if "SRC_OVER" in modes:
        modes.remove("SRC_OVER")
    return ["SRC_OVER", *modes, "masked"]


_SIZE_LOOKUP = threading.Lock()  # One background size lookup at a time.


def _template_costs(template, sizes, unsized, *, own=None, loaded=None):
    """Bytes a workflow's missing files take and its estimated VRAM, as Models ->
    By task shows them; files with unknown sizes are added to unsized."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models import comfy_template_catalogue, model_tasks

    required = [
        item
        for item in comfy_template_catalogue.required_files(template) or []
        if loaded is None or item["name"] in loaded
    ]
    files, download = [], 0
    for item in required:
        local = comfy_template_catalogue.installed_file(item, shared.path_manager)
        size = local.stat().st_size if local is not None else sizes.get(item.get("url"))
        files.append(dict(name=item["name"], folder=item["folder"], bytes=size))
        if local is None and item["name"] != own:
            if size is None:
                download = None
            elif download is not None:
                download += size
    if any(row["bytes"] is None for row in files):
        unsized.append({"files": required})
    return download, model_tasks.vram_estimate(files) if files else None


def _fill_sizes(unsized, cache_dir):
    """Sizes Hugging Face has not told us yet, looked up once in the background."""
    from ruinedfooocus.features.models import model_tasks

    if not unsized or not _SIZE_LOOKUP.acquire(blocking=False):
        return

    def fill():
        try:
            model_tasks.fetch_sizes(unsized, cache_dir)
        finally:
            _SIZE_LOOKUP.release()

    threading.Thread(target=fill, name="rf-editor-workflow-sizes", daemon=True).start()


@router.get("/workflows", dependencies=[Depends(require_owner_mode)])
def get_editor_workflows(checkpoint: str = ""):
    """ComfyUI workflows that run on the current image: the image model's own
    (edit, style reference, inpaint, ControlNet, relight, layers...) and tool
    workflows (upscale, background removal, depth, segmentation...)."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.features.models import comfy_template_catalogue, model_tasks
    from ruinedfooocus.features.generation.template_options import with_targets

    from ruinedfooocus.core.cache_contract import configured_cache_root

    cache_dir = configured_cache_root(shared.path_manager) / "popular"
    sizes = model_tasks.known_sizes(cache_dir)
    unsized = []

    def row(template, title, tags, installed, source, missing=(), model=None, own=None):
        try:
            found = (comfy_templates._run_facts(template) or {}).get("roles", ())
        except Exception:  # Not convertible here: the run reports why.
            found = ()
        download_bytes, vram_bytes = (
            (0, None) if installed else _template_costs(template, sizes, unsized, own=own)
        )
        return dict(
            download_bytes=download_bytes,
            vram_bytes=vram_bytes,
            # What the workflow reads, so the Editor shows only those inputs.
            prompt="positive" in found,
            negative="negative" in found,
            template=template,
            title=title,
            tasks=[tag for tag in tags if tag not in model_tasks.DESCRIPTIVE_TAGS],
            images=len(comfy_templates.image_loaders(template)),
            installed=installed,
            missing=list(missing),
            model=model,
            source=source,
            mask=bool(comfy_templates.mask_inputs(template)),
            options=with_targets(comfy_templates.options(template), template),
        )

    index = comfy_templates.template_index()
    model_rows = []
    if checkpoint:
        for template, title, images in comfy_templates.model_workflows(checkpoint):
            tags = (index.get(template) or {}).get("tags") or []
            if images >= 1:
                # The selected checkpoint stands in for the workflow's base model; a
                # dedicated variant (an edit model) is kept. Missing files (the variant,
                # ControlNet, LoRA, encoder) download on the first run.
                kept = comfy_templates.own_model(template, checkpoint)
                own = None if kept else (template_classes.load().get(template) or {}).get("file")
                loaded = comfy_templates.loaded_names(template)
                missing = [
                    item["name"]
                    for item in comfy_template_catalogue.required_files(template) or []
                    if item["name"] != own
                    and item["name"] in loaded
                    and comfy_template_catalogue.installed_file(item, shared.path_manager) is None
                ]
                model_rows.append(
                    row(template, title, tags, not missing, "model", missing, model=kept, own=own)
                )
        # The page opens on the first: one that is ready, needs one picture, and was made
        # for this very file, before one that downloads another 20 GB model.
        files, chosen = template_classes.load(), Path(checkpoint).name.lower()
        model_rows.sort(
            key=lambda item: (
                not item["installed"],
                item["images"] > 1,
                str((files.get(item["template"]) or {}).get("file") or "").lower() != chosen,
            )
        )
    tool_rows = []
    for entry in comfy_template_catalogue.entries(category="Image tool templates"):
        tags = entry.get("tags") or []
        if "Video" in " ".join(tags) or not comfy_templates.image_loaders(entry["template"]):
            continue
        installed = comfy_template_catalogue.is_installed(entry, shared.path_manager)
        tool_rows.append(row(entry["template"], entry["name"], tags, installed, "tool"))
    # ComfyUI's basic image workflows that need no model (colour curves, mask
    # compositing): they run on the image as they are.
    listed = {item["template"] for item in (*model_rows, *tool_rows)}
    for template, entry in index.items():
        models = [m for m in entry.get("models") or [] if m and m != "None"]
        if (
            template in listed
            or models
            or entry.get("mediaType") != "image"
            or "Node Basics" not in (entry.get("tags") or [])
            or not comfy_templates.image_loaders(template)
        ):
            continue
        title = entry.get("title") or template.replace("_", " ")
        tool_rows.append(row(template, title, entry.get("tags") or [], True, "tool"))
    tool_rows.sort(key=lambda item: not item["installed"])
    if not shared.models.offline:
        _fill_sizes(unsized, cache_dir)
    return {"model": model_rows, "tools": tool_rows}


# The Editor's source kinds and the loader count each needs in a workflow.
_MEDIA_SOURCE_LOADERS = {"video": "videos", "audio": "audios", "3d": "models"}


@router.get("/media-workflows", dependencies=[Depends(require_owner_mode)])
def get_media_workflows(kind: str):
    """ComfyUI workflows that run on a video, audio clip or 3D model as ComfyUI ships
    them (upscale, frame interpolation, video edit and inpaint, audio edit, music
    cover, 3D texturing...), read from the installed templates."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.features.models import comfy_template_catalogue, model_tasks
    from ruinedfooocus.features.generation.template_options import with_targets

    counted = _MEDIA_SOURCE_LOADERS.get(kind)
    if counted is None:
        raise HTTPException(400, f"Unknown source kind: {kind}")
    from ruinedfooocus.core.cache_contract import configured_cache_root

    cache_dir = configured_cache_root(shared.path_manager) / "popular"
    sizes, unsized = model_tasks.known_sizes(cache_dir), []
    rows = []
    for template, entry in comfy_templates.template_index().items():
        inputs = comfy_templates.edit_inputs(template)
        if not inputs or inputs[counted] != 1:
            continue
        loaded = comfy_templates.loaded_names(template)
        missing = [
            item["name"]
            for item in comfy_template_catalogue.required_files(template) or []
            if item["name"] in loaded
            and comfy_template_catalogue.installed_file(item, shared.path_manager) is None
        ]
        try:
            flow = comfy_templates.workflow(template)
            found = comfy_templates.roles(flow)
        except Exception:  # Not runnable with the installed ComfyUI.
            continue
        source_extensions = None
        if kind == "3d" and any(
            node["class_type"] == "Get3DComponents" for node in flow.prompt.values()
        ):
            from ruinedfooocus.features.generation.mesh_tools_pipeline import MESH_SUFFIXES

            source_extensions = list(MESH_SUFFIXES)
        tags = entry.get("tags") or []
        cost = _template_costs(template, sizes, unsized, loaded=loaded) if missing else (0, None)
        rows.append(
            dict(
                template=template,
                title=entry.get("title") or template,
                description=entry.get("description") or "",
                tasks=[tag for tag in tags if tag not in model_tasks.DESCRIPTIVE_TAGS],
                makes=inputs["kind"],
                images=inputs["images"],
                videos=inputs["videos"],
                audios=inputs["audios"],
                models=inputs["models"],
                source_extensions=source_extensions,
                prompt="positive" in found,
                negative="negative" in found,
                voice_ref=False,
                installed=not missing,
                missing=missing,
                download_bytes=0 if not missing else cost[0],
                vram_bytes=None if not missing else cost[1],
                options=with_targets(comfy_templates.options(template), template),
            )
        )
    if kind in ("audio", "video"):
        try:
            from ruinedfooocus.backends.audiocpp import models as audiocpp_models
            from ruinedfooocus.features.generation.audiocpp_pipeline import PREFIX

            from ruinedfooocus.features.generation.template_options import audiocpp_options

            task_filter = (
                audiocpp_models.EDITOR_TASKS
                if kind == "audio"
                else tuple(audiocpp_models.VIDEO_SOURCE_TASKS)
            )
            for entry in audiocpp_models.installed_models(
                task_filter, include_partial=not shared.models.offline
            ):
                settings = audiocpp_models.model_settings(entry["id"])
                if settings is None:
                    continue
                rows.append(
                    dict(
                        template=PREFIX + entry["id"],
                        # The Editor adds the task: "Qwen3-ASR … · audio.cpp (Speech Recognition)".
                        title=f"{entry['name']} · audio.cpp",
                        description=entry.get("description") or "",
                        tasks=[entry["task_label"]],
                        makes=settings["output"],
                        images=0,
                        videos=1 if kind == "video" else 0,
                        audios=1 if kind == "audio" else 0,
                        models=0,
                        prompt=bool(settings["needs_prompt"]),
                        prompt_role=settings["text"],
                        prompt_hint=settings.get("prompt_hint"),
                        negative=False,
                        voice_ref=bool(settings["needs_voice_ref"]),
                        streams=bool(settings.get("streams")),
                        required=settings["required"],
                        installed=True,
                        missing=[],
                        options=audiocpp_options(settings),
                    )
                )
        except Exception:  # audio.cpp is optional.
            pass
    rows.sort(key=lambda row: (not row["installed"], row["title"].lower()))
    if kind == "3d":
        # Mesh tools (decimate, unwrap, render on the GPU; Sculta's inspect and
        # STEP/3MF export): listed after the ComfyUI workflows, in their own order.
        from ruinedfooocus.core.translation_manager import request_locale
        from ruinedfooocus.features.image_processing import mesh_tools

        rows.extend(mesh_tools.editor_rows(request_locale()))
    if not shared.models.offline:
        _fill_sizes(unsized, cache_dir)
    return {"workflows": rows}


@router.get("/capabilities", dependencies=[Depends(require_owner_mode)])
def get_editor_capabilities():
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.image_processing import (
        depth_utilities,
        image_color_tools,
        image_filters,
        image_geometry_tools,
        image_mask_tools,
        image_shaders,
        native_background,
        native_seedvr2,
        native_vision,
        wevisone,
    )

    try:
        rembg_models = list(native_background.local_models(shared.path_manager).keys())
    except Exception:
        rembg_models = []

    try:
        depth_models = [
            {"label": label, "value": value}
            for label, value in native_vision.native_model_choices(shared.path_manager, "depth-map")
        ]
        vision_models = [
            {"label": label, "value": value}
            for label, value in native_vision.native_model_choices(shared.path_manager, "detect")
        ]
        # Segmentation uses SAM models, not the object detectors above.
        segment_models = [
            {"label": label, "value": value}
            for label, value in native_vision.native_model_choices(shared.path_manager, "segment")
        ]
    except Exception:
        depth_models, vision_models, segment_models = [], [], []

    try:
        seedvr2_models = [
            {"label": label, "value": value}
            for label, value in native_seedvr2.model_choices(shared.path_manager)
        ]
    except Exception:
        seedvr2_models = []

    try:
        wevisone_models = [
            {"label": label, "value": value}
            for label, value in wevisone.model_choices(shared.path_manager)
        ]
    except Exception:
        wevisone_models = []

    try:
        coco = list(native_vision.coco_classes())
    except Exception:
        coco = []

    # Installed upscalers first, then the catalogue's, which download on first use.
    from ruinedfooocus.features.generation.automatic_upscale import (
        file_labels,
        registered_upscalers,
    )

    # Scanned now: a run may have downloaded an upscaler since the last scan.
    installed_upscalers = list(shared.path_manager.refresh_upscalers())
    try:
        catalogue_upscalers = sorted(set(registered_upscalers()) - set(installed_upscalers))
    except Exception:  # The catalogue is unreadable: offer what is on disk.
        catalogue_upscalers = []

    # Every catalogue model each tool could use that is not on disk, with its size and
    # an estimated VRAM need: the pickers offer them as downloads.
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.image_processing.tool_downloads import tool_downloads

    try:
        downloads = tool_downloads(
            shared.path_manager,
            configured_cache_root(shared.path_manager) / "popular",
            fetch=not shared.models.offline,
        )
    except Exception:
        downloads = {}

    from ruinedfooocus.features.chat.image_tool_requests import edit_models
    from ruinedfooocus.features.image_editing.edit_tasks import suggested_models

    return {
        "edit_models": suggested_models(edit_models()),
        "downloads": downloads,
        "upscalers": installed_upscalers + catalogue_upscalers,
        "installed_upscalers": installed_upscalers,
        # The names Create gives these files ("2× General (RealESRGAN)").
        "upscaler_labels": file_labels(),
        "rembg_models": rembg_models,
        "depth_models": depth_models,
        "vision_models": vision_models,
        "segment_models": segment_models,
        "seedvr2_models": seedvr2_models,
        "wevisone_models": wevisone_models,
        "coco_classes": coco,
        # Only utilities whose every component has an installed or first-use default;
        # ComfyUI's depth, pose and albedo workflows cover the rest.
        "depth_utilities": [
            {"id": k, "label": depth_utilities.LABELS.get(k, k)}
            for k in depth_utilities.KINDS
            if depth_utilities.runnable(shared.path_manager, k)
        ],
        "filter_modes": [
            {"id": k, "label": image_filters.LABELS.get(k, k)} for k in image_filters.KINDS
        ],
        "shader_effects": image_shaders.page_choices(),
        "curve_interpolations": ["monotone_cubic", "linear"],
        # Blend modes for Compose; SRC_OVER (plain overlay) first as the default.
        "composition_modes": _composition_modes(),
        "transform_operations": [
            "resize",
            "crop",
            "crop-to-mask",
            "pad",
            "rotate",
            "flip",
            "straighten",
        ],
        "transform_fits": ["contain", "stretch", "center-crop"],
        "transform_interpolations": list(image_geometry_tools.INTERPOLATIONS),
        "transform_fsr_versions": ["fsr4", "fsr3", "fsr2", "fsr1"],
        "transform_rotations": ["none", "90 degrees", "180 degrees", "270 degrees"],
        "transform_flips": ["horizontal", "vertical"],
        "transform_padding_styles": ["transparent", "color", "mirror"],
        "color_operations": list(image_color_tools.OPERATIONS),
        "color_blend_modes": list(image_color_tools.BLEND_MODES),
        "color_transfer_methods": list(image_color_tools.TRANSFER_METHODS),
        "color_dithers": list(image_color_tools.DITHERS),
        "color_morphology_operations": list(image_color_tools.MORPHOLOGY_OPERATIONS),
        "mask_operations": list(image_mask_tools.OPERATIONS),
        "mask_channels": list(image_mask_tools.CHANNELS),
    }


@router.post("/sessions", dependencies=[Depends(require_owner_mode)])
def create_editor_session(payload: EditorSessionCreateRequest, request: Request):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core import media_files
    from ruinedfooocus.features.gallery.editor_session import default_store
    from ruinedfooocus.features.gallery.index_store import (
        KIND_ROWS,
        folder_rows,
        index_connection,
    )
    from ruinedfooocus.server.routes.gallery import gallery_folder_paths

    owner = current_request_owner(request)
    source_path: Path | None = None

    if payload.source == "latest":
        last = shared.state.get("last_image")
        # The latest result may be a clip or a model; the Editor opens images only.
        if last and Path(last).is_file() and media_files.suffix_kind(last) == "image":
            source_path = Path(last).resolve()
        else:
            browser = shared.shared_cache.get("browser")
            if browser is not None:
                inside, prefixes = folder_rows(gallery_folder_paths())
                with index_connection(browser) as conn:
                    row = conn.execute(
                        f"SELECT fullpath FROM images WHERE {KIND_ROWS['image']} AND {inside} "
                        "ORDER BY rowid DESC LIMIT 1",
                        prefixes,
                    ).fetchone()
                    if row and Path(row[0]).is_file():
                        source_path = Path(row[0]).resolve()
    elif payload.path:
        candidate = Path(payload.path).expanduser().resolve()
        if candidate.is_file():
            source_path = candidate

    if source_path is None:
        raise HTTPException(404, "No source image is available to open in Editor.")
    if media_files.suffix_kind(source_path) != "image":
        raise HTTPException(415, "The Editor opens images. Open this file from Video, Audio or 3D.")
    if source_path.suffix.lower() != ".exr":  # EXR has its own decoder, not Pillow.
        from PIL import Image

        try:
            # Any unknown suffix counts as an image above; only a readable picture opens.
            with Image.open(source_path) as picture:
                picture.verify()
        except (OSError, ValueError) as error:
            raise HTTPException(415, "This file is not a picture the Editor can open.") from error

    from ruinedfooocus.features.gallery.image_metadata import generation_provenance

    try:
        snapshot = default_store().start(
            source_path,
            provenance=generation_provenance(_file_settings(source_path)) or {},
            owner=owner,
        )
    except ValueError as error:  # Too large, or a kind of picture it cannot keep.
        raise HTTPException(400, str(error)) from error
    return _enrich_snapshot(snapshot)


@router.get("/sessions/{session_id}", dependencies=[Depends(require_owner_mode)])
def get_editor_session(session_id: str, request: Request):

    owner = current_request_owner(request)
    _, snap = _session(session_id, owner)
    return _enrich_snapshot(snap)


@router.post("/sessions/{session_id}/undo", dependencies=[Depends(require_owner_mode)])
def editor_undo(session_id: str, request: Request):

    owner = current_request_owner(request)
    store, snap = _session(session_id, owner)
    updated = store.undo(session_id, snap.revision, owner=owner)
    with _WORKFLOW_LOCK:
        _WORKFLOWS.pop(session_id, None)
    return _enrich_snapshot(updated)


@router.post("/sessions/{session_id}/redo", dependencies=[Depends(require_owner_mode)])
def editor_redo(session_id: str, request: Request):

    owner = current_request_owner(request)
    store, snap = _session(session_id, owner)
    updated = store.redo(session_id, snap.revision, owner=owner)
    with _WORKFLOW_LOCK:
        _WORKFLOWS.pop(session_id, None)
    return _enrich_snapshot(updated)


@router.post("/sessions/{session_id}/save-to-gallery", dependencies=[Depends(require_owner_mode)])
def editor_save_to_gallery(session_id: str, request: Request):
    import shutil

    from PIL import Image, ImageOps
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.image_processing.native_image_formats import needs_preview
    from ruinedfooocus.features.image_processing.source_precision import PLAIN_MODES
    from ruinedfooocus.integrations.media_paths import media_file_url

    owner = current_request_owner(request)
    _, snap = _session(session_id, owner)
    outputs_dir = Path(shared.path_manager.model_paths["temp_outputs_path"]).resolve()
    outputs_dir.mkdir(parents=True, exist_ok=True)
    current = Path(snap.current.path).resolve()
    if current.is_relative_to(outputs_dir):
        # A tool's result is stored there when it is made: no second copy.
        return {
            "path": str(current),
            "filename": current.name,
            "url": media_file_url(current),
            "already": True,
        }
    target = outputs_dir / f"rf-edit-{uuid.uuid4().hex[:10]}.png"
    if needs_preview(current):
        # 16-bit, EXR and AVIF files keep every sample as a copy.
        target = target.with_suffix(current.suffix.lower())
        shutil.copyfile(current, target)
        settings = _file_settings(target)
        width, height = snap.current.frame.size
        metadata = {"width": width, "height": height}
        _list_result(target, metadata | ({"parameters": settings} if settings else {}))
    else:
        with Image.open(current) as img:
            # PNG holds these modes; anything else (CMYK, floating point) as it is shown.
            plain = img.mode in (*PLAIN_MODES, "I;16")
            _save_result(
                ImageOps.exif_transpose(img) if plain else _shown_picture(current), target, snap
            )
    return {"path": str(target), "filename": target.name, "url": media_file_url(target)}


@router.post("/sessions/{session_id}/paint", dependencies=[Depends(require_owner_mode)])
def editor_apply_paint(session_id: str, payload: EditorPaintRequest, request: Request):
    from PIL import Image
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.image_processing.source_precision import painted_source

    owner = current_request_owner(request)
    store, snap = _session(session_id, owner)
    try:
        raw = _decode_png_bytes(payload.image_data)
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            painted = img.convert("RGBA")  # As the page sends it, with or without holes.
    except Exception as error:
        raise HTTPException(400, f"Invalid painted image payload: {error}") from error

    root = configured_cache_root(shared.path_manager) / "editor-sessions"
    root.mkdir(parents=True, exist_ok=True)
    outputs_dir = Path(shared.path_manager.model_paths["temp_outputs_path"]).resolve()
    execution = {"kind": "paint"}
    kept = painted_source(snap.current.path, painted, configured_cache_root(shared.path_manager))
    if kept is None:
        if snap.current.frame.dtype != "uint8":
            execution["precision_conversion"] = "painted 8-bit canvas"
        out_path = root / f"paint-{uuid.uuid4().hex}.png"
        painted.save(out_path, format="PNG")
        if payload.save_to_gallery:
            outputs_dir.mkdir(parents=True, exist_ok=True)
            _save_result(painted, outputs_dir / f"rf-edit-{uuid.uuid4().hex[:10]}.png", snap)
    else:
        pixels, choice = kept
        if snap.current.frame.dtype != str(pixels.dtype):
            execution["precision_conversion"] = f"{snap.current.frame.dtype} to {pixels.dtype}"
        suffix = "." + choice["output_format"]
        if payload.save_to_gallery:
            # One file for the Gallery and the session: these are large.
            outputs_dir.mkdir(parents=True, exist_ok=True)
            out_path = outputs_dir / f"rf-edit-{uuid.uuid4().hex[:10]}{suffix}"
        else:
            out_path = root / f"paint-{uuid.uuid4().hex}{suffix}"
        _write_precise(pixels, choice, out_path, snap)
        if payload.save_to_gallery:
            metadata = {"width": painted.width, "height": painted.height}
            settings = _file_settings(out_path)
            _list_result(out_path, metadata | ({"parameters": settings} if settings else {}))

    ticket = store.capture(
        session_id,
        snap.revision,
        "paint",
        {},
        source_id=snap.current.artifact_id,
        owner=owner,
    )
    updated = store.complete(ticket, out_path, execution=execution, owner=owner)
    with _WORKFLOW_LOCK:
        _WORKFLOWS.pop(session_id, None)
    return _enrich_snapshot(updated)


@router.post("/sessions/{session_id}/histogram", dependencies=[Depends(require_owner_mode)])
def editor_histogram(session_id: str, request: Request):
    from PIL import Image
    from ruinedfooocus.features.image_processing.image_histogram import analyze, capture
    from ruinedfooocus.features.image_processing.source_precision import PLAIN_MODES

    owner = current_request_owner(request)
    _, snap = _session(session_id, owner)
    frame = snap.current.frame
    if frame.dtype == "uint8" and frame.mode in PLAIN_MODES:
        with Image.open(snap.current.path) as img:
            req = capture(img)
    else:
        req = capture(_shown_picture(snap.current.path))
    return analyze(req).as_dict()


@router.post("/sessions/{session_id}/run", dependencies=[Depends(require_owner_mode)])
def editor_run_action(session_id: str, payload: EditorRunRequest, request: Request):
    import ruinedfooocus.app.api_runtime as api_runtime
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.image_processing import (
        depth_utilities,
        image_filters,
        image_shaders,
        wevisone,
    )
    from ruinedfooocus.features.image_processing.source_precision import output_for
    from ruinedfooocus.integrations.media_paths import media_file_url

    owner = current_request_owner(request)
    store, snap = _session(session_id, owner)

    mask_id = None
    if payload.mask_data:
        from PIL import Image

        try:
            raw_mask = _decode_png_bytes(payload.mask_data)
            with Image.open(io.BytesIO(raw_mask)) as readable:
                readable.load()
        except Exception as error:
            raise HTTPException(
                400, "mask_data is not a readable picture; send a PNG as base64 or a data URL."
            ) from error
        mask_dir = configured_cache_root(shared.path_manager) / "editor-sessions"
        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_path = mask_dir / f"mask-{uuid.uuid4().hex}.png"
        with Image.open(io.BytesIO(raw_mask)) as m_img:
            # The brush exports white strokes on transparency at the canvas size; a
            # selection mask is 8-bit grayscale in the source's frame.
            mask = m_img.getchannel("A") if "A" in m_img.getbands() else m_img.convert("L")
            size = snap.current.frame.size  # Upright, as the page shows a phone photo.
            if mask.size != size:
                mask = mask.resize(size, Image.Resampling.BILINEAR)
            mask.save(mask_path, format="PNG")
        mask_ref = store.bind_mask(session_id, mask_path, snap.current.artifact_id, owner=owner)
        mask_id = mask_ref.artifact_id

    context = {
        "session_id": session_id,
        "revision": snap.revision,
        "source_id": snap.current.artifact_id,
    }
    action = payload.action
    if mask_id and action != "rembg":  # There it says what to keep, not what to change.
        context["mask_id"] = mask_id

    opts = dict(payload.options or {})
    keep_rest = bool(opts.pop("keep_rest", False))
    # Pictures that show how something must look ("this phone"), after the edited one; a
    # ComfyUI workflow that takes several images gets the others the same way.
    extra = opts.pop("reference_images", None) or []
    if not isinstance(extra, list) or not all(isinstance(item, str) for item in extra):
        raise HTTPException(400, "reference_images must be a list of images.")
    if extra and action not in ("template", "edit", "inpaint"):
        raise HTTPException(400, f"{action} takes no reference_images.")
    if action == "generate-background":
        return _generate_background(session_id, payload, snap, owner)

    api_payload = {
        "editor_context": context,
        "prompt": payload.prompt,
        "negative_prompt": payload.negative_prompt,
        "n": 1,
    }
    if payload.upscale_width and payload.upscale_height:
        api_payload["size"] = f"{payload.upscale_width}x{payload.upscale_height}"

    if extra:
        api_payload["reference_images"] = [_inline_picture(item) for item in extra]

    compose_manual_record = None
    if action == "upscale":
        if not payload.tool_resource:
            raise HTTPException(400, "Choose an upscale model (tool_resource).")
        # The upscale tool reads its model from the control entry.
        api_payload["controlnet"] = {"type": "upscale", "upscaler": payload.tool_resource or ""}
    elif action == "template":
        # A ComfyUI workflow on the current image: the image model's own (edit,
        # style reference, inpaint...) or a tool workflow run as ComfyUI ships it.
        template = str(opts.pop("template", "") or "")
        if not template:
            raise HTTPException(400, "Choose a ComfyUI workflow.")
        if not mask_id:
            # A masked run is an inpaint request; the mask carries the source.
            api_payload["controlnet"] = {"type": "edit"}
        api_payload["workflow"] = template
        api_payload["as_is"] = bool(opts.pop("as_is", False))
        if opts:
            api_payload["model_options"] = {template: opts}
    elif action == "rembg":
        api_payload["controlnet"] = {"type": "rembg", "force": bool(opts.get("force"))}
        if payload.tool_resource:
            api_payload["rembg_native_model"] = payload.tool_resource
        if mask_id:
            api_payload["rembg_keep"] = str(mask_ref.path)
    elif action in ("depth-map", "detect", "segment"):
        api_payload["controlnet"] = {"type": action}
        if payload.tool_resource:
            api_payload["native_vision_model"] = payload.tool_resource
        api_payload.update(opts)
    elif action in wevisone.KINDS:
        api_payload["controlnet"] = {"type": action}
        if payload.tool_resource:
            api_payload["wevisone_model"] = payload.tool_resource
        api_payload.update(opts)
    elif action in depth_utilities.KINDS:
        api_payload["controlnet"] = {"type": action}
        api_payload.update(opts)
    elif action == "restore-seedvr2":
        api_payload["controlnet"] = {"type": "restore-seedvr2"}
        if payload.tool_resource:
            api_payload["seedvr2_model"] = payload.tool_resource
        api_payload.update(opts)
    elif action == "edit":
        api_payload["controlnet"] = {"type": "edit"}
        if payload.strength is not None:
            api_payload["cn_strength"] = payload.strength
        # Krea 2 edits take a style LoRA and its strength.
        for k in ("image_resize_mode", "krea_style_lora", "krea_style_strength"):
            if k in opts:
                api_payload[k] = opts[k]
    elif action == "outpaint":
        borders = opts.get("borders") or {
            "top": int(opts.get("top", 0)),
            "bottom": int(opts.get("bottom", 0)),
            "left": int(opts.get("left", 0)),
            "right": int(opts.get("right", 0)),
            "feather": int(opts.get("feather", 16)),
        }
        if not any(borders.get(side, 0) > 0 for side in ("top", "bottom", "left", "right")):
            raise HTTPException(400, "Specify at least one positive outpaint border margin.")
        api_payload["borders"] = borders
    elif action in (
        "adjust-image",
        *image_filters.KINDS,
        *image_shaders.KINDS,
    ):
        utility_type = opts.pop("utility_type", None) or (
            "glsl-effect" if action == "adjust-image" else action
        )
        api_payload["controlnet"] = {"type": utility_type}
        api_payload.update(opts)
    elif action in ("image-transform", "image-color", "image-mask"):
        api_payload["controlnet"] = {"type": action}
        _use_second_picture(opts)
        api_payload.update(output_for(action, opts, snap.current.path, snap.current.frame))
        api_payload.update(opts)
    elif action in ("compose", "image-composite"):
        bg_raw = opts.pop("background_path", None)
        if not bg_raw:
            with _WORKFLOW_LOCK:
                bg_raw = (_WORKFLOWS.get(session_id) or {}).get("background_path")
        if not bg_raw:
            raise HTTPException(400, "Choose a background image for composition.")
        bg = Path(bg_raw).expanduser().resolve()
        if not bg.is_file():
            raise HTTPException(404, "Background image not found.")
        fg_path = Path(snap.current.path).resolve()
        if not fg_path.is_file():
            raise HTTPException(404, "Current editor image not found.")
        b64_bg, b64_fg = _inline_file(bg), _inline_file(fg_path)
        # image_composition rejects editor_context/input_image and requires [base, overlay]
        api_payload.pop("editor_context", None)
        api_payload["controlnet"] = {"type": "image-composite"}
        api_payload["composition_images"] = [b64_bg, b64_fg]
        compose_manual_record = "image-composite"
        api_payload.update(opts)
    elif action == "image-grid":
        grid_paths = opts.pop("grid_paths", None) or []
        encoded_images = []
        fg_path = Path(snap.current.path).resolve()
        if fg_path.is_file() and str(fg_path) not in [
            str(Path(p).expanduser().resolve()) for p in grid_paths
        ]:
            encoded_images.append(_inline_file(fg_path))
        for gp in grid_paths:
            p = Path(gp).expanduser().resolve()
            if not p.is_file():
                raise HTTPException(404, f"Grid image not found: {p.name}")
            encoded_images.append(_inline_file(p))
        if not encoded_images:
            raise HTTPException(400, "Select at least one image for Image Grid.")
        api_payload.pop("editor_context", None)
        api_payload["controlnet"] = {"type": "image-grid"}
        api_payload["composition_images"] = encoded_images
        compose_manual_record = "image-grid"
        api_payload.update(opts)
    elif action == "inpaint":
        if mask_id is None and not opts.get("borders"):
            raise HTTPException(
                400, "Draw a mask or configure outpaint borders before running inpaint."
            )
        if opts.get("borders"):
            api_payload["borders"] = opts["borders"]
        # ``strength`` is what the other edits call it: it was ignored without a word.
        if opts.get("inpaint_denoise") is None and payload.strength is not None:
            opts["inpaint_denoise"] = payload.strength
        partial = opts.get("inpaint_denoise")
        if partial is not None and not (isinstance(partial, int | float) and 0 < partial <= 1):
            raise HTTPException(400, "inpaint_denoise must be above 0 and at most 1.")
        for k in ("inpaint_denoise", "inpaint_mask_grow", "image_resize_mode"):
            if k in opts and opts[k] is not None:
                api_payload[k] = opts[k]
    else:
        raise HTTPException(
            400, f"Unknown Editor action: {action}. Use one of: {', '.join(EDITOR_ACTIONS)}."
        )

    needs_checkpoint = action in ("edit", "inpaint", "outpaint") or (
        action == "template" and not api_payload.get("as_is")
    )
    if needs_checkpoint:
        checkpoint = payload.checkpoint or shared.settings.default_settings.get("base_model") or ""
        if checkpoint and not shared.models.get_file("checkpoints", checkpoint):
            installed = shared.models.get_names("checkpoints")
            if installed and not payload.checkpoint:
                checkpoint = installed[0]
        elif not checkpoint:
            installed = shared.models.get_names("checkpoints")
            if installed:
                checkpoint = installed[0]
        try:
            selected = (
                # resolve_model returns the model ID and its entry.
                api_runtime.resolve_model(f"image/{checkpoint}", "image")[1]
                if checkpoint
                else {"kind": "image", "name": "", "family": "SDXL"}
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
    else:
        selected = {"kind": "image", "name": "", "family": "SDXL"}

    if action == "inpaint" and "inpaint_denoise" not in api_payload:
        from ruinedfooocus.features.generation import comfy_templates

        model = selected.get("path") or selected.get("name")
        if (
            _slight_change(payload.prompt)
            and comfy_templates.instruction_edit_template_for(model)
            and not comfy_templates.inpaint_template_for(model)
        ):
            api_payload["inpaint_denoise"] = SUBTLE_STRENGTH

    if (api_payload.get("controlnet") or {}).get("type") == "edit" and action != "template":
        from ruinedfooocus.features.generation import comfy_templates

        by_instruction = comfy_templates.instruction_edit_template_for(
            selected.get("path") or selected.get("name")
        )
        if by_instruction:
            # Mixed with the original: these models have no strength of their own, and do
            # not hear "slightly".
            keep_rest = keep_rest and _one_change(payload.prompt)
            subtle = keep_rest and payload.strength is None and _slight_change(payload.prompt)
            api_payload["edit_strength"] = SUBTLE_STRENGTH if subtle else payload.strength or 1.0
            api_payload["edit_keep"] = keep_rest
            # The changed places whole from the new picture, the rest from the original.
            api_payload["edit_areas"] = keep_rest and _new_shapes(payload.prompt)
            # At a low strength a picture bleached as a whole would show as a gray haze.
            keep_rest = keep_rest or (
                api_payload["edit_strength"] < 1 and _one_change(payload.prompt)
            )
        if by_instruction and keep_rest:
            api_payload["prompt"] = f"{payload.prompt.strip().rstrip('.')}. {KEEP_REST}"
        # A native edit where the model has one, otherwise image-to-image.
        from ruinedfooocus.features.models.image_components import IMG2IMG_DENOISE, edit_control

        control = edit_control(
            selected.get("family"),
            selected.get("name") or "",
            denoise=payload.strength if payload.strength is not None else IMG2IMG_DENOISE,
        )
        api_payload["controlnet"] = control
        if control["type"] == "img2img":
            api_payload.pop("cn_strength", None)

    try:
        job = api_runtime.images(api_payload, selected, owner=owner)
        width, height = snap.current.frame.size
        with generation.listed_job(
            job,
            origin="editor",
            prompt=payload.prompt,
            checkpoint=(selected or {}).get("name") or "",
            width=width,
            height=height,
        ) as files:
            result = api_runtime.wait_for_result(job, timeout=1800)
            files += [str(path) for path in _result_images(result)]
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except HTTPException:
        raise
    except Exception as error:
        if generation.was_stopped(job):
            raise HTTPException(409, "The edit was stopped.") from error
        # Any job failure is reported with its reason, not a bare 500.
        from ruinedfooocus.core.task_errors import describe_error, device_failed

        reason = str(error) or type(error).__name__
        raise HTTPException(
            500, describe_error(error) if device_failed(error) else reason
        ) from error

    images = _result_images(result)
    if compose_manual_record and images:
        out_path = Path(images[0])
        if out_path.is_file():
            ticket = store.capture(
                session_id,
                snap.revision,
                compose_manual_record,
                {},
                source_id=snap.current.artifact_id,
                owner=owner,
            )
            from PIL import Image

            with Image.open(out_path) as output:
                result_size = list(output.size)
            # Composition sets its own canvas and blends the layers; both are intended.
            execution = {
                "kind": compose_manual_record,
                "geometry": {
                    "policy": compose_manual_record,
                    "source": list(ticket.source.frame.size),
                    "result": result_size,
                },
                "alpha_policy": "composited",
            }
            store.complete(ticket, out_path, execution=execution, owner=owner)

    updated_snap = store.snapshot(session_id, owner=owner)
    with _WORKFLOW_LOCK:
        wf = _WORKFLOWS.get(session_id)
        # Only a step that produced a new image moves the workflow on.
        if wf and wf.get("active") and updated_snap.revision != snap.revision:
            idx = wf["current_step"] + 1
            if idx >= len(wf["steps"]):
                wf["active"] = False
                wf["completed"] = True
            else:
                wf["current_step"] = idx

    enriched = _enrich_snapshot(updated_snap)
    ws_manager.broadcast_sync(
        "editor.updated",
        {"session_id": session_id, "snapshot": enriched},
        owner=owner,
    )
    images = _result_images(result)
    return {
        "snapshot": enriched,
        "images": [{"path": str(p), "url": media_file_url(p)} for p in images],
        "notice": _empty_vision_notice(action, images)
        or (
            _unchanged_notice(
                snap.current.path,
                images,
                raw_mask,
                prompt=payload.prompt or "",
                better=_better_model((selected or {}).get("name")),
            )
            if mask_id
            else None
        )
        or _same_notice(action, snap.current.path, images)
        or _smaller_notice(action, snap.current.frame.size, updated_snap.current.frame.size),
    }


def _better_model(used):
    """Whether "Best quality" is installed and was not the model used."""
    from ruinedfooocus.features.chat.image_tool_requests import edit_models
    from ruinedfooocus.features.image_editing.edit_tasks import suggested_models

    try:
        best = suggested_models(edit_models())["best"]
    except Exception:  # A remark about the result never fails the edit.
        return False
    return bool(used and best) and Path(best).name != Path(used).name


def _same_outline(old, new):
    """Whether two pictures ([1, 3, height, width]) show the same thing in the same place:
    letters drawn again as other letters reach 0.98, another content stays under 0.1."""
    import torch

    from ruinedfooocus.backends.comfy.rf_nodes import _blurred

    lines = [
        _blurred((gray - _blurred(gray, 6)).abs(), 3).flatten()
        for gray in (picture.mean(1, keepdim=True) for picture in (old, new))
    ]
    if lines[0].std() < 1e-4 or lines[1].mean() < 0.5 * lines[0].mean():
        return False
    return bool(torch.corrcoef(torch.stack(lines))[0, 1] > 0.7)


def _unchanged_notice(before, images, mask, *, prompt="", better=False):
    """A painted edit whose place looks as before, or still shows what was to go: the model
    did not do it, and "completed" alone sends the user looking for the change."""
    import io

    import numpy as np
    from PIL import Image, ImageOps

    if not images:
        return None
    try:
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import _blurred

        with Image.open(before) as old, Image.open(images[0]) as new:
            if new.has_transparency_data and not old.has_transparency_data:
                return None  # A cutout: the colors stay, what is around them goes.
            old, new = ImageOps.exif_transpose(old).convert("RGB"), new.convert("RGB")
        with Image.open(io.BytesIO(mask)) as painted:
            shape = painted.getchannel("A") if "A" in painted.getbands() else painted.convert("L")
            box = shape.resize(old.size).getbbox()
        if old.size != new.size or box is None:
            return None
        part = min(1.0, 1600 / max(box[2] - box[0], box[3] - box[1]))
        size = [max(16, round(side * part)) for side in (box[2] - box[0], box[3] - box[1])]
        old, new = (
            torch.from_numpy(np.asarray(picture.crop(box).resize(size, 1), "float32") / 255)
            .movedim(-1, 0)
            .unsqueeze(0)
            for picture in (old, new)
        )
        # A changed digit of small text reaches 0.27, the same text drawn again 0.06.
        if _blurred(new - old, 2).abs().amax() > 0.15 or _blurred(new - old, 8).abs().amax() > 0.05:
            if not (REMOVAL.match(prompt) and _same_outline(old, new)):
                return None
            if better:
                return (
                    'It is still there. Paint all of it and run it again, or choose "Best quality".'
                )
            return "It is still there. Paint all of it and run it again."
    except Exception:  # A remark about the result never fails the edit.
        return None
    if better:
        return (
            'Nothing changed in the painted place. Choose "Best quality": it takes minutes, '
            "but it also changes small text."
        )
    return "Nothing changed in the painted place. Say it in full, or run it again."


def _same_notice(action, before, images):
    """A tool run with values that change nothing (no text yet, the picture's own size) said
    "completed" over the same picture."""
    if (
        action not in ("image-transform", "image-color", "adjust-image", "image-curves")
        or not images
    ):
        return None
    from PIL import Image, ImageChops, ImageOps

    try:
        with Image.open(before) as old, Image.open(images[0]) as new:
            old = ImageOps.exif_transpose(old)
            if old.size != new.size:
                return None
            if ImageChops.difference(old.convert("RGBA"), new.convert("RGBA")).getbbox(
                alpha_only=False
            ):
                return None
    except Exception:  # A remark about the result never fails the edit.
        return None
    return "Nothing changed: set the values of this tool first."


def _smaller_notice(action, before, after):
    """An edit model that works at its own size (FLUX.2 Klein: a megapixel) returned a
    smaller picture without a word."""
    if action not in ("edit", "template") or after[0] * after[1] >= 0.95 * before[0] * before[1]:
        return None
    return (
        "The result is smaller than your picture: this model works at its own size. "
        "Use Upscale to enlarge it."
    )


def _empty_vision_notice(action, images):
    """Detection that found nothing returns the picture unchanged, segmentation an empty
    mask or cutout: say so, or it looks as if Run did nothing."""
    if action not in ("detect", "segment") or not images:
        return None
    import json

    from PIL import Image

    try:
        with Image.open(images[0]) as picture:
            source = json.loads(picture.info.get("parameters") or "{}").get("native_vision_source")
    except (OSError, ValueError):
        return None
    if not isinstance(source, dict):
        return None
    found = source.get("count", source.get("instance_count"))
    if found == 0 or source.get("empty") is True:
        return "Nothing was found above the threshold. Lower the threshold or change the class."
    return None


@router.post("/sessions/{session_id}/workflow/start", dependencies=[Depends(require_owner_mode)])
def start_guided_workflow(session_id: str, payload: EditorWorkflowStartRequest):
    if payload.workflow == "background_refine_upscale":
        steps = [
            {"id": "rembg", "label": "Remove background"},
            *(
                [{"id": "generate-background", "label": "Generate a background"}]
                if payload.background == "prompt"
                else []
            ),
            {"id": "compose", "label": "Place on new background"},
            {"id": "edit", "label": "Refine with prompt"},
            {"id": "upscale", "label": "Upscale result"},
        ]
    elif payload.workflow == "refine_upscale":
        steps = [
            {"id": "edit", "label": "Refine with prompt"},
            {"id": "upscale", "label": "Upscale result"},
        ]
    else:
        raise HTTPException(400, f"Unknown guided workflow: {payload.workflow}")

    state = {
        "workflow": payload.workflow,
        "active": True,
        "completed": False,
        "current_step": 0,
        "steps": steps,
    }
    with _WORKFLOW_LOCK:
        _WORKFLOWS[session_id] = state
    return {"guided_workflow": state}


@router.post("/sessions/{session_id}/workflow/skip", dependencies=[Depends(require_owner_mode)])
def skip_guided_workflow_step(session_id: str):
    with _WORKFLOW_LOCK:
        wf = _WORKFLOWS.get(session_id)
        if not wf or not wf.get("active"):
            raise HTTPException(400, "No active guided workflow.")
        idx = wf["current_step"] + 1
        if idx >= len(wf["steps"]):
            wf["active"] = False
            wf["completed"] = True
        else:
            wf["current_step"] = idx
        return {"guided_workflow": dict(wf)}


@router.post("/sessions/{session_id}/workflow/end", dependencies=[Depends(require_owner_mode)])
def end_guided_workflow(session_id: str):
    with _WORKFLOW_LOCK:
        _WORKFLOWS.pop(session_id, None)
    return {"guided_workflow": None}
