"""Editor session, canvas paint/mask persistence, guided workflows, and image editing routes."""

import base64
import io
from pathlib import Path
import threading
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request

from ruinedfooocus.server.auth import current_request_owner, require_owner_mode
from ruinedfooocus.server.schemas import (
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


def _decode_png_bytes(data_url: str) -> bytes:
    raw = data_url.split(",", 1)[1] if "," in data_url and data_url.startswith("data:") else data_url
    return base64.b64decode(raw, validate=True)


@router.post("/sessions", dependencies=[Depends(require_owner_mode)])
def create_editor_session(payload: EditorSessionCreateRequest, request: Request):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.gallery.editor_session import default_store
    from ruinedfooocus.features.gallery.index_store import IMAGE_ROWS, index_connection

    owner = current_request_owner(request)
    source_path: Path | None = None

    if payload.source == "latest":
        last = shared.state.get("last_image")
        if last and Path(last).is_file():
            source_path = Path(last).resolve()
        else:
            browser = shared.shared_cache.get("browser")
            if browser is not None:
                with index_connection(browser) as conn:
                    row = conn.execute(
                        f"SELECT fullpath FROM images WHERE {IMAGE_ROWS} ORDER BY rowid DESC LIMIT 1"
                    ).fetchone()
                    if row and Path(row[0]).is_file():
                        source_path = Path(row[0]).resolve()
    elif payload.path:
        candidate = Path(payload.path).expanduser().resolve()
        if candidate.is_file():
            source_path = candidate

    if source_path is None:
        raise HTTPException(404, "No source image is available to open in Editor.")

    from ruinedfooocus.features.gallery.image_metadata import read_metadata

    snapshot = default_store().start(
        source_path,
        provenance=read_metadata(str(source_path)) or {},
        owner=owner,
    )
    return _enrich_snapshot(snapshot)


@router.get("/sessions/{session_id}", dependencies=[Depends(require_owner_mode)])
def get_editor_session(session_id: str, request: Request):
    from ruinedfooocus.features.gallery.editor_session import default_store

    owner = current_request_owner(request)
    try:
        snap = default_store().snapshot(session_id, owner=owner)
    except ValueError as error:
        raise HTTPException(404, str(error)) from error
    except PermissionError as error:
        raise HTTPException(403, str(error)) from error
    return _enrich_snapshot(snap)


@router.post("/sessions/{session_id}/undo", dependencies=[Depends(require_owner_mode)])
def editor_undo(session_id: str, request: Request):
    from ruinedfooocus.features.gallery.editor_session import default_store

    owner = current_request_owner(request)
    store = default_store()
    snap = store.snapshot(session_id, owner=owner)
    updated = store.undo(session_id, snap.revision, owner=owner)
    with _WORKFLOW_LOCK:
        _WORKFLOWS.pop(session_id, None)
    return _enrich_snapshot(updated)


@router.post("/sessions/{session_id}/redo", dependencies=[Depends(require_owner_mode)])
def editor_redo(session_id: str, request: Request):
    from ruinedfooocus.features.gallery.editor_session import default_store

    owner = current_request_owner(request)
    store = default_store()
    snap = store.snapshot(session_id, owner=owner)
    updated = store.redo(session_id, snap.revision, owner=owner)
    with _WORKFLOW_LOCK:
        _WORKFLOWS.pop(session_id, None)
    return _enrich_snapshot(updated)


@router.post("/sessions/{session_id}/paint", dependencies=[Depends(require_owner_mode)])
def editor_apply_paint(session_id: str, payload: EditorPaintRequest, request: Request):
    from PIL import Image
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.gallery.editor_session import default_store

    owner = current_request_owner(request)
    store = default_store()
    snap = store.snapshot(session_id, owner=owner)
    try:
        raw = _decode_png_bytes(payload.image_data)
        with Image.open(io.BytesIO(raw)) as img:
            img.load()
            painted = img.copy()
    except Exception as error:
        raise HTTPException(400, f"Invalid painted image payload: {error}") from error

    root = configured_cache_root(shared.path_manager) / "editor-sessions"
    root.mkdir(parents=True, exist_ok=True)
    out_path = root / f"paint-{uuid.uuid4().hex}.png"
    painted.save(out_path, format="PNG")

    if payload.save_to_gallery:
        outputs_dir = Path(shared.path_manager.model_paths["temp_outputs_path"]).resolve()
        outputs_dir.mkdir(parents=True, exist_ok=True)
        gallery_path = outputs_dir / f"rf-edit-{uuid.uuid4().hex[:10]}.png"
        painted.save(gallery_path, format="PNG")
        browser = shared.shared_cache.get("browser")
        if browser is not None:
            try:
                browser.add_image(
                    str(gallery_path),
                    gallery_path.name,
                    {"width": painted.width, "height": painted.height},
                    commit=True,
                )
            except Exception:
                pass

    ticket = store.capture(
        session_id,
        snap.revision,
        "paint",
        {},
        source_id=snap.current.artifact_id,
        owner=owner,
    )
    updated = store.complete(ticket, out_path, execution={"kind": "paint"}, owner=owner)
    with _WORKFLOW_LOCK:
        _WORKFLOWS.pop(session_id, None)
    return _enrich_snapshot(updated)


@router.post("/sessions/{session_id}/histogram", dependencies=[Depends(require_owner_mode)])
def editor_histogram(session_id: str, request: Request):
    from PIL import Image
    from ruinedfooocus.features.gallery.editor_session import default_store
    from ruinedfooocus.features.image_processing.image_histogram import analyze, capture

    owner = current_request_owner(request)
    snap = default_store().snapshot(session_id, owner=owner)
    with Image.open(snap.current.path) as img:
        req = capture(img)
    return analyze(req).as_dict()


@router.post("/sessions/{session_id}/run", dependencies=[Depends(require_owner_mode)])
def editor_run_action(session_id: str, payload: EditorRunRequest, request: Request):
    import ruinedfooocus.app.api_runtime as api_runtime
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.features.gallery.editor_session import default_store
    from ruinedfooocus.integrations.media_paths import media_file_url

    owner = current_request_owner(request)
    store = default_store()
    snap = store.snapshot(session_id, owner=owner)

    mask_id = None
    if payload.mask_data:
        from PIL import Image

        raw_mask = _decode_png_bytes(payload.mask_data)
        mask_dir = configured_cache_root(shared.path_manager) / "editor-sessions"
        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_path = mask_dir / f"mask-{uuid.uuid4().hex}.png"
        with Image.open(io.BytesIO(raw_mask)) as m_img:
            m_img.load()
            m_img.save(mask_path, format="PNG")
        mask_ref = store.bind_mask(session_id, mask_path, snap.current.artifact_id, owner=owner)
        mask_id = mask_ref.artifact_id

    context = {
        "session_id": session_id,
        "revision": snap.revision,
        "source_id": snap.current.artifact_id,
    }
    if mask_id:
        context["mask_id"] = mask_id

    checkpoint = payload.checkpoint or shared.settings.default_settings.get("base_model") or ""
    selected = (
        api_runtime.resolve_model(f"image/{checkpoint}", "image")
        if checkpoint
        else {"kind": "image", "name": "", "family": "SDXL"}
    )

    api_payload = {
        "editor_context": context,
        "prompt": payload.prompt,
        "negative_prompt": payload.negative_prompt,
        "n": 1,
    }
    if payload.upscale_width and payload.upscale_height:
        api_payload["size"] = f"{payload.upscale_width}x{payload.upscale_height}"

    action = payload.action
    if action == "upscale":
        api_payload["controlnet"] = {"type": "upscale"}
        if payload.tool_resource:
            api_payload["automatic_upscale"] = payload.tool_resource
    elif action == "rembg":
        api_payload["controlnet"] = {"type": "rembg"}
        if payload.tool_resource:
            api_payload["rembg_native_model"] = payload.tool_resource
    elif action == "depth-map":
        api_payload["controlnet"] = {"type": "depth-map"}
        if payload.tool_resource:
            api_payload["native_vision_model"] = payload.tool_resource
    elif action == "restore-seedvr2":
        api_payload["controlnet"] = {"type": "restore-seedvr2"}
        if payload.tool_resource:
            api_payload["seedvr2_model"] = payload.tool_resource
    elif action == "edit":
        api_payload["controlnet"] = {"type": "edit"}
        if payload.strength is not None:
            api_payload["cn_strength"] = payload.strength
    elif action in (
        "adjust-image",
        "image-filters",
        "image-curves",
        "image-shaders",
        "color-operations",
    ):
        api_payload["controlnet"] = {"type": payload.options.get("utility_type", "image-curves")}
        api_payload.update(payload.options)
    elif action == "compose":
        api_payload["controlnet"] = {"type": "compose"}
        api_payload.update(payload.options)
    elif action == "inpaint":
        if mask_id is None and not payload.options.get("borders"):
            raise HTTPException(400, "Draw a mask or configure outpaint borders before running inpaint.")
        if payload.options.get("borders"):
            api_payload["borders"] = payload.options["borders"]

    if payload.options and action not in ("inpaint",):
        for k, v in payload.options.items():
            api_payload.setdefault(k, v)

    try:
        job = api_runtime.images(api_payload, selected, owner=owner)
        result = api_runtime.wait_for_result(job, timeout=1800)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    except RuntimeError as error:
        raise HTTPException(500, str(error)) from error

    updated_snap = store.snapshot(session_id, owner=owner)
    with _WORKFLOW_LOCK:
        wf = _WORKFLOWS.get(session_id)
        if wf and wf.get("active"):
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
    images = result.get("images", []) if isinstance(result, dict) else []
    return {
        "snapshot": enriched,
        "images": [
            {"path": str(p), "url": media_file_url(p)} for p in images
        ],
    }


@router.post("/sessions/{session_id}/workflow/start", dependencies=[Depends(require_owner_mode)])
def start_guided_workflow(session_id: str, payload: EditorWorkflowStartRequest):
    if payload.workflow == "background_refine_upscale":
        steps = [
            {"id": "rembg", "label": "Remove background"},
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
