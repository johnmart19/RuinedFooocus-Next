"""Settings -> API & Security: who may connect, accounts, API keys, live connections, MCP."""

import base64
import hashlib
import json
from pathlib import Path
import os
import socket
import threading
import time
from ipaddress import ip_address

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from ruinedfooocus.core import access_store
from ruinedfooocus.server.auth import end_sessions, refresh_login, require_owner_mode, revoke_user

GUEST_BLOCKED = ("/api/v1/gallery", "/api/v1/models", "/api/v1/chat", "/api/v1/settings")
_SEEN_FOR = 15 * 60
_MAX_CONNECTIONS = 200


def _loopback(ip: str | None) -> bool:
    try:
        return ip_address((ip or "").strip("[]")).is_loopback
    except ValueError:
        return (ip or "").lower() == "localhost"


class _Blocked:
    """access.json's blocked addresses, re-read only when the file changes.

    The stamp includes the store's save counter: a block and an unblock written
    within one file-time tick would otherwise look unchanged.
    """

    def __init__(self):
        self._stamp = None
        self._ips: frozenset = frozenset()

    def get(self) -> frozenset:
        try:
            info = os.stat(access_store._path())
            stamp = (access_store.generation, info.st_mtime_ns, info.st_size)
        except OSError:
            stamp = (access_store.generation, None, None)
        if stamp != self._stamp:
            self._stamp = stamp
            self._ips = frozenset(access_store.read()["blocked_ips"])
        return self._ips


class ConnectionLog:
    """Clients seen in the last 15 minutes: address, who, what, how often."""

    def __init__(self):
        self._lock = threading.Lock()
        self._seen: dict[tuple, dict] = {}

    def record(self, ip: str, who: str, kind: str, agent: str, path: str) -> None:
        now = time.time()
        with self._lock:
            entry = self._seen.get((ip, who, kind))
            if entry is None:
                if len(self._seen) >= _MAX_CONNECTIONS:
                    oldest = min(self._seen, key=lambda k: self._seen[k]["last_seen"])
                    self._seen.pop(oldest)
                entry = self._seen[(ip, who, kind)] = {
                    "ip": ip,
                    "who": who,
                    "kind": kind,
                    "first_seen": now,
                    "requests": 0,
                }
            entry.update(last_seen=now, agent=agent[:160], last_path=path[:120])
            entry["requests"] += 1

    def recent(self) -> list[dict]:
        cutoff = time.time() - _SEEN_FOR
        with self._lock:
            for key in [k for k, e in self._seen.items() if e["last_seen"] < cutoff]:
                self._seen.pop(key)
            rows = [dict(e) for e in self._seen.values()]
        return sorted(rows, key=lambda e: e["last_seen"], reverse=True)


connections = ConnectionLog()
_blocked = _Blocked()


def _who(request: Request) -> tuple[str, str]:
    """(who, kind) for a request: the desktop window, a signed-in account, an API client."""
    app = request.app
    path = request.url.path
    token = request.headers.get("x-rf-token") or request.query_params.get("token")
    expected = getattr(app.state, "session_token", None)
    if expected and token and token == expected:
        return "Desktop app", "desktop"
    if path.startswith("/mcp"):
        return "MCP client", "mcp"
    if path.startswith(("/v1/", "/tools/")):
        return "API client", "api"
    sessions = getattr(app.state, "rf_sessions", {})
    session = token if token in sessions else request.cookies.get("rf_session")
    user = sessions.get(session) if session else None
    if user:
        info = app.state.rf_session_info.get(session)
        if info is not None:
            info["last_seen"] = time.time()
        return str(user), "account"
    return "Browser", "browser"


class AccessGuard:
    """Refuses blocked addresses, keeps guest accounts out of owner pages, logs connections."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        from starlette.requests import HTTPConnection
        from starlette.responses import JSONResponse

        conn = HTTPConnection(scope)
        ip = conn.client.host if conn.client else ""
        if ip and not _loopback(ip) and ip in _blocked.get():
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 4403})
            return await JSONResponse({"detail": "This address is blocked."}, status_code=403)(
                scope, receive, send
            )
        from ruinedfooocus.integrations.web_access import foreign_page

        refused = foreign_page(conn)
        if refused:
            if scope["type"] == "websocket":
                return await send({"type": "websocket.close", "code": 4403})
            return await JSONResponse({"detail": refused}, status_code=403)(scope, receive, send)
        from ruinedfooocus.server.security_policy import CURRENT_GUEST, guest_user

        # Who is asking, for every file check this request makes (guests: own files).
        CURRENT_GUEST.set(guest_user(Request(scope)) if scope["type"] == "http" else None)
        if scope["type"] == "http":
            request = Request(scope)
            who, kind = _who(request)
            connections.record(ip, who, kind, request.headers.get("user-agent", ""), scope["path"])
            from ruinedfooocus.server.auth import session_role

            if (
                session_role(request) == "guest"
                and scope["path"].startswith(GUEST_BLOCKED)
                and not _guest_allowed(scope)
            ):
                return await JSONResponse(
                    {"detail": "Guest accounts can't open this."}, status_code=403
                )(scope, receive, send)
        return await self.app(scope, receive, send)


def _guest_allowed(scope) -> bool:
    """Guests may list installed models to choose one; the rest of Models stays closed."""
    return scope["method"] == "GET" and scope["path"] == "/api/v1/models/installed"


def _lan_addresses() -> list[str]:
    found = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.add(info[4][0])
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.connect(("10.255.255.255", 1))
            found.add(probe.getsockname()[0])
    except OSError:
        pass
    return sorted(ip for ip in found if not _loopback(ip))


router = APIRouter(
    prefix="/api/v1/access", tags=["access"], dependencies=[Depends(require_owner_mode)]
)


class OptionsBody(BaseModel):
    require_login: bool | None = None
    desktop_lock: bool | None = None


class AccountBody(BaseModel):
    username: str
    password: str
    role: str = "owner"


class AccountPatch(BaseModel):
    password: str | None = None
    role: str | None = None
    blocked: bool | None = None


class KeyBody(BaseModel):
    name: str = ""


class IpBody(BaseModel):
    ip: str


def _running(request: Request) -> dict:
    cfg = getattr(request.app.state, "rf_launch", {})
    return {
        "api": bool(cfg.get("api")),
        "mcp": bool(cfg.get("mcp")),
        "listen": cfg.get("listen") or "127.0.0.1",
        "port": cfg.get("port"),
        "legacy_login": getattr(request.app.state, "legacy_auth", None) is not None,
    }


@router.get("/tools")
def tool_overview(request: Request):
    """Every tool, and where it is offered: Chat's model, MCP, the API."""
    from ruinedfooocus.server import tool_catalog

    launch = getattr(request.app.state, "rf_launch", {}) or {}
    return {
        "tools": tool_catalog.rows(),
        "api_running": bool(launch.get("api")),
        "mcp_enabled": bool(launch.get("mcp")),
        "keys": len(access_store.read()["api_keys"]),
    }


@router.get("")
def access_state(request: Request):
    from ruinedfooocus.server.ws import ws_manager

    data = access_store.read()
    app = request.app
    sessions = [
        {
            "id": hashlib.sha256(token.encode()).hexdigest()[:12],
            "user": info["user"],
            "role": info["role"],
            "ip": info["ip"],
            "agent": info["agent"],
            "created": info["created"],
            "last_seen": info["last_seen"],
        }
        for token, info in getattr(app.state, "rf_session_info", {}).items()
    ]
    return {
        **access_store.public_view(data),
        "login_ready": access_store.login_ready(data),
        "running": _running(request),
        "lan_addresses": _lan_addresses(),
        "live_sockets": ws_manager.client_count(),
        "live": _live(app),
        "connections": connections.recent(),
        "sessions": sessions,
    }


def _live(app) -> list[dict]:
    """Open connections now, named like the connection list (desktop app, account, browser)."""
    from ruinedfooocus.server.ws import ws_manager

    desktop = getattr(app.state, "session_token", None)
    desktop_hash = hashlib.sha256(desktop.encode()).hexdigest() if desktop else None
    rows = []
    for row in ws_manager.live():
        owner = row.pop("owner")
        if owner[0] == "ui-login" and owner[2] == desktop_hash:
            row.update(who="Desktop app", kind="desktop")
        elif owner[0] == "ui-login":
            row.update(who=str(owner[1]), kind="account")
        else:
            row.update(who="Browser", kind="browser")
        rows.append(row)
    return sorted(rows, key=lambda r: r["since"])


def _owners_left(data, *, without=None) -> int:
    return sum(1 for name in access_store.owners(data) if name != without)


def _on_network(app) -> bool:
    """Whether this run listens beyond this PC."""
    host = str((getattr(app.state, "rf_launch", None) or {}).get("listen") or "127.0.0.1")
    return host.lower() != "localhost" and not _loopback(host.strip("[]"))


def _launch_login() -> bool:
    """A sign-in given at the start (--auth) protects RF without the accounts."""
    import os
    import sys

    args = getattr(sys.modules.get("ruinedfooocus.app.arguments"), "args", None)
    return bool(getattr(args, "auth", None) or os.environ.get("RF_UI_AUTH"))


@router.put("/options")
def set_options(body: OptionsBody, request: Request):
    def change(data):
        if body.require_login is not None:
            if body.require_login and not access_store.owners(data):
                raise HTTPException(400, "Add an owner account before asking for sign-in.")
            if (
                not body.require_login
                and data["require_login"]
                and _on_network(request.app)
                and not _launch_login()
            ):
                raise HTTPException(
                    400, "RuinedFooocus is open to your network. Turn that off first and restart."
                )
            data["require_login"] = body.require_login
        if body.desktop_lock is not None:
            if body.desktop_lock and not access_store.owners(data):
                raise HTTPException(400, "Add an owner account before locking the app.")
            data["desktop_lock"] = body.desktop_lock

    access_store.update(change)
    refresh_login(request.app)
    return access_state(request)


@router.post("/accounts")
def add_account(body: AccountBody, request: Request):
    try:
        access_store.add_account(body.username, body.password, body.role)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    refresh_login(request.app)
    return access_state(request)


@router.patch("/accounts/{username}")
def change_account(username: str, body: AccountPatch, request: Request):
    data = access_store.read()
    account = data["accounts"].get(username)
    if account is None:
        raise HTTPException(404, "No such account.")
    losing_owner = account.get("role") == "owner" and (
        body.blocked or (body.role is not None and body.role != "owner")
    )
    if losing_owner and (data["require_login"] or data["desktop_lock"]):
        if _owners_left(data, without=username) == 0:
            raise HTTPException(400, "Keep at least one owner account while sign-in is on.")
    try:
        if body.password:
            access_store.set_password(username, body.password)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if body.role is not None and body.role not in access_store.ROLES:
        raise HTTPException(400, "Unknown role.")

    def change(stored):
        entry = stored["accounts"][username]
        if body.role is not None:
            entry["role"] = body.role
        if body.blocked is not None:
            entry["blocked"] = body.blocked

    access_store.update(change)
    if body.blocked or body.password or body.role is not None:
        revoke_user(request.app, username)
    refresh_login(request.app)
    return access_state(request)


@router.delete("/accounts/{username}")
def delete_account(username: str, request: Request):
    data = access_store.read()
    if username not in data["accounts"]:
        raise HTTPException(404, "No such account.")
    if (data["require_login"] or data["desktop_lock"]) and _owners_left(
        data, without=username
    ) == 0:
        raise HTTPException(400, "Keep at least one owner account while sign-in is on.")
    access_store.update(lambda stored: stored["accounts"].pop(username, None))
    revoke_user(request.app, username)
    refresh_login(request.app)
    return access_state(request)


@router.post("/api-keys")
def add_key(body: KeyBody, request: Request):
    key_id, key = access_store.new_api_key(body.name)
    return {"id": key_id, "key": key, "state": access_state(request)}


@router.delete("/api-keys/{key_id}")
def delete_key(key_id: str, request: Request):
    access_store.update(lambda data: data["api_keys"].pop(key_id, None))
    return access_state(request)


@router.post("/blocked-ips")
def block_ip(body: IpBody, request: Request):
    ip = body.ip.strip()
    try:
        ip_address(ip.strip("[]"))
    except ValueError as exc:
        raise HTTPException(400, "Enter an IP address.") from exc
    if _loopback(ip):
        raise HTTPException(400, "This computer's own address can't be blocked.")

    def change(data):
        if ip not in data["blocked_ips"]:
            data["blocked_ips"].append(ip)

    access_store.update(change)
    sessions = request.app.state.rf_session_info
    end_sessions(request.app, [t for t, info in sessions.items() if info.get("ip") == ip])
    from ruinedfooocus.server.ws import ws_manager

    ws_manager.close_where(lambda _owner, client_ip: client_ip == ip)
    return access_state(request)


@router.delete("/blocked-ips/{ip}")
def unblock_ip(ip: str, request: Request):
    access_store.update(
        lambda data: data.__setitem__("blocked_ips", [x for x in data["blocked_ips"] if x != ip])
    )
    return access_state(request)


@router.delete("/sessions/{session_id}")
def sign_out_session(session_id: str, request: Request):
    app = request.app
    for token in list(app.state.rf_session_info):
        if hashlib.sha256(token.encode()).hexdigest()[:12] == session_id:
            end_sessions(app, [token])
            return access_state(request)
    raise HTTPException(404, "That session already ended.")


# --- MCP --------------------------------------------------------------------------------
# A small Model Context Protocol server (Streamable HTTP, JSON responses) whose tools call
# the OpenAI-compatible API, so it needs the API on and uses the same keys.

MCP_PROTOCOL = "2025-06-18"
# What an MCP client is told when it connects (the "instructions" of initialize).
MCP_INSTRUCTIONS = (
    "RuinedFooocus makes images, videos, 3D models, music and speech on this "
    "computer's GPU with installed local models. Call list_models (images, chat, "
    "upscalers, vision) or list_media_models (video, 3D, audio) first and use their "
    "exact model ids. generate_image, edit_image and upscale_image return images; "
    "generate_video, generate_3d and generate_audio wait for the job (up to an hour) "
    "and return the result's file name, and audio as data. Pictures are sent as "
    "image_base64 (PNG or JPEG, at most 32 MB); nothing is read from your files. A "
    "model that needs a picture refuses a call without one. Jobs run one at a time, "
    "so call tools one after another, not in parallel. Write prompts as a short "
    "visual description; keep counts, colors and quoted text literal."
)


# The tools every MCP client sees; video, 3D and audio are added per installed medium
# by mcp_tools(), from the same definitions Chat's model uses.
MCP_TOOLS = [
    {
        "name": "list_models",
        "description": (
            "List RuinedFooocus's image, chat, vision and upscaler models. Groups marked "
            "'downloads on first use' are fetched the first time a request names them. "
            "Video, 3D and audio models: list_media_models."
        ),
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "generation_settings",
        "description": "Describe the styles, sizes and settings RuinedFooocus accepts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "generate_image",
        "description": (
            "Generate an image from a prompt and return it. Write the prompt the way "
            "generation_settings says for the model (tags or plain sentences)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "What to draw."},
                "model": {"type": "string", "description": "Model id from list_models."},
                "size": {"type": "string", "description": "WIDTHxHEIGHT, e.g. 1024x1024."},
                "negative_prompt": {"type": "string"},
                "seed": {"type": "integer", "description": "Repeat a result; -1 is random."},
                "steps": {"type": "integer", "description": "Leave out for the model's own."},
                "cfg": {"type": "number", "description": "Leave out for the model's own."},
                "loras": {
                    "type": "array",
                    "description": "LoRA ids from generation_settings; strength 1 is full.",
                    "items": {
                        "type": "object",
                        "properties": {"name": {"type": "string"}, "strength": {"type": "number"}},
                        "required": ["name"],
                    },
                },
            },
            "required": ["prompt"],
        },
    },
    {
        "name": "list_media_models",
        "description": "List the installed video, 3D and audio (music, sound, speech) models, with what each needs: a prompt, a picture, or both.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "edit_image",
        "description": "Change a picture as the prompt says (an image model that edits) and return it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "What to change."},
                "image_base64": {"type": "string", "description": "The picture, base64."},
                "model": {"type": "string", "description": "Model id from list_models."},
            },
            "required": ["prompt", "image_base64"],
        },
    },
    {
        "name": "upscale_image",
        "description": "Upscale a picture with an installed upscaler (see list_models) and return it.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "An upscaler id from list_models."},
                "image_base64": {"type": "string", "description": "The picture, base64."},
            },
            "required": ["model", "image_base64"],
        },
    },
    {
        "name": "review_image",
        "description": "Look at a picture with an installed vision model and describe it or its issues.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model": {"type": "string", "description": "A vision model id from list_models."},
                "image_base64": {"type": "string", "description": "The picture, base64."},
                "prompt": {"type": "string", "description": "What to look for (optional)."},
            },
            "required": ["model", "image_base64"],
        },
    },
    {
        "name": "process_image",
        "description": (
            "Apply one image utility without diffusion: upscale (the first upscaler, "
            "or the one named in model), remove_background, or restore (SeedVR2)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": ["upscale", "remove_background", "restore"],
                },
                "image_base64": {"type": "string", "description": "The picture, base64."},
                "model": {
                    "type": "string",
                    "description": "Optional: the upscaler, background model or SeedVR2 "
                    "model to use; the first installed one otherwise.",
                },
            },
            "required": ["operation", "image_base64"],
        },
    },
]


def mcp_tools() -> list[dict]:
    """MCP's tools: the fixed ones, then Chat's generate_video / generate_3d /
    generate_audio for each medium with an installed model, with the same names and
    inputs, except that a picture comes as image_base64 (an MCP client attaches none)."""
    from ruinedfooocus.features.chat import media_tools

    tools = list(MCP_TOOLS)
    for tool in media_tools.schemas():
        function = tool["function"]
        properties = dict(function["parameters"]["properties"])
        if properties.pop("picture", None) is not None:
            properties["image_base64"] = {
                "type": "string",
                "description": "A picture (PNG or JPEG, base64) for a model that takes one.",
            }
        tools.append(
            {
                "name": function["name"],
                "description": function["description"].replace(
                    "the app shows the job and its result",
                    "waits for it (up to an hour) and returns the result",
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": properties,
                    "required": ["model"],
                },
            }
        )
    return tools


# A picture sent to a media tool: at most 32 MB of base64 (about 24 MB of image).
MCP_IMAGE_MAX_BASE64 = 32 * 1024 * 1024


async def _generate_media(request: Request, args: dict) -> list[dict]:
    """One media job through Chat's media tools, waited for (up to an hour)."""
    import asyncio
    import base64
    import uuid

    from ruinedfooocus.features.chat import media_tools
    from ruinedfooocus.integrations import openai_api
    from ruinedfooocus.server.routes import generation

    tool = args.get("tool")
    if tool not in media_tools.MEDIA_TOOLS:
        raise RuntimeError("Unknown media tool.")
    attached = []
    if args.get("image_base64"):
        import io

        import ruinedfooocus.app.state as shared
        from PIL import Image, ImageOps

        from ruinedfooocus.integrations.media_paths import upload_folder

        text = str(args["image_base64"])
        if len(text) > MCP_IMAGE_MAX_BASE64:
            raise RuntimeError("image_base64 is larger than 32 MB.")
        try:
            data = base64.b64decode(text.split(",", 1)[-1], validate=False)
            # Only a real picture is kept, saved as PNG whatever was sent.
            picture = Path(upload_folder(shared.path_manager)) / f"mcp-{uuid.uuid4().hex}.png"

            def keep():
                with Image.open(io.BytesIO(data)) as image:
                    # A phone photo says how it is turned; the PNG has it turned already.
                    ImageOps.exif_transpose(image).save(picture, format="PNG")

            await asyncio.to_thread(keep)
        except Exception:
            raise RuntimeError("image_base64 is not a picture.") from None
        attached.append(str(picture))
    owner = ("mcp", request.client.host if request.client else "local")
    try:
        job_id = await asyncio.to_thread(
            media_tools.start,
            tool,
            {
                "model": args.get("model"),
                "prompt": args.get("prompt") or "",
                "picture": "attached" if attached else None,
                "speakers": args.get("speakers") or None,
                "voice": args.get("voice") or None,
                "language": args.get("language") or None,
            },
            attached=attached,
            owner=owner,
            latest=False,
        )
    except media_tools.MediaToolError as error:
        for path in attached:
            Path(path).unlink(missing_ok=True)
        raise RuntimeError(str(error)) from error
    done = False
    try:
        for _ in range(3600):
            with generation._JOBS_LOCK:
                job = dict(generation._JOBS.get(job_id) or {})
            done = job.get("status") in ("completed", "failed", "cancelled")
            if done:
                break
            if await request.is_disconnected():
                raise RuntimeError("The program that asked for this has gone.")
            await asyncio.sleep(1)
        else:
            raise RuntimeError(f"Job {job_id} took longer than an hour.")
    finally:
        if not done:  # Nobody waits for the result any more: free the graphics card.
            from ruinedfooocus.app import async_worker as worker

            worker.interrupt_processing(job_id, owner=owner)
            generation._mark_cancelled(job_id, owner)
        for path in attached:
            try:
                Path(path).unlink(missing_ok=True)
            except OSError:  # A stopped job still reads it; the cache is cleaned later.
                pass
    if job.get("status") != "completed":
        raise RuntimeError(f"Job {job_id} {job.get('status')}: {job.get('error') or ''}")
    out = []
    for item in job.get("images") or []:
        path = Path(item.get("path") or "")
        # Its name in RF's outputs, not a path on this computer; the link lasts a day.
        text = f"Result: {path.name} (saved in RuinedFooocus)"
        if openai_api.publish_result is not None and path.is_file():
            token = openai_api.publish_result(path)
            text += f"\nDownload: {request.url.replace(path='/v1/images/' + token, query='')}"
        out.append({"type": "text", "text": text})
        if path.suffix.lower() in (".wav", ".mp3", ".flac") and path.is_file():
            mime = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac"}[
                path.suffix.lower()
            ]
            out.append(
                {
                    "type": "audio",
                    "data": await asyncio.to_thread(_file_as_base64, path),
                    "mimeType": mime,
                }
            )
    if not out:
        raise RuntimeError("The job finished without a file.")
    return out


def _file_as_base64(path) -> str:
    import base64

    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


async def _while_connected(request: Request, work):
    """The result of ``work``, or its end when the program that asked has gone: a picture
    nobody waits for must not hold the graphics card."""
    import asyncio

    task = asyncio.ensure_future(work)
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=0.5)
            if not task.done() and await request.is_disconnected():
                raise RuntimeError("The program that asked for this has gone.")
        return task.result()
    finally:
        if not task.done():
            task.cancel()
            await asyncio.wait({task})


class UnknownTool(KeyError):
    """No MCP tool has this name."""


async def _call_api(request: Request, method: str, path: str, body=None):
    try:
        import httpx2 as httpx
    except ModuleNotFoundError as error:
        if error.name != "httpx2":
            raise
        # Python 3.10 uses the original HTTPX client.
        import httpx

    import ruinedfooocus.app.state as shared
    from ruinedfooocus.server.security_policy import MCP_INNER

    # The whole app: a tool called through the /v1 API runs in its mounted sub-app,
    # where /v1/... and /tools/... paths do not resolve.
    root = getattr(shared, "server_app", None) or request.app
    headers = {}
    if request.headers.get("authorization"):
        headers["authorization"] = request.headers["authorization"]
    client_host = request.client.host if request.client else "127.0.0.1"
    transport = httpx.ASGITransport(app=root, client=(client_host, 0))
    # The API counts this key use once, as MCP's (a context variable, not a header).
    marker = MCP_INNER.set(True)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://rf.internal", timeout=None
        ) as client:
            reply = await _while_connected(
                request, client.request(method, path, json=body, headers=headers)
            )
    finally:
        MCP_INNER.reset(marker)
    if reply.status_code >= 400:
        try:
            data = reply.json()
            detail = data.get("detail") or (data.get("error") or {}).get("message") or reply.text
        except ValueError:
            detail = reply.text
        raise RuntimeError(f"{reply.status_code}: {detail}")
    return reply.json()


async def _run_tool(request: Request, name: str, args: dict) -> list[dict]:
    import asyncio

    tools = await asyncio.to_thread(mcp_tools)
    schema = next((t["inputSchema"] for t in tools if t["name"] == name), None)
    if schema is not None:
        unknown = sorted(set(args) - set(schema.get("properties") or {}))
        if unknown:
            known = ", ".join(schema.get("properties") or {}) or "none"
            raise RuntimeError(f"Unknown argument: {', '.join(unknown)}. {name} takes: {known}.")
        needed = [
            key
            for key in schema.get("required") or []
            if key != "model" and not (isinstance(args.get(key), str) and args[key].strip())
        ]
        if needed:
            raise RuntimeError(f"{name} needs {' and '.join(needed)} as text.")
    # Compact replies: an agent pays for every token it reads. /v1/models and
    # /v1/capabilities keep the full detail for clients that need it.
    if name == "list_models":
        data = await _call_api(request, "GET", "/v1/models")
        grouped, families = {}, {}
        for model in data.get("data", []):
            kind = model.get("type") or "other"
            if kind in ("video", "3d", "audio"):
                continue  # list_media_models has these, with what each needs.
            if model.get("installed") is False:
                kind += " (downloads on first use)"
            grouped.setdefault(kind, []).append(model["id"])
            if model.get("type") == "image" and model.get("family"):
                families[model["id"]] = model["family"]
        if families:
            # Which family each image model is: generation_settings says how to prompt it.
            grouped["image families"] = families
        return [{"type": "text", "text": json.dumps(grouped, separators=(",", ":"))}]
    if name == "generation_settings":
        data = await _call_api(request, "GET", "/v1/capabilities")
        sizes = {
            model_id: [
                size.split(" ", 1)[0] for size in info.get("resolutions", []) if size[:1].isdigit()
            ]
            for model_id, info in (data.get("models") or {}).items()
            if info.get("type") == "image"
        }
        from ruinedfooocus.features.prompting.one_button.prompt_formats import (
            WRITING_RULES,
            family_format,
        )

        prompts = {
            model_id: f"{info['family']}: {WRITING_RULES[family_format(info['family'])]}"
            for model_id, info in (data.get("models") or {}).items()
            if info.get("type") == "image" and info.get("family")
        }
        summary = {
            "generate_image": (
                "prompt (required), model (an image id), size (WIDTHxHEIGHT), "
                "negative_prompt, seed, steps, cfg, loras [{name, strength}]"
            ),
            "sizes": sizes,
            # How to write the prompt for each model: tags or plain sentences.
            "prompt_style": prompts,
            "loras": (data.get("loras") or [])[:60],
        }
        return [{"type": "text", "text": json.dumps(summary, separators=(",", ":"))}]
    if name == "list_media_models":
        import asyncio

        from ruinedfooocus.features.chat import media_tools

        listed = await asyncio.to_thread(
            lambda: {media: media_tools.installed(media) for media in ("video", "3d", "audio")}
        )

        # Compact: an agent pays for every token; empty fields and long voice lists go.
        def brief(item):
            item = {k: v for k, v in item.items() if v not in (None, "", [], False)}
            speakers = item.get("speakers")
            if isinstance(speakers, list) and len(speakers) > 12:
                item["speakers"] = speakers[:12] + [f"(+{len(speakers) - 12} more)"]
            return item

        listed = {media: [brief(item) for item in items] for media, items in listed.items()}
        return [{"type": "text", "text": json.dumps(listed, separators=(",", ":"))}]
    from ruinedfooocus.features.chat import media_tools

    if name in media_tools.MEDIA_TOOLS:
        return await _generate_media(request, {**args, "tool": name})
    if name in ("upscale_image", "review_image", "edit_image", "process_image"):
        image = str(args.get("image_base64") or "")
        if len(image) > MCP_IMAGE_MAX_BASE64:
            raise RuntimeError("image_base64 is larger than 32 MB.")
        if not image.startswith("data:"):
            try:
                image = f"data:{_image_mime(image)};base64,{image}"
            except ValueError as error:
                raise RuntimeError(
                    "image_base64 can't be read: send a PNG, JPEG or WebP file as base64."
                ) from error
        if name in ("upscale_image", "review_image") and not args.get("model"):
            kind = "an upscaler" if name == "upscale_image" else "a vision model"
            raise RuntimeError(f"model is required: {kind} id from list_models.")
        if name == "process_image":
            return await _process_image(
                request, image, str(args.get("operation") or ""), str(args.get("model") or "")
            )
        if name == "edit_image":
            body = {
                "prompt": str(args.get("prompt") or ""),
                "images": [{"image_url": image}],
                "response_format": "b64_json",
            }
            if args.get("model"):
                body["model"] = str(args["model"])
            data = await _call_api(request, "POST", "/v1/images/edits", body)
            images = [d for d in data.get("data", []) if d.get("b64_json")]
            if not images:
                raise RuntimeError("The edit returned no image.")
            return [
                {"type": "image", "data": d["b64_json"], "mimeType": _image_mime(d["b64_json"])}
                for d in images
            ]
        if name == "review_image":
            body = {"model": str(args.get("model") or ""), "input_image": image}
            if args.get("prompt"):
                body["prompt"] = str(args["prompt"])
            data = await _call_api(request, "POST", "/tools/image_review", body)
            return [{"type": "text", "text": str(data.get("feedback") or "")}]
        body = {
            "model": str(args.get("model") or ""),
            "input_image": image,
            "response_format": "b64_json",
        }
        data = await _call_api(request, "POST", "/tools/image_upscale", body)
        images = [d for d in data.get("data", []) if d.get("b64_json")]
        if not images:
            raise RuntimeError("The upscale returned no image.")
        return [
            {"type": "image", "data": d["b64_json"], "mimeType": _image_mime(d["b64_json"])}
            for d in images
        ]
    if name == "generate_image":
        body = {"prompt": str(args.get("prompt") or ""), "response_format": "b64_json", "n": 1}
        for key in ("model", "size", "negative_prompt"):
            if args.get(key):
                body[key] = args[key]
        for key in ("seed", "steps", "cfg", "loras"):
            if args.get(key) is not None:
                body[key] = args[key]
        data = await _call_api(request, "POST", "/v1/images/generations", body)
        images = [d for d in data.get("data", []) if d.get("b64_json")]
        if not images:
            raise RuntimeError("The generation returned no image.")
        return [
            {"type": "image", "data": d["b64_json"], "mimeType": _image_mime(d["b64_json"])}
            for d in images
        ]
    raise UnknownTool(name)


# MCP process_image operations, as the Editor's actions.
_PROCESS_ACTIONS = {
    "upscale": "upscale",
    "remove_background": "rembg",
    "restore": "restore-seedvr2",
}


async def _process_image(request: Request, image: str, operation: str, model: str) -> list[dict]:
    """An image utility as the Editor runs it (no Chat model involved): the picture
    opens an Editor session and the action runs on it with the chosen or first model."""
    import asyncio
    import io
    import uuid

    action = _PROCESS_ACTIONS.get(operation)
    if action is None:
        raise RuntimeError("operation: upscale, remove_background or restore.")

    def run():
        from PIL import Image, ImageOps

        from ruinedfooocus.core.cache_contract import configured_cache_root
        from ruinedfooocus.server.routes import editor
        from ruinedfooocus.server.schemas import EditorRunRequest, EditorSessionCreateRequest

        raw = base64.b64decode(image.split(",", 1)[1] if image.startswith("data:") else image)
        root = configured_cache_root() / "editor-inputs"
        root.mkdir(parents=True, exist_ok=True)
        path = root / (uuid.uuid4().hex + ".png")
        with Image.open(io.BytesIO(raw)) as picture:
            ImageOps.exif_transpose(picture).save(path)  # Upright, as the photo shows.
        resource = model or None
        if resource is None:
            caps = editor.get_editor_capabilities()
            choices = {
                "upscale": caps.get("upscalers") or [],
                "rembg": caps.get("rembg_models") or [],
                "restore-seedvr2": [c["value"] for c in caps.get("seedvr2_models") or []],
            }[action]
            resource = choices[0] if choices else None
            if action == "upscale" and not caps.get("installed_upscalers"):
                # None on disk yet: a general 2x model, downloaded on first use.
                resource = next((c for c in choices if "RealESRGAN_x2" in c), resource)
        if action == "upscale" and not resource:
            raise RuntimeError("No upscaler is available: add one in Models.")
        snapshot = editor.create_editor_session(
            EditorSessionCreateRequest(source="upload", path=str(path)), request
        )
        result = editor.editor_run_action(
            snapshot["session_id"], EditorRunRequest(action=action, tool_resource=resource), request
        )
        return [Path(item["path"]) for item in result.get("images") or []]

    try:
        paths = await asyncio.to_thread(run)
    except HTTPException as error:
        raise RuntimeError(str(error.detail)) from error
    out = []
    for path in paths:
        if path.is_file():
            data = base64.b64encode(path.read_bytes()).decode("ascii")
            out.append({"type": "image", "data": data, "mimeType": _image_mime(data)})
    if not out:
        raise RuntimeError("The tool returned no image.")
    return out


async def run_tool(request: Request, name: str, args: dict) -> list[dict]:
    """One tool, as MCP runs it: for the API's /v1/rf/tools/{name}."""
    return await _run_tool(request, name, args)


def _image_mime(b64: str) -> str:
    """The picture's real type from its first bytes (PNG, JPEG or WebP)."""
    head = base64.b64decode(b64[:24] + "=" * (-len(b64[:24]) % 4), validate=False)
    if head.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _api_key_ok(request: Request) -> bool:
    """The API's rule (security_policy.api_key_ok)."""
    from ruinedfooocus.server.security_policy import api_key_ok, bearer

    return api_key_ok(
        request, bearer(request), getattr(request.app.state, "rf_openai_api_key", None)
    )


def install_mcp(app) -> None:
    """Serve MCP at /mcp. Call only when the API is installed."""

    def _reply(msg_id, result=None, error=None):
        out = {"jsonrpc": "2.0", "id": msg_id}
        if error is not None:
            out["error"] = error
        else:
            out["result"] = result
        return out

    async def handle(message: dict, request: Request):
        if not isinstance(message, dict) or not isinstance(message.get("method"), str):
            return _reply(None, error={"code": -32600, "message": "Invalid Request."})
        method = message.get("method")
        msg_id = message.get("id")
        if msg_id is None:  # a notification needs no reply
            return None
        params = message.get("params") or {}
        if not isinstance(params, dict):
            return _reply(msg_id, error={"code": -32602, "message": "Invalid params."})
        if method == "initialize":
            import version

            return _reply(
                msg_id,
                {
                    "protocolVersion": params.get("protocolVersion") or MCP_PROTOCOL,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "RuinedFooocus", "version": str(version.version)},
                    "instructions": MCP_INSTRUCTIONS,
                },
            )
        if method == "ping":
            return _reply(msg_id, {})
        if method == "tools/list":
            import asyncio

            return _reply(msg_id, {"tools": await asyncio.to_thread(mcp_tools)})
        if method == "tools/call":
            try:
                content = await _run_tool(
                    request, str(params.get("name")), params.get("arguments") or {}
                )
                return _reply(msg_id, {"content": content, "isError": False})
            except UnknownTool:
                return _reply(msg_id, error={"code": -32602, "message": "Unknown tool."})
            except Exception as exc:  # report tool failures to the client, not as HTTP errors
                return _reply(
                    msg_id, {"content": [{"type": "text", "text": str(exc)}], "isError": True}
                )
        return _reply(msg_id, error={"code": -32601, "message": f"Unknown method {method}."})

    from fastapi.responses import JSONResponse, Response

    @app.post("/mcp", include_in_schema=False)
    async def mcp_endpoint(request: Request):
        if not request.app.state.rf_launch["mcp"]:
            raise HTTPException(404, "MCP is disabled.")
        origin = request.headers.get("origin")
        # A local API can accept keyless native clients. A browser from another
        # origin must not invoke tools by posting a simple cross-origin request.
        from ruinedfooocus.integrations.web_access import has_api_key

        own = f"{request.url.scheme}://{request.url.netloc}"
        if origin is not None and origin != own and not has_api_key(request):
            raise HTTPException(403, "MCP request origin is not allowed.")
        if not _api_key_ok(request):
            return JSONResponse(
                {"detail": "Invalid API key."},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        try:
            payload = await request.json()
        except ValueError:
            return JSONResponse(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                status_code=400,
            )
        if isinstance(payload, list):
            if not payload:
                return JSONResponse(
                    _reply(None, error={"code": -32600, "message": "Invalid Request."})
                )
            replies = [r for m in payload if (r := await handle(m, request)) is not None]
            return JSONResponse(replies) if replies else Response(status_code=202)
        reply = await handle(payload, request)
        return JSONResponse(reply) if reply is not None else Response(status_code=202)

    @app.get("/mcp", include_in_schema=False)
    def mcp_stream(request: Request):
        if not request.app.state.rf_launch["mcp"]:
            raise HTTPException(404, "MCP is disabled.")
        return Response(status_code=405, headers={"Allow": "POST"})
