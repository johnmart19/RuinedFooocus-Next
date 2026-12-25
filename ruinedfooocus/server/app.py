"""FastAPI + WebSocket backend application factory and uvicorn server entry point."""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from ruinedfooocus.server.auth import configure_auth, create_auth_router, owner_from_websocket
from ruinedfooocus.server.routes import (
    audiocpp,
    chat,
    editor,
    gallery,
    generation,
    media,
    models,
    prompting,
    sculta,
    settings,
    system,
)
from ruinedfooocus.server.ws import ws_manager

# How long the start's background scans wait for a window to open.
FIRST_PAGE_WAIT = 20


def _default_args():
    from ruinedfooocus.app.arguments import args

    return args


def _resolve_frontend_dist(args) -> Path | None:
    explicit = getattr(args, "frontend_dist", None) or os.environ.get("RF_FRONTEND_DIST")
    if explicit:
        candidate = Path(explicit).expanduser().resolve()
        if (candidate / "index.html").is_file():
            return candidate
    from ruinedfooocus.core.paths import APP_ROOT

    default = APP_ROOT / "frontend" / "dist"
    if (default / "index.html").is_file():
        return default
    return None


def _load_nodes() -> None:
    """ComfyUI's nodes, which the first job needs, while the user looks at the page."""
    try:
        from ruinedfooocus.backends.comfy import workflow_runner

        workflow_runner.ensure_builtin_nodes()
    except Exception as error:  # The first job tries again and reports it.
        logging.debug("ComfyUI's nodes were not loaded ahead: %s", error)


def _stop_leftover_audio() -> None:
    try:
        from ruinedfooocus.backends.audiocpp import server

        server._stop_leftover()
    except Exception:  # No path manager yet (tests) or nothing to stop.
        pass


def _shut_down_runtimes() -> None:
    import sys

    preparation = sys.modules.get("ruinedfooocus.app.preparation_admission")
    if preparation is not None:
        try:
            preparation.preparation_admission.close(wait=False)
        except Exception:
            pass
    audio = sys.modules.get("ruinedfooocus.backends.audiocpp.server")
    if audio is not None:
        try:
            audio.stop()
        except Exception:
            pass


async def _reason_as_answer(request, error):
    """RF raises ValueError with a sentence for the user. A route that does not catch it gave a
    bare "Internal Server Error" instead; the console still gets the whole story."""
    import traceback

    from fastapi.responses import JSONResponse
    from ruinedfooocus.server.auth import session_role

    traceback.print_exception(error)
    # A guest is not told: the sentence may name a file on this PC.
    told = "" if session_role(request) == "guest" else str(error)
    return JSONResponse({"detail": told or "Invalid request."}, status_code=400)


class FailureAnswer:
    """Answers an unexpected error itself. Starlette does it outside every middleware, where
    the desktop app's page may not read the answer."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        from starlette.responses import JSONResponse

        started = False

        async def noted(message):
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        try:
            await self.app(scope, receive, noted)
        except Exception:
            if started:
                raise
            logging.getLogger("uvicorn.error").exception("Exception in ASGI application")
            await JSONResponse({"detail": "Internal Server Error"}, status_code=500)(
                scope, receive, send
            )


def create_server_app(args=None, *, install_legacy_routes=False) -> FastAPI:
    """Build the FastAPI + WebSocket application without forcing GPU initialization."""
    cfg = (
        args
        if args is not None
        else SimpleNamespace(
            auth=None,
            session_token=os.environ.get("RF_SESSION_TOKEN"),
            guest=False,
            api=False,
            api_key=None,
            listen=None,
            port=7860,
            frontend_dist=None,
        )
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        ws_manager.bind_loop(asyncio.get_running_loop())
        # An audio.cpp server a killed RF left running still holds its model's
        # VRAM; stop it now rather than when the next audio or image job starts.
        await asyncio.to_thread(_stop_leftover_audio)
        # RAM/VRAM sampling, and freeing idle models when other programs need them.
        from ruinedfooocus.app import resource_monitor

        monitor = resource_monitor.start()
        try:
            yield
        finally:
            monitor.set()
            # Shutdown: stop waiting for model downloads (they resume next time)
            # and stop audio.cpp, so exit is not held up by either.
            await asyncio.to_thread(_shut_down_runtimes)

    app = FastAPI(
        title="RuinedFooocus Backend",
        version="2.0.0",
        openapi_url="/api/openapi.json",
        docs_url="/api/docs",
        lifespan=lifespan,
    )

    session_token = getattr(cfg, "session_token", None) or os.environ.get("RF_SESSION_TOKEN")
    auth_cfg = getattr(cfg, "auth", None) or os.environ.get("RF_UI_AUTH")
    guest = bool(getattr(cfg, "guest", False))
    configure_auth(app, auth=auth_cfg, session_token=session_token, guest=guest)

    from ruinedfooocus.integrations.web_access import OWN_ORIGINS, BodyLimit, PrivateResponses

    app.add_middleware(BodyLimit)
    app.add_middleware(PrivateResponses, guest=guest)

    from ruinedfooocus.server import access

    app.add_middleware(access.AccessGuard)
    app.add_middleware(FailureAnswer)
    # Outermost: without its headers the desktop app cannot read a refusal or an error, and
    # says that RF does not answer.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(OWN_ORIGINS),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.rf_launch = {
        "api": bool(getattr(cfg, "api", False)),
        "mcp": bool(getattr(cfg, "api", False) and getattr(cfg, "mcp", False)),
        "listen": getattr(cfg, "listen", None) or os.environ.get("RF_SERVER_HOST"),
        "port": getattr(cfg, "port", None),
    }

    from ruinedfooocus.server import console_buffer

    console_buffer.install()
    app.add_exception_handler(ValueError, _reason_as_answer)
    app.include_router(create_auth_router())
    app.include_router(system.router)
    app.include_router(media.router)
    app.include_router(generation.router)
    app.include_router(editor.router)
    app.include_router(gallery.router)
    app.include_router(models.router)
    app.include_router(audiocpp.router)
    app.include_router(sculta.router)
    app.include_router(prompting.router)
    app.include_router(chat.router)
    app.include_router(settings.router)
    app.include_router(access.router)

    @app.websocket("/api/v1/ws")
    async def websocket_endpoint(websocket: WebSocket):
        owner = owner_from_websocket(websocket)
        if owner is None:
            await websocket.close(code=4401)
            return
        from ruinedfooocus.server.auth import session_role

        guest = bool(getattr(app.state, "guest", False)) or session_role(websocket) == "guest"
        client = await ws_manager.connect(websocket, owner, guest=guest)
        sender = asyncio.create_task(ws_manager.send_loop(client))
        try:
            client.push(
                {
                    "type": "system.connected",
                    "timestamp": asyncio.get_running_loop().time(),
                    "payload": {"guest": guest},
                }
            )
            while True:
                msg = await websocket.receive_text()
                if msg == "ping":
                    client.push(
                        {
                            "type": "system.pong",
                            "timestamp": asyncio.get_running_loop().time(),
                            "payload": {},
                        }
                    )
        except WebSocketDisconnect:
            pass
        finally:
            sender.cancel()
            ws_manager.disconnect(client)

    if install_legacy_routes:
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.app.api import add_fastapi
        from ruinedfooocus.integrations.openai_api import (
            install as install_openai,
            validate_options,
        )

        shared.server_app = app
        if getattr(cfg, "api", False):
            api_key = validate_options(cfg)
            install_openai(app, key=api_key)
            access.install_mcp(app)
        add_fastapi(app)

    dist_dir = _resolve_frontend_dist(cfg)
    if dist_dir is not None:
        index_html = dist_dir / "index.html"

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str, request: Request):
            if full_path == "mcp" or full_path.startswith(
                ("api/", "v1/", "tools/", "last_image", "gallery/", "mcp/")
            ):
                raise HTTPException(404, "Not found.")
            candidate = (dist_dir / full_path).resolve() if full_path else index_html
            if full_path and candidate.is_relative_to(dist_dir.resolve()) and candidate.is_file():
                return FileResponse(str(candidate))
            # A missing file or schema is not the page: a program asking for
            # /openapi.json would read the page as an answer.
            name = full_path.rstrip("/").rsplit("/", 1)[-1]
            if "." in name or name in ("api", "v1", "tools", "docs", "redoc"):
                raise HTTPException(404, "Not found.")
            return FileResponse(str(index_html))

    return app


def _open_browser(url):
    """Show the page. A PC without a browser (a server, Docker) goes on without."""

    def open_page():
        import webbrowser

        try:
            webbrowser.open(url)
        except Exception as error:
            logging.debug("No browser was opened: %s", error)

    threading.Thread(target=open_page, name="rf-open-browser", daemon=True).start()


def run_server(args=None):
    """Initialize services, bind the port, start uvicorn, and announce readiness."""
    import uvicorn
    import version
    from ruinedfooocus.app import async_worker as worker, desktop_parent
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.app.startup_port import configure_port
    from ruinedfooocus.backends.comfy.model_paths import register_image_model_paths
    from ruinedfooocus.features.gallery.imagebrowser import ImageBrowser
    from ruinedfooocus.integrations.web_access import validate_web_access

    cfg = args if args is not None else _default_args()
    desktop_parent.watch()
    validate_web_access(cfg)
    register_image_model_paths(shared.path_manager)
    if shared.shared_cache.get("browser") is None:
        try:
            shared.shared_cache["browser"] = ImageBrowser()
        except Exception as error:  # A full or read-only drive: the Gallery tries again.
            print(f"The Gallery index could not be opened: {error}", flush=True)

    configure_port(cfg)
    host = cfg.listen or os.environ.get("RF_SERVER_HOST", "127.0.0.1")
    port = int(cfg.port or 7860)
    display_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    local_url = f"http://{display_host}:{port}/"

    from ruinedfooocus.core import remembered
    from ruinedfooocus.core.cache_contract import configured_cache_root

    if not remembered.activate(configured_cache_root(shared.path_manager)):
        # The cold detector imports both torchvision and SeedVR. Let them mark
        # functions without loading the compiler, before workers share sys.modules.
        from ruinedfooocus.backends.comfy.compiler_later import compiler_later

        try:
            with compiler_later():
                from comfy import model_detection  # noqa: F401
        except ImportError:
            pass  # The model browser also runs during first-time setup.
    worker.start_worker()
    generation._ensure_ws_listener()
    shared.models.update_all_models()

    def scan_in_background():
        # Artwork lookups, inbox sorting and the gallery scan read every model and
        # output. Together with the first page they made it take 10 seconds or more, so
        # they start once it is up (or after a while, when no window opens).
        if system.first_page.wait(FIRST_PAGE_WAIT):
            time.sleep(2)
        _load_nodes()
        if not shared.models.offline:
            shared.models.start_metadata_updates()
        shared.models.start_inbox_sorting()
        if shared.settings.default_settings.get("preload_image_model", False):
            from ruinedfooocus.app import warm_start

            warm_start.preload(shared.settings.default_settings.get("base_model"))
        if shared.shared_cache.get("browser") is not None:
            shared.shared_cache["browser"].update_images(only_if_uninitialized=True)
        from ruinedfooocus.core import leftovers

        try:
            leftovers.prune_now(shared.models)
        except Exception as error:  # Only cleaning up.
            logging.debug("Unfinished copies were not removed: %s", error)

    threading.Thread(target=scan_in_background, name="rf-startup-scans", daemon=True).start()

    app = create_server_app(cfg, install_legacy_routes=True)
    ready_payload = {
        "url": local_url.rstrip("/"),
        "host": display_host,
        "port": port,
        "version": getattr(version, "version", "unknown"),
    }

    class _ReadyServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started:
                print(f"RF_SERVER_READY {json.dumps(ready_payload)}", flush=True)
                wanted = not (
                    getattr(cfg, "backend_only", False) or getattr(cfg, "nobrowser", False)
                )
                if wanted and _resolve_frontend_dist(cfg) is not None:
                    _open_browser(local_url)

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
        # API clients poll a long job every few seconds; uvicorn's 5 s default closed
        # the connection between polls, and the next request failed on it.
        timeout_keep_alive=75,
    )
    server = _ReadyServer(config)
    server.run()
