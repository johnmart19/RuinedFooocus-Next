"""Access controls shared by the owner UI and restricted guest server."""

import hashlib
from ipaddress import ip_address
import os
import secrets


def validate_web_access(args):
    args.auth = args.auth or os.environ.get("RF_UI_AUTH")
    if args.auth:
        username, separator, password = args.auth.partition("/")
        if not separator or not username.strip() or not password.strip():
            raise SystemExit(
                "Set RF_UI_AUTH or --auth to username/password with both fields nonempty."
            )
    host = args.listen or os.environ.get("RF_SERVER_HOST", "127.0.0.1")
    try:
        local = ip_address(host.strip("[]")).is_loopback
    except ValueError:
        local = host.lower() == "localhost"
    if not local and not args.guest:
        problem = _network_problem(args)
        if problem and getattr(args, "_listen_from_profile", False):
            print(f"Network access is off for this run: {problem}", flush=True)
            args.listen = None
        elif problem:
            raise SystemExit(problem)
    if args.guest and not args.auth:
        from ruinedfooocus.core import access_store

        if not access_store.login_ready():
            raise SystemExit(_SIGN_IN_NEEDED)
    if getattr(args, "share", False):
        raise SystemExit(
            "Public tunnels are disabled. Use authenticated --listen access on your trusted LAN or VPN."
        )
    if args.guest and (args.api or args.mcp):
        raise SystemExit(
            "Guest mode does not expose the owner API or MCP. Start without --api and --mcp."
        )


_SIGN_IN_NEEDED = (
    "Network access needs sign-in: add an owner account and turn on 'Ask for sign-in in"
    " the browser' in Settings -> API & Security, or set RF_UI_AUTH=username/password."
)


def _network_problem(args):
    """Why RF must not listen beyond this PC yet, or None."""
    from ruinedfooocus.core import access_store

    data = access_store.read()
    if not args.auth and not access_store.login_ready(data):
        return _SIGN_IN_NEEDED
    if args.api and not (args.api_key or os.environ.get("RF_API_KEY")) and not data["api_keys"]:
        return (
            "The API on your network needs a key: create one in Settings -> API & Security,"
            " or set --api-key or RF_API_KEY."
        )
    return None


def _session_registry(app):
    return (
        getattr(app.state, "rf_sessions", None)
        if app is not None and hasattr(app, "state")
        else None
    )


# The desktop app's own page: no web site can have one of these addresses.
APP_ORIGINS = ("http://tauri.localhost", "https://tauri.localhost", "tauri://localhost")
# Pages that are RF itself on another address: the desktop app and the development server.
OWN_ORIGINS = (
    *APP_ORIGINS,
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:7860",
    "http://127.0.0.1:7860",
)


def _named_hosts() -> set[str]:
    """The domain names the owner says are RF's (RF_ALLOWED_HOSTS)."""
    names = os.environ.get("RF_ALLOWED_HOSTS", "").split(",")
    return {name.strip().lower() for name in names} - {""}


def _known_name(host: str) -> bool:
    """An address or a name of this PC. A web page can point its own domain at this PC to
    pass for RF; such a name always has a dot."""
    host = host.strip("[]").rstrip(".").lower()
    try:
        ip_address(host)
        return True
    except ValueError:
        pass
    import socket

    own = socket.gethostname().lower()
    return (
        "." not in host
        or host.endswith(".localhost")
        # How a program in a container reaches the PC it runs on.
        or host in ("host.docker.internal", "host.containers.internal")
        or host in (f"{own}.local", f"{own}.lan", f"{own}.home", f"{own}.fritz.box")
        or host in _named_hosts()
    )


def has_api_key(connection) -> bool:
    """Whether the request carries a valid API key. No web page knows one."""
    scheme, _, given = connection.headers.get("authorization", "").partition(" ")
    given = given.strip()
    if scheme.lower() != "bearer" or not given:
        return False
    import sys

    from ruinedfooocus.core import access_store

    args = getattr(sys.modules.get("ruinedfooocus.app.arguments"), "args", None)
    launch_key = getattr(args, "api_key", None) or os.environ.get("RF_API_KEY")
    if launch_key and same_text(given, launch_key):
        return True
    return access_store.match_api_key(given) is not None


NOT_FOR_PAGES = "Another web page may not use RuinedFooocus."
UNKNOWN_NAME = (
    "RuinedFooocus was opened under a name it does not know. Use its address, turn on sign-in, "
    "or start it with this name in the environment variable RF_ALLOWED_HOSTS."
)


def _has_session_token(connection) -> bool:
    """Whether the request carries a token of the desktop app, which no web page knows. The
    app's pictures and videos come "cross-site" without an origin: only the token tells."""
    state = connection.app.state
    given = connection.headers.get("x-rf-token") or connection.query_params.get("token")
    if not given:
        return False
    known = (getattr(state, "session_token", None), getattr(state, "page_token", None))
    return any(token and same_text(given, token) for token in known) or given in (
        getattr(state, "rf_sessions", None) or {}
    )


def from_desktop_app(connection) -> bool:
    """Whether the desktop app's page asks: connected to an RF it did not start, it has no
    token yet, and the browser engine keeps no cookie for it."""
    return connection.headers.get("origin") in APP_ORIGINS


def foreign_page(connection) -> str:
    """Why this request is refused, or "": another web site's page must not use RF. A browser
    adds where a request comes from, and lets every page send to 127.0.0.1. Programs (API,
    MCP) send neither header."""
    from urllib.parse import urlsplit

    headers, scope = connection.headers, connection.scope
    if scope["path"].startswith("/v1/images/") and scope.get("method") in ("GET", "HEAD"):
        return ""  # A result's link: its token is the secret, and other pages may show it.
    if has_api_key(connection) or _has_session_token(connection):
        return ""
    host = connection.url.hostname or ""
    if not _known_name(host) and not ui_login_required(connection):
        return UNKNOWN_NAME
    origin, site = headers.get("origin"), headers.get("sec-fetch-site")
    if origin in OWN_ORIGINS:
        return ""
    if site == "same-origin":
        # The browser says so and no page can. Behind a proxy the names differ all the same.
        return ""
    if origin and origin != "null":
        try:
            sender = (urlsplit(origin).hostname or "").lower()
        except ValueError:
            return NOT_FOR_PAGES
        if sender in _named_hosts() or origin.partition("://")[2] == headers.get("host", ""):
            return ""
        # Over plain http in the network browsers do not say "same-origin"; a proxy may
        # have left out the port.
        return "" if site is None and sender == host.lower() else NOT_FOR_PAGES
    if site in (None, "none"):
        return NOT_FOR_PAGES if origin == "null" else ""
    # A link on another page may open RF's page, not use it.
    opens_the_page = (
        scope.get("method") == "GET"
        and headers.get("sec-fetch-mode") == "navigate"
        and headers.get("sec-fetch-dest") == "document"
        and not scope["path"].startswith(("/api/", "/v1/", "/mcp"))
    )
    return "" if opens_the_page else NOT_FOR_PAGES


# The largest file the page may upload is 2 GiB (a video); the rest is the form around it.
MAX_BODY_BYTES = 2 * 1024**3 + 16 * 1024**2


class BodyLimit:
    """Stops a request that is larger than anything RF accepts while it arrives. A route
    only sees its file once all of it is on the disk."""

    def __init__(self, app, limit=MAX_BODY_BYTES):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        from starlette.exceptions import HTTPException
        from starlette.responses import JSONResponse

        too_large = f"A request may hold {self.limit // 1024**2:,} MiB."
        length = dict(scope["headers"]).get(b"content-length", b"")
        if length.isdigit() and int(length) > self.limit:
            return await JSONResponse({"detail": too_large}, status_code=413)(scope, receive, send)
        taken = 0

        async def counted():
            nonlocal taken
            message = await receive()
            taken += len(message.get("body", b""))
            if taken > self.limit:
                raise HTTPException(413, too_large)
            return message

        return await self.app(scope, counted, send)


def ui_login_required(connection):
    """A desktop token still protects non-local requests and cross-origin browser calls."""
    state = connection.app.state
    if getattr(state, "auth", None) is not None or getattr(state, "guest", False):
        return True
    if not getattr(state, "session_token", None):
        return False

    def loopback(host):
        try:
            return ip_address(host).is_loopback
        except ValueError:
            return host == "localhost"

    if (
        not connection.client
        or not loopback(connection.client.host)
        or not loopback(connection.url.hostname or "")
    ):
        return True
    if connection.headers.get("sec-fetch-site") not in (None, "same-origin", "none"):
        return True
    origin = connection.headers.get("origin")
    scheme = {"ws": "http", "wss": "https"}.get(connection.url.scheme, connection.url.scheme)
    return origin is not None and origin != f"{scheme}://{connection.url.netloc}"


def same_text(given: str, expected: str) -> bool:
    """compare_digest for any text: it refuses strings outside ASCII."""
    return secrets.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


def login_token(request):
    app = getattr(request, "app", None)
    if app is None:
        return None
    sessions = _session_registry(app)
    expected_token = getattr(app.state, "session_token", None) if hasattr(app, "state") else None
    header_token = request.headers.get("x-rf-token")
    if not header_token:
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            header_token = auth_header[7:].strip()
    if not header_token:
        header_token = request.query_params.get("token")
    if expected_token and header_token and same_text(header_token, expected_token):
        return header_token
    # A browser signs in with a cookie, the desktop app with the same token in the request.
    for token in (header_token, request.cookies.get("rf_session")):
        if not token or not sessions or token not in sessions:
            continue
        info = getattr(app.state, "rf_session_info", {}).get(token)
        if info and _session_expired(info):
            # Signed out: unused for a week, or a month after signing in.
            sessions.pop(token, None)
            app.state.rf_session_info.pop(token, None)
            continue
        return token
    return None


SESSION_IDLE_SECONDS = 7 * 24 * 3600
SESSION_MAX_SECONDS = 30 * 24 * 3600


def _session_expired(info, now=None) -> bool:
    import time

    now = time.time() if now is None else now
    created = info.get("created") or now
    last_seen = info.get("last_seen") or created
    return now - last_seen > SESSION_IDLE_SECONDS or now - created > SESSION_MAX_SECONDS


def require_ui_login(request):
    from fastapi import HTTPException

    if ui_login_required(request) and not login_token(request):
        raise HTTPException(401, "UI login required.")


def authenticated_owner(request):
    """Opaque job ownership derived only from a currently valid server login or session token."""
    if request is None:
        return None
    app = getattr(request, "scope", {}).get("app")
    if app is None or not hasattr(app, "state"):
        return None
    token = login_token(request)
    if token is not None:
        sessions = _session_registry(app)
        user = sessions.get(token, "local") if sessions else "local"
        return ("ui-login", str(user), hashlib.sha256(token.encode()).hexdigest())
    session_id = request.headers.get("x-rf-session") or request.cookies.get("rf_session")
    if session_id and not ui_login_required(request):
        return ("ui", "local", str(session_id))
    return None


class PrivateResponses:
    """Do not cache private responses; guest media uses its own checked route."""

    def __init__(self, app, guest=False):
        self.app = app
        self.guest = guest

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        path = scope.get("path", "")
        from starlette.requests import Request
        from ruinedfooocus.app.resource_lifecycle import (
            _REQUEST_OWNER,
            registry,
            latest_ui_requests,
        )
        from ruinedfooocus.core.translation_manager import (
            _REQUEST_LOCALE,
            resolve_locale,
        )

        req = Request(scope)
        owner = authenticated_owner(req)
        if owner is None and not self.guest:
            app = scope.get("app")
            if app is not None and hasattr(app, "state") and not ui_login_required(req):
                owner = ("ui", "local", "default")
        if (
            self.guest
            and path.startswith(
                ("/api/v1/gallery", "/api/v1/models", "/api/v1/chat", "/api/v1/settings")
            )
            and not (scope["method"] == "GET" and path == "/api/v1/models/installed")
        ):
            from starlette.responses import Response

            return await Response(status_code=403, headers={"Cache-Control": "no-store"})(
                scope, receive, send
            )

        requested_locale = req.headers.get("x-rf-locale")
        locale = resolve_locale(value=requested_locale, request=req)
        owner_context = _REQUEST_OWNER.set(owner)
        locale_context = _REQUEST_LOCALE.set(locale)

        async def private_send(message):
            if message["type"] == "http.response.start":
                from starlette.datastructures import MutableHeaders

                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = "private, no-store"
                headers["Referrer-Policy"] = "no-referrer"
                headers["X-Robots-Tag"] = "noindex, nofollow, noarchive"
                if (
                    owner is not None
                    and path.rstrip("/").endswith("/logout")
                    and message.get("status", 500) < 400
                ):
                    registry.cancel_owner(owner)
                    latest_ui_requests.cancel_owner(owner)
            await send(message)

        try:
            await self.app(scope, receive, private_send)
        finally:
            _REQUEST_LOCALE.reset(locale_context)
            _REQUEST_OWNER.reset(owner_context)
