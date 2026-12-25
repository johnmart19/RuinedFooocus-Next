"""Authentication, session tokens, and guest-mode enforcement for the FastAPI backend."""

import hashlib
import secrets
import time

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel

from ruinedfooocus.integrations.web_access import same_text


class LoginRequest(BaseModel):
    username: str
    password: str


def _parse_auth(raw: str | None) -> tuple[str, str] | None:
    if not raw:
        return None
    username, sep, password = raw.partition("/")
    if not sep or not username.strip() or not password.strip():
        return None
    return username.strip(), password


def configure_auth(
    app, *, auth: str | None = None, session_token: str | None = None, guest: bool = False
):
    """Attach auth state to FastAPI app.state."""
    app.state.legacy_auth = _parse_auth(auth)
    app.state.session_token = session_token or None
    # Tells the desktop app's pictures from another page's; it signs nobody in.
    app.state.page_token = secrets.token_urlsafe(32)
    app.state.guest = bool(guest)
    app.state.rf_sessions = {}
    app.state.rf_session_info = {}
    refresh_login(app)


_ACCOUNTS = ("__accounts__", "")


def refresh_login(app):
    """Recompute whether sign-in is required (launch --auth, or accounts in API & Security).

    app.state.auth is non-None exactly when a browser has to sign in."""
    from ruinedfooocus.core import access_store

    legacy = getattr(app.state, "legacy_auth", None)
    app.state.auth = legacy or (_ACCOUNTS if access_store.login_ready() else None)


def session_role(request: Request) -> str | None:
    """'guest' for a signed-in guest account, otherwise None."""
    from ruinedfooocus.integrations.web_access import login_token

    token = login_token(request)
    info = getattr(request.app.state, "rf_session_info", {}).get(token) if token else None
    return info.get("role") if info else None


def revoke_user(app, username: str) -> int:
    """Sign out every browser signed in as username; returns how many."""
    sessions = getattr(app.state, "rf_sessions", {})
    gone = [t for t, user in sessions.items() if user == username]
    end_sessions(app, gone)
    return len(gone)


def end_sessions(app, tokens) -> None:
    """Forget these sign-ins and close their live connections."""
    from ruinedfooocus.server.ws import ws_manager

    sessions = getattr(app.state, "rf_sessions", {})
    info = getattr(app.state, "rf_session_info", {})
    hashes = set()
    for token in tokens:
        sessions.pop(token, None)
        info.pop(token, None)
        hashes.add(hashlib.sha256(token.encode()).hexdigest())
    if hashes:
        ws_manager.close_where(lambda owner, _ip: owner[0] == "ui-login" and owner[2] in hashes)


def is_authenticated(request: Request) -> bool:
    from ruinedfooocus.integrations.web_access import login_token, ui_login_required

    return not ui_login_required(request) or login_token(request) is not None


def require_auth(request: Request):
    if not is_authenticated(request):
        raise HTTPException(status_code=401, detail="Authentication required.")


def require_owner_mode(request: Request):
    require_auth(request)
    if getattr(request.app.state, "guest", False) or session_role(request) == "guest":
        raise HTTPException(status_code=403, detail="This endpoint is unavailable in guest mode.")


def current_request_owner(request: Request) -> tuple:
    from ruinedfooocus.app.resource_lifecycle import current_owner
    from ruinedfooocus.integrations.web_access import authenticated_owner

    owner = authenticated_owner(request) or current_owner()
    if owner is not None:
        return owner
    session_id = (
        request.headers.get("x-rf-session") or request.cookies.get("rf_session") or "default"
    )
    return ("ui", "local", str(session_id))


def create_auth_router() -> APIRouter:
    router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

    @router.get("/me")
    def auth_me(request: Request):
        from ruinedfooocus.integrations.web_access import (
            from_desktop_app,
            login_token,
            ui_login_required,
        )

        app = request.app
        auth_cfg = getattr(app.state, "auth", None)
        authed = is_authenticated(request)
        # The account this browser signed in with (None for the desktop's own
        # session or a key): the UI then offers Sign out.
        token = login_token(request)
        sessions = getattr(app.state, "rf_sessions", None) or {}
        account = sessions.get(token) if token else None
        return {
            "account": account if isinstance(account, str) else None,
            "authenticated": authed,
            "auth_required": ui_login_required(request),
            "login_required": bool(auth_cfg is not None and not authed),
            "guest": bool(getattr(app.state, "guest", False)) or session_role(request) == "guest",
            "desktop_lock": _desktop_lock(),
            **(
                {"token": app.state.page_token}
                if authed and token is None and from_desktop_app(request)
                else {}
            ),
        }

    @router.post("/login")
    def auth_login(payload: LoginRequest, request: Request, response: Response):
        auth_cfg = getattr(request.app.state, "auth", None)
        if auth_cfg is None:
            return {
                "authenticated": True,
                "guest": bool(getattr(request.app.state, "guest", False)),
            }
        from ruinedfooocus.core import access_store
        from ruinedfooocus.integrations.web_access import from_desktop_app
        from ruinedfooocus.server.security_policy import sign_in_failed, sign_in_succeeded

        ip = request.client.host if request.client else None
        _check_throttle(ip, payload.username)
        legacy = getattr(request.app.state, "legacy_auth", None)
        if (
            legacy is not None
            and same_text(payload.username, legacy[0])
            and same_text(payload.password, legacy[1])
        ):
            expected_user, role = legacy[0], "owner"
        else:
            found = access_store.verify(payload.username, payload.password)
            if found is None:
                sign_in_failed(ip, payload.username)
                raise HTTPException(status_code=401, detail="Invalid username or password.")
            expected_user, role = found
            access_store.record_login(expected_user, ip)
        sign_in_succeeded(ip, payload.username)
        token = secrets.token_urlsafe(32)
        request.app.state.rf_sessions[token] = expected_user
        now = time.time()
        request.app.state.rf_session_info[token] = {
            "user": expected_user,
            "role": role,
            "ip": ip,
            "agent": request.headers.get("user-agent", "")[:160],
            "created": now,
            "last_seen": now,
        }
        response.set_cookie(
            key="rf_session",
            value=token,
            httponly=True,
            samesite="lax",
            path="/",
        )
        return {
            "authenticated": True,
            "username": expected_user,
            "guest": bool(getattr(request.app.state, "guest", False)) or role == "guest",
            **({"token": token} if from_desktop_app(request) else {}),
        }

    @router.post("/unlock")
    def auth_unlock(payload: LoginRequest, request: Request):
        """Check an owner account's password to unlock the desktop window."""
        from ruinedfooocus.core import access_store
        from ruinedfooocus.server.security_policy import sign_in_failed, sign_in_succeeded

        ip = request.client.host if request.client else None
        _check_throttle(ip, payload.username)
        found = access_store.verify(payload.username, payload.password)
        if found is None or found[1] != "owner":
            sign_in_failed(ip, payload.username)
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        sign_in_succeeded(ip, payload.username)
        return {"unlocked": True}

    @router.post("/logout")
    def auth_logout(request: Request, response: Response):
        from ruinedfooocus.integrations.web_access import login_token

        token = login_token(request)
        if token and token in request.app.state.rf_sessions:
            end_sessions(request.app, [token])
        response.delete_cookie("rf_session", path="/")
        return {"authenticated": False}

    return router


def _check_throttle(ip, username) -> None:
    """Refuse a sign-in while this name at this address (or the address) has too many
    recent failures."""
    from ruinedfooocus.server.security_policy import sign_in_wait

    wait = sign_in_wait(ip, username)
    if wait:
        raise HTTPException(
            status_code=429,
            detail=f"Too many failed sign-ins. Try again in {wait} s.",
            headers={"Retry-After": str(wait)},
        )


def _desktop_lock() -> bool:
    from ruinedfooocus.core import access_store

    data = access_store.read()
    return bool(data["desktop_lock"]) and bool(access_store.owners(data))


def owner_from_websocket(websocket) -> tuple | None:
    """Validate token/cookie on a WebSocket connection and return its owner tuple."""
    app = websocket.app
    expected_token = getattr(app.state, "session_token", None)
    from ruinedfooocus.integrations.web_access import ui_login_required

    sessions = getattr(app.state, "rf_sessions", {})

    token = websocket.query_params.get("token") or websocket.headers.get("x-rf-token")
    if not token:
        auth_header = websocket.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()

    if expected_token and token and same_text(token, expected_token):
        return ("ui-login", "local", hashlib.sha256(token.encode()).hexdigest())

    for given in (token, websocket.cookies.get("rf_session")):
        if given and given in sessions:
            user = sessions[given]
            return ("ui-login", str(user), hashlib.sha256(given.encode()).hexdigest())

    if ui_login_required(websocket):
        return None

    session_id = (
        websocket.query_params.get("session") or websocket.headers.get("x-rf-session") or "default"
    )
    return ("ui", "local", str(session_id))
