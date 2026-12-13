"""Authentication, session tokens, and guest-mode enforcement for the FastAPI backend."""

import hashlib
import secrets
from typing import Optional

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel


class LoginRequest(BaseModel):
    username: str
    password: str


def _parse_auth(raw: Optional[str]) -> Optional[tuple[str, str]]:
    if not raw:
        return None
    username, sep, password = raw.partition("/")
    if not sep or not username.strip() or not password.strip():
        return None
    return username.strip(), password


def configure_auth(
    app, *, auth: Optional[str] = None, session_token: Optional[str] = None, guest: bool = False
):
    """Attach auth state to FastAPI app.state."""
    app.state.auth = _parse_auth(auth)
    app.state.session_token = session_token or None
    app.state.guest = bool(guest)
    app.state.rf_sessions = {}


def is_authenticated(request: Request) -> bool:
    app = request.app
    auth_required = getattr(app.state, "auth", None) is not None
    session_token = getattr(app.state, "session_token", None)
    if not auth_required and not session_token:
        return True
    from ruinedfooocus.integrations.web_access import login_token

    return login_token(request) is not None


def require_auth(request: Request):
    if not is_authenticated(request):
        raise HTTPException(status_code=401, detail="Authentication required.")


def require_owner_mode(request: Request):
    require_auth(request)
    if getattr(request.app.state, "guest", False):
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
        app = request.app
        auth_cfg = getattr(app.state, "auth", None)
        session_token = getattr(app.state, "session_token", None)
        authed = is_authenticated(request)
        return {
            "authenticated": authed,
            "auth_required": bool(auth_cfg is not None or session_token),
            "login_required": bool(auth_cfg is not None and not authed),
            "guest": bool(getattr(app.state, "guest", False)),
        }

    @router.post("/login")
    def auth_login(payload: LoginRequest, request: Request, response: Response):
        auth_cfg = getattr(request.app.state, "auth", None)
        if auth_cfg is None:
            return {
                "authenticated": True,
                "guest": bool(getattr(request.app.state, "guest", False)),
            }
        expected_user, expected_pass = auth_cfg
        user_ok = secrets.compare_digest(payload.username, expected_user)
        pass_ok = secrets.compare_digest(payload.password, expected_pass)
        if not (user_ok and pass_ok):
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        token = secrets.token_urlsafe(32)
        request.app.state.rf_sessions[token] = expected_user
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
            "guest": bool(getattr(request.app.state, "guest", False)),
        }

    @router.post("/logout")
    def auth_logout(request: Request, response: Response):
        from ruinedfooocus.integrations.web_access import login_token

        token = login_token(request)
        if token:
            request.app.state.rf_sessions.pop(token, None)
        response.delete_cookie("rf_session", path="/")
        return {"authenticated": False}

    return router


def owner_from_websocket(websocket) -> Optional[tuple]:
    """Validate token/cookie on a WebSocket connection and return its owner tuple."""
    app = websocket.app
    expected_token = getattr(app.state, "session_token", None)
    auth_cfg = getattr(app.state, "auth", None)
    sessions = getattr(app.state, "rf_sessions", {})

    token = websocket.query_params.get("token") or websocket.headers.get("x-rf-token")
    if not token:
        auth_header = websocket.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            token = auth_header[7:].strip()

    if expected_token and token and secrets.compare_digest(token, expected_token):
        return ("ui-login", "local", hashlib.sha256(token.encode()).hexdigest())

    cookie_token = websocket.cookies.get("rf_session")
    if cookie_token and cookie_token in sessions:
        user = sessions[cookie_token]
        return ("ui-login", str(user), hashlib.sha256(cookie_token.encode()).hexdigest())

    if expected_token or auth_cfg is not None:
        return None

    session_id = (
        websocket.query_params.get("session") or websocket.headers.get("x-rf-session") or "default"
    )
    return ("ui", "local", str(session_id))
