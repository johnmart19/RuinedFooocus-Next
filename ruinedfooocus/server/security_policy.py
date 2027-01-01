"""One place for RF's access rules, shared by the REST API, the OpenAI-compatible API,
the tool server and MCP:

- API keys: a valid key always works; with no key stored, only this computer may
  call the API (another computer always needs a key, also after the last key is
  deleted while RF runs).
- Sign-in: failed attempts are limited per address, so a password cannot be guessed
  over the network.
- Guests: they read only files they uploaded or generated, and shared pictures
  (model and workflow previews); never the owner's outputs, uploads or Library.
"""

from __future__ import annotations

import contextvars
import hashlib
import ipaddress
import threading
import time
from pathlib import Path

# Set while MCP calls the API in-process, so the key use is counted once (as MCP's).
# A context variable, unlike a header, cannot be sent by a client.
MCP_INNER: contextvars.ContextVar[bool] = contextvars.ContextVar("rf_mcp_inner", default=False)
# The guest making this request (its account name, "" on a --guest server), or None
# for the owner; set once per request by AccessGuard, read by every file check.
CURRENT_GUEST: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "rf_current_guest", default=None
)


def client_host(request) -> str | None:
    client = getattr(request, "client", None)
    return getattr(client, "host", None) if client is not None else None


def is_local_client(request) -> bool:
    """True for a request from this computer (loopback), or RF's own in-process calls."""
    host = client_host(request)
    # In-process transports carry no address; Starlette's test client says "testclient".
    if host in (None, "testclient", "localhost"):
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False


def api_key_ok(request, given: str, launch_key: str | None, *, count: bool = True) -> bool:
    """The API's rule, for /v1, /tools and /mcp alike."""
    from ruinedfooocus.core import access_store
    from ruinedfooocus.integrations.web_access import same_text

    if launch_key and given and same_text(given, launch_key):
        return True
    key_id = access_store.match_api_key(given) if given else None
    if key_id is not None:
        if count and not MCP_INNER.get():
            access_store.record_key_use(key_id, client_host(request))
        return True
    if launch_key or access_store.read()["api_keys"]:
        return False
    # No key exists: this computer only.
    return is_local_client(request)


def bearer(request) -> str:
    value = request.headers.get("authorization", "")
    return value[7:].strip() if value.lower().startswith("bearer ") else ""


class LoginThrottle:
    """Failed sign-in attempts per key: after limit in WINDOW seconds, wait."""

    LIMIT = 5
    WINDOW = 300.0

    def __init__(self, limit: int | None = None):
        self.LIMIT = limit or self.LIMIT
        self._failures: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: str, now: float) -> list[float]:
        return [t for t in self._failures.get(key, ()) if now - t < self.WINDOW]

    def wait_seconds(self, key: str) -> int:
        """Seconds until this address may try again; 0 when it may now."""
        now = time.monotonic()
        with self._lock:
            stamps = self._recent(key, now)
            if len(stamps) < self.LIMIT:
                return 0
            return max(1, int(self.WINDOW - (now - stamps[0])))

    def failed(self, key: str) -> None:
        with self._lock:
            now = time.monotonic()
            stamps = [*self._recent(key, now), now]
            # Only failures of the last minutes stay, so trying many names fills no memory.
            for old in [k for k in self._failures if not self._recent(k, now)]:
                del self._failures[old]
            self._failures[key] = stamps

    def succeeded(self, key: str) -> None:
        with self._lock:
            self._failures.pop(key, None)


# One name at one address: 5 failures. One address over all names: 20, so guessing
# many names is slow too, without locking out others who share that address.
LOGIN_THROTTLE = LoginThrottle()
ADDRESS_THROTTLE = LoginThrottle(limit=20)


def _name_key(ip: str | None, username: str | None) -> str:
    """One name at one address; a name of any length takes the same room."""
    name = (username or "").strip().lower()
    return f"{ip or ''}|{hashlib.sha256(name.encode('utf-8', 'replace')).hexdigest()}"


def sign_in_wait(ip: str | None, username: str | None) -> int:
    key = _name_key(ip, username)
    return max(LOGIN_THROTTLE.wait_seconds(key), ADDRESS_THROTTLE.wait_seconds(ip or ""))


def sign_in_failed(ip: str | None, username: str | None) -> None:
    LOGIN_THROTTLE.failed(_name_key(ip, username))
    ADDRESS_THROTTLE.failed(ip or "")


def sign_in_succeeded(ip: str | None, username: str | None) -> None:
    LOGIN_THROTTLE.succeeded(_name_key(ip, username))


# --- Guests' files -------------------------------------------------------------------

_GRANTS: dict[str, set[str]] = {}
_GRANTS_LOCK = threading.Lock()


def grant(user: str | None, path) -> None:
    """Let one guest (an owner_key) read a file it uploaded or generated (this run)."""
    if not user:
        return
    try:
        resolved = str(Path(path).resolve())
    except OSError:
        return
    with _GRANTS_LOCK:
        _GRANTS.setdefault(user.lower(), set()).add(resolved)


def granted(user: str | None, path: Path) -> bool:
    if not user:
        return False
    with _GRANTS_LOCK:
        return str(path) in _GRANTS.get(user.lower(), set())


def owner_key(owner) -> str | None:
    """Whose files these are: a signed-in account by name, an anonymous visitor (a
    --guest server without accounts) by its browser session."""
    if not owner:
        return None
    if owner[0] == "ui-login":
        return f"account:{str(owner[1]).lower()}"
    if owner[0] == "ui" and len(owner) > 2:
        return f"session:{owner[2]}"
    return None


def guest_user(request) -> str | None:
    """This guest's file key (owner_key), "" for a guest RF cannot tell apart, or None
    for the owner."""
    from ruinedfooocus.integrations.web_access import authenticated_owner
    from ruinedfooocus.server.auth import session_role

    if session_role(request) == "guest" or getattr(request.app.state, "guest", False):
        return owner_key(authenticated_owner(request)) or ""
    return None


def private_roots() -> list[Path]:
    """Owner folders a guest never reads unless the file is its own."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.core.cache_contract import configured_cache_root
    from ruinedfooocus.integrations.media_paths import upload_folder

    manager = shared.path_manager
    cache = configured_cache_root(manager)
    roots = [Path(upload_folder(manager)), Path(manager.model_paths["temp_outputs_path"])]
    roots += [Path(p) for p in shared.settings.default_settings.get("archive_folders", [])]
    from ruinedfooocus.core import rescue

    roots += rescue.served_paths()  # Results the output folder could not take.
    roots += [
        cache / name
        for name in ("editor-inputs", "editor-sessions", "library-thumbnails", "conversions")
    ]
    out = []
    for root in roots:
        try:
            out.append(root.expanduser().resolve())
        except OSError:
            continue
    return out


def guest_may_read(path: Path, user: str | None = None) -> bool:
    """For a guest: its own files, and anything outside the owner's private folders.
    ``user`` defaults to this request's guest (CURRENT_GUEST)."""
    user = CURRENT_GUEST.get() if user is None else user
    if user is None:
        return True
    if granted(user, path):
        return True
    return not any(path.is_relative_to(root) for root in private_roots())
