"""Accounts, API keys and blocked addresses for API & Security, kept in access.json.

The file sits beside the profile's settings.json, like secrets.json, and is never
exported with a profile or returned whole by the API. Passwords are stored as
PBKDF2-SHA256 hashes and API keys as SHA-256 hashes, so neither can be read back.
"""

import copy
import hashlib
import json
import secrets
import time
from pathlib import Path
from threading import RLock

_LOCK = RLock()
ITERATIONS = 240_000
ROLES = ("owner", "guest")
KEY_PREFIX = "rf-"
# Bumped on every save from this process: two saves can share a file time stamp.
generation = 0


# The file RF started with, once the profile was switched: the sign-in, keys and blocked
# addresses that protect the running server must not change with it.
_started_with: Path | None = None
# The last contents that could be read. A file that is damaged or in use for a moment must
# not look like "no accounts", which would open RF.
_last_good: dict | None = None
_last_path: Path | None = None


def keep_for_this_run() -> None:
    """Called before the profile is switched."""
    global _started_with
    if _started_with is None:
        _started_with = _path()


def _path() -> Path:
    if _started_with is not None:
        return _started_with
    try:
        import ruinedfooocus.app.state as shared

        return Path(shared.settings.settings_path).parent / "access.json"
    except (AttributeError, ImportError):
        from ruinedfooocus.app.arguments import args
        from ruinedfooocus.core.paths import settings_path

        return Path(settings_path(getattr(args, "settings", None))).parent / "access.json"


def _empty() -> dict:
    return {
        "accounts": {},
        "api_keys": {},
        "blocked_ips": [],
        "require_login": False,
        "desktop_lock": False,
    }


def _stored(path) -> dict | None:
    """The file's contents, {} without a file, None when it cannot be read now."""
    for wait in (0, 0.02, 0.1):  # Windows refuses for a moment while it is replaced.
        if wait:
            time.sleep(wait)
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            return stored if isinstance(stored, dict) else None
        except FileNotFoundError:
            return {}
        except ValueError:
            return None
        except OSError:
            continue
    return None


def read() -> dict:
    global _last_good, _last_path
    path = _path()
    stored = _stored(path)
    if stored is None:
        if _last_good is not None and _last_path == path:
            return copy.deepcopy(_last_good)
        # Damaged before this start: kept beside the original, and RF says so.
        from ruinedfooocus.core.config_io import load_json

        stored = load_json(path, {}) if path.is_file() else {}
    data = _empty()
    for key, default in data.items():
        if isinstance(stored.get(key), type(default)):
            data[key] = stored[key]
    _last_good, _last_path = copy.deepcopy(data), path
    return data


def _write(data: dict) -> None:
    global generation, _last_good, _last_path
    from ruinedfooocus.core.config_io import save_json

    path = _path()
    save_json(path, data, mode=0o600)  # Whole or not at all, also in a power cut.
    _last_good, _last_path = copy.deepcopy(data), path
    generation += 1


def update(change) -> dict:
    """Apply change(data) under the lock and save; returns the saved data."""
    with _LOCK:
        data = read()
        change(data)
        _write(data)
        return data


def _hash_password(password: str, salt: str, iterations: int = ITERATIONS) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), bytes.fromhex(salt), iterations
    ).hex()


def clean_username(name: str) -> str:
    name = (name or "").strip()
    if not name or len(name) > 64 or any(c in name for c in "/\\:\n\r\t"):
        raise ValueError("Use a username of 1-64 characters without slashes or colons.")
    if name.lower() == "local":
        raise ValueError("'local' is reserved; choose another username.")
    return name


def check_password_rules(password: str) -> None:
    if len(password or "") < 6:
        raise ValueError("Use a password of at least 6 characters.")


def add_account(username: str, password: str, role: str = "owner") -> None:
    username = clean_username(username)
    check_password_rules(password)
    if role not in ROLES:
        raise ValueError("Unknown role.")

    def change(data):
        if username.lower() in (n.lower() for n in data["accounts"]):
            raise ValueError("An account with this name already exists.")
        salt = secrets.token_hex(16)
        data["accounts"][username] = {
            "salt": salt,
            "iterations": ITERATIONS,
            "hash": _hash_password(password, salt),
            "role": role,
            "blocked": False,
            "created": time.time(),
            "last_login": None,
            "last_ip": None,
        }

    update(change)


def set_password(username: str, password: str) -> None:
    check_password_rules(password)

    def change(data):
        account = data["accounts"].get(username)
        if account is None:
            raise KeyError(username)
        account["salt"] = secrets.token_hex(16)
        account["iterations"] = ITERATIONS
        account["hash"] = _hash_password(password, account["salt"])

    update(change)


def verify(username: str, password: str):
    """The account's name and role when the password matches and it isn't blocked."""
    data = read()
    for name, account in data["accounts"].items():
        if name.lower() != (username or "").strip().lower():
            continue
        expected = account.get("hash", "")
        actual = _hash_password(
            password or "", account.get("salt", "00"), int(account.get("iterations", ITERATIONS))
        )
        if secrets.compare_digest(actual, expected) and not account.get("blocked"):
            return name, account.get("role", "owner")
        return None
    # An unknown name takes as long as a wrong password, so timing shows no names.
    _hash_password(password or "", "00", ITERATIONS)
    return None


def record_login(username: str, ip: str | None) -> None:
    def change(data):
        account = data["accounts"].get(username)
        if account is not None:
            account["last_login"] = time.time()
            account["last_ip"] = ip

    update(change)


def owners(data: dict | None = None) -> list[str]:
    data = data or read()
    return [
        n for n, a in data["accounts"].items() if a.get("role") == "owner" and not a.get("blocked")
    ]


def login_ready(data: dict | None = None) -> bool:
    """Sign-in is switched on and at least one usable owner account exists."""
    data = data or read()
    return bool(data["require_login"]) and bool(owners(data))


def new_api_key(name: str) -> tuple[str, str]:
    """Create a key; returns (id, key). The key is shown once and only its hash is kept."""
    name = (name or "").strip()[:64] or "API key"
    key = KEY_PREFIX + secrets.token_urlsafe(32)
    key_id = secrets.token_hex(6)

    def change(data):
        data["api_keys"][key_id] = {
            "name": name,
            "hash": hashlib.sha256(key.encode()).hexdigest(),
            "hint": key[:7] + "…" + key[-4:],
            "created": time.time(),
            "last_used": None,
            "last_ip": None,
            "uses": 0,
        }

    update(change)
    return key_id, key


def match_api_key(key: str):
    """The id of the stored key that matches, or None."""
    if not key:
        return None
    digest = hashlib.sha256(key.encode()).hexdigest()
    for key_id, entry in read()["api_keys"].items():
        if secrets.compare_digest(entry.get("hash", ""), digest):
            return key_id
    return None


# Uses not written yet: {key id: [how many, when, from where]}. Each API call counts one,
# and writing the file for each made parallel calls fail.
_uses: dict[str, list] = {}
_uses_saved = 0.0
SAVE_USES_SECONDS = 60


def record_key_use(key_id: str, ip: str | None) -> None:
    global _uses_saved
    with _LOCK:
        used = _uses.setdefault(key_id, [0, 0.0, None])
        used[:] = [used[0] + 1, time.time(), ip]
        if time.monotonic() - _uses_saved < SAVE_USES_SECONDS and _uses_saved:
            return
        _uses_saved = time.monotonic()
        try:
            update(_add_uses)
            _uses.clear()
        except OSError:  # Counted again with the next call; the call itself goes on.
            pass


def _add_uses(data) -> None:
    for key_id, (count, when, ip) in _uses.items():
        entry = data["api_keys"].get(key_id)
        if entry is not None:
            entry.update(last_used=when, last_ip=ip, uses=int(entry.get("uses", 0)) + count)


def public_view(data: dict | None = None) -> dict:
    """Everything the Settings page shows, without hashes."""
    data = copy.deepcopy(data or read())
    with _LOCK:
        _add_uses(data)
    return {
        "require_login": data["require_login"],
        "desktop_lock": data["desktop_lock"],
        "blocked_ips": list(data["blocked_ips"]),
        "accounts": [
            {
                "username": n,
                "role": a.get("role", "owner"),
                "blocked": bool(a.get("blocked")),
                "created": a.get("created"),
                "last_login": a.get("last_login"),
                "last_ip": a.get("last_ip"),
            }
            for n, a in data["accounts"].items()
        ],
        "api_keys": [
            {
                "id": k,
                "name": e.get("name"),
                "hint": e.get("hint"),
                "created": e.get("created"),
                "last_used": e.get("last_used"),
                "last_ip": e.get("last_ip"),
                "uses": e.get("uses", 0),
            }
            for k, e in data["api_keys"].items()
        ],
    }
