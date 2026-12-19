"""Accounts, API keys and blocked addresses for API & Security, kept in access.json.

The file sits beside the profile's settings.json, like secrets.json, and is never
exported with a profile or returned whole by the API. Passwords are stored as
PBKDF2-SHA256 hashes and API keys as SHA-256 hashes, so neither can be read back.
"""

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


def _path() -> Path:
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


def read() -> dict:
    data = _empty()
    try:
        stored = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return data
    if isinstance(stored, dict):
        for key, default in data.items():
            if isinstance(stored.get(key), type(default)):
                data[key] = stored[key]
    return data


def _write(data: dict) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(".access.json.tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)
    global generation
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


def record_key_use(key_id: str, ip: str | None) -> None:
    def change(data):
        entry = data["api_keys"].get(key_id)
        if entry is not None:
            entry["last_used"] = time.time()
            entry["last_ip"] = ip
            entry["uses"] = int(entry.get("uses", 0)) + 1

    update(change)


def public_view(data: dict | None = None) -> dict:
    """Everything the Settings page shows, without hashes."""
    data = data or read()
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
