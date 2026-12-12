"""Bring ComfyUI and ComfyUI-GGUF to their channel's revision, verify, roll back.

``update_sources`` runs before package installation: it fetches, chooses each
target with ``native_channels`` and checks it out. ``verify_sources`` runs after
packages match the new requirements: it regenerates the native snapshot for the
checked-out revisions and imports ComfyUI on the CPU. A failure restores the last
working revisions and records the rejected ones, so they are not tried again.
"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from ruinedfooocus.packaging import native_channels as channels

IMPORT_TIMEOUT = 300
SNAPSHOT_TIMEOUT = 600
_pending = {}
_active = {}
_repos = []


def _repo_dir(repo):
    from ruinedfooocus.packaging.launch_util import repo_dir

    return Path(repo_dir(repo["path"]))


def _head(checkout):
    import pygit2

    try:
        repository = pygit2.Repository(str(checkout))
    except Exception:
        return None
    try:
        return str(repository.head.target)
    except Exception:
        return None
    finally:
        repository.free()


def _profile():
    try:
        from ruinedfooocus.core.profile_store import read_profile
        from ruinedfooocus.packaging.startup_options import saved_profile_path

        return read_profile(saved_profile_path())
    except Exception:
        return {}


def active_revision(name, repos):
    """The revision this process uses for ``name`` (after ``update_sources``)."""
    if name in _active:
        return _active[name]
    return next(repo["hash"] for repo in repos if repo["name"] == name)


def _publish(repos):
    from ruinedfooocus.features.models import native_snapshot

    comfy = active_revision("ComfyUI", repos)
    gguf = active_revision("molbal/ComfyUI-GGUF", repos)
    os.environ["RF_NATIVE_PINS"] = f"{comfy}:{gguf}"
    native_snapshot.use_revisions(comfy, gguf, snapshot_path(comfy, gguf))


GENERATOR_INPUTS = (
    "tools/update_native_snapshot.py",
    "tools/audit_native_model_coverage.py",
    "tools/native_capability_inventory.py",
    "ruinedfooocus/resources/model_metadata",
    "ruinedfooocus/resources/defaults/image",
)
_inputs_digest = {}


def rf_inputs_digest(root=None):
    """Fingerprint of RF's own snapshot inputs (generator, recipes, coverage).

    A generated snapshot is reused only while these are unchanged, so a new RF
    recipe is picked up for an already installed ComfyUI revision too.
    """
    from ruinedfooocus.core.paths import APP_ROOT

    root = Path(root or APP_ROOT)
    if root not in _inputs_digest:
        digest = hashlib.sha256()
        for entry in GENERATOR_INPUTS:
            path = root / entry
            files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
            for file in files:
                if file.is_file():
                    digest.update(file.relative_to(root).as_posix().encode() + b"\0")
                    digest.update(file.read_bytes().replace(b"\r\n", b"\n"))
        _inputs_digest[root] = digest.hexdigest()[:12]
    return _inputs_digest[root]


def snapshot_path(comfy, gguf):
    from ruinedfooocus.features.models import native_snapshot

    if (comfy, gguf) == (native_snapshot.ACCEPTED_COMFY_PIN, native_snapshot.ACCEPTED_GGUF_PIN):
        return native_snapshot.DEFAULT_SNAPSHOT
    from ruinedfooocus.core.paths import data_path

    name = f"{comfy[:12]}-{gguf[:12]}-{rf_inputs_digest()}.json"
    return data_path("cache", "native-snapshots", name)


def update_sources(repos, *, offline=False, cli_channel=None, git_clone=None, fetch=None):
    """Check out each repository's target revision; returns {name: revision}."""
    from ruinedfooocus.packaging.launch_util import git_clone as default_clone

    git_clone = git_clone or default_clone
    _repos[:] = repos
    channel = channels.selected_channel(cli_channel, _profile())
    state = channels.read_state()
    if offline:
        for repo in repos:
            _active[repo["name"]] = _head(_repo_dir(repo)) or repo["hash"]
        _publish(repos)
        return dict(_active)

    if channel == "pinned" or not channels.due(state, channel):
        wanted = (
            {repo["name"]: repo["hash"] for repo in repos}
            if channel == "pinned"
            else channels.active_revisions(repos, state)
        )
        for repo in repos:
            ok = git_clone(
                repo["url"], str(_repo_dir(repo)), repo["name"], hash=wanted[repo["name"]]
            )
            _active[repo["name"]] = (
                wanted[repo["name"]] if ok else _head(_repo_dir(repo)) or repo["hash"]
            )
        if channel == "pinned":
            targets = {repo["name"]: channels.Target(repo["hash"], "tested pin") for repo in repos}
            channels.write_state(channels.record(state, channel, targets, ok=True))
        _publish(repos)
        return dict(_active)

    if fetch is None:
        from ruinedfooocus.packaging.git_transport import bounded_git_operation

        def fetch(path):
            bounded_git_operation("fetch", path, "origin")

    for repo in repos:
        checkout = _repo_dir(repo)
        if not checkout.is_dir():
            git_clone(repo["url"], str(checkout), repo["name"], hash=repo["hash"])
        try:
            print(f"Checking {repo['name']} for {channel} updates...", flush=True)
            fetch(checkout)
        except Exception as error:
            print(f"{repo['name']} update check failed: {error}", flush=True)

    def resolve(repo):
        try:
            return channels.resolve_target(repo, channel, _repo_dir(repo))
        except Exception as error:
            print(f"{repo['name']}: {error}; keeping the last working revision.", flush=True)
            good = state.get("repos", {}).get(repo["name"], {}).get("last_good") or repo["hash"]
            return channels.Target(good, "last working revision")

    targets = channels.plan(repos, channel, state, resolve)
    verified = state.get("repos", {})
    for repo in repos:
        target = targets[repo["name"]]
        if not git_clone(repo["url"], str(_repo_dir(repo)), repo["name"], hash=target.revision):
            targets[repo["name"]] = channels.Target(
                _head(_repo_dir(repo)) or repo["hash"], "unchanged (checkout failed)"
            )
        _active[repo["name"]] = targets[repo["name"]].revision
        print(f"{repo['name']}: {targets[repo['name']].label} ({_active[repo['name']][:10]})")
    new = any(
        targets[name].revision != verified.get(name, {}).get("last_good") for name in targets
    ) and any(targets[repo["name"]].revision != repo["hash"] for repo in repos)
    if new:
        _pending.update(channel=channel, targets=targets, state=state)
    else:
        channels.write_state(channels.record(state, channel, targets, ok=True))
    _publish(repos)
    return dict(_active)


def _comfy_root(repos):
    return _repo_dir(next(repo for repo in repos if repo["name"] == "ComfyUI"))


def _gguf_root(repos):
    return _repo_dir(next(repo for repo in repos if repo["name"] == "molbal/ComfyUI-GGUF"))


def regenerate_snapshot(repos, root):
    """Build the native snapshot for the active revisions; returns (ok, reason)."""
    from ruinedfooocus.features.models import native_snapshot

    comfy = active_revision("ComfyUI", repos)
    gguf = active_revision("molbal/ComfyUI-GGUF", repos)
    path = snapshot_path(comfy, gguf)
    if path == native_snapshot.DEFAULT_SNAPSHOT:
        return True, None
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(Path(root) / "tools/update_native_snapshot.py"),
            "--native-root",
            str(_comfy_root(repos)),
            "--gguf-root",
            str(_gguf_root(repos)),
            "--candidate",
            str(path),
            "--native-pin",
            comfy,
            "--gguf-pin",
            gguf,
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=SNAPSHOT_TIMEOUT,
                cwd=root,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            return False, f"snapshot generation failed: {error}"
        if result.returncode or not path.exists():
            detail = (result.stderr or result.stdout).strip().splitlines()[-1:] or ["no output"]
            path.unlink(missing_ok=True)
            return False, f"snapshot generation failed: {detail[0][:300]}"
    try:
        bundled = native_snapshot.load_native_snapshot(native_snapshot.DEFAULT_SNAPSHOT)
        candidate = native_snapshot.parse_native_snapshot(
            json.loads(path.read_text(encoding="utf-8")), pins=(comfy, gguf)
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        path.unlink(missing_ok=True)
        return False, f"generated snapshot is invalid: {error}"
    if bundled is not None:
        delta = native_snapshot.native_snapshot_delta(bundled, candidate)
        if delta["required_removed"]:
            return False, f"required native nodes removed: {sorted(delta['required_removed'])}"
        if delta["required_breaking"]:
            return False, f"required native schemas changed: {sorted(delta['required_breaking'])}"
    return True, None


def import_check(repos):
    """Import ComfyUI and its built-in nodes on the CPU; returns (ok, reason)."""
    code = (
        "import sys, asyncio, inspect\n"
        f"sys.path.insert(0, {str(_comfy_root(repos))!r})\n"
        "sys.argv = ['main.py', '--cpu']\n"
        "import comfy.options; comfy.options.enable_args_parsing()\n"
        "import comfy.cli_args, comfy.sd, comfy.samplers, nodes\n"
        "result = nodes.init_extra_nodes(init_custom_nodes=False)\n"
        "if inspect.isawaitable(result): asyncio.run(result)\n"
        "missing = [n for n in ('KSampler', 'CheckpointLoaderSimple', 'VAEDecode') if n not in nodes.NODE_CLASS_MAPPINGS]\n"
        "sys.exit('missing nodes: ' + ', '.join(missing) if missing else 0)\n"
    )
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1")
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=IMPORT_TIMEOUT,
            env=environment,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, f"ComfyUI import check failed: {error}"
    if result.returncode:
        lines = (result.stderr or result.stdout).strip().splitlines() or ["no output"]
        return False, f"ComfyUI import check failed: {lines[-1][:300]}"
    return True, None


def verify_sources(repos, root, *, git_clone=None, checks=None):
    """Verify newly applied revisions; on failure restore the last working ones.

    Returns ``None`` when nothing was pending, ``True`` when the new revisions are
    kept, ``False`` after a rollback (the caller reconciles packages again).
    """
    if not _pending:
        return None
    from ruinedfooocus.packaging.launch_util import git_clone as default_clone

    git_clone = git_clone or default_clone
    channel, targets, state = _pending["channel"], _pending["targets"], _pending["state"]
    _pending.clear()
    started = time.time()
    reason = None
    for check in checks or (lambda: regenerate_snapshot(repos, root), lambda: import_check(repos)):
        ok, reason = check()
        if not ok:
            break
    else:
        channels.write_state(channels.record(state, channel, targets, ok=True))
        print(f"Native sources verified in {time.time() - started:.0f} s.", flush=True)
        return True
    print(f"Native source update rejected: {reason}. Restoring the last working revisions.")
    channels.write_state(channels.record(state, channel, targets, ok=False, reason=reason))
    restored = channels.active_revisions(repos, channels.read_state())
    for repo in repos:
        name = repo["name"]
        if targets[name].revision == restored[name]:
            restored[name] = repo["hash"]
        git_clone(repo["url"], str(_repo_dir(repo)), name, hash=restored[name])
        _active[name] = restored[name]
    _publish(repos)
    return False


def status(repos=None):
    """A short description of each repository's channel state for Settings."""
    repos = repos or _repos
    state = channels.read_state()
    channel = channels.selected_channel(None, _profile())
    rows = []
    for repo in repos:
        entry = state.get("repos", {}).get(repo["name"], {})
        current = _head(_repo_dir(repo))
        rows.append(
            {
                "name": repo["name"],
                "current": current,
                "label": entry.get("label")
                or ("tested pin" if current == repo["hash"] else "unknown"),
                "pinned": repo["hash"],
                "rejected": sorted(entry.get("rejected", {}).items()),
            }
        )
    return {
        "channel": channel,
        "checked_at": state.get("checked_at"),
        "last_result": state.get("last_result"),
        "repos": rows,
        "digest": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()[:12],
    }
