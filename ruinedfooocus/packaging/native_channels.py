"""Choose and apply the revision of each native source dependency at startup.

ComfyUI and ComfyUI-GGUF follow one update channel:

- ``pinned``: the revision RF was tested with (``git_repos`` in bootstrap);
- ``stable``: the publisher's newest release tag, or RF's tested revision while that is newer;
- ``latest``: the head of the publisher's default branch.

A new revision is checked out, then verified by ``verify`` (regenerated native
snapshot plus an import check). A failed revision is recorded as rejected and the
last working revision is restored, so one bad upstream release cannot keep the
application from starting.
"""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import time

CHANNELS = ("pinned", "stable", "latest")
DEFAULT_CHANNEL = "stable"
CHECK_INTERVAL_SECONDS = 6 * 3600
SETTING = "native_update_channel"
ENVIRONMENT = "RF_NATIVE_CHANNEL"

# Release tags each publisher uses; the newest by this order is "stable".
STABLE_TAGS = {
    "ComfyUI": (re.compile(r"v(\d+)\.(\d+)\.(\d+)"), lambda match: tuple(map(int, match.groups()))),
    "molbal/ComfyUI-GGUF": (re.compile(r"v(\d\d)-(\d\d)-(\d\d)"), lambda match: match.groups()),
}


@dataclass(frozen=True)
class Target:
    revision: str
    label: str


def state_path():
    from ruinedfooocus.core.paths import data_path

    return data_path("cache", "native-updates.json")


def read_state(path=None):
    try:
        value = json.loads(Path(path or state_path()).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def write_state(state, path=None):
    path = Path(path or state_path())
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def selected_channel(cli_value=None, profile=None):
    """CLI, then RF_NATIVE_CHANNEL, then the saved profile, then the default."""
    for value in (cli_value, os.environ.get(ENVIRONMENT), (profile or {}).get(SETTING)):
        if isinstance(value, str) and value.strip().lower() in CHANNELS:
            return value.strip().lower()
    return DEFAULT_CHANNEL


def _stable_tag(repo_name, tags):
    """The newest release tag by the publisher's own numbering, or None."""
    rule = STABLE_TAGS.get(repo_name)
    if rule is None:
        return None
    pattern, key = rule
    matches = [(key(match), tag) for tag in tags if (match := pattern.fullmatch(tag))]
    return max(matches)[1] if matches else None


def _default_branch(repo):
    head = repo.references.get("refs/remotes/origin/HEAD")
    if head is not None:
        try:
            return head.resolve().target
        except Exception:
            pass
    for name in ("refs/remotes/origin/master", "refs/remotes/origin/main"):
        reference = repo.references.get(name)
        if reference is not None:
            return reference.target
    return None


def _newer(repository, revision, than):
    """Whether ``revision`` is in this checkout and was built on top of ``than``."""
    import pygit2

    try:
        return repository.descendant_of(revision, than)
    except (KeyError, ValueError, pygit2.GitError):  # Not fetched, or no such revision.
        return False


def resolve_target(repo_entry, channel, checkout):
    """The revision ``channel`` selects in an already fetched ``checkout``."""
    if channel == "pinned":
        return Target(repo_entry["hash"], "tested pin")
    import pygit2

    repository = pygit2.Repository(str(checkout))
    try:
        if channel == "stable":
            tags = [
                name[len("refs/tags/") :]
                for name in repository.references
                if name.startswith("refs/tags/")
            ]
            tag = _stable_tag(repo_entry["name"], tags)
            if tag is None:
                return Target(repo_entry["hash"], "tested pin (no release tag)")
            commit = repository.revparse_single(f"refs/tags/{tag}").peel(pygit2.Commit)
            if _newer(repository, repo_entry["hash"], commit.id):
                return Target(repo_entry["hash"], f"tested pin, newer than {tag}")
            return Target(str(commit.id), tag)
        target = _default_branch(repository)
        if target is None:
            return Target(repo_entry["hash"], "tested pin (no default branch)")
        return Target(str(target), "latest")
    finally:
        repository.free()


def due(state, channel, now=None, repos=()):
    """Whether the network check for ``channel`` should run now: also when an update of RF
    brought another tested revision, which its new features may need."""
    now = time.time() if now is None else now
    if state.get("channel") != channel:
        return True
    pins = state.get("pins")
    if repos and pins != {repo["name"]: repo["hash"] for repo in repos}:
        return True
    try:
        return now - float(state.get("checked_at", 0)) >= CHECK_INTERVAL_SECONDS
    except (TypeError, ValueError):
        return True


# RF once looked for its own nodes in ComfyUI, and rejected every update for it.
_WRONGLY_REJECTED = re.compile(r"missing nodes: RF\w+(?:, RF\w+)*$")


def rejected(entry, revision):
    """Whether this revision failed its check, for a reason that still counts."""
    reason = entry.get("rejected", {}).get(revision)
    return reason is not None and not _WRONGLY_REJECTED.search(str(reason))


def plan(repos, channel, state, resolve, now=None):
    """Targets for every repository, honouring rejected revisions.

    ``resolve(repo)`` returns the channel's Target for that repository. A target
    that already failed verification falls back to the last working revision,
    then to the tested pin.
    """
    now = time.time() if now is None else now
    targets = {}
    for repo in repos:
        entry = state.get("repos", {}).get(repo["name"], {})
        target = resolve(repo) if channel != "pinned" else Target(repo["hash"], "tested pin")
        if rejected(entry, target.revision):
            good = entry.get("last_good") or repo["hash"]
            target = Target(good, f"last working revision ({target.label} was rejected)")
        targets[repo["name"]] = target
    return targets


def record(state, channel, targets, *, ok, reason=None, now=None, repos=()):
    """Store the outcome of applying ``targets``."""
    now = time.time() if now is None else now
    state = dict(state)
    state.update(channel=channel, checked_at=now)
    if repos:
        state["pins"] = {repo["name"]: repo["hash"] for repo in repos}
    repos = dict(state.get("repos", {}))
    for name, target in targets.items():
        entry = dict(repos.get(name, {}))
        entry["current"] = target.revision
        entry["label"] = target.label
        if ok:
            entry["last_good"] = target.revision
            if entry.get("rejected"):
                entry["rejected"] = {
                    revision: why
                    for revision, why in entry["rejected"].items()
                    if revision != target.revision
                }
        else:
            failed = dict(entry.get("rejected", {}))
            failed[target.revision] = reason or "verification failed"
            entry["rejected"] = failed
        repos[name] = entry
    state["repos"] = repos
    state["last_result"] = "ok" if ok else f"rolled back: {reason}"
    return state


def active_revisions(repos, state):
    """The revision each repository should be at without a network check."""
    entries = state.get("repos", {})
    return {
        repo["name"]: entries.get(repo["name"], {}).get("last_good") or repo["hash"]
        for repo in repos
    }
