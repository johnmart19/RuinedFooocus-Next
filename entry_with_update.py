import os
import sys

# pip warns for every installed tool that the Python's Scripts folder is not on
# PATH; RF runs them through Python, so the warning is noise. pip stores this
# variable as the "warn" flag itself, hence 0.
os.environ.setdefault("PIP_NO_WARN_SCRIPT_LOCATION", "0")

print("Starting RuinedFooocus Python; checking startup policy...", flush=True)

from pathlib import Path
from ruinedfooocus.core.paths import source_checkout, startup_marker
from ruinedfooocus.packaging.startup_options import (
    offline_startup,
    python_problem,
    skip_dependency_install,
    source_updates_enabled,
)


if problem := python_problem():
    sys.exit(problem)


def start_again(*extra):
    """Run this script in a fresh process, in place of this one."""
    command = [sys.executable, *sys.argv, *extra]
    if os.name != "nt":
        os.execv(sys.executable, command)
    # Windows has no exec: os.execv splits paths with spaces and returns to the console
    # while the new process still runs, so Quit and Ctrl+C would miss it.
    import subprocess

    sys.exit(subprocess.call(command))


root = Path(__file__).resolve().parent
sys.path.append(str(root))
os.chdir(root)

offline = offline_startup()

repair = "--repair" in sys.argv
healed = False
if repair and not skip_dependency_install():
    from ruinedfooocus.packaging.self_heal import heal

    # A crash or power cut during an install can leave damaged package files; remove
    # them so the install below and the repaired package plan put them back.
    print("Checking installed packages for damage...", flush=True)
    healed = heal() is not None

if not skip_dependency_install():
    from ruinedfooocus.core.dependency_cache import needed, record
    from ruinedfooocus.packaging.bootstrap_lock import install_bootstrap

    # Bootstrap before importing application helpers, which require packaging.
    reinstall_bootstrap = startup_marker("reinstall").exists() or healed
    if needed(root, "bootstrap", force=reinstall_bootstrap):
        print("Check pre-requirements", flush=True)
        install_bootstrap(root, force=reinstall_bootstrap)
        record(root, "bootstrap")
    sys._rf_bootstrap_checked = True
    # ruinedfooocus/app/bootstrap.py must not replace pygit2/cffi after the updater loads their DLLs.

if offline:
    print("Offline mode. No update.", flush=True)
elif not source_checkout(root):
    print(
        "Archive installation: Git updates are disabled. Replace application files to upgrade.",
        flush=True,
    )
elif source_updates_enabled():
    bupdated = False
    repo = None
    try:
        import pygit2

        pygit2.option(pygit2.GIT_OPT_SET_OWNER_VALIDATION, 0)

        repo_path = Path(__file__).resolve().parent
        repo = pygit2.Repository(str(repo_path))
        from ruinedfooocus.packaging.source_updates import tracked_changes

        changes = tracked_changes(repo)
        if changes:
            raise RuntimeError(
                "Tracked source changes found. Keeping them; automatic update skipped: "
                + ", ".join(sorted(changes)[:5])
            )
        if repo.head_is_detached:
            raise RuntimeError("Detached source revision; automatic update skipped.")
        expected_head = (repo.head.name, repo.head.target)
        branch_name = repo.head.shorthand

        remote_name = "origin"
        from ruinedfooocus.packaging.git_transport import bounded_git_operation

        print("Checking application updates...", flush=True)
        bounded_git_operation("fetch", repo_path, remote_name)

        # The published development branch was renamed to main. Fetch keeps the stale
        # remote ref, so a checkout still on development follows main once it exists.
        renamed = {"development": "main"}.get(branch_name)
        if renamed and f"refs/remotes/{remote_name}/{renamed}" in repo.references:
            print(f"The {branch_name} branch is now {renamed}; updating from {renamed}.")
            branch_name = renamed
        remote_reference = f"refs/remotes/{remote_name}/{branch_name}"
        remote_commit = repo.revparse_single(remote_reference)

        merge_result, _ = repo.merge_analysis(remote_commit.id)

        if merge_result & pygit2.GIT_MERGE_ANALYSIS_UP_TO_DATE:
            print("You have the latest version", flush=True)
        elif merge_result & pygit2.GIT_MERGE_ANALYSIS_FASTFORWARD:
            from ruinedfooocus.packaging.source_updates import fast_forward

            fast_forward(repo, remote_commit, expected_head)
            print("Updating Files", flush=True)
            bupdated = True
        elif merge_result & pygit2.GIT_MERGE_ANALYSIS_NORMAL:
            print(
                "Local and remote history diverge; automatic update skipped. Reconcile the branch manually."
            )
    except Exception as e:
        print("Automatic update not applied. Continuing with installed source.", flush=True)
        print(str(e), flush=True)
    finally:
        if repo is not None:
            repo.free()
    if bupdated:
        print("Update succeeded!!")
        # Check the new dependency files in a fresh process, before updater
        # imports can hold native package DLLs open on Windows.
        start_again()
else:
    print("Automatic application source updates are off for this profile.", flush=True)
print("Preparing application runtime...", flush=True)
# Importing the module prepares the runtime and starts the application.
try:
    import ruinedfooocus.app.bootstrap  # noqa: E402,F401
except (SyntaxError, ImportError) as error:
    # A damaged installed package (a power cut during an install) stops startup before
    # the installer can run. Repair once: reinstall damaged packages and restart, with a
    # full --repair only when some could not be reinstalled directly.
    from ruinedfooocus.packaging.self_heal import heal

    if repair or skip_dependency_install():
        raise
    print(f"Startup failed: {error}. Checking installed packages for damage...", flush=True)
    later = heal()
    if later is None:
        raise
    start_again(*(["--repair"] if later else []))
