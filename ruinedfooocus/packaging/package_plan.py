"""Pure base/overlay package admission and hash-locked execution.

Resolution is a separate, explicit pip dry run. A PackagePlan contains the full
closure, including already installed packages, so execution never resolves an
RF overlay independently of the publisher base. No compute module is imported.
"""

from dataclasses import asdict, dataclass, replace
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.tags import sys_tags
from packaging.utils import canonicalize_name

from ruinedfooocus.packaging.runtime_support import (
    RuntimeArtifact,
    RuntimeCandidate,
    RuntimeTarget,
    capability_decision,
)


@dataclass(frozen=True)
class PackageLayer:
    identity: str
    requirements: tuple[str, ...]
    source: str
    revision: str
    license: str
    digest: str
    artifact_index: str = ""
    artifact_sources: tuple[str, ...] = ()
    allow_prereleases: bool = False


@dataclass(frozen=True)
class PackagePlan:
    target_json: str
    layers: tuple[PackageLayer, ...]
    artifacts: tuple[RuntimeArtifact, ...]
    environment: str
    recipe: str
    exceptions: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    restart_required: bool = False
    decision_json: str = "{}"

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()

    @property
    def ready(self):
        return not self.conflicts


class InstallError(RuntimeError):
    """An installation that stopped for a reason outside RF; the text says what to do."""


_DOWNLOAD_FAILED = (
    "The packages could not be downloaded. Check the internet connection, the proxy "
    "(HTTPS_PROXY) and free disk space (a GPU runtime needs many GB), then start "
    "RuinedFooocus again. Files that arrived completely are kept."
)
# The longest file name below site-packages: ROCm's kernel libraries, then package licences.
_LONGEST_FILE = {"rocm": 155, "other": 140}


def require_path_room(artifacts, site=None, *, long_paths=None):
    """Stop before gigabytes are downloaded that Windows could not unpack in this folder."""
    from ruinedfooocus.core.model_folders import WINDOWS_MAX_PATH, long_paths_enabled

    if long_paths_enabled() if long_paths is None else long_paths:
        return
    site = str(site or sysconfig.get_path("purelib"))
    rocm = any(canonicalize_name(item.name).startswith("rocm-sdk-") for item in artifacts)
    over = len(site) + 1 + _LONGEST_FILE["rocm" if rocm else "other"] - WINDOWS_MAX_PATH
    if over > 0:
        raise InstallError(
            f"The folder's path is {over} characters too long for Windows: {site}. Move "
            "RuinedFooocus to a shorter folder such as C:\\RuinedFooocus, or turn on long "
            "paths (Windows Settings > System > For developers), then start again."
        )


def require_core_torch_compatibility(version, *, api_floor="2.7", exceptions=()):
    """Check the core API floor even when pip requirements are already satisfied.

    Installed metadata alone cannot qualify an older native API. An exception
    must be supplied explicitly by the independently qualified recipe producer.
    """
    from packaging.version import Version

    if not version:
        raise RuntimeError(
            "Pinned ComfyUI requires an installed Torch runtime; no packages were changed"
        )
    if (
        api_floor
        and Version(version) < Version(api_floor)
        and f"core-torch-floor:{version}" not in exceptions
    ):
        raise RuntimeError(
            f"Core API requires Torch >= {api_floor}; {version} needs an independently qualified legacy exception. "
            "Select a compatible runtime/core environment before starting; no packages were changed."
        )


def current_target():
    """Capture this interpreter; do not substitute host tags for a WSL guest."""
    return RuntimeTarget(
        platform.system(),
        platform.machine(),
        platform.python_version(),
        sysconfig.get_config_var("SOABI") or sys.implementation.cache_tag,
        frozenset(str(tag) for tag in sys_tags()),
        implementation=sys.implementation.name,
        environment="wsl" if "microsoft" in platform.release().lower() else "native",
        marker_environment=default_environment(),
    )


def target_identity(target):
    values = asdict(target)
    values["wheel_tags"] = sorted(values["wheel_tags"])
    return json.dumps(values, sort_keys=True)


def read_layer(path, *, identity, source, revision, license):
    data = Path(path).read_bytes()
    requirements = []
    for line in data.decode("utf-8").splitlines():
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith("#"):
            # Nested requirements/options would hide a second source of policy.
            Requirement(line)
            requirements.append(line)
    return PackageLayer(
        identity, tuple(requirements), source, revision, license, hashlib.sha256(data).hexdigest()
    )


def defer_to_core(base, layer):
    """Drop ``layer`` requirements for packages the core layer pins exactly.

    ComfyUI's requirements own packages such as comfy-kitchen; an RF pin for the
    same package would block every ComfyUI update that moves it.
    """
    owned = {
        canonicalize_name(requirement.name)
        for requirement in map(Requirement, base.requirements)
        if any(spec.operator in ("==", "===") for spec in requirement.specifier)
    }
    kept = tuple(
        line
        for line in layer.requirements
        if canonicalize_name(Requirement(line).name) not in owned
    )
    return layer if kept == layer.requirements else replace(layer, requirements=kept)


def plan_packages(
    target,
    decision,
    pinned_base,
    rf_overlay,
    artifacts,
    *,
    environment,
    recipe,
    exceptions=(),
    api_floor="2.7",
):
    """Validate a resolved combined closure. Unknown evidence cannot be installed.

    ``decision`` is the shared capability result for the selected hardware route;
    it must admit acquisition, not merely enumerate an installed package name.
    Package metadata is independently checked even after that decision succeeds.
    """
    layers = tuple(pinned_base) + tuple(rf_overlay)
    artifacts = tuple(artifacts)
    conflicts = []
    if not decision.get("eligible"):
        conflicts.extend(decision.get("reasons") or ("Runtime capability has not been admitted",))
    by_name = {canonicalize_name(item.name): item for item in artifacts}
    markers = dict(target.marker_environment)
    markers.setdefault("python_version", ".".join(target.python_version.split(".")[:2]))
    markers.setdefault("python_full_version", target.python_version)
    # Validate the root requirements as well as every transitive dependency.
    for layer in layers:
        if not all((layer.source, layer.revision, layer.license, layer.digest)):
            conflicts.append(f"Provenance is incomplete for {layer.identity}")
        for raw in layer.requirements:
            requirement = Requirement(raw)
            from ruinedfooocus.packaging.runtime_support import _marker_variables

            if requirement.marker:
                missing = _marker_variables(requirement.marker) - markers.keys() - {"extra"}
                if missing:
                    conflicts.append(f"{layer.identity}: marker metadata missing {sorted(missing)}")
                    continue
                if not requirement.marker.evaluate(markers | {"extra": ""}):
                    continue
            artifact = by_name.get(canonicalize_name(requirement.name))
            if artifact is None or not requirement.specifier.contains(
                artifact.version, prereleases=True
            ):
                conflicts.append(
                    f"{layer.identity} requires {requirement}; combined closure differs"
                )
            elif requirement.url and artifact.source != requirement.url:
                conflicts.append(
                    f"{layer.identity} requires a different URL for {requirement.name}"
                )
            elif not requirement.extras.issubset(artifact.extras):
                conflicts.append(f"{layer.identity} has unresolved extras for {requirement.name}")
            if artifact and layer.artifact_index:
                from urllib.parse import urlsplit

                expected = urlsplit(layer.artifact_index)
                actual = urlsplit(artifact.source)
                extra_source = any(
                    artifact.source == source
                    or artifact.source.startswith(source.rstrip("/") + "/")
                    for source in layer.artifact_sources
                )
                if not extra_source and (
                    actual.scheme != expected.scheme
                    or actual.netloc != expected.netloc
                    or not actual.path.startswith(expected.path.rstrip("/") + "/")
                ):
                    conflicts.append(
                        f"{layer.identity}: {artifact.name} is from the wrong vendor index"
                    )
    torch = by_name.get("torch")
    if torch:
        try:
            require_core_torch_compatibility(
                torch.version, api_floor=api_floor, exceptions=exceptions
            )
        except RuntimeError as error:
            conflicts.append(str(error))
    closure = capability_decision(
        target,
        RuntimeCandidate(
            backend="cpu",
            operation="packages",
            systems=(target.system,),
            machines=(target.machine,),
            environments=(target.environment,),
            device_kind="cpu",
            artifacts=artifacts,
            closure_complete=True,
            native_payload=True,
            python_validated=True,
        ),
    )
    if not closure["eligible"]:
        conflicts.extend(closure["reasons"])
    for item in artifacts:
        if len(item.sha256) != 64 or any(char not in "0123456789abcdef" for char in item.sha256):
            conflicts.append(f"Missing SHA256 artifact identity for {item.name}")
    return PackagePlan(
        target_identity(target),
        layers,
        artifacts,
        str(Path(environment).resolve()),
        recipe,
        tuple(exceptions),
        tuple(dict.fromkeys(conflicts)),
        decision_json=json.dumps(decision, sort_keys=True),
    )


def artifacts_from_report(report, requirements):
    """Convert a pip --ignore-installed report to immutable wheel identities."""
    extras = {}
    markers = default_environment()
    for raw in requirements:
        requirement = Requirement(raw)
        if requirement.marker and not requirement.marker.evaluate(markers | {"extra": ""}):
            continue
        extras.setdefault(canonicalize_name(requirement.name), set()).update(requirement.extras)
    entries = report.get("install", ())
    # Extras requested transitively must be retained for closure marker checks.
    changed = True
    while changed:
        changed = False
        for entry in entries:
            parent = canonicalize_name(entry["metadata"]["name"])
            for raw in entry["metadata"].get("requires_dist", ()):
                requirement = Requirement(raw)
                if requirement.marker and not any(
                    requirement.marker.evaluate(markers | {"extra": extra})
                    for extra in ("", *extras.get(parent, ()))
                ):
                    continue
                requested = extras.setdefault(canonicalize_name(requirement.name), set())
                previous = len(requested)
                requested.update(requirement.extras)
                changed |= len(requested) != previous
    artifacts = []
    for entry in entries:
        metadata, download = entry["metadata"], entry["download_info"]
        url = download["url"]
        artifacts.append(
            RuntimeArtifact(
                metadata["name"],
                metadata["version"],
                unquote(urlsplit(url).path).rsplit("/", 1)[-1],
                True,
                metadata.get("requires_python", ""),
                tuple(metadata.get("requires_dist", ())),
                url,
                download.get("archive_info", {}).get("hashes", {}).get("sha256", ""),
                tuple(sorted(extras.get(canonicalize_name(metadata["name"]), ()))),
            )
        )
    return tuple(artifacts)


def resolve_packages(
    layers, *, index="https://pypi.org/simple", extra_indexes=(), constraints=(), runner=None
):
    """One wheel-only resolution, without changing the target environment."""
    runner = subprocess.run if runner is None else runner
    requirements = tuple(raw for layer in layers for raw in layer.requirements)
    # pip 26.3 can reject an indexed pin plus a same-version constraint when
    # its explicit local wheel appears later. Establish direct sources first;
    # retain every indexed requirement and constraint for normal conflict checks.
    direct = tuple(raw for raw in requirements if Requirement(raw).url)
    indexed = tuple(raw for raw in requirements if not Requirement(raw).url)
    with TemporaryDirectory(prefix="rf-package-plan-") as temporary:
        path, report = Path(temporary) / "requirements.txt", Path(temporary) / "report.json"
        path.write_text("\n".join((*direct, *indexed)) + "\n", encoding="utf-8")
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--dry-run",
            "--ignore-installed",
            "--only-binary=:all:",
            "--report",
            str(report),
            "-r",
            str(path),
            "--index-url",
            index,
        ]
        if any(layer.allow_prereleases for layer in layers):
            command.append("--pre")
        if constraints:
            constraints_file = Path(temporary) / "constraints.txt"
            constraints_file.write_text("\n".join(constraints) + "\n", encoding="utf-8")
            command += ["--constraint", str(constraints_file)]
        for extra in extra_indexes:
            command += ["--extra-index-url", extra]
        try:
            runner(command, check=True)
        except subprocess.CalledProcessError as error:
            raise InstallError(_DOWNLOAD_FAILED) from error
        return artifacts_from_report(json.loads(report.read_text(encoding="utf-8")), requirements)


def _download(artifacts, root, interpreter, runner):
    """Fetch the hash-locked wheels into ``root``; the command that installs exactly them."""
    locked = root / "locked.txt"
    locked.write_text(
        "\n".join(f"{item.name} @ {item.source} --hash=sha256:{item.sha256}" for item in artifacts)
        + "\n",
        encoding="utf-8",
    )
    wheels = root / "wheels"
    try:
        runner(
            [
                interpreter,
                "-m",
                "pip",
                "download",
                "--require-hashes",
                "--no-deps",
                "--only-binary=:all:",
                "--dest",
                str(wheels),
                "-r",
                str(locked),
            ],
            check=True,
        )
    except subprocess.CalledProcessError as error:
        raise InstallError(_DOWNLOAD_FAILED) from error
    # Use local artifact paths so installation cannot consult a mutable index.
    local = root / "local.txt"
    local.write_text(
        "\n".join(
            f"{item.name} @ {(wheels / item.filename).as_uri()} --hash=sha256:{item.sha256}"
            for item in artifacts
        )
        + "\n",
        encoding="utf-8",
    )
    return [
        interpreter,
        "-m",
        "pip",
        "install",
        "--no-index",
        "--no-deps",
        "--require-hashes",
        "-r",
        str(local),
    ]


def _of_the_graphics_card(name):
    """A package of the PyTorch build: several GB, and chosen for this PC's graphics card."""
    name = canonicalize_name(name)
    return name in ("rocm", "torch", "torchvision", "torchaudio") or name.startswith(
        ("rocm-", "amd-torch", "nvidia-", "pytorch-triton", "triton")
    )


def _pip_problems(runner):
    result = runner(
        [sys.executable, "-m", "pip", "check"], check=False, capture_output=True, text=True
    )
    return {line.strip() for line in (result.stdout or "").splitlines() if line.strip()}


def update_outdated(files, installed, *, runner=None):
    """Install only what is missing or outdated in the requirement ``files`` (ComfyUI's
    first), and say whether that was enough. One new version of a small library otherwise
    planned and fetched everything again, PyTorch and ROCm with it. Whatever touches those,
    or does not work out, is left to the full plan."""
    from ruinedfooocus.packaging.install_lock import installation_lock
    from ruinedfooocus.packaging.launch_util import requirement_is_met

    runner = subprocess.run if runner is None else runner
    core, *others = (
        read_layer(file, identity="update", source="RuinedFooocus", revision="", license="")
        for file in files
    )
    lines = [*core.requirements]
    for layer in others:
        lines += defer_to_core(core, layer).requirements
    wanted = [r for r in map(Requirement, lines) if not r.marker or r.marker.evaluate()]
    outdated = [r for r in wanted if not requirement_is_met(r)]
    if not outdated or any(r.url or _of_the_graphics_card(r.name) for r in outdated):
        return False
    limits = [f"{r.name}{r.specifier}" for r in wanted if r.specifier and not r.url]
    limits += [f"{name}=={version}" for name, version in installed["versions"].items()]
    with TemporaryDirectory(prefix="rf-package-update-") as temporary:
        root = Path(temporary)
        (root / "wanted.txt").write_text("\n".join(map(str, outdated)), encoding="utf-8")
        (root / "limits.txt").write_text("\n".join(limits), encoding="utf-8")
        command = [sys.executable, "-m", "pip", "install", "--dry-run", "--only-binary=:all:"]
        command += ["--report", str(root / "report.json"), "-r", str(root / "wanted.txt")]
        command += [
            "--constraint",
            str(root / "limits.txt"),
            "--index-url",
            "https://pypi.org/simple",
        ]
        try:
            runner(command, check=True)
            report = json.loads((root / "report.json").read_text(encoding="utf-8"))
            artifacts = artifacts_from_report(report, [str(r) for r in outdated])
            loaded = {canonicalize_name(name) for name in ("torch", "onnxruntime", "numpy")}
            if not artifacts or any(
                _of_the_graphics_card(item.name)
                or len(item.sha256) != 64
                or (canonicalize_name(item.name) in loaded and item.name in sys.modules)
                for item in artifacts
            ):
                return False
            names = ", ".join(f"{item.name} {item.version}" for item in artifacts)
            print(f"Updating only: {names}", flush=True)
            before = _pip_problems(runner)
            with installation_lock(Path(sys.prefix).resolve()):
                runner(_download(artifacts, root, sys.executable, runner), check=True)
        except (subprocess.CalledProcessError, InstallError, OSError, ValueError) as error:
            print(f"The small update did not work out ({type(error).__name__}): full check.")
            return False
    importlib.invalidate_caches()
    return not _pip_problems(runner) - before


def execute_plan(plan, digest, *, runner=None, force=False, interpreter=None):
    """Acquire hash-locked wheels before mutation, then install the same closure.

    Main-environment pip installation cannot promise rollback. Acquisition and
    failed validation leave it intact; a pip failure requires restart/repair and
    is reported as such. Imported native packages cannot be replaced in-process.
    """
    from ruinedfooocus.packaging.install_lock import installation_lock

    runner = subprocess.run if runner is None else runner
    interpreter = str(interpreter or sys.executable)
    main_environment = Path(plan.environment) == Path(sys.prefix).resolve()
    if digest != plan.digest or not plan.ready:
        raise RuntimeError("Package plan is changed or unresolved: " + "; ".join(plan.conflicts))
    if plan.target_json != target_identity(current_target()):
        raise RuntimeError(
            "Package plan belongs to a different interpreter/environment; resolve again"
        )
    if not main_environment:
        result = runner(
            [
                interpreter,
                "-c",
                "import json,sys,sysconfig,platform; print(json.dumps([sys.prefix,platform.python_version(),sysconfig.get_config_var('SOABI') or sys.implementation.cache_tag,platform.machine(),sys.implementation.name]))",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        prefix, version, abi, machine, implementation = json.loads(result.stdout)
        target = json.loads(plan.target_json)
        if Path(prefix).resolve() != Path(plan.environment) or (
            version,
            abi,
            machine,
            implementation,
        ) != (
            target["python_version"],
            target["python_abi"],
            target["machine"],
            target["implementation"],
        ):
            raise RuntimeError(
                "Optional interpreter ABI/environment differs from the frozen package plan"
            )
    native_names = {"torch", "onnxruntime", "numpy"}

    def check_imports():
        if not main_environment:
            return
        for artifact in plan.artifacts:
            name = canonicalize_name(artifact.name)
            vendor_library = (
                name.startswith(("rocm-sdk-", "nvidia-", "pytorch-triton", "triton"))
                or name == "rocm"
            )
            if (name in native_names and name.replace("-", "_") in sys.modules) or (
                vendor_library and "torch" in sys.modules
            ):
                try:
                    same = importlib.metadata.version(artifact.name) == artifact.version
                except importlib.metadata.PackageNotFoundError:
                    same = False
                if force or not same:
                    raise RuntimeError(
                        "Native runtime is imported; restart before applying the package plan"
                    )

    check_imports()
    if main_environment:
        require_path_room(plan.artifacts)
    with (
        installation_lock(plan.environment),
        TemporaryDirectory(prefix="rf-packages-") as temporary,
    ):
        command = _download(plan.artifacts, Path(temporary), interpreter, runner)
        if force:
            command.append("--force-reinstall")
        check_imports()
        try:
            runner(command, check=True)
            check_consistency(interpreter, plan, runner)
            if main_environment:
                for artifact in plan.artifacts:
                    if importlib.metadata.version(artifact.name) != artifact.version:
                        raise RuntimeError(
                            f"Installed identity differs from the frozen plan: {artifact.name}"
                        )
            else:
                expected = {item.name: item.version for item in plan.artifacts}
                runner(
                    [
                        interpreter,
                        "-c",
                        "import importlib.metadata as m,json; expected=json.loads("
                        + repr(json.dumps(expected))
                        + "); assert all(m.version(name)==version for name,version in expected.items()), 'Installed identities differ from package plan'",
                    ],
                    check=True,
                )
        except subprocess.CalledProcessError as error:
            raise InstallError(
                "The packages were not installed completely. Check free disk space, close other "
                "RuinedFooocus windows, then start with --repair (in the desktop app: Repair "
                "and restart)."
            ) from error
    return replace(plan, restart_required=True)


def unrelated_problems(report, planned):
    """The `pip check` lines about packages RF does not install (a module left over
    from an older version, a user's own addition). They must not block startup."""
    own = {canonicalize_name(name) for name in planned}
    lines = [line.strip() for line in report.splitlines() if line.strip()]
    return [line for line in lines if canonicalize_name(line.split()[0]) not in own]


def check_consistency(interpreter, plan, runner):
    """Fail on a broken requirement of an installed RF package; report the rest."""
    result = runner(
        [interpreter, "-m", "pip", "check"], check=False, capture_output=True, text=True
    )
    if result.returncode == 0:
        return
    report = (result.stdout or "") + (result.stderr or "")
    ignored = unrelated_problems(report, [item.name for item in plan.artifacts])
    lines = [line.strip() for line in report.splitlines() if line.strip()]
    blocking = [line for line in lines if line not in ignored]
    for line in ignored:
        print(f"Package check (not an RF package, ignored): {line}", flush=True)
    if blocking:
        raise subprocess.CalledProcessError(result.returncode, result.args, report)


def save_plan(plan, path):
    """Retain reviewable provenance and exact artifacts, without re-resolution."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps({"digest": plan.digest, "plan": asdict(plan)}, sort_keys=True, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)
    return path


def preserved_torch_commands(installed):
    """Keep exact installed vendor companions when only adding RF dependencies."""
    commands = []
    versions = installed.get("versions", {})
    for name in (
        "torch",
        "torchvision",
        *sorted(set(versions) - {"torch", "torchvision", "transformers"}),
    ):
        version = versions.get(name)
        if version is None:
            raise RuntimeError(f"Installed vendor stack has no {name} companion")
        local = version.partition("+")[2]
        # AMD's triton is "3.9.0+git0a6e13e6.rocm10.2.0": taken for PyPI's, it stopped every
        # start after the first install on Linux.
        amd = any(part.startswith("rocm") for part in local.split("."))
        if amd or name.startswith("rocm-sdk-") or name == "rocm":
            index = "https://stable.repo.amd.com/rocm/whl-next/"
        elif local.startswith("cu") or local in ("cpu", "xpu"):
            index = "https://download.pytorch.org/whl/" + local
        else:
            index = "https://pypi.org/simple"
        commands.append([f"{name}=={version}", "--index-url", index])
    return commands


def committed_requirements(checkout):
    """(HEAD, requirements.txt as committed there). Read with pygit2, which RF installs:
    a PC that runs the desktop app or the portable build need not have the git program."""
    import pygit2

    # The folder may belong to another user (an external drive, an administrator install).
    pygit2.option(pygit2.GIT_OPT_SET_OWNER_VALIDATION, False)  # pyright: ignore[reportCallIssue]
    repository = pygit2.Repository(str(checkout))
    try:
        commit = repository.head.peel(pygit2.Commit)
        return str(commit.id), commit.tree["requirements.txt"].read_raw()
    finally:
        repository.free()


def bootstrap_plan(
    root,
    core_revision,
    recipe,
    commands,
    *,
    candidate,
    adapters=(),
    installed=None,
    admission_evidence=(),
    openvino=False,
):
    """Resolve the pinned embedded core and classified RF additions together.

    The caller has already selected/validated hardware using the shared runtime
    policy. This function additionally proves exact Python/package admission.
    No legacy API-floor exception is granted implicitly.
    """
    root = Path(root)
    core = root / "repositories/ComfyUI"
    actual, base_data = committed_requirements(core)
    if actual != core_revision:
        raise RuntimeError(
            "ComfyUI checkout differs from the pinned package base; update it before installation"
        )
    base_path = core / "requirements.txt"
    if base_path.read_bytes().replace(b"\r\n", b"\n") != base_data.replace(b"\r\n", b"\n"):
        raise RuntimeError(
            "ComfyUI requirements have local changes; package planning preserves them and stops"
        )
    base = read_layer(
        base_path,
        identity="comfy-core",
        source="https://github.com/Comfy-Org/ComfyUI",
        revision=core_revision,
        license="GPL-3.0",
    )
    overlay = [
        read_layer(
            root / "pip/modules.txt",
            identity="rf-overlay",
            source="RuinedFooocus/pip/modules.txt",
            revision="sha256-content",
            license="GPL-3.0",
        )
    ]
    overlay = [defer_to_core(base, layer) for layer in overlay]
    # Also when the API is off: other packages bring httpx2 in, and a newer one than the
    # API's stopped the next offline start with --api.
    overlay.append(
        read_layer(
            root / "requirements_api_versions.txt",
            identity="rf-api",
            source="RuinedFooocus/requirements_api_versions.txt",
            revision="sha256-content",
            license="GPL-3.0",
        )
    )
    if openvino:
        from ruinedfooocus.packaging.openvino_runtime import VERSION

        requirement = f"openvino=={VERSION}"
        overlay.append(
            PackageLayer(
                "rf-openvino",
                (requirement,),
                "https://pypi.org/simple",
                VERSION,
                "Apache-2.0",
                hashlib.sha256(requirement.encode()).hexdigest(),
                artifact_index="https://pypi.org/simple",
                artifact_sources=("https://files.pythonhosted.org/packages",),
            )
        )
    recipe_layers, indexes = [], []
    for number, command in enumerate(commands):
        index = (
            command[command.index("--index-url") + 1]
            if "--index-url" in command
            else "https://pypi.org/simple"
        )
        indexes.append(index)
        roots = []
        skip = False
        for part in command:
            if skip:
                skip = False
                continue
            if part in ("--index-url", "--extra-index-url"):
                skip = True
            elif not part.startswith("--"):
                Requirement(part)
                roots.append(part)
        prereleases = "--pre" in command
        digest = hashlib.sha256(
            json.dumps(
                {"requirements": roots, "allow_prereleases": prereleases}, sort_keys=True
            ).encode()
        ).hexdigest()
        recipe_layers.append(
            PackageLayer(
                f"torch-recipe:{recipe}:{number}",
                tuple(roots),
                index,
                recipe,
                "publisher-distribution",
                digest,
                index,
                ("https://files.pythonhosted.org/packages",)
                if index == "https://pypi.org/simple"
                else (
                    "https://stable.repo.amd.com/rocm/pytorch/whl-next",
                    "https://stable.repo.amd.com/rocm/core/whl-next",
                )
                if index.rstrip("/") == "https://stable.repo.amd.com/rocm/whl-next"
                else ("https://download-r2.pytorch.org" + urlsplit(index).path.rstrip("/"),)
                if urlsplit(index).scheme == "https"
                and urlsplit(index).netloc == "download.pytorch.org"
                and urlsplit(index).path.startswith("/whl/")
                else (),
                allow_prereleases=prereleases,
            )
        )
    if installed:
        roots = tuple(
            f"{name}=={version}" for name, version in installed.get("versions", {}).items()
        )
        overlay.append(
            PackageLayer(
                "preserved-vendor-constraints",
                roots,
                "installed-manifest",
                "exact-versions",
                "publisher-distribution",
                hashlib.sha256("\n".join(roots).encode()).hexdigest(),
            )
        )
    # A kept ROCm stack (a --cpu start on an AMD install keeps it) also needs the
    # locally built rocm metadata package, or "rocm==<version>" cannot resolve.
    if recipe.startswith("rocm") or (installed and "rocm" in installed.get("versions", {})):
        from ruinedfooocus.packaging.rocm_installer import rocm_metadata_layer
        from ruinedfooocus.packaging.runtime_bundles import bundle_for

        version = (
            installed["versions"]["rocm"]
            if installed and "rocm" in installed.get("versions", {})
            else bundle_for(recipe).torch.partition("+rocm")[2]
        )
        overlay.append(rocm_metadata_layer(version))
        selector_source = Requirement(overlay[-1].requirements[0]).url
        recipe_layers = [
            replace(item, artifact_sources=(*item.artifact_sources, selector_source))
            if any(canonicalize_name(Requirement(raw).name) == "rocm" for raw in item.requirements)
            else item
            for item in recipe_layers
        ]
    layers = (base, *recipe_layers, *overlay)
    artifacts = resolve_packages(
        layers,
        index=indexes[0] if indexes else "https://pypi.org/simple",
        extra_indexes=tuple(dict.fromkeys((*indexes[1:], "https://pypi.org/simple"))),
    )
    target = current_target()
    decision = capability_decision(
        target, replace(candidate, artifacts=artifacts, closure_complete=True), adapters
    )
    decision["observed_adapter_ids"] = tuple(item["adapter_id"] for item in adapters)
    decision["adapter_candidates"] = tuple(admission_evidence)
    result = plan_packages(
        target,
        decision,
        (base, *recipe_layers),
        overlay,
        artifacts,
        environment=sys.prefix,
        recipe=recipe,
    )
    if not result.ready:
        raise RuntimeError(
            "Combined ComfyUI/RF package plan is unavailable: " + "; ".join(result.conflicts)
        )
    return result
