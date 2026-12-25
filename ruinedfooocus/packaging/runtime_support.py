"""Select a runtime without importing PyTorch into the installer process."""

import importlib.metadata
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field


@dataclass(frozen=True)
class RuntimeTarget:
    """Interpreter/environment supplied by the caller, never discovered by this policy.

    ``wheel_tags`` are the exact interpreter's supported tags, in string form.
    Supplying guest tags for WSL is essential: Windows host tags are not usable.
    """

    system: str
    machine: str
    python_version: str
    python_abi: str
    wheel_tags: frozenset[str] = frozenset()
    implementation: str = "cpython"
    environment: str = "native"
    marker_environment: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeArtifact:
    """One exact artifact from a resolved dependency closure or installed manifest."""

    name: str
    version: str
    filename: str | None = None
    available: bool | None = None
    requires_python: str = ""
    requirements: tuple[str, ...] = ()
    source: str = ""
    sha256: str = ""
    extras: tuple[str, ...] = ()


@dataclass(frozen=True)
class RuntimeCandidate:
    """One runtime to install, with what is known about it.

    Unknown evidence stays ``None``; a package name alone proves nothing. ``backend`` is the
    exact platform (cu132, rocm10.2, xpu, cpu), ``recipe_id`` the caller's name for it.
    """

    backend: str
    operation: str
    systems: tuple[str, ...]
    machines: tuple[str, ...] = ("x86_64",)
    environments: tuple[str, ...] = ("native",)
    adapter_id: str | None = None
    device_kind: str = "gpu"
    vendor: str | None = None
    hardware_supported: bool | None = None
    driver_supported: bool | None = None
    artifacts: tuple[RuntimeArtifact, ...] = ()
    required_packages: tuple[str, ...] = ()
    closure_complete: bool | None = None
    native_executable: bool = False
    native_payload: bool | None = None
    python_validated: bool | None = None
    recipe_id: str | None = None
    # Nobody listed this GPU, system or driver: install, then check that it works.
    trial: bool = False


def _machine_name(machine):
    return {"amd64": "x86_64", "aarch64": "arm64"}.get(machine.lower(), machine.lower())


def _marker_variables(marker):
    """Read variable names from public marker syntax without treating literals as names."""
    tokens = re.findall(
        r""""(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[A-Za-z_][A-Za-z_0-9]*""", str(marker)
    )
    names = {
        "implementation_name",
        "implementation_version",
        "os_name",
        "platform_machine",
        "platform_release",
        "platform_system",
        "platform_version",
        "python_full_version",
        "platform_python_implementation",
        "python_version",
        "sys_platform",
        "extra",
        "extras",
        "dependency_groups",
    }
    return names.intersection(tokens)


def _artifact_reasons(target, candidate):
    """Validate exact wheel tags, Requires-Python and the complete declared closure."""
    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename
    from packaging.version import InvalidVersion, Version

    rejected, unknown = [], []
    artifacts = {canonicalize_name(item.name): item for item in candidate.artifacts}
    if len(artifacts) != len(candidate.artifacts):
        rejected.append("Dependency closure contains duplicate package identities")
    if candidate.closure_complete is False:
        rejected.append("Dependency closure is incomplete or conflicting")
    elif candidate.closure_complete is not True:
        unknown.append("Dependency closure has not been verified")
    if not candidate.artifacts and not candidate.native_executable:
        unknown.append("Exact runtime wheel artifacts are unknown")
    for name in candidate.required_packages:
        if canonicalize_name(name) not in artifacts:
            rejected.append(f"Dependency closure is missing {name}")
    # Missing target metadata is unknown, not an empty string that can silently
    # skip a dependency. Check every referenced variable before evaluation so
    # packaging cannot fill missing values from the installer's host environment.
    markers = dict(
        python_version=".".join(target.python_version.split(".")[:2]),
        python_full_version=target.python_version,
        implementation_name=target.implementation,
        platform_python_implementation="CPython"
        if target.implementation == "cpython"
        else target.implementation,
        platform_system=target.system,
        platform_machine=target.machine,
        extra="",
    )
    if target.implementation == "cpython":
        markers["implementation_version"] = target.python_version
    if target.system in ("Windows", "Linux", "Darwin"):
        markers["sys_platform"] = {"Windows": "win32", "Linux": "linux", "Darwin": "darwin"}[
            target.system
        ]
        markers["os_name"] = "nt" if target.system == "Windows" else "posix"
    markers.update(target.marker_environment)
    for artifact in candidate.artifacts:
        name = canonicalize_name(artifact.name)
        if not artifact.source:
            unknown.append(f"Artifact source is unknown for {name}")
        if artifact.available is False:
            rejected.append(f"No published artifact is available for {name}")
        elif artifact.available is not True:
            unknown.append(f"Artifact availability is unknown for {name}")
        try:
            version = Version(artifact.version)
            if artifact.requires_python and not SpecifierSet(artifact.requires_python).contains(
                target.python_version, prereleases=True
            ):
                rejected.append(f"{name} requires Python {artifact.requires_python}")
            if artifact.filename:
                wheel_name, wheel_version, _, tags = parse_wheel_filename(artifact.filename)
                if canonicalize_name(wheel_name) != name or wheel_version != version:
                    rejected.append(f"Wheel identity does not match {name}=={artifact.version}")
                if not target.wheel_tags:
                    unknown.append("Interpreter wheel tags are unknown")
                elif not target.wheel_tags.intersection(str(tag) for tag in tags):
                    rejected.append(
                        f"{name} has no wheel matching {target.python_abi}/{target.system}/{target.machine}"
                    )
            else:
                unknown.append(f"Exact wheel filename is unknown for {name}")
            for raw in artifact.requirements:
                requirement = Requirement(raw)
                if requirement.marker:
                    missing = sorted(
                        key
                        for key in _marker_variables(requirement.marker)
                        if key not in markers or markers[key] is None
                    )
                    if missing:
                        unknown.append(
                            f"Dependency marker for {name} needs target metadata: {', '.join(missing)}"
                        )
                        continue
                if requirement.marker and not any(
                    requirement.marker.evaluate(markers | {"extra": extra})
                    for extra in ("", *artifact.extras)
                ):
                    continue
                dependency = artifacts.get(canonicalize_name(requirement.name))
                if dependency is None:
                    rejected.append(f"{name} requires missing {requirement}")
                elif requirement.url:
                    if dependency.source != requirement.url:
                        rejected.append(
                            f"{name} requires a different source for {requirement.name}"
                        )
                elif not requirement.specifier.contains(dependency.version, prereleases=True):
                    rejected.append(f"{name} requires {requirement}; found {dependency.version}")
                if dependency is not None and not requirement.extras.issubset(dependency.extras):
                    rejected.append(f"{name} requires unresolved extras for {requirement.name}")
        except (
            InvalidVersion,
            InvalidSpecifier,
            InvalidWheelFilename,
            InvalidRequirement,
            ValueError,
        ) as error:
            rejected.append(f"Invalid artifact metadata for {name}: {error}")
    return rejected, unknown


def capability_decision(target, candidate, adapters=None):
    """Whether this exact runtime may be installed here (``eligible``), and why not.
    Decides from what the caller found out; looks nothing up itself."""
    rejected, unknown, notes = [], [], []
    if candidate.operation == "image" and candidate.backend in ("cuda", "rocm"):
        unknown.append("Exact runtime platform is unknown")
    if target.system not in candidate.systems:
        rejected.append(f"Route requires {'/'.join(candidate.systems)}")
    if target.environment not in candidate.environments:
        rejected.append(f"Route is not available in {target.environment}")
    if _machine_name(target.machine) not in tuple(
        _machine_name(value) for value in candidate.machines
    ):
        rejected.append(f"Route is not published for {target.machine}")
    adapter = next(
        (item for item in adapters or () if item.get("adapter_id") == candidate.adapter_id), None
    )
    if candidate.device_kind != "cpu":
        if candidate.adapter_id is None:
            unknown.append("Runtime adapter identity is unknown")
        elif adapters is None:
            unknown.append("Adapter inventory is unavailable")
        elif adapter is None:
            rejected.append("Selected adapter is absent from this inventory")
        else:
            if adapter.get("kind", "gpu") != candidate.device_kind:
                rejected.append("Adapter GPU/NPU kind does not match this route")
            if candidate.vendor and adapter.get("vendor") != candidate.vendor:
                rejected.append("Adapter vendor does not match this route")
            if adapter.get("location") == "guest" and target.environment != "wsl":
                rejected.append("Guest adapter does not belong to this native environment")
            if (
                adapter.get("location") == "host"
                and target.system != "Windows"
                and target.environment != "wsl"
            ):
                rejected.append("Windows host adapter does not belong to native Linux")
            if (
                adapter.get("location") == "host"
                and target.environment == "wsl"
                and adapter.get("guest_available") is False
            ):
                rejected.append("Host adapter is unavailable in the WSL guest")
        for label, value in (
            ("Device architecture", candidate.hardware_supported),
            ("Driver", candidate.driver_supported),
        ):
            if value is False:
                rejected.append(f"{label} is unsupported by this route")
            elif value is None and candidate.trial:
                notes.append(f"{label} is checked after the installation")
            elif value is not True:
                unknown.append(f"{label} compatibility has not been verified")
    if candidate.native_payload is False:
        rejected.append("Native runtime payload is missing")
    elif candidate.native_payload is not True:
        unknown.append("Native runtime payload has not been verified")
    artifact_rejected, artifact_unknown = _artifact_reasons(target, candidate)
    rejected += artifact_rejected
    unknown += artifact_unknown
    if (
        candidate.artifacts or not candidate.native_executable
    ) and candidate.python_validated is not True:
        # An available ABI wheel and vendor validation are distinct facts.
        unknown.append(
            "Publisher has not validated this Python interpreter"
            if candidate.python_validated is False
            else "Publisher Python validation is unknown"
        )
    return dict(
        backend=candidate.backend,
        recipe_id=candidate.recipe_id,
        operation=candidate.operation,
        adapter_id=candidate.adapter_id,
        device_kind=candidate.device_kind,
        eligible=not rejected and not unknown,
        python_validated=candidate.python_validated,
        reasons=tuple(dict.fromkeys(rejected + unknown + notes)),
    )


class GpuUnusable(RuntimeError):
    """PyTorch's packages are intact, but its GPU does not work (card or driver)."""


def _read_installed_torch(backend="rocm"):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    try:
        version = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None
    try:
        import torch
    except Exception:
        if backend in version.lower() or (backend == "cuda" and "+cu" in version.lower()):
            raise
        return None
    runtime = (
        "cpu"
        if backend == "cpu"
        else torch.version.hip
        if backend == "rocm"
        else getattr(torch.version, "xpu", None)
        if backend == "xpu"
        else torch.version.cuda
    )
    if not runtime:
        return None
    if backend == "cpu":
        if (torch.ones((2, 2), device="cpu") @ torch.ones((2, 2), device="cpu"))[0, 0].item() != 2:
            raise RuntimeError("CPU kernel check failed.")
    if backend == "cuda" and not torch.cuda.is_available():
        return None
    if backend == "xpu":
        if not torch.xpu.is_available():
            return None
        x = torch.ones((16, 16), device="xpu")
        if (x @ x)[0, 0].item() != 16:
            raise RuntimeError("XPU kernel check failed.")
        runtime = str(runtime)
    # ROCm without a visible GPU (hidden devices, a CPU session) keeps its package
    # validation: that is not evidence of a broken install worth repairing.
    if backend == "cuda" or (backend == "rocm" and torch.cuda.is_available()):
        # Validate kernels too: an import and version can succeed with GPU wheels
        # or a driver the device cannot run.
        x = torch.ones((16, 16), device="cuda")
        y = x @ x
        torch.cuda.synchronize()
        if y[0, 0].item() != 16:
            raise RuntimeError(f"{backend.upper()} kernel check failed.")

    # Importing validates the native extensions before the bundle is preserved.
    import torchvision

    if backend == "rocm" and torch.cuda.is_available():
        # AMD's index carries several vision builds per release; one whose native
        # extension does not match this Torch fails only when a GPU op runs.
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]], device="cuda")
        if torchvision.ops.nms(boxes, torch.ones(1, device="cuda"), 0.5).item() != 0:
            raise RuntimeError("ROCm torchvision kernel check failed.")
        torch.cuda.synchronize()

    versions = {name: importlib.metadata.version(name) for name in ("torch", "torchvision")}
    for name in versions:
        for raw in importlib.metadata.requires(name) or []:
            requirement = Requirement(raw)
            dependency = canonicalize_name(requirement.name)
            if dependency not in versions or (
                requirement.marker and not requirement.marker.evaluate()
            ):
                continue
            if not requirement.specifier.contains(versions[dependency], prereleases=True):
                raise RuntimeError(f"{name} requires {requirement}, found {versions[dependency]}")
    return {"hip" if backend == "rocm" else backend: runtime, "versions": versions}


# Validated bundles of this process, by the identity of the packages they describe.
_PROBED = {}
# A CUDA probe also exercises the driver, which can change without the packages.
_REMEMBERED_BACKENDS = ("rocm", "xpu", "cpu")


def _bundle_identity(backend):
    """What a validated bundle depends on: the interpreter and the installed packages.

    Reinstalling, repairing or replacing torch or torchvision rewrites their
    metadata, so the identity changes and the bundle is validated again.
    """
    parts = [backend, sys.executable]
    for name in ("torch", "torchvision"):
        try:
            distribution = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            return None
        record = distribution.locate_file("") / (
            f"{distribution.metadata['Name'].replace('-', '_')}-{distribution.version}.dist-info"
        )
        try:
            stamp = (record / "RECORD").stat()
        except OSError:
            return None
        parts += [name, distribution.version, stamp.st_size, stamp.st_mtime_ns]
    return json.dumps(parts)


def _probe_cache_file():
    from ruinedfooocus.core.paths import data_path

    return data_path("cache", "torch-probe.json")


def _probe_installed_torch(backend):
    """Validate the installed bundle once per set of installed packages.

    Importing torch in a child process costs several seconds and startup asks more
    than once. A ROCm or CPU bundle that validated stays valid until its packages
    change; a failed or empty result is never remembered.
    """
    identity = _bundle_identity(backend) if backend in _REMEMBERED_BACKENDS else None
    if identity is None:
        return _run_torch_probe(backend)
    if identity in _PROBED:
        return _PROBED[identity]
    try:
        saved = json.loads(_probe_cache_file().read_text(encoding="utf-8"))
        bundle = saved.get(identity) if isinstance(saved, dict) else None
        key = "hip" if backend == "rocm" else backend
        if (
            isinstance(bundle, dict)
            and isinstance(bundle.get(key), str)
            and isinstance(bundle.get("versions"), dict)
        ):
            _PROBED[identity] = bundle
            return bundle
    except (OSError, ValueError):
        pass
    bundle = _run_torch_probe(backend)
    if bundle is not None:
        _PROBED[identity] = bundle
        try:
            path = _probe_cache_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            # One entry: an older identity describes packages that are gone.
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps({identity: bundle}), encoding="utf-8")
            os.replace(temporary, path)
        except OSError:
            pass
    return bundle


def _run_torch_probe(backend):
    """Keep torch imports isolated and normalize child-process probe failures."""
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import json; from ruinedfooocus.packaging.runtime_support import _read_installed_torch; "
                    f"print(json.dumps(_read_installed_torch({backend!r})))"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=90,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"Installed {backend.upper()} validation could not finish.") from error
    if result.returncode:
        raise RuntimeError(result.stderr or f"Installed {backend.upper()} validation failed.")
    try:
        bundle = json.loads(result.stdout.strip().splitlines()[-1])
        key = "hip" if backend == "rocm" else backend
        if bundle is not None and (
            not isinstance(bundle, dict)
            or not isinstance(bundle.get(key), str)
            or not bundle[key]
            or not isinstance(bundle.get("versions"), dict)
            or not isinstance(bundle["versions"].get("torch"), str)
        ):
            raise ValueError("Invalid runtime bundle")
        return bundle
    except (ValueError, IndexError) as error:
        raise RuntimeError(
            f"Installed {backend.upper()} validation returned invalid output."
        ) from error


def torch_packages_work():
    """Whether the installed torch and torchvision load and calculate without a GPU.
    Tells a damaged install from a GPU or driver that does not work with a good one."""
    try:
        return _run_torch_probe("cpu") is not None
    except RuntimeError:
        return False


def _last_line(error):
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return lines[-1][:300] if lines else "no message"


def inspect_installed_xpu():
    """The installed Intel XPU PyTorch when it sees a GPU, else None."""
    try:
        return _probe_installed_torch("xpu")
    except RuntimeError as error:
        if not torch_packages_work():
            print("Installed XPU packages need repair; checking installation requirements.")
            return None
        raise GpuUnusable(
            f"PyTorch XPU does not work with this GPU or its driver ({_last_line(error)}). "
            "Update the Intel graphics driver and start again"
        ) from error


def inspect_installed_cpu():
    try:
        return _probe_installed_torch("cpu")
    except RuntimeError:
        return None


def inspect_installed_cuda(os_platform):
    override = os.environ.get("TORCH_PLATFORM", "")
    if os_platform not in ("Windows", "Linux") or (override and not override.startswith("cu")):
        return None
    try:
        if "rocm" in importlib.metadata.version("torch").lower():
            return None
    except importlib.metadata.PackageNotFoundError:
        return None
    try:
        return _probe_installed_torch("cuda")
    except RuntimeError:
        # Allow the installer to repair a broken CUDA environment.
        print("Installed CUDA packages need repair; checking installation requirements.")
        return None


def installed_cuda_platform(bundle):
    major, minor, *_ = bundle["cuda"].split(".")
    return f"cu{major}{minor}"


def inspect_installed_rocm(os_platform, repair=False):
    """Probe in a child process so pip never replaces a loaded torch DLL."""
    override = os.environ.get("TORCH_PLATFORM", "")
    if os_platform not in ("Windows", "Linux") or (override and not override.startswith("rocm")):
        return None
    try:
        if "+cu" in importlib.metadata.version("torch").lower():
            return None
    except importlib.metadata.PackageNotFoundError:
        return None
    try:
        return _probe_installed_torch("rocm")
    except RuntimeError as error:
        # An install that was cut off leaves torch without torchvision or with damaged
        # files: installing again completes it. Intact packages are not replaced.
        if repair or not torch_packages_work():
            print("Installed ROCm packages need repair; checking AMD installation requirements.")
            return None
        raise GpuUnusable(
            f"PyTorch ROCm does not work with this GPU or its driver ({_last_line(error)}). "
            "Update AMD Software and start again; --repair (in the desktop app: Repair and "
            "restart) installs the packages again"
        ) from error


def installed_rocm_platform(bundle):
    # ROCm release and HIP component versions differ; prefer the wheel's release tag.
    version = bundle["versions"]["torch"]
    match = re.search(r"\+rocm(\d+)\.(\d+)", version)
    if not match:
        match = re.match(r"(\d+)\.(\d+)", bundle["hip"])
    if not match:
        raise RuntimeError(f"Unrecognized ROCm build: {version}")
    return f"rocm{match[1]}.{match[2]}"


# What torchruntime names for GPUs that RF has no PyTorch for.
_NO_PYTORCH = ("cpu", "directml", "rocm5.5", "mps")


def _platform_for(torchruntime, gpus):
    """Try every vendor group before a mixed list falls back to CPU."""
    vendors = dict.fromkeys(str(getattr(gpu, "vendor_id", "")).lower() for gpu in gpus)
    groups = [gpus]
    groups += [
        [gpu for gpu in gpus if str(getattr(gpu, "vendor_id", "")).lower() == vendor]
        for vendor in vendors
    ]
    for group in groups:
        try:
            selected = torchruntime.platform_detection.get_torch_platform(group)
        except (NotImplementedError, RuntimeError):
            continue
        if selected not in _NO_PYTORCH:
            return selected
    return "cpu"


def select_torch_platform(torchruntime, os_platform, installed_rocm=None, installed_cuda=None):
    """The PyTorch platform for this start: TORCH_PLATFORM, the installed one, or one that
    fits this PC's GPUs."""
    override = os.environ.get("TORCH_PLATFORM")
    if override:
        if override.strip().lower() == "directml":
            raise RuntimeError(
                "TORCH_PLATFORM=directml is no longer supported; PyTorch DirectML has been removed. "
                "Unset TORCH_PLATFORM or choose a supported backend (CUDA, ROCm, XPU, or CPU)."
            )
        return "cpu" if override in _NO_PYTORCH else override
    if installed_rocm:
        return installed_rocm_platform(installed_rocm)
    if installed_cuda:
        return installed_cuda_platform(installed_cuda)
    from ruinedfooocus.packaging.cuda_selection import nvidia_devices, select_cuda
    from ruinedfooocus.packaging.hardware_inventory import scan_gpus
    from ruinedfooocus.packaging.vendor_admission import xpu_device_family_supported

    gpus = [
        gpu
        for gpu in scan_gpus(torchruntime.device_db)
        if gpu.vendor_id.lower() != "8086" or xpu_device_family_supported(gpu.device_name)
    ]
    # WSL and virtual machines may not show an NVIDIA card in the PCI list. A driver alone
    # (left from a moved disk) names no card.
    if not (any(gpu.vendor_id.lower() == "10de" for gpu in gpus) or nvidia_devices()[0]):
        return _platform_for(torchruntime, gpus)
    try:
        return select_cuda()
    except RuntimeError as error:
        others = [gpu for gpu in gpus if gpu.vendor_id.lower() != "10de"]
        selected = _platform_for(torchruntime, others)
        if selected == "cpu":
            print(f"NVIDIA CUDA unavailable: {error}")
        return selected
