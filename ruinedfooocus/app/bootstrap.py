import os
import platform
import sys
import threading
import version
import warnings
from pathlib import Path
from ruinedfooocus.packaging.rocm_installer import ROCM_PLATFORM, automatic_rocm_plan
from ruinedfooocus.packaging.runtime_support import (
    inspect_installed_rocm,
    inspect_installed_cuda,
    inspect_installed_cpu,
    select_torch_platform,
)
from ruinedfooocus.packaging.gpu_installer import (
    preserve_installed_rocm,
    preserve_installed_cuda,
    installed_torch_constraints,
    torch_install_commands,
)
from ruinedfooocus.backends.comfy.comfy_compat import (
    configure_device_environment,
    configure_torch_allocator,
)

# Redirected output uses the console codepage (e.g. cp1251); model text or file
# names it cannot encode must not crash the operation that logs them.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="backslashreplace")

from ruinedfooocus.core.paths import prune_temp, redirect_tool_caches  # noqa: E402
from ruinedfooocus.packaging.cpu_threads import limit_threads  # noqa: E402

# Before torch, Hugging Face or MIOpen load: their caches and temp files go under
# RF's cache folder.
_SYSTEM_TEMP = os.environ.get("TEMP") or os.environ.get("TMP")
redirect_tool_caches()
prune_temp(system_temp=_SYSTEM_TEMP)
limit_threads()
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["DO_NOT_TRACK"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["CMAKE_POLICY_VERSION_MINIMUM"] = "3.5"

warnings.filterwarnings(
    "ignore", category=UserWarning, message="TypedStorage is deprecated", module=r"torch(\..*)?"
)

from ruinedfooocus.packaging.launch_util import (
    run,
    python,
    repo_dir,
    is_installed,
    requirements_met,
    script_path,
    dir_repos,
)


git_repos = [
    {
        "name": "ComfyUI",
        "path": "ComfyUI",
        "url": "https://github.com/comfy-org/ComfyUI",
        "hash": "908b255d84823bcd8449ce149bdd1ef3706a6490",
        "add_path": "ComfyUI",
    },
    {
        "name": "molbal/ComfyUI-GGUF",
        "path": "molbal_comfyui_gguf",
        "url": "https://github.com/molbal/ComfyUI-GGUF",
        "hash": "81f36548bbe866dbf30053ff8fac6f8a49ccaa2c",
        "add_path": "",
    },
]


def installed_xpu_version(reinstall=False):
    """The installed torch version when it is the pinned Intel XPU build, else None."""
    import importlib.metadata

    from ruinedfooocus.packaging.runtime_bundles import bundle_for

    try:
        installed = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return None
    keep = not reinstall and installed == f"{bundle_for('xpu').torch}+xpu"
    return installed if keep else None


def require_comfy_checkout():
    """The ComfyUI requirements file, or a named first-run failure instead of a traceback."""
    base_file = Path(repo_dir("ComfyUI")) / "requirements.txt"
    if not base_file.is_file():
        raise SystemExit(
            f"ComfyUI could not be downloaded to {repo_dir('ComfyUI')}. "
            "Check the internet connection or proxy, then start RuinedFooocus again."
        )
    return base_file


def requirements_still_met(file):
    """``requirements_met``, asked again only when the file or an installed package changed."""
    import hashlib
    from ruinedfooocus.core.dependency_cache import needed, record

    stage = "requirements " + hashlib.sha256(Path(file).read_bytes()).hexdigest()[:16]
    if not needed(script_path, stage):
        return True
    met = requirements_met(file)
    if met:
        record(script_path, stage)
    return met


def prepare_environment(skip_install=False):
    print(f"Python {sys.version}")
    print(f"RuinedFooocus version: {version.version}")

    modules_file = "pip/modules.txt"
    from ruinedfooocus.packaging import gpu_route

    if skip_install:
        import importlib.metadata
        from ruinedfooocus.packaging.package_plan import require_core_torch_compatibility

        try:
            installed_version = importlib.metadata.version("torch")
        except importlib.metadata.PackageNotFoundError:
            installed_version = None
        require_core_torch_compatibility(installed_version)
        if not args.cpu and (problem := gpu_route.installed_gpu_problem(platform.system())):
            gpu_route.use_cpu(args, problem, explicit=gpu_route.explicit_choice(args))
        print("Skip pip check.")
    else:
        from ruinedfooocus.core.dependency_cache import needed, record
        from ruinedfooocus.packaging.bootstrap_lock import install_bootstrap

        maintenance_needed = needed(script_path, "maintenance", force=REINSTALL_ALL)
        if not getattr(sys, "_rf_bootstrap_checked", False) and needed(
            script_path, "bootstrap", force=REINSTALL_ALL
        ):
            install_bootstrap(script_path, force=REINSTALL_ALL)
        # Modules RF no longer uses: spandrel_extra_arches (ComfyUI's optional
        # non-commercial upscale architectures, which call the deprecated
        # torch.jit.script) and Gradio from the old UI, with hf-gradio, which
        # needs gradio_client and so fails pip check once Gradio is gone.
        old_modules = [
            name
            for name in (
                "llama-cpp-python",
                "spandrel_extra_arches",
                "gradio",
                "gradio_client",
                "hf-gradio",
            )
            if maintenance_needed and is_installed(name)
        ]
        if old_modules:
            run(
                f'"{python}" -m pip uninstall --quiet -y {" ".join(old_modules)}',
                "Check for old modules",
                "Couldn't check old modules",
                live=False,
            )
        if maintenance_needed:
            record(script_path, "maintenance")
        if not getattr(sys, "_rf_bootstrap_checked", False):
            record(script_path, "bootstrap")

        import torchruntime

        os_platform = platform.system()
        from ruinedfooocus.packaging.backend_preferences import apply_saved_image_backend

        apply_saved_image_backend(args, os_platform, reinstall=REINSTALL_ALL or REINSTALL_TORCH)
        if args.cuda_nightly:
            from ruinedfooocus.packaging.cuda_selection import select_cuda_nightly

            os.environ["TORCH_PLATFORM"] = select_cuda_nightly(
                os_platform, os.environ.get("TORCH_PLATFORM")
            )
        # What the user chose (or saved in Settings), before RF's own choice goes there too.
        chosen_platform = os.environ.get("TORCH_PLATFORM") or ""
        reinstall_torch = REINSTALL_ALL or REINSTALL_TORCH
        explicit = gpu_route.explicit_choice(args)
        if not (args.cpu or reinstall_torch or args.rocm10) and (
            problem := gpu_route.installed_gpu_problem(os_platform)
        ):
            gpu_route.use_cpu(args, problem, explicit=explicit)
        installed_rocm = inspect_installed_rocm(os_platform, repair=reinstall_torch or args.rocm10)
        installed_cuda = inspect_installed_cuda(os_platform)
        installed_cpu = inspect_installed_cpu() if args.cpu else None
        keep_cpu = bool(installed_cpu and not (REINSTALL_ALL or REINSTALL_TORCH))
        torch_platform = select_torch_platform(
            torchruntime, os_platform, installed_rocm, installed_cuda
        )
        keep_cuda = preserve_installed_cuda(
            installed_cuda,
            torch_platform,
            REINSTALL_ALL or REINSTALL_TORCH or args.rocm10 or args.cuda_nightly,
        )
        keep_rocm = preserve_installed_rocm(
            installed_rocm,
            torch_platform,
            REINSTALL_ALL or REINSTALL_TORCH or args.rocm10,
        )

        rocm_plan = None
        if args.rocm10:
            rocm_plan = automatic_rocm_plan(os_platform, ROCM_PLATFORM, force=True)
            if rocm_plan is None:
                raise RuntimeError("--rocm10 requires a supported AMD GPU on Windows or Linux/WSL.")
            torch_platform = rocm_plan.platform
            os.environ["TORCH_PLATFORM"] = torch_platform
        elif not keep_rocm and not TORCH_FROZEN:
            rocm_plan = automatic_rocm_plan(os_platform, torch_platform)
            if rocm_plan:
                torch_platform = rocm_plan.platform
            elif torch_platform.startswith("rocm") and not explicit:
                torch_platform = gpu_route.use_cpu(
                    args, "AMD's current PyTorch does not support this AMD GPU"
                )

        keep_xpu = torch_platform == "xpu" and installed_xpu_version(reinstall_torch)
        installed_torch = installed_torch_constraints()
        installed_torch = (
            installed_torch if (installed_torch or {}).get("versions", {}).get("torch") else None
        )
        preserve = bool(
            installed_torch
            and (
                TORCH_FROZEN
                or keep_cpu
                or keep_xpu
                or keep_rocm
                or keep_cuda
                or (args.cpu and not reinstall_torch)
            )
        )
        if (
            not (preserve or reinstall_torch or explicit)
            and torch_platform.startswith("cu")
            and gpu_route.cuda_bundle_installed(torch_platform)
        ):
            # The right packages are there and load: the card or its driver is at fault,
            # and installing them again at every start would not help.
            torch_platform = gpu_route.use_cpu(args, gpu_route.unusable(torch_platform))
            preserve = True
        admission = None
        if not preserve and torch_platform in gpu_route.NAMES:
            from ruinedfooocus.core.paths import startup_marker
            from ruinedfooocus.packaging import wsl_rocm
            from ruinedfooocus.packaging.hardware_inventory import gpu_inventory, is_wsl

            wsl = is_wsl()
            if (
                wsl
                and torch_platform == "rocm10.2"
                and not wsl_rocm.accepted(
                    args,
                    marker=startup_marker(wsl_rocm.MARKER),
                    environ={"TORCH_PLATFORM": chosen_platform},
                )
            ):
                refused = wsl_rocm.REFUSED
            else:
                admission = gpu_route.admit(
                    os_platform,
                    torch_platform,
                    gpu_inventory()["adapters"],
                    rocm_args=rocm_plan.args if rocm_plan else (),
                    wsl=wsl,
                )
                refused = admission.refused
                if admission.trial:
                    print(
                        "This GPU, driver or system is not in the publisher's tested list: "
                        f"installing {gpu_route.NAMES[torch_platform]}, then checking that it works.",
                        flush=True,
                    )
            if refused:
                torch_platform = gpu_route.use_cpu(args, refused, explicit=explicit)
                # The installed PyTorch also runs on the CPU: nothing to replace.
                if installed_torch and not REINSTALL_ALL:
                    preserve, reinstall_torch = True, False

        # Native image fallback is independent of Chat and optional image engines.
        if torch_platform == "cpu":
            if not args.cpu:
                from ruinedfooocus.core.device_fallback import warn_cpu_fallback

                warn_cpu_fallback(
                    "ComfyUI image processing", "no compatible PyTorch GPU backend was detected"
                )
            args.cpu = True
        os.environ["TORCH_PLATFORM"] = torch_platform
        configure_torch_allocator(torch_platform, os_platform, args)

        print(f"Torch platform: {os_platform}: {torch_platform}")

    if skip_install:
        print("Skip check of required modules.")
    else:
        os.environ["FLASH_ATTENTION_SKIP_CUDA_BUILD"] = "TRUE"

        # Resolve the publisher base and RF/API additions before changing Torch.
        from ruinedfooocus.packaging.package_plan import (
            InstallError,
            bootstrap_plan,
            execute_plan,
            preserved_torch_commands,
            save_plan,
            require_core_torch_compatibility,
        )
        from ruinedfooocus.packaging.runtime_support import RuntimeCandidate
        from ruinedfooocus.packaging.runtime_bundles import python_bundle_supported
        from ruinedfooocus.packaging.hardware_inventory import gpu_inventory
        from ruinedfooocus.packaging.openvino_runtime import installed_version as openvino_version

        clone_git_repos(offline=False)
        core_revision = active_comfy_revision()
        base_file = require_comfy_checkout()
        if preserve:
            require_core_torch_compatibility(installed_torch["versions"]["torch"])
        needs_packages = (
            reinstall_torch
            or not preserve
            or not requirements_still_met(base_file)
            or not requirements_still_met(modules_file)
            or (args.openvino_image and not openvino_version())
            or (args.api and not requirements_met("requirements_api_versions.txt"))
        )
        if needs_packages and preserve and not (args.openvino_image and not openvino_version()):
            from ruinedfooocus.packaging.package_plan import update_outdated

            files = (base_file, modules_file, "requirements_api_versions.txt")
            needs_packages = not (
                update_outdated(files, installed_torch) and all(map(requirements_met, files[:2]))
            )
        if needs_packages:
            commands = (
                preserved_torch_commands(installed_torch)
                if preserve
                else [rocm_plan.args]
                if rocm_plan
                else torch_install_commands(
                    torchruntime, torch_platform, os_platform, nightly=args.cuda_nightly
                )
            )
            cpu_route = torch_platform == "cpu" or preserve
            adapters = [] if cpu_route else gpu_inventory()["adapters"]
            vendor = (
                "nvidia"
                if torch_platform.startswith("cu")
                else "amd"
                if torch_platform.startswith("rocm")
                else "intel"
                if torch_platform == "xpu"
                else None
            )
            matching = [item for item in adapters if not vendor or item.get("vendor") == vendor]
            # CUDA's own selection has checked every card and the driver. For AMD and
            # Intel the admission above says what is known.
            hardware = driver = None
            evidence = ()
            selected_adapter = matching[0] if matching else None
            if not preserve and torch_platform.startswith("cu"):
                from ruinedfooocus.packaging.cuda_selection import validate_cuda_runtime

                validate_cuda_runtime(torch_platform, nightly=args.cuda_nightly)
                hardware = driver = True
            elif not preserve and torch_platform in gpu_route.NAMES:
                adapters, evidence = list(admission.adapters), admission.evidence
                selected_adapter = admission.adapter
                hardware, driver = admission.hardware, admission.driver
            candidate = RuntimeCandidate(
                backend="cpu" if preserve else torch_platform,
                operation="packages" if preserve else "image",
                systems=(os_platform,),
                machines=(platform.machine(),),
                environments=("native", "wsl"),
                adapter_id=selected_adapter["adapter_id"] if selected_adapter else None,
                device_kind="cpu" if cpu_route else "gpu",
                vendor=vendor,
                hardware_supported=hardware,
                driver_supported=driver,
                required_packages=("torch", "torchvision"),
                native_payload=True,
                python_validated=python_bundle_supported(torch_platform),
                recipe_id=torch_platform,
                trial=bool(not preserve and torch_platform in gpu_route.NAMES and admission.trial),
            )
            try:
                plan = bootstrap_plan(
                    script_path,
                    core_revision,
                    torch_platform,
                    commands,
                    candidate=candidate,
                    adapters=adapters,
                    installed=installed_torch if preserve else None,
                    admission_evidence=evidence,
                    openvino=args.openvino_image,
                )
                from ruinedfooocus.core.paths import data_path

                save_plan(plan, data_path("cache", "package-plans", plan.digest + ".json"))
                execute_plan(plan, plan.digest, force=reinstall_torch)
            except InstallError as error:
                raise SystemExit(str(error)) from None
            installed_torch = installed_torch_constraints()
            if problem := gpu_route.installed_result(torch_platform, os_platform):
                torch_platform = gpu_route.use_cpu(args, problem, explicit=explicit)
                configure_torch_allocator(torch_platform, os_platform, args)
            torchruntime.configure()

    if not skip_install:
        from ruinedfooocus.packaging.linux_gpu_prerequisites import ensure_gpu_jit_toolchain

        ensure_gpu_jit_toolchain(
            enabled=not args.cpu and torch_platform.startswith(("rocm", "cu", "xpu"))
        )

    if not (
        getattr(args, "backend_only", False)
        or getattr(args, "frontend_dist", None)
        or os.environ.get("RF_FRONTEND_DIST")
    ):
        from ruinedfooocus.core.paths import APP_ROOT
        from ruinedfooocus.packaging.frontend_build import ensure_frontend

        # A clone or source ZIP has no built UI; the desktop app carries its own.
        ensure_frontend(APP_ROOT / "frontend", offline=skip_install)

    if args.api:
        print("Check API dependencies")
        api_requirements = "requirements_api_versions.txt"
        if REINSTALL_ALL or not requirements_met(api_requirements):
            if skip_install:
                if not requirements_met(api_requirements):
                    raise RuntimeError(
                        "API dependencies are missing. Launch once without --offline/--skip-dependency-install to install them."
                    )
            elif not requirements_met(api_requirements):
                raise RuntimeError(
                    "Combined package plan did not satisfy the API dependency closure."
                )

    if not skip_install:
        # Package installation above can change the environment fingerprint.
        record(script_path, "bootstrap")
        record(script_path, "maintenance")


_checked_git_repos = set()


def clone_git_repos(offline=False):
    """Bring the native repositories to their update channel's revision once."""
    from ruinedfooocus.packaging import native_sources

    # Both preparation and runtime path setup call this function. A network
    # failure must not spend the same deadline twice at launch.
    checked = bool(_checked_git_repos)
    if not checked:
        _checked_git_repos.add(True)
        native_sources.update_sources(
            git_repos, offline=offline, cli_channel=getattr(args, "native_channel", None)
        )
    for repo in git_repos:
        add_path = str(Path(script_path) / dir_repos / repo["add_path"])
        if add_path not in sys.path:
            sys.path.append(add_path)


def active_comfy_revision():
    from ruinedfooocus.packaging import native_sources

    return native_sources.active_revision("ComfyUI", git_repos)


from ruinedfooocus.app.arguments import args
from ruinedfooocus.app.startup_port import configure_port
from ruinedfooocus.integrations.web_access import validate_web_access

validate_web_access(args)
configure_port(args)

# Warn if using python 3.10
import time

py_ver = platform.python_version().split(".")
if int(py_ver[0]) == 3 and int(py_ver[1]) <= 10:
    print("")
    print("WARNING: Python 3.10 is deprecated and support will be removed.")
    print("Install Python 3.11 or newer, delete the venv folder and start RuinedFooocus again.")
    print("See the Install section of readme.md.")
    print("")
    time.sleep(3)
    # input("Press enter to continue...")

from ruinedfooocus.core.paths import startup_marker
from ruinedfooocus.packaging.startup_options import skip_dependency_install

REINSTALL_ALL_PATH = startup_marker("reinstall")
REINSTALL_TORCH_PATH = startup_marker("reinstalltorch")
REINSTALL_ALL = REINSTALL_ALL_PATH.exists() or bool(getattr(args, "repair", False))
REINSTALL_TORCH = REINSTALL_TORCH_PATH.exists()
TORCH_FROZEN = startup_marker("freezetorch").exists() and not (REINSTALL_ALL or REINSTALL_TORCH)

configure_device_environment(args)

from ruinedfooocus.backends.comfy.image_compute import finalize_compute

finalize_compute(args)

offline = os.environ.get("RF_OFFLINE") == "1" or args.offline
skip_install = skip_dependency_install()
from ruinedfooocus.packaging.backend_preferences import (
    cli_overrides,
    openvino_selected,
    record_decision,
)

backend = args._compute_status["backend"]
args.openvino_image = openvino_selected(
    args,
    {
        "image_backend": backend["saved_image_backend"],
        "cpu_everywhere": backend["cpu_everywhere"],
    },
)
if args.openvino_image:
    from ruinedfooocus.packaging.hardware_inventory import detect_gpus, image_backend_choices

    args.openvino_image = "openvino" in image_backend_choices(detect_gpus())
    if args.openvino_image:
        args.cpu = True
elif (
    backend["saved_image_backend"] == "auto"
    and not backend["cpu_everywhere"]
    and not args.cpu
    and not cli_overrides(args)
):
    from ruinedfooocus.packaging.hardware_inventory import detect_gpus
    from ruinedfooocus.packaging.integrated_gpu import automatic_openvino

    # Automatic on an Intel iGPU without PyTorch XPU: OpenVINO for the models it
    # accelerates, PyTorch CPU for the rest (the device check follows the install).
    if automatic_openvino(detect_gpus()):
        args.openvino_image = "auto"
        args.cpu = True
if args.cpu:
    os.environ["TORCH_PLATFORM"] = "cpu"
if os.environ.get("TORCH_PLATFORM") == "cpu":
    args.cpu = True

if args.rocm10 and (skip_install or args.cpu or TORCH_FROZEN):
    raise RuntimeError(
        "--rocm10 cannot be combined with offline/--skip-dependency-install, CPU or freezetorch mode."
    )
if args.cuda_nightly and (skip_install or args.rocm10 or args.cpu or TORCH_FROZEN):
    raise RuntimeError(
        "--cuda-nightly cannot be combined with offline/--skip-dependency-install, ROCm, CPU or freezetorch mode."
    )

if args.legacy:
    if args.cuda_nightly or args.rocm10 or args.cpu:
        raise RuntimeError(
            "--legacy is a CUDA profile and cannot be combined with CPU, ROCm or CUDA nightly."
        )
    from ruinedfooocus.packaging.cuda_selection import select_cuda_legacy

    os.environ["TORCH_PLATFORM"] = select_cuda_legacy(
        platform.system(),
        os.environ.get("TORCH_PLATFORM"),
        install=not (skip_install or TORCH_FROZEN),
    )

if skip_install:
    print("Dependency installation disabled.")
    from ruinedfooocus.packaging.backend_preferences import apply_saved_image_backend

    apply_saved_image_backend(args, platform.system(), reinstall=False)
    if os.environ.get("TORCH_PLATFORM"):
        print(f"Torch platform: {platform.system()}: {os.environ['TORCH_PLATFORM']}")
    if REINSTALL_ALL or REINSTALL_TORCH:
        print(
            "Reinstall request pending: restart without --offline/--skip-dependency-install to apply it."
        )

prepare_environment(skip_install)


def _load_web_server():
    """The web server's modules, read while PyTorch loads: neither needs the other, and
    both take most of the start. A problem is reported where they are really used."""
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except Exception:
        pass


threading.Thread(target=_load_web_server, name="rf-load-server", daemon=True).start()
if not skip_install:
    from ruinedfooocus.packaging import native_sources

    if native_sources.verify_sources(git_repos, script_path) is False:
        # The rejected revision's packages may differ; match the restored one.
        prepare_environment(skip_install)
if args.openvino_image == "auto":
    from ruinedfooocus.packaging.integrated_gpu import openvino_gpu_available
    from ruinedfooocus.packaging.openvino_runtime import installed_version as openvino_version

    available, detail = (
        openvino_gpu_available()
        if openvino_version()
        else (False, "OpenVINO is not installed (dependency installation is off)")
    )
    if available:
        print(
            f"Image backend: Automatic uses OpenVINO on {detail} for Anima, SDXL and PixelDiT, CPU otherwise."
        )
    else:
        args.openvino_image = False
        print(f"Image backend: Automatic uses the CPU. {detail}.")
    record_decision(args, automatic_openvino=available, automatic_openvino_detail=detail)
from ruinedfooocus.packaging.sage_attention import prepare_sage

prepare_sage(args, install=not skip_install)
finalize_compute(args)

if not skip_install and REINSTALL_ALL:
    try:
        REINSTALL_ALL_PATH.unlink(missing_ok=True)
    except OSError:
        print("ERROR: Failed to remove 'reinstall'. Please remove it manually.")
if not skip_install and REINSTALL_TORCH:
    try:
        REINSTALL_TORCH_PATH.unlink(missing_ok=True)
    except OSError:
        print("ERROR: Failed to remove 'reinstalltorch'. Please remove it manually.")

try:
    clone_git_repos(offline)
except Exception:
    print("WARNING: Failed checking git-repos. Trying to start without update.")

# Initialize native memory services before UI model discovery imports backend modules.
from ruinedfooocus.backends.comfy.comfy_compat import initialize_backend
from ruinedfooocus.backends.comfy.compiler_later import compiler_later

if getattr(args, "debug", False):
    from ruinedfooocus.app import debug_log
    from ruinedfooocus.core.paths import data_path

    print(f"Detailed log: {debug_log.start(data_path('cache', 'debug'))}", flush=True)

# The next steps print nothing for several seconds; say what is happening.
print("Loading the image runtime...", flush=True)
with compiler_later():
    initialize_backend(args)
try:
    # Which attention ComfyUI chose for this GPU: PyTorch's (flash/memory-efficient
    # SDPA kernels where the GPU has them), split or sub-quadratic.
    from comfy.ldm.modules.attention import optimized_attention

    print(f"Image attention: {optimized_attention.__name__.removeprefix('attention_')}", flush=True)
except Exception:
    pass

from ruinedfooocus.core.paths import data_path

upload_cache = str(data_path("cache", "uploads"))
# Delete old upload cache when requested
import shutil

try:
    if args.clean_cache and Path(upload_cache).is_dir() and not Path(upload_cache).is_symlink():
        shutil.rmtree(upload_cache)
except FileNotFoundError:
    pass
except PermissionError:
    pass
except Exception as e:
    print(f"An error occurred: {e!s}")


def launch_server():
    # After a ComfyUI or template update, rebuild the model-to-template map in the
    # background now, not on the first template lookup.
    from ruinedfooocus.backends.comfy import template_classes

    template_classes.ensure_current()
    from ruinedfooocus.app.state import path_manager
    from ruinedfooocus.integrations.media_paths import unlocked_folder

    try:
        unlocked_folder(path_manager)  # Deletes old ones.
    except OSError:
        pass
    print("Starting backend server...", flush=True)
    from ruinedfooocus.server.app import run_server

    run_server(args)


launch_server()
