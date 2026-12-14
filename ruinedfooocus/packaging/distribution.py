"""Source archive preparation; platform runtime bundles are separate releases."""

import ast
from io import BytesIO
import json
from pathlib import Path
import subprocess
import zipfile

# Re-exported: callers ask this module whether they run from a checkout.
from ruinedfooocus.core.paths import source_checkout  # noqa: F401

PORTABLE_TARGETS = ("windows-cuda", "windows-rocm", "linux-cuda", "linux-rocm")
USER_DIRECTORIES = (
    "settings",
    "outputs",
    "models",
    "cache",
    "venv",
    "repositories",
    "tmp",
    "chatbots",
    "llamas",
    "assistants",
    "prompt_presets",
    "history-backups",
    ".codex",
    ".claude",
    ".agents",
)
WEIGHT_SUFFIXES = (".safetensors", ".ckpt", ".gguf", ".pth", ".pt", ".onnx", ".bin")
MAX_MODEL_DOCUMENTATION_BYTES = 16 * 1024
MODEL_DOCUMENTATION_FILES = ("models/README.md",)


def git(root, *arguments):
    return subprocess.check_output(["git", "-C", str(root), *arguments])


def _append_model_documentation(root, commit, archive):
    # Match regular file entries at the selected revision, not working-tree paths.
    files = []
    entries = git(root, "ls-tree", "-rlz", commit, "--", *MODEL_DOCUMENTATION_FILES)
    for entry in entries.split(b"\0"):
        attributes, _, path = entry.partition(b"\t")
        if (
            attributes.startswith(b"100644 blob ")
            and int(attributes.rsplit(maxsplit=1)[1]) <= MAX_MODEL_DOCUMENTATION_BYTES
        ):
            name = path.decode("utf-8", errors="surrogateescape")
            if name in MODEL_DOCUMENTATION_FILES:
                files.append(name)
    if files:
        documentation = git(
            root, "-c", "core.autocrlf=false", "archive", "--format=zip", commit, "--", *files
        )
        with zipfile.ZipFile(BytesIO(documentation)) as source:
            for entry in source.infolist():
                archive.writestr(entry, source.read(entry))


# Developer-only folders the end-user portable build leaves out.
DEVELOPER_DIRECTORIES = ("tests", "tools", ".github")


def build_source_archive(root, output, ref="HEAD", *, exclude=()):
    root, output = Path(root).resolve(), Path(output).resolve()
    commit = git(root, "rev-parse", "--verify", f"{ref}^{{commit}}").decode().strip()
    bootstrap = git(root, "show", f"{commit}:ruinedfooocus/app/bootstrap.py").decode("utf-8")
    tree = ast.parse(bootstrap)
    repositories = ast.literal_eval(
        next(
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(isinstance(name, ast.Name) and name.id == "git_repos" for name in node.targets)
        )
    )
    manifest = {
        "kind": "source-archive",
        "source_commit": commit,
        "backend_pins": {item["name"]: item["hash"] for item in repositories},
        "portable_targets": list(PORTABLE_TARGETS),
        "runtime_bundled": False,
        "models_bundled": False,
        "data_environment": "RF_DATA_DIR",
    }
    exclusions = [f":(exclude){name}" for name in USER_DIRECTORIES]
    exclusions += [f":(exclude,icase)*{suffix}" for suffix in WEIGHT_SUFFIXES]
    exclusions += [":(exclude)AGENTS.md", ":(exclude)CLAUDE.md", ":(exclude)distribution.json"]
    exclusions += [f":(exclude){name}" for name in ("reinstall", "reinstalltorch", "freezetorch")]
    exclusions += [f":(exclude){name}" for name in exclude]
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation is outside cleanup: an existing artifact is never removed.
    destination = output.open("x+b")
    try:
        with destination:
            subprocess.run(
                [
                    "git",
                    "-c",
                    "core.autocrlf=false",
                    "-C",
                    str(root),
                    "archive",
                    "--format=zip",
                    commit,
                    "--",
                    ".",
                    *exclusions,
                ],
                stdout=destination,
                check=True,
            )
            with zipfile.ZipFile(destination, "a", compression=zipfile.ZIP_DEFLATED) as archive:
                _append_model_documentation(root, commit, archive)
                names = archive.namelist()
                if len(names) != len(set(names)):
                    raise ValueError("Archive contains duplicate paths")
                if any(name.lower().endswith(WEIGHT_SUFFIXES) for name in names):
                    raise ValueError("Source archives must not include model weights")
                if any(
                    name.startswith("models/")
                    and not name.endswith("/")
                    and name not in MODEL_DOCUMENTATION_FILES
                    for name in names
                ):
                    raise ValueError("Source archives can include only model documentation")
                entry = zipfile.ZipInfo(
                    "distribution.json", date_time=archive.infolist()[0].date_time
                )
                entry.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(entry, json.dumps(manifest, indent=2) + "\n")
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return manifest


PORTABLE_FOLDER = "RuinedFooocus"
PORTABLE_PYTHON = "python"
PORTABLE_README = """RuinedFooocus portable for Windows
==================================

Start RuinedFooocus.exe (when included) or RuinedFooocus.bat. No Python or Git
installation is needed: this folder contains its own Python in the python folder.

The first start downloads and installs the image runtime for your graphics card
(NVIDIA CUDA, AMD ROCm, Intel XPU or CPU) into that Python, which takes a while
and several GB of disk space. Later starts reuse it. Graphics drivers stay a
system prerequisite: install a current NVIDIA or AMD driver first.

Models are not included. Download them in Models, or place your own files in the
models folders. Settings, outputs and models stay in this folder; set the
RF_DATA_DIR environment variable to keep them elsewhere. To upgrade, replace the
application files and keep settings, outputs and models.
"""


def build_windows_portable(root, output, runtime, runtime_source, ref="HEAD", desktop_exe=None):
    """Pack the exact-revision source with an extracted, verified CPython runtime.

    The GPU package stack is not bundled: it depends on the user's device, and the
    launcher installs the matching runtime into the bundled Python on first start.
    When `desktop_exe` is given, it is bundled as `RuinedFooocus.exe` at the root.
    """
    import tempfile

    root, output, runtime = Path(root).resolve(), Path(output).resolve(), Path(runtime)
    desktop_path = None
    if desktop_exe is not None:
        desktop_path = Path(desktop_exe)
        if not desktop_path.is_file() or desktop_path.suffix.lower() != ".exe":
            raise ValueError("The desktop app executable was not found.")
    if not (runtime / "python.exe").is_file() or not (runtime / "Lib/site-packages/pip").is_dir():
        raise ValueError("The portable runtime needs python.exe and its bundled pip.")
    if any(runtime.joinpath("Lib/site-packages").glob("torch*")):
        raise ValueError("The portable runtime must not carry a device-specific package stack.")
    output.parent.mkdir(parents=True, exist_ok=True)
    destination = output.open("x+b")
    try:
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.zip"
            manifest = build_source_archive(root, source, ref, exclude=DEVELOPER_DIRECTORIES)
            manifest.update(
                kind="windows-portable",
                runtime_bundled=True,
                desktop_app_bundled=desktop_path is not None,
                python=dict(runtime_source, folder=PORTABLE_PYTHON),
                gpu_runtime="installed into the bundled Python on first start",
            )
            if desktop_path is not None:
                manifest["desktop_exe"] = "RuinedFooocus.exe"
            with (
                destination,
                zipfile.ZipFile(source) as archive,
                zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as portable,
            ):
                stamp = archive.infolist()[0].date_time

                def add(name, data):
                    entry = zipfile.ZipInfo(f"{PORTABLE_FOLDER}/{name}", date_time=stamp)
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    entry.external_attr = 0o644 << 16
                    portable.writestr(entry, data)

                for entry in archive.infolist():
                    if entry.is_dir() or entry.filename == "distribution.json":
                        continue
                    add(entry.filename, archive.read(entry))
                for path in sorted(runtime.rglob("*")):
                    if path.is_file() and "__pycache__" not in path.parts:
                        add(
                            f"{PORTABLE_PYTHON}/{path.relative_to(runtime).as_posix()}",
                            path.read_bytes(),
                        )
                if desktop_path is not None:
                    add("RuinedFooocus.exe", desktop_path.read_bytes())
                add("PORTABLE.txt", PORTABLE_README.replace("\n", "\r\n"))
                add("distribution.json", json.dumps(manifest, indent=2) + "\n")
                names = portable.namelist()
                if len(names) != len(set(names)):
                    raise ValueError("Portable archive contains duplicate paths")
    except BaseException:
        output.unlink(missing_ok=True)
        raise
    return manifest
