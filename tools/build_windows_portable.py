"""Build a Windows portable ZIP: exact-revision source plus a verified bundled CPython.

The runtime is python.org's official NuGet package, checked against the SHA-512
that nuget.org publishes for it. No GPU packages or model weights are bundled; the
launcher installs the matching image runtime into the bundled Python on first start.
"""

import argparse
import base64
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ruinedfooocus.packaging.distribution import build_windows_portable

DEFAULT_DESKTOP_EXE = ROOT / "frontend" / "src-tauri" / "target" / "release" / "ruinedfooocus.exe"

# python.org's NuGet package; nuget.org catalog entry 2025.04.08.14.01.15.
PYTHON_RUNTIME = dict(
    version="3.12.10",
    url="https://api.nuget.org/v3-flatcontainer/python/3.12.10/python.3.12.10.nupkg",
    sha512="u9pNz2iKlCEbYtUJaKkbOPMF0LjR7NkCafdKhvigpPzrt8oWKgdTpHaR6z3wyWQAm9PYGUxv0Zr66NX9AeHMDw==",
    bytes=14515433,
    publisher="Python Software Foundation",
)


def verified_package(path):
    data = Path(path).read_bytes()
    digest = base64.b64encode(hashlib.sha512(data).digest()).decode()
    if len(data) != PYTHON_RUNTIME["bytes"] or digest != PYTHON_RUNTIME["sha512"]:
        raise ValueError("The Python package does not match its published size and SHA-512.")
    return data


def extract_runtime(package, destination):
    """Unpack only the package's tools/ runtime; refuse paths that leave it."""
    destination = Path(destination).resolve()
    with zipfile.ZipFile(package) as archive:
        for entry in archive.infolist():
            if entry.is_dir() or not entry.filename.startswith("tools/"):
                continue
            target = (destination / entry.filename[len("tools/") :]).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("The Python package contains a path outside its runtime.")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(entry))
    python = destination / "python.exe"
    version = subprocess.check_output(
        [str(python), "-I", "-c", "import platform; print(platform.python_version())"],
        text=True,
    ).strip()
    if version != PYTHON_RUNTIME["version"]:
        raise ValueError(f"The bundled Python reports {version}, not {PYTHON_RUNTIME['version']}.")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ref", default="HEAD")
    parser.add_argument("--package", type=Path, help="An already downloaded python nupkg")
    parser.add_argument(
        "--desktop-exe",
        type=Path,
        help="Path to built Tauri executable (defaults to release build when present)",
    )
    parser.add_argument(
        "--no-desktop-exe",
        action="store_true",
        help="Omit RuinedFooocus.exe even when a release binary is present",
    )
    args = parser.parse_args()
    if sys.platform != "win32":
        print("The Windows portable build must run on Windows.", file=sys.stderr)
        return 1
    desktop_exe = None
    if not args.no_desktop_exe:
        if args.desktop_exe is not None:
            desktop_exe = args.desktop_exe
        elif DEFAULT_DESKTOP_EXE.is_file():
            desktop_exe = DEFAULT_DESKTOP_EXE
    with tempfile.TemporaryDirectory() as folder:
        package = args.package or Path(folder) / "python.nupkg"
        if args.package is None:
            with urllib.request.urlopen(PYTHON_RUNTIME["url"], timeout=120) as response:
                with package.open("wb") as file:
                    shutil.copyfileobj(response, file)
        verified_package(package)
        runtime = extract_runtime(package, Path(folder) / "python")
        source = {key: PYTHON_RUNTIME[key] for key in ("version", "url", "sha512", "publisher")}
        try:
            result = build_windows_portable(
                ROOT, args.output, runtime, source, args.ref, desktop_exe=desktop_exe
            )
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            print(error, file=sys.stderr)
            return 1
    print(f"Windows portable: {args.output} ({result['source_commit']})")
    if result.get("desktop_app_bundled"):
        print("Bundled desktop app: RuinedFooocus.exe")
    print(f"Bundled Python {PYTHON_RUNTIME['version']}; the GPU runtime installs on first start.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
