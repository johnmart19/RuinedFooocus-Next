"""Build the desktop app and its downloads from this checkout, on Windows or Linux.

    build_desktop.bat            (Windows)
    ./build_desktop.sh           (Linux)
    python tools/build_desktop.py [--no-portable] [--out dist]

What it makes, in `dist/`:
- Windows: the MSI and setup.exe installers (they carry RF and its own Python),
  the portable zip with RuinedFooocus.exe, and SHA256SUMS-windows.txt.
- Linux: the .deb, .rpm and AppImage (they carry RF's source; the app creates
  its venv on first start), and SHA256SUMS-linux.txt.

It needs Node.js (with npm), Rust (cargo) and Git; on Linux also Tauri's system
libraries (see docs/development.md). The app files come from the current commit,
so commit your changes first: uncommitted edits are not in the build. The release
workflow (.github/workflows/desktop-release.yml) runs the same steps.
"""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
BUNDLE = FRONTEND / "src-tauri" / "target" / "release" / "bundle"
WINDOWS = sys.platform == "win32"


def say(text):
    print(f"\n== {text}", flush=True)


def run(command, cwd=ROOT):
    print("$ " + " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], cwd=cwd, check=True)


def tool(name):
    """The executable for a command (npm is npm.cmd on Windows)."""
    for candidate in (f"{name}.cmd", f"{name}.exe", name) if WINDOWS else (name,):
        found = shutil.which(candidate)
        if found:
            return found
    # rustup puts cargo here; a terminal opened before the install lacks it on PATH.
    cargo_bin = Path.home() / ".cargo" / "bin" / (f"{name}.exe" if WINDOWS else name)
    if cargo_bin.is_file():
        os.environ["PATH"] = f"{cargo_bin.parent}{os.pathsep}{os.environ.get('PATH', '')}"
        return str(cargo_bin)
    return None


VC_TOOLS = "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
BUILD_TOOLS_HINT = (
    "- Visual Studio C++ Build Tools (Rust's MSVC linker and the Windows SDK): install "
    "Build Tools for Visual Studio with the 'Desktop development with C++' workload: "
    "https://visualstudio.microsoft.com/visual-cpp-build-tools/"
)


def msvc_installed(vswhere=None, run=subprocess.run):
    """True when Visual Studio or its Build Tools carry the x64 C++ tools."""
    if vswhere is None:
        base = os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)"
        vswhere = Path(base) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not Path(vswhere).is_file():
        return False
    try:
        found = run(
            [
                str(vswhere),
                "-products",
                "*",
                "-requires",
                VC_TOOLS,
                "-property",
                "installationPath",
            ],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    except OSError:
        return False
    return bool(found)


def check_prerequisites():
    missing = []
    hints = {
        "npm": "Node.js 22 or newer: https://nodejs.org",
        "cargo": "Rust (stable): https://rustup.rs",
        "git": "Git: https://git-scm.com",
    }
    for name in ("npm", "cargo", "git"):
        if tool(name) is None:
            missing.append(f"- {name}: install {hints[name]}")
    # Rust's Windows toolchain links with MSVC; without it `tauri build` fails late
    # with "link.exe not found".
    if WINDOWS and not msvc_installed():
        missing.append(BUILD_TOOLS_HINT)
    if missing:
        print("These tools are needed to build the desktop app:\n" + "\n".join(missing))
        if WINDOWS:
            print(
                "Run `install_prerequisites.bat desktop` to install them, then open a new terminal."
            )
        if not WINDOWS:
            print(
                "On Ubuntu also: sudo apt install libwebkit2gtk-4.1-dev libappindicator3-dev "
                "librsvg2-dev patchelf libxdo-dev libssl-dev build-essential file"
            )
        raise SystemExit(1)


def commit():
    head = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if dirty:
        print(
            "Note: there are uncommitted changes. The app files come from the commit "
            f"{head}; commit first to include your edits."
        )
    return head


def version():
    namespace = {}
    exec((ROOT / "version.py").read_text(encoding="utf-8"), namespace)
    return str(namespace.get("version", "dev"))


def payload(stamp, workdir):
    """Unpack the files the installers carry into src-tauri/payload."""
    archive = Path(workdir) / "payload.zip"
    if WINDOWS:
        say("Preparing the installer payload (RF with its own Python)")
        run(
            [
                sys.executable,
                "tools/build_windows_portable.py",
                "--output",
                archive,
                "--no-desktop-exe",
            ]
        )
    else:
        say("Preparing the package payload (RF's source)")
        run([sys.executable, "tools/build_source_archive.py", "--output", archive])
    run([sys.executable, "tools/prepare_desktop_payload.py", archive, "--stamp", stamp])


def collect(out, patterns):
    out.mkdir(parents=True, exist_ok=True)
    # This build replaces the installers and sums an earlier one left in `out`.
    for stale in ("*.msi", "*-setup.exe", "*.deb", "*.rpm", "*.AppImage", "SHA256SUMS-*.txt"):
        for path in out.glob(stale):
            path.unlink()
    copied = []
    for folder, pattern in patterns:
        for path in sorted((BUNDLE / folder).glob(pattern)):
            target = out / path.name
            shutil.copy2(path, target)
            copied.append(target)
    return copied


def checksums(out, files, name):
    lines = []
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"{digest} *{path.name}")
    (out / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", type=Path, default=ROOT / "dist", help="Where the builds go (default: dist)"
    )
    parser.add_argument("--no-portable", action="store_true", help="Windows: skip the portable zip")
    args = parser.parse_args()
    if sys.platform not in ("win32", "linux"):
        print("The desktop builds are made on Windows or Linux.")
        return 1
    check_prerequisites()
    head = commit()
    release = version()
    stamp = f"{release}-{head}"
    out = args.out.resolve()

    with tempfile.TemporaryDirectory() as workdir:
        say("Installing the frontend's packages")
        run([tool("npm"), "ci"], cwd=FRONTEND)
        payload(stamp, workdir)
        # Installers from earlier builds (other versions) stay in the bundle folders.
        for folder in ("msi", "nsis", "deb", "rpm", "appimage"):
            shutil.rmtree(BUNDLE / folder, ignore_errors=True)
        say("Building the desktop app and its installers (this takes a few minutes)")
        run(
            [tool("npx"), "tauri", "build", "--config", "src-tauri/tauri.payload.json"],
            cwd=FRONTEND,
        )

        if WINDOWS:
            files = collect(out, [("msi", "*.msi"), ("nsis", "*-setup.exe")])
            if not args.no_portable:
                say("Building the portable zip")
                portable = out / f"RuinedFooocus-{release}-windows-portable.zip"
                portable.unlink(missing_ok=True)
                exe = FRONTEND / "src-tauri" / "target" / "release" / "ruinedfooocus.exe"
                run(
                    [
                        sys.executable,
                        "tools/build_windows_portable.py",
                        "--output",
                        portable,
                        "--desktop-exe",
                        exe,
                    ]
                )
                files.append(portable)
            checksums(out, files, "SHA256SUMS-windows.txt")
        else:
            files = collect(out, [("deb", "*.deb"), ("rpm", "*.rpm"), ("appimage", "*.AppImage")])
            checksums(out, files, "SHA256SUMS-linux.txt")

    say(f"Done: {len(files)} files in {out} (app files from commit {head})")
    for path in files:
        print(f"  {path.name}  ({path.stat().st_size / 2**20:.1f} MiB)")
    return 0


if __name__ == "__main__":
    os.chdir(ROOT)
    raise SystemExit(main())
