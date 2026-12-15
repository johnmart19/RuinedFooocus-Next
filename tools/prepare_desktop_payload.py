"""Unpack the files a desktop installer carries into frontend/src-tauri/payload.

The release workflow builds the portable zip (Windows, with its own Python) or the
source zip (Linux) and unpacks it here; `tauri build --config
src-tauri/tauri.payload.json` then bundles the folder, and the installed app copies
it to a writable per-user folder on first start (see `installed_root` in
src-tauri/src/lib.rs). PAYLOAD_VERSION tells the app when an install brings new code.
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = ROOT / "frontend" / "src-tauri" / "payload"


def unpack(archive, dest, stamp):
    dest = Path(dest)
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    with zipfile.ZipFile(archive) as source:
        names = [n for n in source.namelist() if not n.endswith("/")]
        tops = {PurePosixPath(n).parts[0] for n in names}
        strip = len(tops) == 1 and all(len(PurePosixPath(n).parts) > 1 for n in names)
        for name in names:
            parts = PurePosixPath(name).parts[1:] if strip else PurePosixPath(name).parts
            if not parts or ".." in parts:
                continue
            # The installed app is the window itself; the portable copy of it is not needed.
            if parts == ("RuinedFooocus.exe",):
                continue
            target = dest.joinpath(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read(name))
    if not (dest / "launch.py").is_file():
        raise ValueError("The archive has no launch.py at its root.")
    (dest / "PAYLOAD_VERSION").write_text(stamp + "\n", encoding="utf-8")
    return sum(1 for p in dest.rglob("*") if p.is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Portable or source zip")
    parser.add_argument(
        "--stamp", required=True, help="Version and commit, e.g. 15.12.2026-abc1234"
    )
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    args = parser.parse_args()
    try:
        count = unpack(args.archive, args.dest, args.stamp)
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Desktop payload: {count} files in {args.dest} ({args.stamp})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
