"""Run Sculta's CLI on one mesh: decimate, unwrap, inspect, export or render.

Each run copies the source into a private work folder and confines Sculta's file
access to it (``--fs-root``), so a script never reads anything else. Imported meshes
from image-to-3D models are rarely closed solids, so runs use ``--no-strict``: Sculta
still reports what is open or non-manifold, and the report is returned with the
result.
"""

import json
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from ruinedfooocus.backends.sculta import runtime
from ruinedfooocus.core.child_process import start_process
from ruinedfooocus.core.translation_manager import localize

# Sculta's import budgets (crates/sculta-core/src/import.rs): larger files are refused.
MAX_IMPORT_BYTES = 32 * 1024 * 1024
MAX_IMPORT_FACES = 200_000
SOURCE_SUFFIXES = (".glb", ".obj", ".stl")
EXPORT_FORMATS = ("step", "3mf", "stl", "obj", "glb")
UNITS = ("mm", "cm", "m", "in")
VIEWS = ("quad", "iso", "front", "back", "left", "right", "top")
ACTIONS = ("decimate", "unwrap", "inspect", "export", "render")
# Unwrapping a dense or non-manifold mesh can take many minutes.
DEFAULT_TIMEOUT = 600.0

_RUNS: dict[str, subprocess.Popen] = {}
_CANCELLED: set[str] = set()
_ACTIVE: set[str] = set()
_RUNS_LOCK = threading.Lock()
_SLOT = threading.Semaphore(1)


class ScultaError(RuntimeError):
    """A run that could not start or did not finish; the message is for the user."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@dataclass
class RunResult:
    files: list[Path] = field(default_factory=list)
    text: str = ""
    report: dict = field(default_factory=dict)


def glb_triangles(path) -> int | None:
    """Triangles a GLB's meshes hold (each mesh counted once), read from its JSON
    chunk; None when the file is not a readable GLB."""
    try:
        with Path(path).open("rb") as f:
            header = f.read(20)
            if len(header) < 20 or header[:4] != b"glTF":
                return None
            length, chunk_type = struct.unpack("<II", header[12:20])
            if chunk_type != 0x4E4F534A:  # "JSON"
                return None
            document = json.loads(f.read(length))
    except (OSError, ValueError, struct.error):
        return None
    accessors = document.get("accessors") or []

    def count(index):
        try:
            return int(accessors[index].get("count") or 0)
        except (IndexError, TypeError, AttributeError):
            return 0

    total = 0
    for mesh in document.get("meshes") or []:
        for primitive in mesh.get("primitives") or []:
            if primitive.get("mode", 4) != 4:
                continue
            if "indices" in primitive:
                total += count(primitive["indices"]) // 3
            else:
                total += count((primitive.get("attributes") or {}).get("POSITION", -1)) // 3
    return total


def check_source(path, locale=None) -> Path:
    """The source when Sculta can open it, else a ScultaError saying why."""
    path = Path(path)
    if path.suffix.lower() not in SOURCE_SUFFIXES:
        raise ScultaError(localize("Sculta opens GLB, OBJ and STL meshes.", locale))
    try:
        size = path.stat().st_size
    except OSError:
        raise ScultaError(localize("The source file was not found.", locale), 404) from None
    if size > MAX_IMPORT_BYTES:
        raise ScultaError(
            localize(
                "Sculta opens files up to 32 MB; this one is {size} MB. Make the model "
                "with fewer faces or a smaller texture first.",
                locale,
                size=round(size / 1024 / 1024, 1),
            )
        )
    if path.suffix.lower() == ".glb":
        triangles = glb_triangles(path)
        if triangles is not None and triangles > MAX_IMPORT_FACES:
            raise ScultaError(
                localize(
                    "Sculta opens meshes up to 200,000 triangles; this one has {count}. "
                    "Generate it with fewer faces first.",
                    locale,
                    count=f"{triangles:,}",
                )
            )
    return path


def _number(options, name, default, low, high, cast=float):
    try:
        value = cast(options.get(name, default))
    except (TypeError, ValueError):
        value = default
    return min(max(value, low), high)


def _choice(options, name, choices, default):
    value = str(options.get(name) or default).lower()
    return value if value in choices else default


def script(action, source_name, options, *, scale=None) -> str:
    """The Sculta-Pipe script for an action on the work folder's source file."""
    lines = []
    if action == "export":
        lines.append(f'units("{_choice(options, "unit", UNITS, "mm")}")')
    model = f'model = load("{source_name}")'
    if action == "decimate":
        ratio = _number(options, "percent", 50, 1, 99) / 100
        model += f" | decimate(ratio={ratio:.4f})"
    elif action == "unwrap":
        angle = _number(options, "angle", 45, 1, 89)
        margin = _number(options, "margin", 0.01, 0.0, 0.2)
        # New UVs no longer match the old texture: a plain material replaces it.
        model += (
            ' | mat("rf_unwrapped", color=(0.8, 0.8, 0.8), metallic=0.0, roughness=0.6)'
            f" | unwrap(angle={angle:g}, margin={margin:g})"
        )
    elif action == "export" and scale:
        model += f" | scale({scale:.8g}, {scale:.8g}, {scale:.8g})"
    lines.append(model)
    return "\n".join(lines) + "\n"


def output_suffix(action, options) -> str | None:
    if action in ("decimate", "unwrap"):
        return ".glb"
    if action == "export":
        return "." + _choice(options, "format", EXPORT_FORMATS, "step")
    if action == "render":
        return ".png"
    return None


def _kill(process):
    try:
        process.kill()
    except OSError:
        pass


def cancel(run_id) -> bool:
    """Stop a run (also one still copying its source); False when none has this id."""
    with _RUNS_LOCK:
        process = _RUNS.get(run_id)
        if run_id in _ACTIVE:
            _CANCELLED.add(run_id)
    if process is not None:
        _kill(process)
    return process is not None or run_id in _CANCELLED


def _execute(args, workdir, run_id, timeout, cancelled, locale) -> tuple[int, str]:
    flags = subprocess.CREATE_NO_WINDOW if platform.system() == "Windows" else 0
    # Tied to RF: when RF is killed, Sculta ends too instead of working on for nobody.
    process, job = start_process(
        args,
        cwd=workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        creationflags=flags,
    )
    with _RUNS_LOCK:
        _RUNS[run_id] = process
    chunks = []
    reader = threading.Thread(target=lambda: chunks.append(process.stdout.read()), daemon=True)
    reader.start()
    started = time.monotonic()
    try:
        while process.poll() is None:
            if cancelled():
                _kill(process)
                raise ScultaError(localize("Stopped.", locale), 409)
            if time.monotonic() - started > timeout:
                _kill(process)
                raise ScultaError(
                    localize(
                        "Sculta did not finish in {minutes} minutes. Dense or non-manifold "
                        "meshes are slow to unwrap: decimate the mesh first.",
                        locale,
                        minutes=round(timeout / 60),
                    ),
                    504,
                )
            time.sleep(0.1)
    finally:
        with _RUNS_LOCK:
            _RUNS.pop(run_id, None)
        process.wait()
        if job is not None:
            job.close()  # Also ends what Sculta started, which would hold the pipe open.
        reader.join(5)
        process.stdout.close()
    output = b"".join(chunks).decode("utf-8", errors="replace")
    return process.returncode, output


def _error_line(output) -> str:
    """Sculta's own error: its first ERR line, else the last line it printed."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("ERR:"):
            return line.removeprefix("ERR:").strip()
    return lines[-1] if lines else ""


def _fail(output, locale, killed=False):
    if killed:
        raise ScultaError(localize("Stopped.", locale), 409)
    detail = _error_line(output)
    if "max face budget" in detail or "max size" in detail:
        raise ScultaError(
            localize(
                "Sculta opens meshes up to 200,000 triangles and 32 MB. Generate this "
                "model with fewer faces first.",
                locale,
            )
        )
    raise ScultaError(
        localize("Sculta could not process the mesh: {detail}", locale, detail=detail)
    )


def _inspect_json(cli, workdir, source_name, run_id, timeout, cancelled, locale, unit=None):
    args = [str(cli), "inspect", "--json"]
    if unit:
        args += ["--unit", unit]
    code, output = _execute(args + [source_name], workdir, run_id, timeout, cancelled, locale)
    try:
        report = json.loads(output[output.index("{") :])
    except ValueError:
        _fail(output, locale)
    if code != 0:
        _fail(output, locale)
    return report


def _parts(report) -> list[dict]:
    """One {name, invariants} per mesh the report describes."""
    if isinstance(report.get("parts"), list) and report["parts"]:
        return [
            {"name": part.get("part") or part.get("name") or "", **part}
            for part in report["parts"]
            if isinstance(part, dict)
        ]
    return [{"name": report.get("part") or "", **report}]


def summary(report, locale=None, name=None) -> str:
    """A readable inspection: per mesh, triangles, whether it is a closed solid,
    open and non-manifold edges, size, volume and area. ``name`` titles a single
    mesh (the user's file name, not the work copy's); "" leaves the title out."""
    unit = report.get("unit") or "m"
    yes, no = localize("yes", locale), localize("no", locale)
    parts = _parts(report)
    if name is not None and len(parts) == 1:
        parts = [dict(parts[0], name=name)]
    blocks = []
    for part in parts:
        inv = part.get("invariants") or {}
        if not inv:
            continue
        size = inv.get("size") or [0, 0, 0]
        lines = [
            part["name"] if name is None or part["name"] else "",
            localize("Triangles: {count}", locale, count=f"{int(inv.get('tris') or 0):,}"),
            localize("Vertices: {count}", locale, count=f"{int(inv.get('verts') or 0):,}"),
            localize(
                "Watertight solid: {answer}",
                locale,
                answer=yes if inv.get("watertight") else no,
            ),
            localize(
                "Open edges: {count}", locale, count=f"{int(inv.get('boundary_edges') or 0):,}"
            ),
            localize(
                "Non-manifold edges: {count}",
                locale,
                count=f"{int(inv.get('non_manifold_edges') or 0):,}",
            ),
            localize("Separate pieces: {count}", locale, count=int(inv.get("components") or 0)),
            localize(
                "Size: {x} × {y} × {z} {unit}",
                locale,
                x=f"{size[0]:.3g}",
                y=f"{size[1]:.3g}",
                z=f"{size[2]:.3g}",
                unit=unit,
            ),
            localize(
                "Volume: {value} {unit}³",
                locale,
                value=f"{float(inv.get('volume') or 0):.4g}",
                unit=unit,
            ),
            localize(
                "Surface area: {value} {unit}²",
                locale,
                value=f"{float(inv.get('surface_area') or 0):.4g}",
                unit=unit,
            ),
        ]
        blocks.append("\n".join(line for line in lines if line))
    return "\n\n".join(blocks)


def run(
    action,
    source,
    options=None,
    *,
    run_id="",
    target_for=None,
    cancelled=lambda: False,
    timeout=DEFAULT_TIMEOUT,
    locale=None,
) -> RunResult:
    """Run ``action`` on ``source``. ``target_for(suffix)`` names where a result file
    goes; the file is moved there. Raises ScultaError with a message for the user."""
    options = dict(options or {})
    if action not in ACTIONS:
        raise ScultaError(localize("Unknown Sculta action: {action}", locale, action=action))
    cli = runtime.cli_path()
    if cli is None:
        raise ScultaError(localize("Sculta is not installed.", locale), 409)
    source = check_source(source, locale)
    if not _SLOT.acquire(blocking=False):
        raise ScultaError(localize("Sculta is busy with another mesh.", locale), 409)
    outer = cancelled

    def cancelled():
        return outer() or run_id in _CANCELLED

    with _RUNS_LOCK:
        _ACTIVE.add(run_id)
    try:
        with tempfile.TemporaryDirectory(prefix="rf-sculta-") as work:
            workdir = Path(work)
            source_name = "source" + source.suffix.lower()
            shutil.copyfile(source, workdir / source_name)
            if action == "inspect":
                report = _inspect_json(
                    cli, workdir, source_name, run_id, timeout, cancelled, locale
                )
                return RunResult(text=summary(report, locale, source.name), report=report)
            scale = None
            measured = None  # The source's size in the export unit, when read.
            if action == "export":
                longest = _number(options, "longest_side", 0.0, 0.0, 1e6)
                if longest > 0:
                    unit = _choice(options, "unit", UNITS, "mm")
                    measured = _inspect_json(
                        cli, workdir, source_name, run_id, timeout, cancelled, locale, unit
                    )
                    size = max((_parts(measured)[0].get("invariants") or {}).get("size") or [0])
                    if size > 0:
                        scale = longest / size
            suffix = output_suffix(action, options)
            (workdir / "job.sculta").write_text(
                script(action, source_name, options, scale=scale), encoding="utf-8"
            )
            output_name = "result" + suffix
            args = [str(cli)]
            if action == "render":
                view = _choice(options, "view", VIEWS, "quad")
                size = int(_number(options, "size", 1024, 256, 2048, int))
                args += ["render", "--view", view, "--size", str(size)]
            else:
                args += ["eval"]
                if action == "export":
                    args += ["--unit", _choice(options, "unit", UNITS, "mm")]
            args += ["--no-strict", "--fs-root", ".", "--out", output_name, "job.sculta"]
            code, output = _execute(args, workdir, run_id, timeout, cancelled, locale)
            produced = workdir / output_name
            if code != 0 or not produced.is_file():
                _fail(output, locale, killed=cancelled())
            # What the result is, read back as Inspect reports it (Sculta's own
            # status line flags every open AI mesh as an error).
            text = ""
            if suffix in SOURCE_SUFFIXES:
                report = _inspect_json(
                    cli, workdir, output_name, run_id, timeout, cancelled, locale
                )
                text = summary(report, locale, "")
            elif action == "export":
                unit = _choice(options, "unit", UNITS, "mm")
                if measured is None:
                    measured = _inspect_json(
                        cli, workdir, source_name, run_id, timeout, cancelled, locale, unit
                    )
                size = (_parts(measured)[0].get("invariants") or {}).get("size") or [0, 0, 0]
                factor = scale or 1.0
                text = localize(
                    "Saved as {format}. Size: {x} × {y} × {z} {unit}",
                    locale,
                    format=suffix.lstrip(".").upper(),
                    x=f"{size[0] * factor:.4g}",
                    y=f"{size[1] * factor:.4g}",
                    z=f"{size[2] * factor:.4g}",
                    unit=unit,
                )
            target = Path(target_for(suffix)) if target_for else source.with_suffix(suffix)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(produced), str(target))
            return RunResult(files=[target], text=text)
    finally:
        with _RUNS_LOCK:
            _ACTIVE.discard(run_id)
            _CANCELLED.discard(run_id)
        _SLOT.release()
