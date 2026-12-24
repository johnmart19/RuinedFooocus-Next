"""audio.cpp coverage: what the installed release declares and what RF does with it.

Reads the installed release's model_specs and simulates every downloadable package
as installed (no weights needed). For every package/task RF routes it then:

  1. serializes the real Create config or Editor row, as the API sends it;
  2. generates cases: defaults, each option set to a valid non-default value, zero
     and false where valid, invalid values, and a stale option from an old preset;
  3. builds each case's job payload with the frontend's own code
     (tools/audiocpp_payloads.ts, run with Node) and keeps the page's messages;
  4. sends the payload through the backend's preflight (the check every job passes
     before it is queued) with test files for file options;
  5. checks scope and omission (values only where their control points, nothing
     unset, zero and false kept), required values, the result kind, that valid
     cases are accepted and invalid ones refused, and that the page flags the
     invalid values the backend refuses.

    venv/Scripts/python.exe tools/audiocpp_coverage.py [--json out.json] [--markdown out.md]
                                                       [--part 1/6]

Evidence, from weakest to strongest:
  declared      a spec lists the family, package or task
  downloadable  RF can fetch the package (Hugging Face snapshot, gguf/safetensors)
  routed        RF runs the package/task from Create or the Editor
  asserted      the generated cases above passed for this package/task
  task test     a unit test runs this task type through the pipeline (inherited by
                every package of the task; not a test of the package itself)
  live          run end to end on a real model (see LIVE: revision, runtime, date)
Many declared family/variant/task combinations are intentionally not routed; the
report gives each one's reason. Simulated install state is not a real install.
"""

import argparse
import collections
import functools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# RF's app state writes its settings when it loads: into a folder of this run's own, not
# the user's (and parts running at once would fail on one another's files).
_DATA = tempfile.TemporaryDirectory(prefix="rf-coverage-", ignore_cleanup_errors=True)
os.environ["RF_DATA_DIR"] = _DATA.name

from ruinedfooocus.backends.audiocpp import models, runtime, server  # noqa: E402

runtime.root = lambda: ROOT / "repositories" / "audio.cpp"  # The user's installed release.

# Package/task pairs run end to end on a real model through the app.
LIVE = {
    ("kokoro_82m_q8_0", "tts"): (
        "2026-12-14 · rev ed48036b · v0.9.8-mr3-acemusic Vulkan · Create; streamed "
        "playback and mid-stream cancel at rev cc5d8c3f"
    ),
    ("fish_drama3_small_iq3_xxs", "clone"): (
        "2026-12-14 · rev ed48036b · v0.9.8-mr3-acemusic Vulkan · Editor"
    ),
    ("qwen3_asr_0_6b_q8_0", "asr"): (
        "2026-12-14 · rev ed48036b · v0.9.8-mr3-acemusic Vulkan · Editor, "
        "with FireRed VAD + Qwen3 aligner"
    ),
    ("firered_vad_f32", "vad"): (
        "2026-12-14 · rev 7727653d · v0.9.8-mr3-acemusic Vulkan · Editor, standalone: "
        "one segment 0.00-2.71 s on a 2.7 s clip"
    ),
    ("qwen3_forced_aligner_0_6b_q8_0", "align"): (
        "2026-12-14 · rev a247c0f7 · v0.9.8-mr3-acemusic Vulkan · Editor, standalone, "
        "language en: two timed spans"
    ),
    (
        "dbs_tiger_f32",
        "sep",
    ): "2026-12-14 · rev 3a735846 · v0.9.8-mr3-acemusic Vulkan · jobs API on a 2.5 s speech clip: 3 stems",
    (
        "ced_tiny_f32",
        "classify",
    ): "2026-12-14 · rev 3a735846 · v0.9.8-mr3-acemusic Vulkan · jobs API on a 2.5 s speech clip: Speech synthesizer 65.3%",
    (
        "smart_turn_v3_2_f32",
        "turn",
    ): "2026-12-14 · rev 3a735846 · v0.9.8-mr3-acemusic Vulkan · jobs API on a 2.5 s speech clip: end of turn, 98.9%",
    (
        "open_wake_word_alexa_f32",
        "wake_word",
    ): "2026-12-14 · rev 3a735846 · v0.9.8-mr3-acemusic Vulkan · jobs API on a 2.5 s speech clip: nothing found (no 'Alexa')",
    (
        "reuse_f32",
        "s2s",
    ): "2026-12-14 · rev 3a735846 · v0.9.8-mr3-acemusic Vulkan · jobs API on a 2.5 s speech clip: enhanced WAV",
    (
        "tone_color_vc_f16",
        "vc",
    ): "2026-12-14 · rev 3a735846 · v0.9.8-mr3-acemusic Vulkan · jobs API on a 2.5 s speech clip: converted WAV, Kokoro clip as target voice",
    (
        "dettato_f16",
        "midi",
    ): "2026-12-14 · rev 3a735846 · v0.9.8-mr3-acemusic Vulkan · jobs API on a 2.5 s speech clip: .mid in the Library",
    (
        "nemotron_3_diar_q8_0",
        "diar",
    ): "2026-12-14 · rev 3a735846 · v0.9.8-mr3-acemusic Vulkan · jobs API on a 2.5 s speech clip: speaker_0 0.00-2.52 s",
    ("talkinghead_realtime_f16", "talking"): (
        "2026-12-14 · rev 3a735846 · v0.9.8-mr3-acemusic Vulkan · jobs API on a 2.5 s speech clip: 768x768 25 fps MP4, 63 frames (2.52 s) with 2.51 s AAC, Krea 2 portrait"
    ),
    ("irodori_tts_v4_small_q8_0", "design"): (
        "2026-12-14 · rev bd06e48b+ · v0.9.8-mr3-acemusic Vulkan · jobs API: Japanese text with a voice instruction, 4.28 s of speech at 48 kHz"
    ),
    ("stable_audio_3_small_music_q8_0", "music"): (
        "2026-12-14 · rev bd06e48b+ · v0.9.8-mr3-acemusic Vulkan · jobs API: 10 s prompt, 10.0 s stereo 44.1 kHz"
    ),
    ("yue2_rs_ftw_4_6b_bf16", "music"): (
        "2026-12-17 · v0.9.8-mr3-acemusic Vulkan on RX 7900 XTX · RF generation pipeline: "
        "7.199 s stereo 48 kHz WAV, with and without generated ABC; native stage events verified"
    ),
    ("stable_audio_3_small_sfx_q8_0", "sfx"): (
        "2026-12-14 · rev bd06e48b+ · v0.9.8-mr3-acemusic Vulkan · jobs API: 6 s gravel footsteps prompt, 6.0 s stereo"
    ),
    ("stable_audio_3_small_music_q8_0", "edit"): (
        "2026-12-14 · rev bd06e48b+ · v0.9.8-mr3-acemusic Vulkan · jobs API: init audio (2.5 s speech) at noise 0.6, 6.0 s stereo; inpaint of a 1-2 s mask, 6.0 s"
    ),
    ("soulx_singer_svc_q8_0", "svc"): (
        "2026-12-14 · rev bd06e48b+ · v0.9.8-mr3-acemusic Vulkan · jobs API: 2.5 s source and voice reference, 2.51 s at 24 kHz"
    ),
}
STALE = "old_setting_from_a_preset"
# The server's own request schema (GET /openapi.json of the installed release),
# an oracle independent of RF's option layer.
CONTRACT = ROOT / "tests" / "fixtures" / "audiocpp_openapi_v0.9.9.json"


def flow_cases(entries, cases):
    """Page flows built with the frontend's code: clearing a set value, and
    switching to the next Create model with this one's values (a stale draft)."""
    flows = []
    create = [ref for ref, entry in entries.items() if entry["place"] == "create"]
    for ref, entry in entries.items():
        together = next((v for n, v, *_ in cases[ref] if n == "all"), {})
        listed = [{"group": g, "key": k, "value": v} for (g, k), v in together.items()]
        if not listed:
            continue
        cleared = [
            item for item in listed if (item["group"], item["key"]) not in requirements_keys(entry)
        ]
        flows.append(
            {
                "id": f"{ref}|flow:clear",
                "place": entry["place"],
                "row": entry.get("row"),
                "config": entry.get("config"),
                "values": listed,
                "clear": [{"group": i["group"], "key": i["key"]} for i in cleared],
            }
        )
        if entry["place"] == "create" and len(create) > 1:
            other = create[(create.index(ref) + 1) % len(create)]
            flows.append(
                {
                    "id": f"{other}|flow:switch-from:{ref}",
                    "place": "create",
                    "config": entries[other]["config"],
                    "fromConfig": entry["config"],
                    "values": listed,
                }
            )
    return flows


def requirements_keys(entry):
    return {
        (o["targets"][0]["template"], o["targets"][0]["key"])
        for o in options_of(entry)
        if o.get("required")
    }


def flow_checks(entries, results, files_folder):
    """Clearing leaves only what is required; switching models drops the old
    model's values (nothing stale reaches the new model's preflight)."""
    failures = collections.defaultdict(list)
    for key, result in results.items():
        ref, _, flow = key.partition("|flow:")
        if not flow:
            continue
        if "payload" not in result:
            failures[ref].append((f"flow {flow}", f"builder failed: {result.get('error')}"))
            continue
        groups = result["payload"].get("comfy_template_options") or {}
        sent = {(g, k) for g, kv in groups.items() for k in kv}
        entry = entries[ref]
        if flow == "clear":
            if extra := sent - requirements_keys(entry):
                failures[ref].append(("flow clear", f"cleared values still sent: {sorted(extra)}"))
            continue
        targets = {(o["targets"][0]["template"], o["targets"][0]["key"]) for o in options_of(entry)}
        if extra := sent - targets:
            failures[ref].append((f"flow {flow}", f"another model's values sent: {sorted(extra)}"))
        problem = preflight(ref, models.model_settings(ref), groups, files_folder) or ""
        if "older preset" in problem or "must be" in problem:
            failures[ref].append((f"flow {flow}", f"stale values reached the backend: {problem}"))
    return failures


def make_adapter_fixtures(specs):
    """One installed adapter per family with an adapter slot, in the layout its
    loader reads, so adapter cases have a real choice."""
    import hashlib

    for spec in specs:
        if not models.adapter_slots(spec):
            continue
        root = models.adapters_root(spec["family"])
        root.mkdir(parents=True, exist_ok=True)
        if models.adapter_layout(spec["family"]) == "tower":
            folder = root / "fixture-voice"
            folder.mkdir(exist_ok=True)
            weights = b"weights"
            (folder / "adapter.safetensors").write_bytes(weights)
            descriptor = {
                "format": models.TOWER_FORMAT,
                "rank": 4,
                "alpha": 8,
                "sha256": hashlib.sha256(weights).hexdigest(),
            }
            (folder / "adapter.json").write_text(json.dumps(descriptor))
        else:
            (root / "fixture.safetensors").write_bytes(b"weights")


def task_tests():
    """{task: [test files]} for tests that run a task type (``...@<task>``)."""
    found = collections.defaultdict(set)
    for path in (ROOT / "tests").glob("test_audiocpp*.py"):
        text = path.read_text(encoding="utf-8")
        for task in models.TASKS:
            if re.search(rf'@{task}\b|^\s*"{task}": \(', text, re.M):
                found[task].add(path.name)
    return {task: sorted(files) for task, files in found.items()}


def declared_rows(specs, real_installed):
    """Every declared package/task with how far RF takes it, and why not further."""
    rows = []
    for spec in specs:
        reason = models.unrouted(spec)
        for package in spec.get("packages", []):
            downloadable = models._downloadable(spec, package)
            tasks = models.package_tasks(spec, package) if downloadable else []
            for declared in spec.get("tasks") or []:
                task = models.rf_task(spec, declared)
                row = dict(
                    family=spec["family"],
                    package=package["id"],
                    precision=package.get("precision") or "",
                    declared_task=declared,
                    task=task,
                    downloadable=downloadable,
                    routed=downloadable and not reason and task in tasks,
                    installed=real_installed.get(package["id"], False),
                    live=LIVE.get((package["id"], task)),
                    reason=None,
                )
                if not downloadable:
                    row["reason"] = "not downloadable (format or source)"
                elif reason:
                    row["reason"] = reason
                elif task not in models.TASKS:
                    row["reason"] = f"task '{task}' unknown to RF"
                elif models.is_component(spec, package):
                    row["reason"] = "a part other packages load, not a model"
                elif task not in tasks:
                    row["reason"] = "variant does not run this task"
                rows.append(row)
    return rows


# --- case generation --------------------------------------------------------------

DATA_HEADERS = {
    ".mid": b"MThd\0\0\0\6\0\0\0\1\0\x60",
    ".npy": b"\x93NUMPY\x01\x00v\x00{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }"
    + b" " * 40,
    ".safetensors": (2).to_bytes(8, "little") + b"{}",
    ".pth": b"PK\x03\x04data",
    ".pt": b"PK\x03\x04data",
    ".index": b"IxFIdata",
    ".csv": b"0.0,100.0\n",
    ".json": b"[]",
    ".txt": b"0.1,0.2\n",
    ".bin": b"\x00\x00\x00\x00",
    ".raw": b"\x00\x00\x00\x00",
    ".f32": b"\x00\x00\x00\x00",
}
MEDIA_FILES = {"audio/*": ".wav", "video/*": ".mp4", "image/*": ".png"}


class Files:
    """Small test files for file options, inside the folder jobs may read."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.made = {}

    def for_option(self, option):
        accept = option.get("accept") or ""
        suffix = MEDIA_FILES.get(accept) or (accept.split(",")[0] if accept else ".bin")
        if suffix not in self.made:
            path = self.folder / f"fixture{suffix}"
            if not path.is_file():  # The recording (fixture.wav) is a real one.
                path.write_bytes(DATA_HEADERS.get(suffix, b"RIFF0000WAVEdata"))
            self.made[suffix] = str(path)
        return [self.made[suffix]] if option.get("list") else self.made[suffix]

    def missing(self, option):
        path = str(self.folder / "deleted-since-it-was-chosen.npy")
        return [path] if option.get("list") else path


def _number(option, zero=False):
    low, high, exclusive = option.get("min"), option.get("max"), option.get("exclusive_min")
    is_int = option["kind"] == "INT"
    if zero:
        if (low is None or low < 0 or (low == 0 and not exclusive)) and (high is None or high >= 0):
            return 0 if is_int else 0.0
        return None
    default = option.get("default")
    candidates = []
    if isinstance(default, (int, float)) and not isinstance(default, bool):
        candidates += [default + 1, default - 1 if is_int else default * 0.5]
    lo = low if low is not None else 0
    hi = high if high is not None else lo + 10
    candidates.append((lo + hi) / 2)
    for value in candidates:
        value = math.ceil(value) if is_int else round(float(value), 4)
        if low is not None and (value < low or (exclusive and value <= low)):
            continue
        if high is not None and value > high:
            continue
        if value != default:
            return value
    return None


def valid_value(option, files):
    kind = option["kind"]
    if kind == "BOOLEAN":
        return not bool(option.get("default"))
    if kind in ("INT", "FLOAT"):
        return _number(option)
    if kind == "COMBO":
        choices = [c for c in option.get("choices") or [] if c != str(option.get("default"))]
        return choices[-1] if choices else None
    if kind == "FILE":
        return files.for_option(option)
    if kind == "SPEAKERS":
        voice = files.for_option({**option, "kind": "FILE"})
        return f"{voice},{voice}"
    if kind == "VOICE_PAIRS":
        voice = files.for_option({**option, "kind": "FILE"})
        return json.dumps([{"audio": voice, "text": "Hello there."}])
    if option.get("list"):
        return "first\nsecond"
    return "test text"


def invalid_value(option, files):
    """A value the spec rules out, and whether the page itself must flag it."""
    kind = option["kind"]
    if kind in ("INT", "FLOAT"):
        if option.get("max") is not None:
            return option["max"] + 1, True
        if option.get("min") is not None:
            return option["min"] - 1, True
        return "abc", True
    if kind == "BOOLEAN":
        return "yes", False
    if kind == "COMBO" and option.get("choices"):
        return "__not_a_choice__", True
    if kind == "FILE":
        return files.missing(option), False
    if kind == "SPEAKERS":
        return files.missing({**option, "kind": "FILE"}), False
    return None, False


def options_of(entry):
    if entry["place"] == "editor":
        return entry["row"]["options"]
    return entry["config"]["templates"]["options"]


def requirements(entry, files):
    """Values every case of a row needs: required options, one of each
    "provide this or" pair, and the models an option needs."""
    values = {}
    options = options_of(entry)
    for option in options:
        target = option["targets"][0]
        if option.get("required") or "This model needs them." in (option.get("info") or ""):
            values[(target["template"], target["key"])] = valid_value(option, files)
    for option in options:
        other = re.search(r"provide this or (\w+)", option.get("info") or "", re.I)
        if other and option["name"] < other.group(1):
            target = option["targets"][0]
            values.setdefault((target["template"], target["key"]), valid_value(option, files))
    return values


def dependencies(entry, option):
    """Values ``option`` needs: session dependency choices (an aligner for
    timestamps) and the control it is gated on (an adapter for its strength)."""
    needed = {}
    for gate in option.get("requires") or []:
        for other in options_of(entry):
            target = other["targets"][0]
            if (target["template"], target["key"]) != (gate["template"], gate["key"]):
                continue
            choices = [c for c in other.get("choices") or [] if c != models.NO_ADAPTER]
            if other["kind"] == "COMBO" and choices:
                needed[(gate["template"], gate["key"])] = choices[0]
                break
        if needed:
            break
    for name in models._REQUIRES.findall(option.get("info") or ""):
        for other in options_of(entry):
            choices = [c for c in other.get("choices") or [] if c != models.NO_MODEL]
            if other["name"] == name and other.get("dependency") and choices:
                needed[(other["targets"][0]["template"], name)] = choices[0]
    return needed


def make_cases(entry, files):
    base = requirements(entry, files)
    cases = [("defaults", dict(base), "accept", False)]
    for option in options_of(entry):
        if option.get("dependency"):
            continue
        target = option["targets"][0]
        key = (target["template"], target["key"])
        label = f"{target['template']}.{option['name']}"
        needs = {**base, **dependencies(entry, option)}
        value = valid_value(option, files)
        if value is not None:
            cases.append((f"set:{label}", {**needs, key: value}, "accept", False))
        if option["kind"] in ("INT", "FLOAT"):
            zero = _number(option, zero=True)
            if zero is not None:
                cases.append((f"zero:{label}", {**needs, key: zero}, "accept", False))
        elif option["kind"] == "BOOLEAN" and option.get("default") is not False:
            cases.append((f"false:{label}", {**needs, key: False}, "accept", False))
        bad, page_flags = invalid_value(option, files)
        if bad is not None:
            cases.append((f"invalid:{label}", {**needs, key: bad}, "refuse", page_flags))
    cases.append(("stale", {**base, ("audiocpp", STALE): 1}, "accept", False))
    # Every option set at once, to catch settings that interfere.
    together = dict(base)
    for option in options_of(entry):
        if option.get("dependency") or option.get("name", "").endswith("_switching"):
            continue
        value = valid_value(option, files)
        if value is not None:
            target = option["targets"][0]
            together.update(dependencies(entry, option))
            together[(target["template"], target["key"])] = value
    cases.append(("all", together, "accept", False))
    return cases


# --- the checks -------------------------------------------------------------------


def serialize(pairs):
    """The real Create configs and Editor rows for the routed pairs, as the API
    sends them, keyed by ``package@task``."""
    from ruinedfooocus.server.routes import editor, generation

    entries = {}
    with patch("ruinedfooocus.features.generation.comfy_templates.template_index", return_value={}):
        for kind in ("audio", "video"):
            for row in editor.get_media_workflows(kind)["workflows"]:
                ref = row["template"].removeprefix("audiocpp:")
                if row["template"].startswith("audiocpp:") and ref in pairs:
                    entries.setdefault(ref, {"place": "editor", "row": row})
    for ref in pairs:
        task = models.parse_model_id(ref)[1]
        if models.TASKS[task]["place"] == "create" and ref not in entries:
            entries[ref] = {
                "place": "create",
                "config": generation._audiocpp_model_config(f"audiocpp:{ref}"),
            }
    return entries


def run_payloads(cases, folder, node):
    source, output = folder / "cases.json", folder / "payloads.json"
    source.write_text(json.dumps(cases), encoding="utf-8")
    subprocess.run(
        [
            node,
            "--experimental-strip-types",
            "--no-warnings",
            str(ROOT / "tools" / "audiocpp_payloads.ts"),
            str(source),
            str(output),
        ],
        check=True,
        cwd=ROOT,
    )
    return {item["id"]: item for item in json.loads(output.read_text(encoding="utf-8"))}


def preflight(ref, settings, groups, files_folder):
    """The backend's check before queuing; None when accepted, else its message."""
    from fastapi import HTTPException

    from ruinedfooocus.server.routes.generation import _check_audiocpp_job

    gen_data = {
        "prompt": "Hello there.",
        "comfy_template_options": json.loads(json.dumps(groups)),
    }
    if settings["source"]:
        gen_data["media_audio_path"] = str(files_folder / "fixture.wav")
    if settings["needs_voice_ref"]:
        gen_data["media_voice_path"] = str(files_folder / "fixture.wav")
    try:
        _check_audiocpp_job(ref, gen_data)
    except HTTPException as error:
        return str(error.detail)
    return None


def check(entries, cases, results, files_folder):
    """Failures per package/task: [(case, problem)]."""
    failures = collections.defaultdict(list)
    for ref, entry in entries.items():
        settings = models.model_settings(ref)
        task = models.parse_model_id(ref)[1]
        expected_kind = models.TASKS[task]["output"]
        if entry["place"] == "editor":
            made = entry["row"]["makes"]
        else:
            made = entry["config"]["audiocpp"]["output"]
        if made != expected_kind:
            failures[ref].append(("result kind", f"shows {made}, the task returns {expected_kind}"))
        for name, values, expect, page_flags in cases[ref]:
            result = results.get(f"{ref}|{name}") or {}
            if "payload" not in result:
                failures[ref].append((name, f"payload builder failed: {result.get('error')}"))
                continue
            groups = result["payload"].get("comfy_template_options") or {}
            if "roundtrip" in result and result["roundtrip"] != groups and expect == "accept":
                failures[ref].append(
                    (name, f"reuse restores {result['roundtrip']}, the job sent {groups}")
                )
            sent = {(g, k): v for g, kv in groups.items() for k, v in kv.items()}
            wanted = {key: value for key, value in values.items() if key[1] != STALE}
            if sent != wanted:
                extra = {k: v for k, v in sent.items() if wanted.get(k, object()) != v}
                lost = {k: v for k, v in wanted.items() if sent.get(k, object()) != v}
                failures[ref].append((name, f"payload differs: sent {extra}, missing {lost}"))
            problem = preflight(ref, settings, groups, files_folder)
            if expect == "accept" and problem:
                failures[ref].append((name, f"valid case refused: {problem}"))
            if expect == "refuse" and not problem:
                failures[ref].append((name, "invalid value accepted by the backend"))
            if expect == "accept" and result["messages"]:
                failures[ref].append((name, f"page refuses a valid case: {result['messages']}"))
            if expect == "refuse" and page_flags and not result["messages"]:
                failures[ref].append((name, "page accepts a value the backend refuses"))
        # A stale option reaching the backend directly is refused with a reason.
        stale = models.validate(ref, {STALE: 1}, None, None, check_install=False)
        if not any("older preset" in problem for problem in stale):
            failures[ref].append(("stale (direct)", f"not refused: {stale}"))
    return failures


def executed_checks(entries, cases, results, files_folder, contract):
    """Run cases through the real pipeline and the real HTTP client code against a
    stand-in server, and check what audio.cpp would receive against oracles that do
    not come from RF's option layer: the raw spec JSON (option names, types, enum
    values, min/max, session and load names, modes) and the server's OpenAPI request
    schema (``contract``). A defect shared by RF's option layer and the generated
    expectations still fails here. Returns (failures, executed case count)."""
    import base64
    import types

    from ruinedfooocus.backends.audiocpp import server
    from ruinedfooocus.core import media_files
    from ruinedfooocus.features.generation import audiocpp_pipeline

    wav = files_folder / "fixture.wav"
    wav64 = base64.b64encode(wav.read_bytes()).decode()
    frames = {"format": "rgb24", "width": "2", "height": "2", "frames": "1", "fps": "25"}
    voice = base64.b64encode(b"\0\0\x80?").decode()  # One float32: 1.0.
    replies = {
        "speaker": {"artifacts": [{"kind": "speaker_embedding", "payload": voice}]},
        "song": {"artifacts": [{"id": "semantic.json", "kind": "semantic", "payload": "WzFd"}]},
        "audio": {"audio": wav64},
        "text": {"text": "ok"},
        "midi": {"artifacts": [{"id": "m", "kind": "midi", "payload": "TVRoZA=="}]},
        "video": {
            "artifacts": [
                {
                    "id": "v",
                    "kind": "custom",
                    "payload": base64.b64encode(b"\0" * 12).decode(),
                    "meta": frames,
                }
            ]
        },
    }

    class Reply:
        ok, status_code = True, 200

        def __init__(self, body, url):
            self.body, self.url = body, url
            self.content = base64.b64decode(wav64)

        def json(self):
            return {"result": self.body}

        def iter_lines(self, decode_unicode=False):
            event = {"type": "task.stream.event", "event": {"audio": wav64}}
            yield "data: " + json.dumps(event)
            yield "data: " + json.dumps({"type": "task.stream.done", "result": self.body})

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    failures = collections.defaultdict(list)
    worker = types.SimpleNamespace(add_result=lambda *a: None, check_interrupt=lambda g: None)
    executed = 0
    for ref in entries:
        spec, _package = models.find_package(ref)
        raw = {
            scope: {e.get("name"): e for e in (spec.get("options") or {}).get(scope) or []}
            for scope in ("request", "session", "load")
        }
        settings = models.model_settings(ref)
        speaker = settings["task"] == "speaker"
        reply = replies["speaker" if speaker else settings["output"]]
        listed = next(e for e in models.installed_models(models.ALL_TASKS) if e["id"] == ref)
        picked = [
            c
            for c in cases[ref]
            if c[0] in ("defaults", "all") or c[0].startswith(("set:", "zero:", "false:"))
        ]
        for name, values, _expect, _flags in picked:
            payload = (results.get(f"{ref}|{name}") or {}).get("payload") or {}
            gen_data = {
                "task_id": 1,
                audiocpp_pipeline.MODEL_KEY: ref,
                "prompt": "Hello there.",
                "seed": 5,
                "media_audio_path": str(wav),
                "media_voice_path": str(wav),
                "stream_audio": bool(payload.get("stream_audio")),
                "comfy_template_options": payload.get("comfy_template_options") or {},
            }
            bodies = []

            def post(
                url, json=None, stream=False, timeout=None, bodies=bodies, reply=reply, ref=ref
            ):
                model = str((json or {}).get("model") or "")
                if model.endswith("@speaker") and ref != model:
                    return Reply(replies["speaker"], url)  # RF's own voice comparison.
                if not model.startswith(ref.split("@")[0]) and model:
                    return Reply(reply, url)  # The second model of a pair.
                bodies.append((url, json))
                paired = ((json.get("request") or {}).get("options") or {}).get("stop_after")
                return Reply(replies["song"] if paired == "semantic" else reply, url)

            server._SESSIONS.clear()
            with (
                patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
                patch.object(server, "ensure_running", return_value=1),
                patch("requests.post", side_effect=post),
                patch.object(server, "to_wav", side_effect=lambda p, *a, **k: (Path(p), False)),
                patch.object(server, "save_video", return_value=wav),
                patch.object(media_files, "audio_info", return_value={}),
                patch.object(media_files, "video_info", return_value={}),
            ):
                try:
                    audiocpp_pipeline.pipeline().process(dict(gen_data))
                except Exception as error:
                    failures[ref].append((f"run {name}", f"{type(error).__name__}: {error}"))
                    continue
            executed += 1
            label = f"run {name}"
            for url, body in bodies:
                schema = (
                    contract["SpeechRequest"]
                    if url.endswith("/speech")
                    else contract["TaskRequest"]
                )
                request = body if url.endswith("/speech") else body.get("request") or {}
                top = set(request) - {"model", "input"}
                if extra := top - set(schema):
                    failures[ref].append(
                        (label, f"fields the server schema lacks: {sorted(extra)}")
                    )
                if "seed" in request and "seed" not in raw["request"]:
                    failures[ref].append((label, "sends a seed the spec does not declare"))
                for key, value in (request.get("options") or {}).items():
                    if problem := _raw_problem(raw["request"].get(key), value):
                        failures[ref].append((label, f"option {key}={value!r}: {problem}"))
            # The model's server entry: session and load options keyed <family>.<name>,
            # each one the spec declares, and a mode the family has.
            entry = server._entry(listed)
            modes = set(spec.get("modes") or ["offline"])
            if entry["mode"] not in modes:
                failures[ref].append((label, f"mode {entry['mode']} not in {sorted(modes)}"))
            for group, scope in (("session_options", "session"), ("load_options", "load")):
                for key, value in (entry.get(group) or {}).items():
                    family, _, option = key.partition(".")
                    if family != spec["family"]:
                        failures[ref].append((label, f"{group} key {key} lacks the family prefix"))
                        continue
                    known = raw[scope].get(option) or raw["session"].get(option)
                    if problem := _raw_problem(known, value):
                        failures[ref].append((label, f"{group} {key}={value!r}: {problem}"))
            # What the case set for the session and adapters reached the entry.
            for (group, key), value in values.items():
                if group in ("audiocpp_session", "audiocpp_adapters") and not key.endswith(
                    "_switching"
                ):
                    sent = (entry.get("session_options") or {}) | (entry.get("load_options") or {})
                    got = sent.get(f"{spec['family']}.{key}")
                    if value in (models.NO_ADAPTER, models.NO_MODEL):
                        continue
                    expected = value
                    if group == "audiocpp_adapters" and isinstance(value, str):
                        expected = str(models.adapters_root(spec["family"]) / value)
                    if isinstance(value, str) and group == "audiocpp_session" and got:
                        continue  # a dependency picker sends the picked model's file
                    if got != expected:
                        failures[ref].append(
                            (label, f"{key}={value!r} did not reach the model config ({got!r})")
                        )
    return failures, executed


def _raw_problem(entry, value):
    """Why ``value`` does not fit the raw spec entry, read without RF's option layer."""
    if entry is None:
        return "not declared by the spec"
    kind = entry.get("type")
    if kind == "bool":
        return None if isinstance(value, bool) else "spec type is bool"
    if kind in ("int", "float"):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"spec type is {kind}"
        if kind == "int" and float(value) != int(value):
            return "spec type is int"
        if entry.get("min") is not None and value < entry["min"]:
            return f"below the spec minimum {entry['min']}"
        if entry.get("max") is not None and value > entry["max"]:
            return f"above the spec maximum {entry['max']}"
        return None
    if kind == "enum":
        allowed = [str(v) for v in entry.get("values") or []]
        if allowed and str(value) not in allowed:
            return f"not one of {allowed}"
        return None
    if kind in ("string_list", "path_list"):
        ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
        return None if ok else f"spec type is {kind}"
    return None if isinstance(value, str) else f"spec type is {kind}"


def collect(part=None):
    # Found before the checks below stand in for FFmpeg.
    node = shutil.which("node") or shutil.which("node.exe")
    if node is None:
        raise SystemExit("Node is needed to build payloads with the frontend's code.")
    specs = runtime.specs()
    default = ROOT / "models" / "audio" / "audio_cpp"
    with patch(
        "ruinedfooocus.app.state.path_manager",
        SimpleNamespace(model_paths={"audio_cpp_path": str(default)}),
        create=True,
    ):
        real_installed = {
            package["id"]: models.is_installed(package)
            for spec in specs
            for package in spec.get("packages", [])
        }
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        files_folder = folder / "files"
        files_folder.mkdir()
        with wave.open(str(files_folder / "fixture.wav"), "wb") as clip:
            clip.setparams((1, 2, 16000, 0, "NONE", ""))
            clip.writeframes(b"\0" * 16000)
        manager = SimpleNamespace(
            model_paths={
                "audio_cpp_path": str(folder / "models"),
                "cache_path": str(folder / "cache"),
                "temp_outputs_path": str(folder / "outputs"),
            }
        )
        with (
            patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            patch.object(models, "is_installed", return_value=True),
            patch.object(runtime, "status", return_value={"phase": "ready"}),
            patch.object(runtime, "installed", return_value=runtime.installed()),
            patch.object(models.shutil, "which", return_value="ffmpeg"),
            # The specs and simulated installs do not change during a run: look up
            # packages and dependency choices once instead of scanning every time.
            patch.object(runtime, "specs", return_value=specs),
            patch.object(models, "find_package", functools.lru_cache(None)(models.find_package)),
            patch.object(models, "installed_for", functools.lru_cache(None)(models.installed_for)),
            patch.object(models, "adapters", functools.lru_cache(None)(models.adapters)),
            patch.object(models, "convert_downloaded"),  # There are no weights to convert.
            patch.object(server, "too_large", functools.lru_cache(None)(server.too_large)),
            patch(
                "ruinedfooocus.server.routes.media._allowed_roots",
                return_value=[files_folder.resolve()],
            ),
        ):
            make_adapter_fixtures(specs)
            rows = declared_rows(specs, real_installed)
            if part:
                index, of = part
                families = [spec["family"] for spec in specs][index - 1 :: of]
                rows = [row for row in rows if row["family"] in families]
            pairs = {f"{r['package']}@{r['task']}" for r in rows if r["routed"]}
            entries = serialize(pairs)
            files = Files(files_folder)
            cases, payload_cases = {}, []
            for ref, entry in entries.items():
                cases[ref] = make_cases(entry, files)
                for name, values, _expect, _flags in cases[ref]:
                    payload_cases.append(
                        {
                            "id": f"{ref}|{name}",
                            "place": entry["place"],
                            "row": entry.get("row"),
                            "config": entry.get("config"),
                            "values": [
                                {"group": g, "key": k, "value": v} for (g, k), v in values.items()
                            ],
                        }
                    )
            flows = flow_cases(entries, cases)
            results = run_payloads(payload_cases + flows, folder, node)
            failures = check(entries, cases, results, files_folder)
            contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
            ran, executed = executed_checks(entries, cases, results, files_folder, contract)
            for ref, problems in ran.items():
                failures[ref].extend(problems)
            frontend = sum(1 for item in results.values() if "payload" in item)
            for ref, problems in flow_checks(entries, results, files_folder).items():
                failures[ref].extend(problems)
    tests = task_tests()
    for row in rows:
        ref = f"{row['package']}@{row['task']}"
        row["serialized"] = ref in entries
        row["cases"] = len(cases.get(ref, []))
        row["asserted"] = bool(row["routed"] and ref in entries and not failures.get(ref))
        row["task_tests"] = tests.get(row["task"], []) if row["routed"] else []
        row["failures"] = failures.get(ref, [])
    unserialized = sorted(pairs - set(entries))
    counts = {
        "frontend_payloads": frontend,
        "backend_preflight": sum(len(c) for c in cases.values()),
        "executed_pipeline": executed,
        "frontend_flows": sum(1 for k in results if "|flow:" in k),
    }
    return specs, rows, counts, unserialized


def summary(specs, rows, counts, unserialized):
    def count(predicate, key):
        return len({key(row) for row in rows if predicate(row)})

    family = lambda row: row["family"]  # noqa: E731
    package = lambda row: row["package"]  # noqa: E731
    pair = lambda row: (row["package"], row["task"])  # noqa: E731
    return {
        "families": {
            "declared": len(specs),
            "downloadable": count(lambda r: r["downloadable"], family),
            "routed": count(lambda r: r["routed"], family),
        },
        "packages": {
            "declared": sum(len(spec.get("packages", [])) for spec in specs),
            "downloadable": count(lambda r: r["downloadable"], package),
            "routed": count(lambda r: r["routed"], package),
            "installed": count(lambda r: r["installed"], package),
        },
        "package_tasks": {
            "declared": count(lambda r: True, pair),
            "routed": count(lambda r: r["routed"], pair),
            "asserted": count(lambda r: r["asserted"], pair),
            "task_test": count(lambda r: bool(r["task_tests"]), pair),
            "live": count(lambda r: r["live"], pair),
        },
        "evidence": counts,
        "unserialized": unserialized,
        "task_names": {
            "declared": sorted({r["task"] for r in rows}),
            "routed": sorted({r["task"] for r in rows if r["routed"]}),
            "with_task_test": sorted({r["task"] for r in rows if r["task_tests"]}),
        },
        "not_routed": dict(
            collections.Counter(r["reason"] for r in rows if not r["routed"]).most_common()
        ),
    }


def markdown(found, rows):
    lines = ["# audio.cpp coverage", "", f"Runtime: {runtime.installed()}", ""]
    for group in ("families", "packages", "package_tasks"):
        values = found[group]
        lines.append(f"- **{group}**: " + ", ".join(f"{k} {v}" for k, v in values.items()))
    names = found["task_names"]
    lines.append(
        f"- **task names**: {len(names['routed'])} routed of {len(names['declared'])} declared; "
        f"{len(names['with_task_test'])} with a pipeline test"
    )
    evidence = found["evidence"]
    lines += [
        "",
        "## Evidence, kept apart",
        "",
        f"- frontend payloads built with the page's code: {evidence['frontend_payloads']} "
        f"(of which page flows: clear, model switch: {evidence['frontend_flows']})",
        f"- backend preflight cases: {evidence['backend_preflight']}",
        f"- executed pipeline runs (real HTTP bodies and model config, stand-in server): "
        f"{evidence['executed_pipeline']}",
        f"- package/tasks with a task-type pipeline test: {found['package_tasks']['task_test']}",
        f"- package/tasks run on a real model: {found['package_tasks']['live']}",
    ]
    lines += ["", "## Not routed, by reason", ""]
    lines += [f"- {count} × {reason}" for reason, count in found["not_routed"].items()]
    lines += ["", "## Failures (generated cases)", ""]
    failed = [r for r in rows if r["failures"]]
    for row in failed:
        for name, problem in row["failures"]:
            lines.append(f"- {row['package']}@{row['task']} · {name}: {problem}")
    if found["unserialized"]:
        lines.append(f"- not serialized by the API: {', '.join(found['unserialized'])}")
    if not failed and not found["unserialized"]:
        lines.append("- none")
    lines += ["", "## Live verified (revision, runtime, date)", ""]
    lines += [f"- {p}@{t}: {note}" for (p, t), note in LIVE.items()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json")
    parser.add_argument("--markdown")
    parser.add_argument(
        "--specs",
        help="check another model_specs folder (e.g. audio.cpp main) instead of the "
        "installed release's; its new options are checked like the installed ones",
    )
    parser.add_argument(
        "--part",
        type=lambda text: tuple(int(number) for number in text.split("/")),
        help="check only a share of the families, e.g. 2/6: run all parts at once to save time",
    )
    args = parser.parse_args()
    if args.part and not (len(args.part) == 2 and 1 <= args.part[0] <= args.part[1]):
        parser.error("--part needs a number and a total, e.g. 2/6")
    # RF's app state reads the command line on import; it gets none of ours.
    sys.argv = sys.argv[:1]
    sys.stdout.reconfigure(encoding="utf-8")
    if args.specs:
        loaded = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(Path(args.specs).glob("*.json"))
        ]
        runtime.specs = lambda: [spec for spec in loaded if spec.get("family")]
    if not runtime.specs():
        print("audio.cpp is not installed: no specs to check.")
        return 1
    specs, rows, counts, unserialized = collect(args.part)
    found = summary(specs, rows, counts, unserialized)
    text = markdown(found, rows)
    print(text)
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": found, "rows": rows}, indent=1))
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
    return 1 if any(r["failures"] for r in rows) or unserialized else 0


if __name__ == "__main__":
    raise SystemExit(main())
