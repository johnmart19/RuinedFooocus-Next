"""audio.cpp coverage: what the installed release declares and what RF does with it.

Reads the installed release's model_specs, simulates every downloadable package as
installed (no weights needed) and builds each package/task's Create or Editor
settings through RF's own code, so a contract error shows up as a failure here.

    venv/Scripts/python.exe tools/audiocpp_coverage.py [--json out.json] [--markdown out.md]

States, from weakest to strongest:
  declared      a spec lists the family, package or task
  downloadable  RF can fetch the package (Hugging Face snapshot, gguf/safetensors)
  routed        RF runs the package/task from Create or the Editor
  installed     the package's files are on this machine
  fixture       a unit test covers the path with a stand-in spec
  live          run end to end on a real model (see LIVE below)
"""

import argparse
import collections
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ruinedfooocus.backends.audiocpp import models, runtime  # noqa: E402
from ruinedfooocus.features.generation import template_options  # noqa: E402

# Tasks a fixture test exercises (tests/test_audiocpp*.py).
FIXTURE_TASKS = {"tts", "clone", "design", "music", "sep", "vc", "edit", "asr", "diar", "midi"}
# Package/task pairs run end to end on a real model through the app, with the date.
LIVE = {
    ("kokoro_82m_q8_0", "tts"): "2026-12-14, Create, Vulkan",
    ("fish_drama3_small_iq3_xxs", "clone"): "2026-12-14, Editor, Vulkan",
    ("qwen3_asr_0_6b_q8_0", "asr"): "2026-12-14, Editor + FireRed VAD + Qwen3 aligner, Vulkan",
}


def collect():
    specs = runtime.specs()
    with tempfile.TemporaryDirectory() as folder:
        manager = SimpleNamespace(
            model_paths={"audio_cpp_path": folder, "cache_path": str(Path(folder) / "cache")}
        )
        real_installed = {}
        with patch("ruinedfooocus.app.state.path_manager", manager, create=True):
            for spec in specs:
                for package in spec.get("packages", []):
                    real_installed[package["id"]] = False
        # The real install state, from the default models folder.
        default = Path(__file__).resolve().parents[1] / "models" / "audio_cpp"
        real = SimpleNamespace(model_paths={"audio_cpp_path": str(default)})
        with patch("ruinedfooocus.app.state.path_manager", real, create=True):
            for spec in specs:
                for package in spec.get("packages", []):
                    real_installed[package["id"]] = models.is_installed(package)
        with (
            patch("ruinedfooocus.app.state.path_manager", manager, create=True),
            patch.object(models, "is_installed", return_value=True),
        ):
            rows, failures = [], collections.Counter()
            examples = {}
            for spec in specs:
                family = spec["family"]
                reason = models.unrouted(spec)
                declared = [t for t in spec.get("tasks") or []]
                packages = spec.get("packages", [])
                for package in packages:
                    downloadable = models._downloadable(spec, package)
                    tasks = models.package_tasks(spec, package) if downloadable else []
                    for task in declared:
                        routed = downloadable and not reason and task in tasks
                        state = dict(
                            family=family,
                            package=package["id"],
                            precision=package.get("precision") or "",
                            task=task,
                            downloadable=downloadable,
                            routed=routed,
                            installed=real_installed.get(package["id"], False),
                            fixture=routed and task in FIXTURE_TASKS,
                            live=LIVE.get((package["id"], task)),
                            place=models.TASKS.get(task, {}).get("place"),
                            output=models.TASKS.get(task, {}).get("output"),
                            route=models.TASKS.get(task, {}).get("route"),
                            reason=None,
                        )
                        if not downloadable:
                            state["reason"] = "not downloadable (format or source)"
                        elif reason:
                            state["reason"] = reason
                        elif task not in models.TASKS:
                            state["reason"] = f"task '{task}' unknown to RF"
                        elif task not in tasks:
                            state["reason"] = "variant does not run this task"
                        if routed:
                            try:
                                settings = models.model_settings(f"{package['id']}@{task}")
                                template_options.audiocpp_options(settings)
                            except Exception as error:  # A contract bug: report it.
                                key = f"{type(error).__name__}: {str(error)[:120]}"
                                failures[key] += 1
                                examples.setdefault(key, f"{package['id']}@{task}")
                                state["routed"] = False
                                state["reason"] = key
                        rows.append(state)
    return specs, rows, failures, examples


def summary(specs, rows):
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
            "fixture": count(lambda r: r["fixture"], pair),
            "live": count(lambda r: r["live"], pair),
        },
        "task_names": {
            "declared": sorted({r["task"] for r in rows}),
            "routed": sorted({r["task"] for r in rows if r["routed"]}),
        },
        "not_routed": dict(
            collections.Counter(r["reason"] for r in rows if not r["routed"]).most_common()
        ),
    }


def markdown(found, failures, examples):
    lines = ["# audio.cpp coverage", ""]
    for group in ("families", "packages", "package_tasks"):
        values = found[group]
        lines.append(f"- **{group}**: " + ", ".join(f"{k} {v}" for k, v in values.items()))
    lines.append(
        f"- **task names**: {len(found['task_names']['routed'])} routed of "
        f"{len(found['task_names']['declared'])} declared"
    )
    lines += ["", "## Not routed, by reason", ""]
    lines += [f"- {count} × {reason}" for reason, count in found["not_routed"].items()]
    lines += ["", "## Contract failures", ""]
    lines += [f"- {n} × {k} (e.g. {examples[k]})" for k, n in failures.most_common()] or ["- none"]
    lines += ["", "## Live verified", ""]
    lines += [f"- {p}@{t}: {note}" for (p, t), note in LIVE.items()]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json")
    parser.add_argument("--markdown")
    args = parser.parse_args()
    # RF's app state reads the command line on import; it gets none of ours.
    sys.argv = sys.argv[:1]
    sys.stdout.reconfigure(encoding="utf-8")
    if not runtime.specs():
        print("audio.cpp is not installed: no specs to check.")
        return 1
    specs, rows, failures, examples = collect()
    found = summary(specs, rows)
    text = markdown(found, failures, examples)
    print(text)
    if args.json:
        Path(args.json).write_text(json.dumps({"summary": found, "rows": rows}, indent=1))
    if args.markdown:
        Path(args.markdown).write_text(text, encoding="utf-8")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
