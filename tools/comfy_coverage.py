"""ComfyUI coverage: what each installed template lets the user change, and whether it works.

Runs on CPU with the pinned ComfyUI and the installed workflow templates (no model
weights). For every template in RF's model-class map, plus every installed template
an Editor source kind lists, it:

  1. converts the official workflow JSON for ComfyUI's executor;
  2. classifies every literal widget the graph can run, independently of RF's option
     list: RF's own control (prompt, seed, size, sampling, frame rate...), a model
     file RF picks, an output or routing detail, an option RF lists, a setting that
     only runs behind a switch, or an unlisted setting (to review);
  3. sets each listed option to a valid non-default value (with its switch on when
     it has one) and builds the graph RF submits, checking that exactly that input
     changes and nothing else does;
  4. builds the same values into a job payload with the frontend's own code
     (tools/comfy_payloads.ts, run with Node) and composes that payload, so a value
     the page drops or files under the wrong key is caught; also checks that the
     saved options rebuild the same payload (Gallery reuse, presets) and that a
     cleared control is left out.

    venv/Scripts/python.exe tools/comfy_coverage.py [--json out.json] [--only id ...]

A graph that builds is not a live run: no template is executed here.
"""

import argparse
import collections
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.argv = [sys.argv[0], "--cpu", *sys.argv[1:]]
sys.path.insert(0, str(ROOT / "repositories" / "ComfyUI"))
sys.path.insert(0, str(ROOT))

import comfy.cli_args as comfy_args  # noqa: E402

comfy_args.args.cpu = True

from ruinedfooocus.backends.comfy import template_classes  # noqa: E402
from ruinedfooocus.features.generation import comfy_templates as ct  # noqa: E402
from ruinedfooocus.features.generation import template_options as ui  # noqa: E402

KIND_WORKSPACE = {"image": "images", "video": "video", "audio": "audio", "3d": "3d"}
OUTPUT_WIDGETS = {"filename_prefix", "format", "codec", "save_metadata"}


def changed_value(option):
    """A valid value different from the option's default, or None."""
    kind, default = option["kind"], option["default"]
    if kind == "BOOLEAN":
        return not bool(default)
    if kind == "COMBO":
        return next((c for c in option.get("choices", []) if c != default), None)
    if kind == "STRING":
        return "rf coverage text"
    if kind == "COLOR":
        return "#336699" if str(default).lower() != "#336699" else "#996633"
    low, high = option.get("min"), option.get("max")
    base = default or 0
    step = option.get("step") or (1 if kind == "INT" else 0.1)
    for candidate in (base + step, base - step):
        candidate = int(candidate) if kind == "INT" else round(candidate, 6)
        if (low is None or candidate >= low) and (high is None or candidate <= high):
            return candidate
    return None


def flat(prompt):
    return {
        (node, widget): json.dumps(value, sort_keys=True)
        for node, body in prompt.items()
        for widget, value in body["inputs"].items()
        if not isinstance(value, list)
    }


def build(template, chosen):
    data = {"positive_prompt": "p", "seed": 1, ct.OPTIONS_KEY: chosen}
    return ct.compose_as_is(template, data, check=False)[0]


def option_target(flow, option):
    if option.get("node_input"):
        return tuple(option["name"].split(".", 1))
    return (option["node"], option["widget"])


def classify(template, flow, listed):
    """{category: [(node, widget, class)]} for every literal widget the graph can run."""
    outputs = ct.result_outputs(flow.prompt, flow.outputs)
    reachable = ct._reachable(flow, outputs, {}) | ct._switch_inputs(flow.prompt, outputs)
    gated = set()
    for option in listed:
        if option["kind"] == "BOOLEAN":
            node, widget = option_target(flow, option)
            gated |= ct._reachable(flow, outputs, {(node, widget): not option["default"]})
    roles = {(c.node, c.widget) for c in ct.roles(flow).values()}
    roles |= set(ct.frame_rate_controls(flow.prompt))
    roles |= set(ct.audio_duration_controls(flow.prompt))
    targets = {option_target(flow, option): option for option in listed}
    found = collections.defaultdict(list)
    for key, node in flow.prompt.items():
        live = key in reachable or key in gated
        for widget, value in node["inputs"].items():
            if isinstance(value, list):
                continue
            item = (key, widget, node["class_type"])
            if not live:
                found["inactive branch"].append(item)
            elif (key, widget) in targets:
                found[
                    "behind a switch" if targets[(key, widget)].get("requires") else "option"
                ].append(item)
            elif (key, widget) in roles or widget in ct.ROLE_WIDGETS:
                found["RF control"].append(item)
            elif widget.endswith("_name") or str(value).lower().endswith(ct.MODEL_FILE_SUFFIXES):
                found["model file"].append(item)
            elif widget in OUTPUT_WIDGETS:
                found["output detail"].append(item)
            elif ct.PLUMBING.search(node["class_type"]) or "." in widget:
                found["routing"].append(item)
            else:
                found["unlisted"].append(item)
    return found


def stub_config(template, kind):
    """A Create config for ``template`` as the API shapes it (options picked explicitly)."""
    templates = ui.build_model_template_payload("", picked=template)
    return {
        "checkpoint": f"coverage/{template}.safetensors",
        "family": "coverage",
        "uses_cfg": True,
        "pixel_space": False,
        "is_sdxl": False,
        "is_layered": False,
        "supports_yaml_recipe": False,
        "family_flags": {},
        "performance_choices": [],
        "selected_performance": "",
        "templates": templates,
        "resolutions": [],
        "samplers": [],
        "schedulers": [],
        "guidance_fields": [],
        "media": {
            "kind": kind,
            "template": template,
            "length": None,
            "frame_rate": None,
            "duration": None,
            "inputs": ["positive"],
            "from_image": False,
            "from_prompt": True,
            "from_video": False,
            "from_audio": False,
            "needs": [],
            "accepts": [],
        },
    }


def run_payloads(cases, folder, node):
    source, output = folder / "cases.json", folder / "payloads.json"
    source.write_text(json.dumps(cases), encoding="utf-8")
    subprocess.run(
        [
            node,
            "--experimental-strip-types",
            "--no-warnings",
            str(ROOT / "tools" / "comfy_payloads.ts"),
            str(source),
            str(output),
        ],
        check=True,
        cwd=ROOT,
    )
    return {item["id"]: item for item in json.loads(output.read_text(encoding="utf-8"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--no-node", action="store_true", help="skip the frontend payload step")
    args = parser.parse_args(sys.argv[2:])

    mapping = template_classes.load()
    index = ct.template_index()
    templates = sorted(set(mapping) | {t for t in index if ct.edit_inputs(t)})
    if args.only:
        templates = [t for t in templates if t in args.only]
    report = {
        "templates": len(templates),
        "classes": len({entry.get("class") for entry in mapping.values()}),
        "categories": collections.Counter(),
        "conversion errors": [],
        "options": 0,
        "options checked": 0,
        "option failures": [],
        "payload failures": [],
        "unlisted": [],
    }
    cases, expected = [], {}
    for template in templates:
        try:
            flow = ct.workflow(template)
            listed = ct.options(template)
            kind = ct.safe_template_kind(template) or "image"
        except Exception as error:  # noqa: BLE001 - reported, not raised
            report["conversion errors"].append((template, f"{type(error).__name__}: {error}"))
            continue
        for category, items in classify(template, flow, listed).items():
            report["categories"][category] += len(items)
            if category == "unlisted":
                report["unlisted"] += [(template, *item) for item in items]
        try:
            base = build(template, {})
        except Exception as error:  # noqa: BLE001
            report["conversion errors"].append((template, f"compose: {error}"))
            continue
        config = stub_config(template, kind)
        for option in listed:
            report["options"] += 1
            value = changed_value(option)
            if value is None:
                continue
            gate = {g["key"]: g["value"] for g in option.get("requires", [])[:1]}
            node, widget = option_target(flow, option)
            try:
                before = build(template, gate) if gate else base
                after = build(template, {**gate, option["name"]: value})
            except Exception as error:  # noqa: BLE001
                report["option failures"].append((template, option["label"], f"build: {error}"))
                continue
            report["options checked"] += 1
            problem = None
            toggle = node in ct._switch_inputs(
                flow.prompt, ct.result_outputs(flow.prompt, flow.outputs)
            )
            if toggle:
                # A switch is resolved away: it works when it changes the branch run.
                if set(before) == set(after) and flat(before) == flat(after):
                    problem = "switching it changes nothing"
            elif node not in after:
                problem = "its node is not in the graph"
            elif json.dumps(after[node]["inputs"].get(widget)) != json.dumps(
                ct.option_value(option, value)
            ):
                problem = f"wrote {after[node]['inputs'].get(widget)!r}"
            else:
                shared = set(before) & set(after)
                others = [
                    k
                    for k in set(flat(before)) | set(flat(after))
                    if k[0] in shared
                    and k != (node, widget)
                    and not (k[0] == node and k[1].startswith(widget + "."))  # a choice's inputs
                    and flat(before).get(k) != flat(after).get(k)
                ]
                if others:
                    problem = f"also changed {sorted(others)[:3]}"
            if problem:
                report["option failures"].append((template, option["label"], problem))
            case_id = f"{template}|{option['name']}"
            cases.append(
                {
                    "id": case_id,
                    "workspace": KIND_WORKSPACE.get(kind, "images"),
                    "config": config,
                    "values": [{"group": template, "key": k, "value": v} for k, v in gate.items()]
                    + [{"group": template, "key": option["name"], "value": value}],
                    "clear": [],
                }
            )
            expected[case_id] = (template, option, value, node, widget, gate)
        if listed:
            first = listed[0]
            cases.append(
                {
                    "id": f"{template}|cleared",
                    "workspace": KIND_WORKSPACE.get(kind, "images"),
                    "config": config,
                    "values": [
                        {"group": template, "key": first["name"], "value": changed_value(first)}
                    ],
                    "clear": [{"group": template, "key": first["name"]}],
                }
            )
    node_exe = None if args.no_node else shutil.which("node") or shutil.which("node.exe")
    if cases and node_exe:
        with tempfile.TemporaryDirectory() as folder:
            results = run_payloads(cases, Path(folder), node_exe)
        report["payload cases"] = len(results)
        for case_id, result in results.items():
            template = case_id.split("|", 1)[0]
            if result.get("error"):
                report["payload failures"].append((case_id, result["error"]))
                continue
            sent = result["payload"].get(ct.OPTIONS_KEY) or {}
            if case_id.endswith("|cleared"):
                if sent.get(template) or {}:
                    report["payload failures"].append(
                        (case_id, f"cleared value still sent: {sent}")
                    )
                continue
            _, option, value, node, widget, gate = expected[case_id]
            if json.dumps(result.get("roundtrip"), sort_keys=True) != json.dumps(
                sent, sort_keys=True
            ):
                report["payload failures"].append((case_id, "reuse rebuilds different options"))
            try:
                graph = ct.compose_as_is(
                    template, {"positive_prompt": "p", "seed": 1, ct.OPTIONS_KEY: sent}, check=False
                )[0]
            except Exception as error:  # noqa: BLE001
                report["payload failures"].append((case_id, f"compose: {error}"))
                continue
            flow = ct.workflow(template)
            if node in ct._switch_inputs(flow.prompt, ct.result_outputs(flow.prompt, flow.outputs)):
                if graph != build(template, {**gate, option["name"]: value}):
                    report["payload failures"].append(
                        (case_id, "page and API build different graphs")
                    )
                continue
            got = graph.get(node, {}).get("inputs", {}).get(widget)
            if json.dumps(got) != json.dumps(ct.option_value(option, value)):
                report["payload failures"].append((case_id, f"graph has {got!r} from {sent}"))
    report["categories"] = dict(report["categories"])
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}
    print(json.dumps(summary, indent=1))
    for key in ("conversion errors", "option failures", "payload failures"):
        for item in report[key][:20]:
            print(f"  {key}: {item}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    failed = report["option failures"] or report["payload failures"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
