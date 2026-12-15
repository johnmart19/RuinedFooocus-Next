"""ComfyUI coverage: what each installed template lets the user change, and whether it works.

Runs on CPU with the pinned ComfyUI and the installed workflow templates (no model
weights are loaded). For every template in RF's model-class map, plus every
installed template an Editor source kind lists, it:

  1. converts the official workflow JSON for ComfyUI's executor (a conversion error
     fails the run);
  2. classifies every literal widget the graph can run, independently of RF's option
     list: RF's own control (prompt, seed, size, sampling, frame rate...), a model
     file RF picks, an output or routing detail, an option RF lists, a setting that
     only runs behind a switch or choice, a node no switch reaches, or unlisted; and
     separately fails on a switch or a dynamic choice's input left unlisted;
  3. sets each listed option to a valid non-default value, with only the switch and
     choice states it needs that differ from their defaults (parents otherwise left
     alone), builds the graph RF submits (compose_as_is) and checks that exactly
     that input changes; a switch is also set explicitly to its default, which must
     change nothing;
  4. builds the same values with the frontend's own code (tools/comfy_payloads.ts,
     Node): Create's payload for an ordinary image config (no media section) or the
     media kind's config, its badge count, a reset (cleared) value, an untouched
     draft and reuse of the saved options; and the image Editor's workflow panel
     selection. Each payload is composed and the graph input checked;
  5. for each installed checkpoint under models/, takes Automatic's templates for its
     class (text to image, edit, inpaint) and checks every option through the
     model-backed composer (compose) with the model bound.

    venv/Scripts/python.exe tools/comfy_coverage.py [--json out.json] [--only id ...]
                                                     [--no-node] [--no-models]

Options with no other valid value are counted as skipped. A graph that builds is
not a live run: nothing is executed here.
"""

import argparse
import collections
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
# RF's and ComfyUI's argument parsers read sys.argv on import: give them CPU only.
ARGS = sys.argv[1:]
sys.argv = [sys.argv[0], "--cpu"]
sys.path.insert(0, str(ROOT / "repositories" / "ComfyUI"))
sys.path.insert(0, str(ROOT))

import comfy.cli_args as comfy_args  # noqa: E402

comfy_args.args.cpu = True

from ruinedfooocus.backends.comfy import template_classes  # noqa: E402
from ruinedfooocus.backends.comfy import workflow_templates as wt  # noqa: E402
from ruinedfooocus.features.generation import comfy_templates as ct  # noqa: E402
from ruinedfooocus.features.generation import template_options as ui  # noqa: E402

KIND_WORKSPACE = {"image": "images", "video": "video", "audio": "audio", "3d": "3d"}
SWITCH_CLASS = re.compile(r"switch|boolean", re.IGNORECASE)
OUTPUT_WIDGETS = {"filename_prefix", "format", "codec", "save_metadata"}
CHECKPOINT_FOLDERS = ("checkpoints", "diffusion_models")
FAILURES = (
    "conversion errors",
    "required inputs",
    "option failures",
    "omitted",
    "audit blind spots",
    "payload failures",
    "model failures",
)


def changed_value(option):
    """A valid value different from the option's default, or None."""
    kind, default = option["kind"], option["default"]
    if kind == "BOOLEAN":
        return not bool(default)
    if kind == "COMBO":
        return next((c for c in option.get("choices", []) if str(c) != str(default)), None)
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
    data = {"positive_prompt": "p", "seed": 1, ct.OPTIONS_KEY: {template: chosen}}
    return ct.compose_as_is(template, data, check=False)[0]


def option_target(option):
    if option.get("node_input"):
        return tuple(option["name"].split(".", 1))
    return (option["node"], option["widget"])


def needed_states(option, by_name):
    """{parent: value} for the switch and choice states the option needs that differ
    from their defaults (a parent already at the needed value is left untouched);
    None when a named parent is not listed."""
    gates = list(option.get("requires_all") or []) + list(option.get("requires") or [])[:1]
    states = {}
    for gate in gates:
        parent = by_name.get(gate["key"])
        if parent is None:
            return None
        if str(parent["default"]) != str(gate["value"]):
            states[gate["key"]] = gate["value"]
    return states


def expected(graph, option, value):
    node, widget = option_target(option)
    if node not in graph:
        return f"its node {node} is not in the graph"
    got = graph[node]["inputs"].get(widget)
    if json.dumps(got) != json.dumps(ct.option_value(option, value)):
        return f"graph has {got!r}"
    return None


def switch_nodes(flow):
    return ct._switch_inputs(flow.prompt, ct.result_outputs(flow.prompt, flow.outputs))


def classify(flow, listed):
    """{category: [(node, widget, class)]} for every literal widget the graph can run,
    plus switches and dynamic-choice inputs found unlisted."""
    outputs = ct.result_outputs(flow.prompt, flow.outputs)
    toggles = ct._switch_inputs(flow.prompt, outputs)
    reachable = ct._reachable(flow, outputs, {}) | toggles
    gated = set()
    for option in listed:
        if option["kind"] == "BOOLEAN":
            gated |= ct._reachable(flow, outputs, {option_target(option): not option["default"]})
    roles = {(c.node, c.widget) for c in ct.roles(flow).values()}
    roles |= set(ct.frame_rate_controls(flow.prompt))
    roles |= set(ct.audio_duration_controls(flow.prompt))
    targets = {option_target(option): option for option in listed}
    classes = ct._node_mappings()[0]
    found = collections.defaultdict(list)
    for key, node in flow.prompt.items():
        live = key in reachable or key in gated
        node_class = classes.get(node["class_type"])
        for widget, value in node["inputs"].items():
            if isinstance(value, list):
                continue
            item = (key, widget, node["class_type"])
            listed_here = (key, widget) in targets
            routing = bool(ct.PLUMBING.search(node["class_type"]))
            # A switch is a setting even on a routing node (a switch node is one):
            # checked before routing nodes are set aside.
            if live and not listed_here:
                if (
                    key in toggles
                    and isinstance(value, bool)
                    and (key, widget) not in roles
                    and (SWITCH_CLASS.search(node["class_type"]) or not routing)
                ):
                    found["omitted switch"].append(item)
                elif (
                    not routing
                    and "." in widget
                    and "parent_choice" in wt.widget_schema(node_class, widget)[1]
                ):
                    found["omitted choice input"].append(item)
            if not live:
                found["inactive branch"].append(item)
            elif listed_here:
                option = targets[(key, widget)]
                gated_option = option.get("requires") or option.get("requires_all")
                found["behind a switch or choice" if gated_option else "option"].append(item)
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


def graph_problems(graph, outputs):
    """ComfyUI's validation of ``graph``, one output at a time (a graph where one
    output validates hides the others' errors), as {category: [message]}.
    A missing local file or example input is a skipped check, not a failure."""
    import asyncio
    import uuid

    import execution

    found = collections.defaultdict(list)
    seen = set()
    for output in outputs:
        _, _, _, node_errors = asyncio.run(
            execution.validate_prompt(str(uuid.uuid4()), graph, [output])
        )
        for node_id, detail in (node_errors or {}).items():
            for item in detail.get("errors", []):
                message = f"{detail.get('class_type', '?')} ({node_id}): {item.get('message')} "
                message += str(item.get("details", ""))
                if message in seen:
                    continue
                seen.add(message)
                text = message.lower()
                if "type mismatch" in text:
                    found["type mismatch"].append(message[:200])
                elif "required input is missing" in text:
                    found["required input missing"].append(message[:200])
                elif "value not in list" in text or re.search(
                    r"invalid (image|video|audio|3d model) file", text
                ):
                    found["missing file"].append(message[:200])
                else:
                    found["other"].append(message[:200])
    return found


def omission_blind_spots(flow, listed):
    """Listed switches the audit would not notice if the option list lost them:
    each switch in the graph is removed in turn and must come back as omitted."""
    toggles = switch_nodes(flow)
    missed = []
    for option in listed:
        node, widget = option_target(option)
        value = flow.prompt.get(node, {}).get("inputs", {}).get(widget)
        if option["kind"] != "BOOLEAN" or node not in toggles or not isinstance(value, bool):
            continue
        rest = [other for other in listed if other is not option]
        found = classify(flow, rest)
        flagged = found.get("omitted switch", []) + found.get("omitted choice input", [])
        if (node, widget) not in {(key, name) for key, name, _ in flagged}:
            missed.append(option["label"])
    return missed


def required_input_self_check(graph, outputs):
    """Remove one required widget input from a graph that validates and check the
    validation reports it; None when it does, else what went wrong."""
    classes = ct._node_mappings()[0]
    for key, node in graph.items():
        node_class = classes.get(node["class_type"])
        try:
            required = (node_class.INPUT_TYPES().get("required") or {}) if node_class else {}
        except Exception:  # noqa: BLE001
            continue
        for widget, value in node["inputs"].items():
            if widget in required and not isinstance(value, list):
                broken = json.loads(json.dumps(graph))
                del broken[key]["inputs"][widget]
                problems = graph_problems(broken, outputs)["required input missing"]
                if any(f"({key})" in p and widget in p for p in problems):
                    return None
                return f"removing {node['class_type']} ({key}).{widget} was not reported"
    return "no required widget input to remove"


def create_config(template, kind):
    """A Create config for ``template`` as the API shapes it (workflow picked
    explicitly). An image config has no media section, as for image models."""
    config = {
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
        "templates": ui.build_model_template_payload("", picked=template),
        "resolutions": [],
        "samplers": [],
        "schedulers": [],
        "guidance_fields": [],
    }
    if kind != "image":
        config["media"] = {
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
        }
    return config


def run_payloads(cases, folder, node):
    source, output = folder / "cases.json", folder / "payloads.json"
    source.write_text(json.dumps(cases, default=str), encoding="utf-8")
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


def installed_checkpoints():
    files = []
    for folder in CHECKPOINT_FOLDERS:
        for path in sorted((ROOT / "models" / folder).glob("**/*")):
            if path.suffix.lower() in (".safetensors", ".gguf", ".ckpt") and path.is_file():
                files.append(path)
    return files


def check_models(report):
    """Automatic's templates for each installed image checkpoint, through compose()."""
    for path in installed_checkpoints():
        try:
            if ct.model_kind(str(path)) != "image":
                continue
            found = ct.mode_templates(str(path))
        except Exception as error:  # noqa: BLE001 - not an image model RF maps
            report["model skipped"].append((path.name, str(error)[:80]))
            continue
        for mode, template in found:
            report["model templates"] += 1
            flow = ct.workflow(template)
            toggles = switch_nodes(flow)
            by_name = {o["name"]: o for o in ct.options(template)}
            images = None if mode == "Text to Image" else ["coverage.png"] * 4
            for option in by_name.values():
                value = changed_value(option)
                states = needed_states(option, by_name)
                if value is None or states is None:
                    report["skipped"].append((template, option["label"], "model: no other value"))
                    continue
                if option_target(option)[0] in toggles:
                    continue  # a switch is resolved away; its branch is checked as-is
                data = {
                    "positive_prompt": "p",
                    "seed": 1,
                    ct.OPTIONS_KEY: {template: {**states, option["name"]: value}},
                    ct.EDIT_KEY: images,
                }
                try:
                    with patch.object(ct, "_relative", side_effect=lambda p, f: Path(p).name):
                        graph = ct.compose(template, str(path), data)[0]
                except Exception as error:  # noqa: BLE001
                    report["model failures"].append(
                        (path.name, template, option["label"], str(error)[:100])
                    )
                    continue
                report["model options checked"] += 1
                if problem := expected(graph, option, value):
                    report["model failures"].append((path.name, template, option["label"], problem))


def check_template(template, report, cases, expect):
    flow = ct.workflow(template)
    listed = ct.options(template)
    kind = ct.safe_template_kind(template) or "image"
    for category, items in classify(flow, listed).items():
        report["categories"][category] += len(items)
        if category == "unlisted":
            report["unlisted"] += [(template, *item) for item in items]
        if category.startswith("omitted"):
            report["omitted"] += [(template, category, *item) for item in items]
    by_name = {option["name"]: option for option in listed}
    toggles = switch_nodes(flow)
    config = create_config(template, kind)
    workspace = KIND_WORKSPACE.get(kind, "images")
    editor = bool(ct.image_loaders(template))
    api_options = ui.with_targets(listed, template)
    create = {"place": "create", "workspace": workspace, "config": config}
    cases.append({"id": f"{template}|untouched", **create, "values": [], "clear": []})
    for option in listed:
        report["options"] += 1
        value = changed_value(option)
        states = needed_states(option, by_name)
        if states is None:
            report["option failures"].append(
                (template, option["label"], "needs an unlisted control")
            )
            continue
        if value is None:
            report["skipped"].append((template, option["label"], "no other valid value"))
            continue
        node, widget = option_target(option)
        try:
            before = build(template, states)
            after = build(template, {**states, option["name"]: value})
        except Exception as error:  # noqa: BLE001
            report["option failures"].append((template, option["label"], f"build: {error}"))
            continue
        report["options checked"] += 1
        toggle = node in toggles
        if toggle:
            problem = None
            if flat(before) == flat(after) and set(before) == set(after):
                problem = "switching it changes nothing"
            elif flat(build(template, {**states, option["name"]: option["default"]})) != flat(
                before
            ):
                problem = "setting it to its default changes the graph"
        else:
            problem = expected(after, option, value)
            if not problem:
                shared = set(before) & set(after)
                others = [
                    k
                    for k in set(flat(before)) | set(flat(after))
                    if k[0] in shared
                    and k != (node, widget)
                    and not (k[0] == node and k[1].startswith(widget + "."))
                    and flat(before).get(k) != flat(after).get(k)
                ]
                if others:
                    problem = f"also changed {sorted(others)[:3]}"
        if problem:
            report["option failures"].append((template, option["label"], problem))
        values = [{"group": template, "key": k, "value": v} for k, v in states.items()]
        values.append({"group": template, "key": option["name"], "value": value})
        cases.append(
            {"id": f"{template}|set|{option['name']}", **create, "values": values, "clear": []}
        )
        cases.append(
            {
                "id": f"{template}|reset|{option['name']}",
                **create,
                "values": values,
                "clear": [{"group": template, "key": option["name"]}],
            }
        )
        expect[f"{template}|set|{option['name']}"] = (option, value, states, toggle)
        if editor:
            cases.append(
                {
                    "id": f"{template}|editor|{option['name']}",
                    "place": "editor",
                    "template": template,
                    "options": api_options,
                    "values": {**states, option["name"]: value},
                }
            )
            expect[f"{template}|editor|{option['name']}"] = (option, value, states, toggle)


def check_payloads(results, report, expect):
    fail = report["payload failures"].append
    for case_id, result in results.items():
        template, step = case_id.split("|")[:2]
        if result.get("error"):
            fail((case_id, result["error"]))
            continue
        sent = result.get("sent") or {}
        if step == "untouched":
            if sent or result.get("counted"):
                fail((case_id, f"an untouched draft sends {sent}, counts {result.get('counted')}"))
            continue
        name = case_id.split("|", 2)[2]
        if step == "reset":
            if name in (sent.get(template) or {}):
                fail((case_id, "a cleared value is still sent"))
            continue
        option, value, states, toggle = expect[case_id]
        if name not in (sent.get(template) or {}):
            fail((case_id, f"not sent: {sent}"))
            continue
        if step == "set":
            if json.dumps(result.get("roundtrip"), sort_keys=True) != json.dumps(
                sent, sort_keys=True
            ):
                fail((case_id, "reuse rebuilds different options"))
            if not result.get("counted"):
                fail((case_id, "the section badge does not count it"))
        try:
            graph = build(template, sent.get(template) or {})
        except Exception as error:  # noqa: BLE001
            fail((case_id, f"compose: {error}"))
            continue
        if toggle:
            if flat(graph) != flat(build(template, {**states, option["name"]: value})):
                fail((case_id, "the page and the API build different graphs"))
        elif problem := expected(graph, option, value):
            fail((case_id, problem))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--no-node", action="store_true", help="skip the frontend payload step")
    parser.add_argument("--no-models", action="store_true", help="skip installed checkpoints")
    args = parser.parse_args(ARGS)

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
        "skipped": [],
        "option failures": [],
        "omitted": [],
        "audit blind spots": [],
        "required inputs": [],
        "skipped checks": collections.Counter(),
        "unlisted": [],
        "payload cases": 0,
        "payload failures": [],
        "model templates": 0,
        "model options checked": 0,
        "model failures": [],
        "model skipped": [],
    }
    cases, expect = [], {}
    self_checked = False
    for template in templates:
        try:
            ct.workflow(template)
            graph, outputs = ct.compose_as_is(
                template, {"positive_prompt": "p", "seed": 1}, check=False
            )
        except Exception as error:  # noqa: BLE001 - reported, and fails the run
            report["conversion errors"].append((template, f"{type(error).__name__}: {error}"))
            continue
        # ComfyUI's own validation, output by output: links between mismatched
        # types and missing required inputs fail; missing local files (weights,
        # example media) are counted as skipped checks.
        problems = graph_problems(graph, outputs)
        report["conversion errors"] += [(template, p) for p in problems["type mismatch"]]
        report["required inputs"] += [(template, p) for p in problems["required input missing"]]
        report["conversion errors"] += [(template, p) for p in problems["other"]]
        if problems["missing file"]:
            report["skipped checks"]["missing local file"] += 1
        if not self_checked and not problems:
            # The audit itself must catch a required input taken away.
            problem = required_input_self_check(graph, outputs)
            if problem:
                report["audit blind spots"].append((template, problem))
            self_checked = True
        check_template(template, report, cases, expect)
        blind = omission_blind_spots(ct.workflow(template), ct.options(template))
        report["audit blind spots"] += [(template, f"omitted switch {label}") for label in blind]

    node_exe = None if args.no_node else shutil.which("node") or shutil.which("node.exe")
    if node_exe is None:
        report["payload cases"] = "skipped (no Node)"
    elif cases:
        with tempfile.TemporaryDirectory() as folder:
            results = run_payloads(cases, Path(folder), node_exe)
        report["payload cases"] = len(results)
        check_payloads(results, report, expect)
    if args.no_models:
        report["model templates"] = "skipped"
    else:
        check_models(report)
    report["categories"] = dict(report["categories"])
    report["skipped checks"] = dict(report["skipped checks"])
    summary = {k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}
    print(json.dumps(summary, indent=1))
    for key in FAILURES:
        for item in report[key][:20]:
            print(f"  {key}: {item}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    return 1 if any(report[key] for key in FAILURES) else 0


if __name__ == "__main__":
    sys.exit(main())
