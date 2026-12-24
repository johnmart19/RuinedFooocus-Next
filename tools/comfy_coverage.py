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
    if kind == "BOX":
        return {**default, "x": int(default["x"]) + 1}
    if kind == "BOXES":
        if default:
            return [{**default[0], "x": int(default[0]["x"]) + 1}, *default[1:]]
        return [{"x": 0, "y": 0, "width": 64, "height": 64, "metadata": {"type": "obj"}}]
    if kind == "CURVE":
        return {**default, "points": [[0.0, 0.0], [0.5, 0.4], [1.0, 1.0]]}
    if kind == "COLORS":
        return [*default[:15], "#336699"]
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


def node_options(template):
    """The options that set a node's input. RF's own (rf.mesh_prepare...) have no node; their
    own tests cover them."""
    return [item for item in ct.options(template) if item.get("node") or item.get("node_input")]


def option_target(option):
    if option.get("node_input"):
        return tuple(option["name"].split(".", 1))
    return (option["node"], option["widget"])


def needed_states(option, by_name):
    """{parent: value} for the switch and choice states the option needs that differ
    from their defaults (a parent already at the needed value is left untouched);
    None when a named parent is not listed."""
    # One of the "requires" states is enough: one its parent already has, if any.
    any_of = list(option.get("requires") or [])
    held = [
        gate
        for gate in any_of
        if gate["key"] in by_name and str(by_name[gate["key"]]["default"]) == str(gate["value"])
    ]
    gates = list(option.get("requires_all") or []) + (held or any_of)[:1]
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
    got = ct._unwrapped(graph[node]["inputs"].get(widget))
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
    # The chosen model decides these (Pixal3D or TRELLIS.2): not shown on purpose.
    chosen_by_model = {str(key) for key in ct._model_switch_nodes(flow.prompt)}
    reachable = ct._reachable(flow, outputs, {}) | toggles
    gated = set()
    for option in listed:
        if option["kind"] == "BOOLEAN":
            gated |= ct._reachable(flow, outputs, {option_target(option): not option["default"]})
    filled = ct.roles(flow).values()
    roles = {pair for c in filled for pair in ((c.node, c.widget), *c.also)}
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
                    and key not in chosen_by_model
                    and isinstance(value, bool)
                    and (key, widget) not in roles
                    and (SWITCH_CLASS.search(node["class_type"]) or not routing)
                ):
                    found["omitted switch"].append(item)
                elif (
                    not routing
                    and "." in widget
                    and (key, widget) not in roles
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
            elif (node["class_type"], widget) in ct.INTERNAL_WIDGETS:
                # An editor's own state (a canvas's last upstream value, a preview's view).
                found["internal state"].append(item)
            elif ct.PLUMBING.search(node["class_type"]) or "." in widget:
                found["routing"].append(item)
            else:
                found["unlisted"].append(item)
    return found


PROBLEM_KINDS = ("type mismatch", "required input missing", "missing file", "other")
ASSET_SUFFIXES = (
    *ct.MODEL_FILE_SUFFIXES,
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".webm", ".mov", ".mkv",
    ".wav", ".mp3", ".flac", ".ogg", ".obj", ".glb", ".gltf", ".ply", ".stl", ".fbx",
)  # fmt: skip
INVALID_ASSET = re.compile(r"invalid (image|video|audio|3d model) file")


def _missing_asset(item):
    """Whether a validation error is only a local file this machine lacks: a model
    file or a template's example media not in the list, or a loader's "invalid
    ... file". A bad choice of any other value (a resize method) is not."""
    text = f"{item.get('message')} {item.get('details', '')}".lower()
    if INVALID_ASSET.search(text):
        return True
    if item.get("type") != "value_not_in_list":
        return False
    value = (item.get("extra_info") or {}).get("received_value")
    values = value if isinstance(value, list) else [value]
    return all(isinstance(v, str) and v.lower().endswith(ASSET_SUFFIXES) for v in values)


def graph_problems(graph, outputs):
    """ComfyUI's validation of ``graph``, one output at a time on its own copy (an
    output that validates hides the others' errors, and validation rewrites the
    inputs it reads), as {kind: [message]} for every kind in PROBLEM_KINDS.
    A missing local file or example input is a skipped check, not a failure; an
    error with no node (an unknown node class) is reported under "other"."""
    import asyncio
    import uuid

    import execution

    found = {kind: [] for kind in PROBLEM_KINDS}
    seen = set()

    def add(kind, message):
        if message not in seen:
            seen.add(message)
            found[kind].append(message[:200])

    for output in outputs:
        copy = json.loads(json.dumps(graph))
        valid, error, _, node_errors = asyncio.run(
            execution.validate_prompt(str(uuid.uuid4()), copy, [output])
        )
        if not valid and error and not node_errors:
            add("other", f"{error.get('message', '')} {error.get('details', '')}".strip())
        for node_id, detail in (node_errors or {}).items():
            for item in detail.get("errors", []):
                message = f"{detail.get('class_type', '?')} ({node_id}): {item.get('message')} "
                message += str(item.get("details", ""))
                text = message.lower()
                if "type mismatch" in text:
                    add("type mismatch", message)
                elif "required input is missing" in text:
                    add("required input missing", message)
                elif _missing_asset(item):
                    add("missing file", message)
                else:
                    add("other", message)
    return found


def omission_blind_spots(flow, listed):
    """Listed switches the audit would not notice if the option list lost them:
    each switch in the graph is removed in turn and must come back as omitted."""
    toggles = switch_nodes(flow)
    missed, tested = [], 0
    for option in listed:
        node, widget = option_target(option)
        value = flow.prompt.get(node, {}).get("inputs", {}).get(widget)
        if option["kind"] != "BOOLEAN" or node not in toggles or not isinstance(value, bool):
            continue
        tested += 1
        rest = [other for other in listed if other is not option]
        found = classify(flow, rest)
        flagged = found.get("omitted switch", []) + found.get("omitted choice input", [])
        if (node, widget) not in {(key, name) for key, name, _ in flagged}:
            missed.append(option["label"])
    return tested, missed


SELF_CHECKS = 5  # graphs the required-input self-check runs on
NOTHING_TO_REMOVE = "no required widget input to remove"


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
    return NOTHING_TO_REMOVE


def validator_self_check(graph, outputs):
    """Break a graph that validates in two ways the report must call failures: an
    unknown node class (ComfyUI reports it without a node) and an invalid choice
    that is not a file (a resize method). None when both are reported."""
    classes = ct._node_mappings()[0]
    broken = json.loads(json.dumps(graph))
    first = next(iter(broken))
    broken[first]["class_type"] = "RFCoverageUnknownNode"
    if not graph_problems(broken, outputs)["other"]:
        return "an unknown node class was not reported"
    for key, node in graph.items():
        node_class = classes.get(node["class_type"])
        for widget, value in node["inputs"].items():
            kind, schema = wt.widget_schema(node_class, widget)
            if kind != "COMBO" or not isinstance(value, str) or "." in widget:
                continue
            # A plain choice list ComfyUI knows: it checks those (not a dynamic
            # choice, nor a Custom Combo whose options live in the workflow file).
            if wt.dynamic_choices(node_class, widget) or not schema.get("choices"):
                continue
            if value.lower().endswith(ASSET_SUFFIXES):
                continue
            broken = json.loads(json.dumps(graph))
            broken[key]["inputs"][widget] = "rf-coverage-invalid-choice"
            found = graph_problems(broken, outputs)
            if not any(widget in p for p in found["other"]):
                return f"an invalid {node['class_type']}.{widget} was not a failure"
            return None
    return NOTHING_TO_REMOVE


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
    from ruinedfooocus.core.model_folders import MEDIA_FOLDERS

    files = []
    models = ROOT / "models"
    # Check the current image library as well as older, unsorted installations.
    roots = [
        models / "images" / name for name in MEDIA_FOLDERS["images"] if name in CHECKPOINT_FOLDERS
    ]
    roots.extend(models / name for name in CHECKPOINT_FOLDERS)
    for folder in roots:
        for path in sorted(folder.glob("**/*")):
            if path.suffix.lower() in (".safetensors", ".gguf", ".ckpt") and path.is_file():
                files.append(path)
    return files


def check_models(report):
    """Automatic's templates for each installed image checkpoint, through compose()."""
    for path in installed_checkpoints():
        report["checkpoint files"] += 1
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
            by_name = {o["name"]: o for o in node_options(template)}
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
    listed = node_options(template)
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
            # Bounded by the limits of the choice these states pick.
            picked = {name: by_name[name]["default"] for name in by_name}
            picked.update(states)
            problem = expected(after, ct.variant_for(option, picked.get), value)
            if not problem:
                shared = set(before) & set(after)
                # A menu also sets the number of its choice, a value its copies.
                linked = {
                    pair
                    for control in ct.workflow(template).controls
                    if (control.node, control.widget) == (node, widget)
                    for pair in control.also
                }
                at = after.get(node, {}).get("inputs", {}).get("index")
                choices = option.get("choices") or []
                if widget == "choice" and value in choices and at == choices.index(value):
                    linked.add((node, "index"))  # CustomCombo's second output.
                others = [
                    k
                    for k in set(flat(before)) | set(flat(after))
                    if k[0] in shared
                    and k != (node, widget)
                    and not (k[0] == node and k[1].startswith(widget + "."))
                    and k not in linked
                    and flat(before).get(k) != flat(after).get(k)
                ]
                if others:
                    problem = f"also changed {sorted(others)[:3]}"
        if problem:
            report["option failures"].append((template, option["label"], problem))
        # An input several choices bring: a second valid value under each choice,
        # bounded by that choice's own limits.
        for variant in option.get("variants") or ():
            branch = {**states, **{gate["key"]: gate["value"] for gate in variant["when"]}}
            limited = {**option, **{k: v for k, v in variant.items() if k != "when"}}
            other = changed_value(limited)
            report["branch checks"] += 1
            if other is None:
                report["skipped"].append((template, option["label"], "no other value here"))
                continue
            try:
                graph = build(template, {**branch, option["name"]: other})
            except Exception as error:  # noqa: BLE001
                report["option failures"].append((template, option["label"], f"branch: {error}"))
                continue
            got = graph.get(node, {}).get("inputs", {}).get(widget)
            if json.dumps(got) != json.dumps(ct.option_value(limited, other)):
                report["option failures"].append(
                    (template, option["label"], f"under {branch}: graph has {got!r}")
                )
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
    parser.add_argument(
        "--part",
        type=lambda text: tuple(int(number) for number in text.split("/")),
        help="check only a share of the templates, e.g. 2/6 (with --no-models all parts can "
        "run at once)",
    )
    args = parser.parse_args(ARGS)

    mapping = template_classes.load()
    index = ct.template_index()
    templates = sorted(set(mapping) | {t for t in index if ct.edit_inputs(t)})
    if args.only:
        templates = [t for t in templates if t in args.only]
    if args.part:
        number, of = args.part
        templates = templates[number - 1 :: of]
    report = {
        "templates": len(templates),
        "classes": len({entry.get("class") for entry in mapping.values()}),
        "categories": collections.Counter(),
        "conversion errors": [],
        "options": 0,
        "options checked": 0,
        "branch checks": 0,
        "skipped": [],
        "option failures": [],
        "omitted": [],
        "audit blind spots": [],
        "self checks": {
            "required input": {"executed": 0, "passed": 0, "skipped": 0},
            "omitted switch": {"executed": 0, "passed": 0, "skipped": 0},
            "validator": {"executed": 0, "passed": 0, "skipped": 0},
        },
        "required inputs": [],
        "skipped checks": collections.Counter(),
        "unlisted": [],
        "payload cases": 0,
        "payload failures": [],
        "model templates": 0,
        "checkpoint files": 0,
        "model options checked": 0,
        "model failures": [],
        "model skipped": [],
    }
    cases, expect = [], {}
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
        checks = report["self checks"]
        if checks["required input"]["executed"] < SELF_CHECKS and not any(
            problems[kind] for kind in ("type mismatch", "required input missing", "other")
        ):
            # The audit itself must catch a required input taken away.
            for name, check in (
                ("required input", required_input_self_check),
                ("validator", validator_self_check),
            ):
                problem = check(graph, outputs)
                if problem == NOTHING_TO_REMOVE:
                    checks[name]["skipped"] += 1
                    continue
                checks[name]["executed"] += 1
                if problem:
                    report["audit blind spots"].append((template, problem))
                else:
                    checks[name]["passed"] += 1
        check_template(template, report, cases, expect)
        tested, blind = omission_blind_spots(ct.workflow(template), node_options(template))
        checks["omitted switch"]["executed"] += tested
        checks["omitted switch"]["passed"] += tested - len(blind)
        report["audit blind spots"] += [(template, f"omitted switch {label}") for label in blind]

    for name, counts in report["self checks"].items():
        if not counts["executed"]:
            report["audit blind spots"].append(("(run)", f"the {name} self-check never ran"))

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
