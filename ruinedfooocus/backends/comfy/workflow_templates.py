"""Run official ComfyUI workflow templates: saved (UI) workflow -> executable prompt.

ComfyUI's browser frontend converts a saved workflow into the prompt its executor
runs. This module does the same in Python so RF can execute the official templates
shipped with ComfyUI (``comfyui-workflow-templates``) without per-model code:

- subgraphs are inlined; their inputs are matched by name;
- widget values are mapped with the node's own input schema, including V3 dynamic
  combos and the frontend's ``control_after_generate`` entries;
- frontend-only nodes (notes, reroutes, comparisons) are dropped;
- ``controls`` lists the template's user-facing inputs (the subgraph's promoted
  widgets), which RF binds to its prompt, seed, size and model selections.

Node classes come from ``nodes.NODE_CLASS_MAPPINGS``; the caller initialises ComfyUI.
"""

from dataclasses import dataclass, field
from functools import lru_cache
import json
from pathlib import Path

IMAGE_OUTPUTS = frozenset({"SaveImage", "PreviewImage", "SaveImageAdvanced"})
# Output nodes RF runs as a plain SaveImage: RF writes its own files and metadata.
PLAIN_SAVE = frozenset({"SaveImageAdvanced"})
CUSTOM_COMBOS = frozenset({"CustomCombo"})
# A workflow whose only result is a mask preview (SAM3 video segmentation) saves the
# masks: as a black-and-white video at the source's frame rate, or as images.
MASK_PREVIEWS = frozenset({"MaskPreview"})
CONTROL_VALUES = frozenset({"fixed", "randomize", "increment", "decrement"})
SCALAR_TYPES = frozenset({"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COLOR", "LOAD_3D"})
BYPASSED = (2, 4)


class TemplateError(ValueError):
    """The template uses a construct the converter does not support."""


class MissingNode(ValueError):
    """A node of the template is not registered. Not a ``TemplateError``, which is true of
    the workflow for good and kept between starts: a repaired package brings the node back."""


@dataclass(frozen=True)
class Control:
    """One user-facing template input: which node widget it sets, and its default."""

    name: str
    node: str
    widget: str
    default: object = None
    # The label the template author gave the input, and ComfyUI's input schema for
    # the widget it sets: kind (INT, FLOAT, BOOLEAN, STRING or COMBO), range, choices.
    label: str = ""
    kind: str = ""
    options: dict = field(default_factory=dict, compare=False, hash=False)
    # Further (node, widget) places the same input feeds: all of them take its value.
    also: tuple = ()


@dataclass
class Workflow:
    prompt: dict
    controls: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    # Choices a template wrote itself, by node: a Custom Combo node's options live
    # in the workflow file, not in ComfyUI's node schema.
    choices: dict = field(default_factory=dict)
    # Node titles the template author wrote ("Enable 4steps LoRA?"), by node.
    titles: dict = field(default_factory=dict)
    # The named group (subgraph) each node sits in ("Film Grain"), by node.
    groups: dict = field(default_factory=dict)


def _link(raw):
    if isinstance(raw, dict):
        return raw["id"], raw["origin_id"], raw["origin_slot"], raw["target_id"], raw["target_slot"]
    return tuple(raw[:5])


def _spec(value):
    kind = value[0] if isinstance(value, (list, tuple)) else value
    options = value[1] if isinstance(value, (list, tuple)) and len(value) > 1 else {}
    return kind, options if isinstance(options, dict) else {}


def _is_widget(kind, options=None):
    """Whether an input is a widget (saved in ``widgets_values``): a plain value
    type, a choice list, a multi-type input with a widget (a frame rate that takes
    FLOAT or INT), or a structured value with a default and its own editor
    (a crop region, bounding boxes, a colour palette)."""
    if isinstance(kind, list) or kind in SCALAR_TYPES:
        return True
    options = options or {}
    return bool(options.get("widgetType")) or (
        isinstance(kind, str) and kind.isupper() and "default" in options
    )


_INPUTS: dict = {}
INPUTS_KEPT_SECONDS = 5.0


def node_inputs(node_class):
    """A node class's INPUT_TYPES, kept for a few seconds. ComfyUI builds it anew each time,
    model file lists included, and describing all workflows asks 15,000 times. Read only."""
    import time

    now = time.monotonic()
    kept = _INPUTS.get(node_class)
    if kept is not None and now - kept[0] < INPUTS_KEPT_SECONDS:
        return kept[1]
    schema = node_class.INPUT_TYPES()
    if len(_INPUTS) > 2000:
        _INPUTS.clear()
    _INPUTS[node_class] = (now, schema)
    return schema


def widget_schema(node_class, widget):
    """(kind, options) of one widget from a node class's INPUT_TYPES."""
    if node_class is None:
        return "", {}
    try:
        schema = node_inputs(node_class)
    except Exception:  # A node whose schema needs runtime state is shown without range.
        return "", {}
    for group in ("required", "optional"):
        value = (schema.get(group) or {}).get(widget)
        if value is None:
            continue
        kind, options = _spec(value)
        if options.get("widgetType"):
            kind = options["widgetType"]  # "FLOAT,INT" shown as its widget's type.
        if isinstance(kind, list):
            return "COMBO", {"choices": list(kind)}
        if kind == "COMBO":
            return "COMBO", {"choices": list(options.get("options") or [])}
        if kind == DYNAMIC_COMBO:
            # A choice that brings its own inputs ("photo" adds a camera field).
            keys = [choice_key(choice.get("key")) for choice in options.get("options") or []]
            return "COMBO", {"choices": keys, **_kept(options)}
        return str(kind), _kept(options)
    if "." in widget:
        # An input of one dynamic choice is saved as "<choice widget>.<input>", and
        # one inside a nested choice as "<choice>.<nested choice>.<input>".
        found_specs = _nested_inputs(node_class, widget)
        if found_specs:
            described = [_describe(value) for value, _ in found_specs]
            kind, first = described[0]
            schema = {
                **first,
                "parent_choice": found_specs[0][1][-1][1],
                # The choices that bring it (several choices may share an input
                # name), each with every choice above it when nested.
                "choice_chains": [chain for _, chain in found_specs],
            }
            if len(found_specs) > 1 and any(d != described[0] for d in described[1:]):
                # Each choice's own limits and default (SCAIL's stick radius goes to
                # 0.08, OpenPose's to 0.05); the option shows the widest.
                schema["variants"] = [
                    {"chain": chain, **options, **_default(value)}
                    for (value, chain), (_, options) in zip(found_specs, described, strict=True)
                ]
                lows = [d[1].get("min") for d in described]
                highs = [d[1].get("max") for d in described]
                schema["min"] = None if None in lows else min(lows)
                schema["max"] = None if None in highs else max(highs)
            return kind, schema
    return "", {}


def _describe(value):
    """(kind, options) of one input spec, as an option shows it."""
    kind, options = _spec(value)
    if options.get("widgetType"):
        kind = options["widgetType"]
    if isinstance(kind, list):
        return "COMBO", {"choices": list(kind)}
    if kind == "COMBO":
        return "COMBO", {"choices": list(options.get("options") or [])}
    if kind == DYNAMIC_COMBO:
        # A choice inside a choice: offered by its keys.
        keys = [choice_key(c.get("key")) for c in options.get("options") or []]
        return "COMBO", {"choices": keys, **_kept(options)}
    return str(kind), _kept(options)


def _default(value):
    _, options = _spec(value)
    return {"default": options["default"]} if "default" in options else {}


def _choice_inputs(choice):
    """{name: spec} of the inputs one dynamic choice brings."""
    found = {}
    for group in ("required", "optional"):
        found.update((choice.get("inputs") or {}).get(group) or {})
    return found


def _nested_inputs(node_class, widget):
    """Every (spec, [(choice path, choice key), ...]) that brings a dotted dynamic
    input, outer choice first; [] when no choice brings it."""
    parts = widget.split(".")
    found = []

    def walk(path, choices, rest, chain):
        for choice in choices:
            inputs = _choice_inputs(choice)
            if rest[0] not in inputs:
                continue
            here = [*chain, (path, choice_key(choice.get("key")))]
            spec = inputs[rest[0]]
            if len(rest) == 1:
                found.append((spec, here))
                continue
            kind, options = _spec(spec)
            if kind == DYNAMIC_COMBO:
                walk(f"{path}.{rest[0]}", options.get("options") or [], rest[1:], here)

    walk(parts[0], dynamic_choices(node_class, parts[0]), parts[1:], [])
    return found


DYNAMIC_COMBO = "COMFY_DYNAMICCOMBO_V3"
DYNAMIC_GROUP = "COMFY_DYNAMICGROUP_V3"


def choice_key(key):
    """A dynamic choice's key as a workflow saves it: a str Enum member (ResizeType)
    is its value ("scale by multiplier"), not its name."""
    return str(getattr(key, "value", key))


def _kept(options):
    keep = ("min", "max", "step", "multiline", "tooltip", "display_name")
    return {k: options[k] for k in keep if k in options}


def dynamic_choices(node_class, widget):
    """The choices of a dynamic combo input, each {"key", "inputs"}; [] for others."""
    try:
        schema = node_inputs(node_class)
    except Exception:
        return []
    for group in ("required", "optional"):
        value = (schema.get(group) or {}).get(widget)
        if value is not None:
            kind, options = _spec(value)
            return list(options.get("options") or []) if kind == DYNAMIC_COMBO else []
    return []


def dynamic_tree(node_class, widget, inputs):
    """The inputs the chosen path of dynamic choice ``widget`` brings, nested
    choices included: (names, {name: default}). A nested choice's value is the
    one in ``inputs``, else its default, else its first choice."""
    names, defaults = set(), {}

    def walk(path, choices, picked):
        for choice in choices:
            if choice_key(choice.get("key")) != str(picked):
                continue
            for sub, spec in _choice_inputs(choice).items():
                name = f"{path}.{sub}"
                names.add(name)
                kind, options = _spec(spec)
                if "default" in options:
                    defaults[name] = options["default"]
                if kind == DYNAMIC_COMBO:
                    nested = options.get("options") or []
                    value = inputs.get(name, options.get("default"))
                    if value is None and nested:
                        value = choice_key(nested[0].get("key"))
                        defaults[name] = value
                    walk(name, nested, value)

    walk(widget, dynamic_choices(node_class, widget), inputs.get(widget))
    return names, defaults


def dynamic_defaults(node_class, widget, key):
    """{"<widget>.<input>": default} for the inputs dynamic choice ``key`` brings."""
    found = {}
    for choice in dynamic_choices(node_class, widget):
        if choice_key(choice.get("key")) != str(key):
            continue
        for group in ("required", "optional"):
            for sub, value in ((choice.get("inputs") or {}).get(group) or {}).items():
                _, options = _spec(value)
                if "default" in options:
                    found[f"{widget}.{sub}"] = options["default"]
    return found


def _input_types(node_class) -> set:
    try:
        schema = node_inputs(node_class)
    except Exception:
        return set()
    found = set()
    for group in ("required", "optional"):
        for value in (schema.get(group) or {}).values():
            kind = value[0] if isinstance(value, (list, tuple)) and value else value
            if isinstance(kind, str):
                found.update(part.strip() for part in kind.split(","))
    return found


def output_kind(node_type, node_class):
    """The kind of result an output node saves (image, video, audio, 3d), read from
    the data type ComfyUI's node takes, or None for other output nodes (text
    previews). A new ComfyUI save node of a known type needs no RF change."""
    if node_type in IMAGE_OUTPUTS:
        return "image"
    if node_class is None or not getattr(node_class, "OUTPUT_NODE", False):
        return None
    types = _input_types(node_class)
    if "VIDEO" in types:
        return "video"
    if "AUDIO" in types:
        return "audio"
    if any(kind == "MESH" or kind.startswith("FILE_3D") for kind in types):
        return "3d"
    if "IMAGE" in types and "fps" in _widget_inputs(node_class):
        return "video"  # Animated WebP/PNG and WebM savers take frames and a rate.
    return None


def _widget_inputs(node_class) -> set:
    try:
        schema = node_inputs(node_class)
    except Exception:
        return set()
    return {name for group in ("required", "optional") for name in (schema.get(group) or {})}


def widget_names(node_class, values):
    """Input names in ``widgets_values`` order; ``None`` marks a control entry."""
    schema = node_inputs(node_class)
    names, position = [], 0

    def add(name, kind, options):
        nonlocal position
        names.append(name)
        position += 1
        seedlike = kind == "INT" and name.rsplit(".", 1)[-1] in ("seed", "noise_seed")
        if options.get("control_after_generate") or seedlike:
            if position < len(values) and values[position] in CONTROL_VALUES:
                names.append(None)
                position += 1

    def walk(schema_dict, prefix=""):
        nonlocal position
        for group in ("required", "optional"):
            for name, value in (schema_dict.get(group) or {}).items():
                kind, options = _spec(value)
                full_name = f"{prefix}{name}"
                if _is_widget(kind, options):
                    add(full_name, kind, options)
                elif kind == DYNAMIC_GROUP:
                    # A row count, then each row's fields in template order, saved
                    # as "<group>.<row>.<field>" (Load LoRA's rows of LoRA file,
                    # strength and on/off).
                    count = values[position] if position < len(values) else 0
                    names.append(None)
                    position += 1
                    rows = count if isinstance(count, int) and not isinstance(count, bool) else 0
                    template = options.get("template") or {}
                    for row in range(rows):
                        for group_name in ("required", "optional"):
                            for field_name, field_spec in (template.get(group_name) or {}).items():
                                field_kind, field_options = _spec(field_spec)
                                add(f"{full_name}.{row}.{field_name}", field_kind, field_options)
                elif kind == "COMFY_DYNAMICCOMBO_V3":
                    choice = values[position] if position < len(values) else None
                    names.append(full_name)
                    position += 1
                    for option in options.get("options", []):
                        if choice_key(option.get("key")) == str(choice):
                            walk(option.get("inputs") or {}, f"{full_name}.")
                            break

    walk(schema)
    return names


def complete(prompt, node_classes, *, optional=False):
    """What ComfyUI's page adds to a workflow before it runs it: a node's own default for
    an input the file does not have yet (MoGe's refine_steps), and the place of a Custom
    Combo's choice, which some workflows use instead of its words. ``optional``: also for
    inputs the node could do without."""
    for node in prompt.values():
        inputs, node_class = node["inputs"], node_classes.get(node["class_type"])
        if node_class is None:
            continue
        if node["class_type"] in CUSTOM_COMBOS:
            listed = {
                value: int(name[6:]) - 1
                for name, value in inputs.items()
                if name.startswith("option") and name[6:].isdigit()
            }
            if not isinstance(inputs.get("choice"), list):
                inputs["index"] = listed.get(inputs.get("choice"), 0)
        schema = node_inputs(node_class)
        for group in ("required", "optional") if optional else ("required",):
            for name, value in (schema.get(group) or {}).items():
                kind, options = _spec(value)
                if name in inputs or not _is_widget(kind, options) or "default" not in options:
                    continue
                default = options["default"]
                inputs[name] = {"__value__": default} if isinstance(default, list) else default
    return prompt


def _by_name(node, node_class, found):
    """(input, value) pairs of a node's widgets. Newer files name them, and only then is a
    value still right when ComfyUI has added an input between two others since."""
    named = node.get("widgets_values_named")
    if not isinstance(named, dict) or not named:
        return found
    schema = node_inputs(node_class)
    kinds = {
        name: _spec(value)[0]
        for group in ("required", "optional")
        for name, value in (schema.get(group) or {}).items()
    }
    return [
        (name, value)
        for name, value in named.items()
        # A group's own entry is its number of rows, not an input.
        if kinds.get(str(name).split(".", 1)[0], DYNAMIC_GROUP) != DYNAMIC_GROUP
        or ("." in name and name.split(".", 1)[0] in kinds)
    ]


class _Scope:
    def __init__(self, graph, prefix, instance=None):
        self.graph = graph
        self.prefix = prefix
        self.instance = instance  # (parent scope, instance node, subgraph definition)
        self.nodes = {node["id"]: node for node in graph.get("nodes", [])}
        self.links = {}
        for raw in graph.get("links", []) or []:
            link = _link(raw)
            self.links[link[0]] = link

    def node_id(self, node):
        return f"{self.prefix}{node['id']}"


class Converter:
    def __init__(self, document, node_classes):
        self.document = document
        self.classes = node_classes
        self.subgraphs = {
            sg["id"]: sg for sg in document.get("definitions", {}).get("subgraphs", [])
        }
        self.prompt = {}
        self.choices = {}
        self.titles = {}
        self.groups = {}
        self.root = _Scope(document, "")

    # --- link resolution -------------------------------------------------------------
    def _enter(self, scope, node):
        definition = self.subgraphs[node["type"]]
        return _Scope(definition, f"{scope.node_id(node)}:", (scope, node, definition))

    def _source(self, scope, link_id):
        """An API reference ``[node, slot]`` for a link, or ``None`` (keep the widget)."""
        link = scope.links.get(link_id)
        if link is None:
            return None
        origin, slot = link[1], link[2]
        if origin == -10:  # the subgraph's input node
            parent, instance, definition = scope.instance
            name = definition.get("inputs", [])[slot].get("name")
            for item in instance.get("inputs", []):
                if item.get("name") == name and item.get("link") is not None:
                    return self._source(parent, item["link"])
            return None
        node = scope.nodes.get(origin)
        if node is None:
            return None
        if node.get("mode") in BYPASSED:
            return self._bypass(scope, node, slot)
        if node["type"] in self.subgraphs:
            inner = self._enter(scope, node)
            outputs = self.subgraphs[node["type"]].get("outputs", [])
            link_ids = outputs[slot].get("linkIds") if slot < len(outputs) else None
            if link_ids and link_ids[0] in inner.links:
                return self._source(inner, link_ids[0])
            if slot < len(outputs):
                return self._orphan_output(inner, outputs[slot].get("type"))
            return None
        if node["type"] == "PrimitiveNode":
            # The frontend's widget primitive mirrors its value into every widget it
            # feeds, so each consumer keeps its own (equal) widget value.
            return None
        if node["type"] == "Reroute":
            first = (node.get("inputs") or [{}])[0].get("link")
            return self._source(scope, first) if first is not None else None
        self._emit(scope, node)
        return [scope.node_id(node), slot]

    def _orphan_output(self, scope, wanted):
        """A subgraph output whose link the template lost (LTX-2 LoRA's video
        output names a link that does not exist): the one inner output of that
        type left unconnected, if there is exactly one; otherwise None."""
        if not wanted:
            return None
        found = [
            (node, index)
            for node in scope.nodes.values()
            if node.get("mode") not in BYPASSED and node["type"] not in self.subgraphs
            for index, output in enumerate(node.get("outputs") or [])
            if output.get("type") == wanted and not output.get("links")
        ]
        if len(found) != 1:
            return None
        node, index = found[0]
        self._emit(scope, node)
        return [scope.node_id(node), index]

    def _bypass(self, scope, node, slot):
        """A bypassed node passes its first input of the same type through."""
        wanted = (node.get("outputs") or [{}])[slot].get("type") if node.get("outputs") else None
        for item in node.get("inputs", []):
            # An input may accept several types ("IMAGE,MASK") or any ("*").
            accepted = str(item.get("type") or "").split(",")
            if item.get("link") is not None and (wanted in accepted or "*" in accepted):
                return self._source(scope, item["link"])
        return None

    def _instance_values(self, instance, definition):
        """The values set on a subgraph node itself, by input name. They replace what the
        nodes inside were left with: FLUX.3 Klein's KSampler holds 15 steps and CFG 1, the
        subgraph node says 50 and 3.5. Older files keep them inside only ({})."""
        named = instance.get("widgets_values_named")
        if isinstance(named, dict):
            return named
        values = instance.get("widgets_values")
        if not isinstance(values, list) or not values:
            return {}
        # Unnamed: in the order of the subgraph's inputs that feed a widget.
        links = {link[0]: link for link in map(_link, definition.get("links") or [])}
        nodes = {node["id"]: node for node in definition.get("nodes") or []}
        names = [
            entry.get("name")
            for entry in definition.get("inputs") or []
            if any(
                self._is_widget_slot(nodes, links.get(link_id))
                for link_id in entry.get("linkIds") or []
            )
        ]
        return dict(zip(names, values, strict=True)) if len(names) == len(values) else {}

    def _is_widget_slot(self, nodes, link):
        target = nodes.get(link[3]) if link else None
        slots = (target or {}).get("inputs") or []
        if target is None or link[4] >= len(slots):
            return False
        slot = slots[link[4]]
        inner = self.subgraphs.get(target["type"])
        if slot.get("widget") or inner is None:
            return bool(slot.get("widget"))
        return slot.get("name") in self._instance_values(target, inner)

    def _promoted(self, scope, link_id):
        """(True, value) when a subgraph node outside sets what this link carries."""
        link = scope.links.get(link_id)
        if link is None or link[1] != -10 or scope.instance is None:
            return False, None
        parent, instance, definition = scope.instance
        entries = definition.get("inputs") or []
        if link[2] >= len(entries):
            return False, None
        name = entries[link[2]].get("name")
        outer = next(
            (item for item in instance.get("inputs") or [] if item.get("name") == name), {}
        )
        if outer.get("link") is not None:
            found, value = self._promoted(parent, outer["link"])
            if found:
                return True, value
        values = self._instance_values(instance, definition)
        return name in values, values.get(name)

    def _subgraph_scalar(self, scope, link_id):
        """Scalar widget value shared by siblings when an unlinked subgraph input fans out."""
        link = scope.links.get(link_id)
        if link is None or link[1] != -10 or scope.instance is None:
            return None
        _, _, definition = scope.instance
        def_inputs = definition.get("inputs") or []
        if link[2] >= len(def_inputs):
            return None
        for sibling_id in def_inputs[link[2]].get("linkIds") or []:
            sibling = scope.links.get(sibling_id)
            target = scope.nodes.get(sibling[3]) if sibling else None
            if target is None or target["type"] in self.subgraphs:
                continue
            node_class = self.classes.get(target["type"])
            if node_class is None:
                continue
            target_inputs = target.get("inputs") or []
            slot = target_inputs[sibling[4]] if sibling[4] < len(target_inputs) else {}
            widget = (slot.get("widget") or {}).get("name")
            if not widget:
                continue
            raw = target.get("widgets_values")
            if isinstance(raw, dict):
                if widget in raw and not isinstance(raw[widget], (dict, list)):
                    return raw[widget]
                continue
            values = list(raw or [])
            for wname, wvalue in zip(widget_names(node_class, values), values, strict=False):
                if wname == widget:
                    return wvalue
        return None

    # --- node emission ---------------------------------------------------------------
    def _emit(self, scope, node):
        key = scope.node_id(node)
        if key in self.prompt:
            return
        node_class = self.classes.get(node["type"])
        if node_class is None:
            raise MissingNode(f"node {node['type']} is not available in this ComfyUI")
        self.prompt[key] = None  # cycle guard
        raw = node.get("widgets_values")
        inputs = {}
        if isinstance(raw, dict):
            inputs.update({k: v for k, v in raw.items() if not isinstance(v, (dict, list))})
            raw = []
        values = list(raw or [])
        if node["type"] in CUSTOM_COMBOS:
            # [choice, index, option, option, ..., ""]: the options the author wrote.
            self.choices[key] = [v for v in values[2:] if isinstance(v, str) and v]
            # They go along as on ComfyUI's page: ``complete`` finds the choice among them.
            inputs.update({f"option{n}": v for n, v in enumerate(self.choices[key], 1)})
        # Extra trailing values (upload buttons, frontend state) have no input.
        found = zip(widget_names(node_class, values), values, strict=False)
        for name, value in _by_name(node, node_class, found):
            if name is not None:
                # A list widget value (bounding boxes, a colour palette) is wrapped
                # as ComfyUI's frontend sends it: a bare list means a link.
                inputs[name] = {"__value__": value} if isinstance(value, list) else value
        if node.get("title"):
            self.titles[key] = str(node["title"])
        if scope.instance is not None and scope.instance[2].get("name"):
            self.groups[key] = str(scope.instance[2]["name"])
        for item in node.get("inputs", []):
            if item.get("link") is None:
                continue
            target_name = (item.get("widget") or {}).get("name") or item["name"]
            resolved = self._source(scope, item["link"])
            if resolved is not None:
                inputs[target_name] = resolved
                continue
            promoted, value = self._promoted(scope, item["link"])
            if promoted:
                inputs[target_name] = {"__value__": value} if isinstance(value, list) else value
            elif target_name not in inputs:
                scalar = self._subgraph_scalar(scope, item["link"])
                if scalar is not None:
                    inputs[target_name] = scalar
        self.prompt[key] = {"class_type": node["type"], "inputs": inputs}

    def _walk_outputs(self, scope, outputs):
        for node in scope.graph.get("nodes", []):
            if node.get("mode") in BYPASSED:
                continue
            if node["type"] in self.subgraphs:
                self._walk_outputs(self._enter(scope, node), outputs)
            elif node["type"] in MASK_PREVIEWS or output_kind(
                node["type"], self.classes.get(node["type"])
            ):
                self._emit(scope, node)
                key = scope.node_id(node)
                if node["type"] in PLAIN_SAVE:
                    images = self.prompt[key]["inputs"].get("images")
                    self.prompt[key] = {
                        "class_type": "SaveImage",
                        "inputs": {"images": images, "filename_prefix": "ComfyUI"},
                    }
                outputs.append(key)

    # --- user-facing controls --------------------------------------------------------
    def _schema(self, node_type, widget):
        """(kind, options) of one widget from the node class's INPUT_TYPES."""
        return widget_schema(self.classes.get(node_type), widget)

    def _fed(self, scope, entry):
        """(node id, widget, node type) of everything a subgraph input feeds: the nodes in
        the subgraph itself first, then those of the subgraphs inside it."""
        inside = []
        for link_id in entry.get("linkIds") or []:
            link = scope.links.get(link_id)
            target = scope.nodes.get(link[3]) if link else None
            if target is None or target.get("mode") in BYPASSED:
                continue
            slots = target.get("inputs", [])
            slot = slots[link[4]] if link[4] < len(slots) else {}
            if target["type"] in self.subgraphs:
                inside.append((target, slot.get("name")))
                continue
            key = scope.node_id(target)
            widget = (slot.get("widget") or {}).get("name") or slot.get("name")
            if key in self.prompt and widget:
                yield key, widget, target["type"]
        for target, name in inside:
            for inner in self.subgraphs[target["type"]].get("inputs", []):
                if name and inner.get("name") == name:
                    yield from self._fed(self._enter(scope, target), inner)

    def _controls(self):
        """The top-level subgraph's inputs, each resolved to the widget it feeds."""
        controls, seen = [], set()
        for node in self.root.graph.get("nodes", []):
            if node["type"] not in self.subgraphs or node.get("mode") in BYPASSED:
                continue
            definition = self.subgraphs[node["type"]]
            scope = self._enter(self.root, node)
            linked = {
                item.get("name") for item in node.get("inputs", []) if item.get("link") is not None
            }
            for entry in definition.get("inputs", []):
                name = entry.get("name")
                if not name or name in seen or name in linked:
                    continue
                fed = list(self._fed(scope, entry))
                if not fed:
                    continue
                (key, widget, node_type), *rest = fed
                seen.add(name)
                kind, options = self._schema(node_type, widget)
                if kind == "COMBO" and not options.get("choices") and key in self.choices:
                    options = {**options, "choices": list(self.choices[key])}
                controls.append(
                    Control(
                        name,
                        key,
                        widget,
                        self.prompt[key]["inputs"].get(widget),
                        label=entry.get("label") or entry.get("localized_name") or name,
                        kind=kind,
                        options=options,
                        also=tuple((other, field) for other, field, _type in rest),
                    )
                )
        # Primitive nodes on the top level are the inputs a template shows directly
        # (Ideogram 4.6's Prompt and Magic prompt switch); their title is the label.
        for node in self.root.graph.get("nodes", []):
            if not str(node.get("type", "")).startswith("Primitive"):
                continue
            if node.get("mode") in BYPASSED:
                continue
            key = self.root.node_id(node)
            if key not in self.prompt or "value" not in self.prompt[key]["inputs"]:
                continue
            title = str(node.get("title") or node["type"])
            name = title
            while name in seen:
                name = f"{title}_{key}"
            seen.add(name)
            kind, options = self._schema(node["type"], "value")
            controls.append(
                Control(
                    name,
                    key,
                    "value",
                    self.prompt[key]["inputs"]["value"],
                    label=title,
                    kind=kind,
                    options=options,
                )
            )
        return controls

    def convert(self):
        outputs = []
        self._walk_outputs(self.root, outputs)
        self.prompt = {key: value for key, value in self.prompt.items() if value}
        previews = [key for key in outputs if self.prompt[key]["class_type"] in MASK_PREVIEWS]
        results = [key for key in outputs if key not in previews]
        if results:
            # Mask previews beside real results are only previews (Anima's inpaint
            # also passes its mask on through one): left as they are.
            outputs = results
        else:
            for key in previews:
                _save_masks(self.prompt, key)
        if not outputs:
            raise TemplateError("the template has no image, video, audio or 3D output")
        return Workflow(
            self.prompt,
            self._controls(),
            outputs,
            dict(self.choices),
            dict(self.titles),
            dict(self.groups),
        )


def _save_masks(prompt, key):
    """Replace mask preview ``key`` with a save of the masks as images, or as a video
    when the masks come from a loaded video (its frame rate is kept)."""
    masks = prompt[key]["inputs"].get("masks") or prompt[key]["inputs"].get("mask")
    image = f"{key}:rf_masks"
    prompt[image] = {"class_type": "MaskToImage", "inputs": {"mask": masks}}
    components = next(
        (k for k, node in prompt.items() if node["class_type"] == "GetVideoComponents"), None
    )
    if components is None:
        prompt[key] = {
            "class_type": "SaveImage",
            "inputs": {"images": [image, 0], "filename_prefix": "ComfyUI"},
        }
        return
    video = f"{key}:rf_video"
    prompt[video] = {
        "class_type": "CreateVideo",
        "inputs": {"images": [image, 0], "fps": [components, 2]},
    }
    prompt[key] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": [video, 0],
            "filename_prefix": "ComfyUI",
            "format": "auto",
            "codec": "auto",
        },
    }


def convert(document, node_classes=None):
    """Convert a saved ComfyUI workflow (dict) into an executable :class:`Workflow`."""
    if node_classes is None:
        import nodes

        node_classes = nodes.NODE_CLASS_MAPPINGS
    return Converter(document, node_classes).convert()


def load(path, node_classes=None, enable=()):
    """Convert a template file. ``enable`` names node types the template ships
    bypassed that should run (an optional input image the user supplied)."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if enable:
        for graph in (document, *document.get("definitions", {}).get("subgraphs", [])):
            for node in graph.get("nodes", []):
                if node.get("type") in enable and node.get("mode") in BYPASSED:
                    node["mode"] = 0
    return convert(document, node_classes)


def bypassed(document, node_type) -> int:
    """How many nodes of ``node_type`` the saved workflow ships bypassed."""
    return sum(
        node.get("type") == node_type and node.get("mode") in BYPASSED
        for graph in (document, *document.get("definitions", {}).get("subgraphs", []))
        for node in graph.get("nodes", [])
    )


SWITCHES = frozenset({"ComfySwitchNode", "ComfySoftSwitchNode"})
PRIMITIVES = frozenset({"PrimitiveBoolean", "PrimitiveInt", "PrimitiveFloat", "PrimitiveString"})


def literal(prompt, value):
    """A constant behind ``value``: itself, or a primitive node's value."""
    if isinstance(value, list) and len(value) == 2 and str(value[0]) in prompt:
        node = prompt[str(value[0])]
        if node["class_type"] in PRIMITIVES and not isinstance(node["inputs"].get("value"), list):
            return True, node["inputs"].get("value")
        return False, None
    return True, value


def prune(prompt, outputs):
    """Resolve switches with a constant choice and drop nodes no output reaches.

    ComfyUI validates every node an output depends on, so an unused optional branch
    (for example a turbo LoRA behind an off switch) would otherwise fail validation.
    """
    prompt = json.loads(json.dumps(prompt))

    def chosen(reference):
        while isinstance(reference, list) and str(reference[0]) in prompt:
            node = prompt[str(reference[0])]
            if node["class_type"] not in SWITCHES:
                return reference
            known, switch = literal(prompt, node["inputs"].get("switch"))
            if not known:
                return reference
            reference = node["inputs"].get("on_true" if switch else "on_false")
        return reference

    for node in prompt.values():
        for name, value in list(node["inputs"].items()):
            if isinstance(value, list) and len(value) == 2:
                node["inputs"][name] = chosen(value)
    keep = reachable_nodes(prompt, outputs)
    return {key: value for key, value in prompt.items() if key in keep}


def reachable_nodes(prompt, outputs):
    """Output nodes and all dependencies in the current graph."""
    keep, stack = set(), [str(output) for output in outputs]
    while stack:
        key = stack.pop()
        if key in keep or key not in prompt:
            continue
        keep.add(key)
        for value in prompt[key]["inputs"].values():
            if isinstance(value, list) and len(value) == 2:
                stack.append(str(value[0]))
    return keep


def templates_root():
    """The installed official template JSON folder, or ``None``."""
    try:
        import comfyui_workflow_templates_json as package
    except ImportError:
        return None
    root = _package_templates(package.__file__)
    return root if root.is_dir() else None


@lru_cache(maxsize=4)
def _package_templates(file):
    """Resolved once: describing the workflows asks for this folder 1,000 times."""
    return Path(file).resolve().parent / "templates"


# RF's own templates (ComfyUI workflow JSON with an official-format index.json) for
# model classes ComfyUI supports but ships no template for. Their ids start with this
# prefix, so they never shadow an official template.
RF_PREFIX = "rf_"


def rf_templates_root():
    """RF's own template folder (`resources/comfy_templates`), or ``None``."""
    from ruinedfooocus.core.paths import resource_path

    root = Path(resource_path("comfy_templates"))
    return root if (root / "index.json").is_file() else None


def template_roots():
    """The template folders, official first: [(root, rf_owned)]."""
    return [
        (root, owned)
        for root, owned in ((templates_root(), False), (rf_templates_root(), True))
        if root is not None
    ]


def template_file(template_id):
    """The JSON file of a template id: official, else RF's own; ``None`` if neither."""
    for root, owned in template_roots():
        if owned and not str(template_id).startswith(RF_PREFIX):
            continue
        path = root / f"{template_id}.json"
        if path.is_file():
            return path
    return None
