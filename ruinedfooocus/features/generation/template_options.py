"""Model options and workflow descriptors from ComfyUI's official templates."""

import json
from urllib.parse import quote

from ruinedfooocus.core.translation_manager import localize
from ruinedfooocus.features.generation import comfy_templates

KEY = comfy_templates.OPTIONS_KEY
WORKFLOW_KEY = comfy_templates.WORKFLOW_KEY


def mode_label(mode, locale="en"):
    """A ComfyUI mode tag in the requested language."""
    labels = {
        "Text to Image": localize("Text to image", locale),
        "Image Edit": localize("Edit", locale),
        "Inpainting": localize("Inpaint", locale),
        "Outpainting": localize("Outpaint", locale),
        "ControlNet": localize("ControlNet", locale),
        "Depth": localize("Depth", locale),
        "Style Reference": localize("Style reference", locale),
        "Image Upscale": localize("Upscale", locale),
        "Remove Background": localize("Remove background", locale),
        "Layer Decompose": localize("Layers", locale),
        "Relight": localize("Relight", locale),
        "Style Transfer": localize("Style transfer", locale),
        "Character Replacement": localize("Character replacement", locale),
        "Layout": localize("Layout", locale),
        "Text to Video": localize("Text to video", locale),
        "Image to Video": localize("Image to video", locale),
        "Video to Video": localize("Video to video", locale),
        "Video Edit": localize("Video edit", locale),
        "Lip Sync": localize("Lip sync", locale),
        "Frame Interpolation": localize("Frame interpolation", locale),
        "Text to Music": localize("Text to music", locale),
        "Text to Speech": localize("Text to speech", locale),
        "Text to Audio": localize("Text to audio", locale),
        "Audio": localize("Audio", locale),
        "Image to 3D": localize("Image to 3D", locale),
        "3D": localize("3D", locale),
    }
    return labels.get(mode, mode)


# The option group audio.cpp's pipeline reads its request options from.
AUDIOCPP_GROUP = "audiocpp"


def with_targets(options, group):
    """The options with the one place each value is sent: ``{group: {name: value}}``
    in the job's template options. Every option list the UI receives (Create and the
    Editor, ComfyUI and audio.cpp) carries targets, so a value is never dropped."""
    return [
        dict(
            {k: v for k, v in option.items() if k not in INTERNAL_KEYS},
            targets=option.get("targets") or [{"template": group, "key": option["name"]}],
            modes=option.get("modes") or [],
            **_requires(option, group),
        )
        for option in options
    ]


# Where a ComfyUI option is written in the graph: the server's business only.
INTERNAL_KEYS = frozenset({"node", "widget", "node_input"})


def _requires(option, group):
    """The switch and choice states an option depends on (``requires``: one of;
    ``requires_all``: all of), each with the template it is set in."""
    found = {
        key: [{"template": group, **gate} for gate in option[key]]
        for key in ("requires", "requires_all")
        if option.get(key)
    }
    if option.get("variants"):
        # An input several choices bring: each choice's own limits and default.
        found["variants"] = [
            {**variant, "when": [{"template": group, **gate} for gate in variant["when"]]}
            for variant in option["variants"]
        ]
    return found


NO_ADAPTER = "None"


def audiocpp_options(settings):
    """Every control an audio.cpp model and task shows, with its target group:
    request options (``audiocpp``), session options that reload the model
    (``audiocpp_session``) and one picker plus strength per adapter slot
    (``audiocpp_adapters``)."""
    # Some families declare the same setting in both scopes: a session value is
    # the model's default (changing it reloads the model) and a request value
    # overrides it for one run. Both stay as separate controls, labelled so.
    shared = {o["name"] for o in settings["options"]} & {
        o["name"] for o in settings.get("session_options") or []
    }
    request = with_targets(
        [
            dict(option, label=f"{option['label']} (this run)")
            if option["name"] in shared
            else option
            for option in settings["options"]
        ],
        AUDIOCPP_GROUP,
    )
    for option in request:
        if option.get("purpose") == "data" and settings.get("model"):
            # Data files go through the audio.cpp upload, which checks their type.
            option["upload"] = (
                f"/api/v1/audio-cpp/files?model={quote(settings['model'])}"
                f"&option={quote(option['name'])}"
            )
    session = with_targets(
        [
            dict(
                option,
                label=(
                    f"{option['label']} (model default)"
                    if option["name"] in shared
                    else option["label"]
                ),
                info=(option["info"] + " Reloads the model.").strip(),
            )
            for option in settings.get("session_options") or []
        ],
        "audiocpp_session",
    )
    adapters = []
    from ruinedfooocus.backends.audiocpp import models as audiocpp_models

    for slot in settings.get("adapters") or []:
        part = f"{slot['part']} " if slot["part"] else ""
        folder = audiocpp_models.adapters_folder_label(settings["family_id"])
        # Strength and rank only matter with an adapter chosen (or switching on):
        # shown and sent only then.
        gate = [{"template": "audiocpp_adapters", "key": slot["name"]}]
        if slot.get("switch_root"):
            gate.append(
                {
                    "template": "audiocpp_adapters",
                    "key": audiocpp_models.SWITCHING.format(slot=slot["name"]),
                }
            )
            # Only when the runtime declares it (Fish Drama 3 after v0.9.8).
            adapters.append(
                dict(
                    name=audiocpp_models.SWITCHING.format(slot=slot["name"]),
                    label=f"{part}Switch adapters without reloading".strip(),
                    kind="BOOLEAN",
                    scope="adapter",
                    default=False,
                    choices=[],
                    info=(
                        "Keeps every installed adapter ready and picks one per run, so "
                        "changing it does not reload the model. Reserves room for the "
                        "largest rank on every run, including runs without an adapter."
                    ),
                    advanced=False,
                    required=False,
                    min=None,
                    max=None,
                    step=None,
                    multiline=False,
                )
            )
        adapters.append(
            dict(
                name=slot["name"],
                label=f"{part}Adapter".strip(),
                kind="COMBO",
                scope="adapter",
                default=NO_ADAPTER,
                choices=[NO_ADAPTER, *slot["files"]],
                info=(
                    f"An audio.cpp adapter for this family, from {folder}"
                    + (
                        " (folders with adapter.json and adapter.safetensors). "
                        if slot.get("layout") == "tower"
                        else ". "
                    )
                    + (
                        "With switching on, changing it does not reload the model; "
                        if slot.get("switch_root")
                        else "Changing it reloads the model; "
                    )
                    + "None runs the base model."
                ),
                # With none installed the menu has only None: kept with the advanced
                # options, where its help still says where adapters go.
                advanced=not slot["files"],
                required=False,
                min=None,
                max=None,
                step=None,
                multiline=False,
                adapter=True,
            )
        )
        if slot.get("max_rank"):
            adapters.append(
                dict(
                    name=slot["max_rank"],
                    label=f"{part}Maximum adapter rank".strip(),
                    requires=gate,
                    kind="INT",
                    scope="adapter",
                    default=slot.get("max_rank_default"),
                    choices=[],
                    info=(
                        "The highest rank an adapter may have. When switching, it sets "
                        "the reserved size; left empty, RF uses the largest installed rank."
                    ),
                    advanced=True,
                    required=False,
                    min=slot.get("max_rank_min"),
                    max=slot.get("max_rank_max"),
                    step=1,
                    multiline=False,
                )
            )
        if slot["scale"]:
            adapters.append(
                dict(
                    name=slot["scale"],
                    label=f"{part}Adapter strength".strip(),
                    requires=gate,
                    kind="FLOAT",
                    scope="adapter",
                    default=slot["scale_default"] if slot["scale_default"] is not None else 1.0,
                    choices=[],
                    info="Multiplies the adapter's own scale; 0 turns it off.",
                    advanced=False,
                    required=False,
                    # The spec's own limits: the backend checks the same ones.
                    min=slot["scale_min"] if slot["scale_min"] is not None else 0.0,
                    max=slot["scale_max"],
                    exclusive_min=bool(slot.get("scale_exclusive")),
                    step=0.05,
                    multiline=False,
                    adapter_for=slot["name"],
                )
            )
    return request + with_targets(adapters, "audiocpp_adapters") + session


def _safe(function, *args, default):
    try:
        return function(*args)
    except Exception:  # Unknown file or ComfyUI not ready: nothing to show.
        return default


def template_options(name):
    """[(mode, template id, options)] for the template-run modes of a checkpoint name."""
    found = _safe(comfy_templates.mode_templates, name, default=[]) if name else []
    return [
        (mode, template, options)
        for mode, template in found
        if (options := _safe(comfy_templates.options, template, default=[]))
    ]


def model_modes(name):
    """The modes ComfyUI's templates offer for the model's class."""
    return _safe(comfy_templates.modes, name, default=[]) if name else []


def workflow_choices(name, locale="en"):
    """Dropdown choices: Automatic, then the model's runnable templates by title."""
    from ruinedfooocus.features.generation.template_titles import template_title

    found = _safe(comfy_templates.model_workflows, name, default=[]) if name else []
    choices = [(localize("Automatic", locale), "")]
    for template, title, images in found:
        title = template_title(title, locale)
        if images == 1:
            label = localize("{title}, 1 input image", locale, title=title)
        elif images:
            label = localize("{title}, {count} input images", locale, title=title, count=images)
        else:
            label = title
        choices.append((label, template))
    return choices


def summary(name, locale="en"):
    found = model_modes(name)
    if not found:
        return ""
    return localize(
        "ComfyUI templates for this model: {modes}.",
        locale,
        modes=", ".join(mode_label(mode, locale) for mode in found),
    )


def _same_setting(option, labels):
    """What two templates' options must share to be one control: label, kind,
    default, choices, limits, and the settings they depend on (by label, since
    node ids differ between templates)."""

    def conditions(key):
        return tuple(
            sorted(
                (labels.get(gate["key"], gate["key"]), json.dumps(gate["value"], default=str))
                for gate in option.get(key) or ()
            )
        )

    return (
        option["label"],
        option["kind"],
        bool(option.get("advanced")),
        json.dumps(option.get("default"), default=str),
        json.dumps(list(option.get("choices") or []), default=str),
        option.get("min"),
        option.get("max"),
        option.get("step"),
        conditions("requires"),
        conditions("requires_all"),
    )


def merged(groups):
    """One entry per option across modes: (option, [(template, name), ...], modes).

    Templates of the same model often share an input (Ideogram's magic prompt is in
    both its text-to-image and edit templates); one control then sets it for all.
    Only identical settings are joined: Krea 2's prompt enhance is on by default
    for text to image and off for style reference, so each keeps its own control,
    and so does anything that depends on one of them.
    """
    labels = {
        template: {option["name"]: option["label"] for option in options}
        for _, template, options in groups
    }
    entries = []  # [option, [(template, name)], [modes]]
    by_key = {}
    for mode, template, options in groups:
        for option in options:
            key = _same_setting(option, labels[template])
            index = by_key.get(key)
            if index is not None and template not in {t for t, _ in entries[index][1]}:
                entry = entries[index]
            else:
                entry = [option, [], [], {}]
                by_key[key] = len(entries)
                entries.append(entry)
            entry[1].append((template, option["name"]))
            entry[3][template] = (mode, option)
            if mode and mode not in entry[2]:
                entry[2].append(mode)

    def parents(entry):
        """For each target, the entries its conditions name in that template."""
        found = set()
        for template, (_, option) in entry[3].items():
            for key in ("requires", "requires_all"):
                for gate in option.get(key) or ():
                    for i, other in enumerate(entries):
                        if (template, gate["key"]) in other[1]:
                            found.add((labels[template].get(gate["key"]), i))
        return found

    # A joined setting whose switch was kept apart per template is split too.
    changed = True
    while changed:
        changed = False
        for index, entry in enumerate(list(entries)):
            if len(entry[1]) < 2:
                continue
            seen = {}
            for label, parent in parents(entry):
                seen.setdefault(label, set()).add(parent)
            if all(len(found) == 1 for found in seen.values()):
                continue
            entries.pop(index)
            for template, (mode, option) in reversed(list(entry[3].items())):
                entries.insert(
                    index,
                    [
                        option,
                        [(template, option["name"])],
                        [mode] if mode else [],
                        {template: (mode, option)},
                    ],
                )
            changed = True
            break
    return [(option, targets, modes) for option, targets, modes, _ in entries]


def build_model_template_payload(name, picked="", locale="en"):
    """Structured template-options payload for API and frontend clients."""
    modes = model_modes(name)
    # Each workflow with the number of input images it reads (0: none).
    images = {
        template: count
        for template, _, count in (
            _safe(comfy_templates.model_workflows, name, default=[]) if name else []
        )
    }
    workflows = [
        {"value": value, "label": label, "images": images.get(value, 0)}
        for label, value in workflow_choices(name, locale)
    ]
    if picked:
        options = _safe(comfy_templates.options, picked, default=[])
        groups = [("", picked, options)] if options else []
    else:
        groups = template_options(name)
    entries = merged(groups)
    several = len({mode for mode, _, _ in groups if mode}) > 1
    # A setting kept apart per mode (different defaults or limits) is named by mode.
    label_counts = {}
    for option, _, _ in entries:
        label_counts[option["label"]] = label_counts.get(option["label"], 0) + 1
    rendered_options = []
    for option, targets, entry_modes in entries:
        label = option["label"]
        if label_counts[label] > 1 and entry_modes:
            label = f"{label} ({', '.join(mode_label(mode, locale) for mode in entry_modes)})"
        # RF's own descriptions are in the catalogue; a template author's stays as written.
        info = localize(option["info"], locale) if option.get("info") else None
        if several and entry_modes and len(entry_modes) < len(groups):
            where = ", ".join(mode_label(mode, locale) for mode in entry_modes)
            info = f"{info} · {where}" if info else where
        rendered_options.append(
            {
                "name": option["name"],
                "label": label,
                "kind": option["kind"],
                "default": option["default"],
                "info": info,
                "advanced": bool(option.get("advanced")),
                "min": option.get("min"),
                "max": option.get("max"),
                "step": option.get("step") or (1 if option["kind"] == "INT" else None),
                "choices": list(option.get("choices", [])),
                "choice_labels": option.get("choice_labels"),
                "multiline": bool(option.get("multiline")),
                "targets": [{"template": t_id, "key": k} for t_id, k in targets],
                "modes": list(entry_modes),
                **_requires(option, targets[0][0]),
            }
        )
    return {
        # The workflow these options were built for ("" for Automatic), so a
        # page can tell a response for another selection from its own.
        "picked": picked,
        "modes": list(modes),
        "mode_labels": [mode_label(mode, locale) for mode in modes],
        "summary": summary(name, locale),
        "workflows": workflows,
        "options": rendered_options,
    }
