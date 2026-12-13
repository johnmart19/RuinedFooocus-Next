"""Create's "Model options": what ComfyUI's templates offer for the selected model.

The panel lists the modes ComfyUI's official templates provide for the model's
class (text to image, edit, inpaint, ControlNet, upscale, ...) and, for each mode RF
runs through a template, that template's own inputs (`comfy_templates.options`):
every input the template author promoted, labelled and typed by the template and
ComfyUI's node schema (turbo mode, magic prompt, prompt refinement, LoRA strength,
...). A new model's modes and options appear without RF code. Choices travel with
the request as ``comfy_template_options``, kept per template so each mode applies
its own.

**Workflow** lists every official template RF can run for the model's class
(``comfy_templates.model_workflows``): Automatic picks one from the request, any
other runs that template with the source and reference images in order. New
ComfyUI templates appear after a ComfyUI update without RF changes.
"""

import gradio as gr

from ruinedfooocus.core.translation_manager import localize, request_locale
from ruinedfooocus.core.translation_manager import translate_ui as t
from ruinedfooocus.features.generation import comfy_templates

KEY = comfy_templates.OPTIONS_KEY


def mode_label(mode, locale):
    """A ComfyUI mode tag as shown in the browser's language."""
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
    }
    return labels.get(mode, mode)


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


def workflow_choices(name, locale):
    """Dropdown choices: Automatic, then the model's runnable templates by title."""
    found = _safe(comfy_templates.model_workflows, name, default=[]) if name else []
    choices = [(localize("Automatic", locale), "")]
    for template, title, images in found:
        label = (
            localize("{title}, {count} input images", locale, title=title, count=images)
            if images
            else title
        )
        choices.append((label, template))
    return choices


def summary(name, locale):
    found = model_modes(name)
    if not found:
        return ""
    return localize(
        "ComfyUI templates for this model: {modes}.",
        locale,
        modes=", ".join(mode_label(mode, locale) for mode in found),
    )


def component(option, value):
    """The Gradio control for one template option."""
    common = dict(label=option["label"], info=option.get("info") or None)
    kind = option["kind"]
    if kind == "BOOLEAN":
        return gr.Checkbox(value=bool(value), **common)
    if kind in ("INT", "FLOAT"):
        return gr.Number(
            value=value,
            minimum=option.get("min"),
            maximum=option.get("max"),
            step=option.get("step") or (1 if kind == "INT" else None),
            precision=0 if kind == "INT" else None,
            **common,
        )
    if kind == "COMBO":
        return gr.Dropdown(choices=list(option.get("choices", [])), value=value, **common)
    return gr.Textbox(value=value, lines=3 if option.get("multiline") else 1, **common)


def _bind(control, chosen, targets):
    """Store a control's value for every (template, input name) it stands for."""
    control.change(
        lambda new, current, targets=tuple(targets): _store_all(current, targets, new),
        inputs=[control, chosen],
        outputs=chosen,
        queue=False,
        show_progress="hidden",
        api_visibility="undocumented",
    )


def merged(groups):
    """One entry per option across modes: (option, [(template, name), ...], modes).

    Templates of the same model often share an input (Ideogram's magic prompt is in
    both its text-to-image and edit templates); one control then sets it for all.
    """
    entries = {}
    for mode, template, options in groups:
        for option in options:
            key = (option["label"], option["kind"], bool(option.get("advanced")))
            entry = entries.setdefault(key, (option, [], []))
            entry[1].append((template, option["name"]))
            if mode and mode not in entry[2]:
                entry[2].append(mode)
    return list(entries.values())


def _store_all(current, targets, new):
    current = dict(current or {})
    for template, key in targets:
        current[template] = {**(current.get(template) or {}), key: new}
    return current


def create_ui(model, model_refresh=None):
    from ruinedfooocus.app import state as shared

    chosen = gr.State({})
    shared.add_ctrl(KEY, chosen)
    visible = bool(model_modes(model.value))
    with gr.Accordion(
        t("Model options"),
        open=visible,
        visible=visible,
        elem_id="generation-template-options",
    ) as panel:
        workflow = gr.Dropdown(
            label=t("Workflow"),
            choices=workflow_choices(model.value, None),
            value="",
            info=t(
                "Automatic picks ComfyUI's template from the request. Another choice runs that template, with the Image tools source and references as its input images."
            ),
            elem_id="generation-template-workflow",
        )
        shared.add_ctrl(comfy_templates.WORKFLOW_KEY, workflow)

        # Re-rendered on page load, model and workflow change; a new model starts
        # from its templates' defaults (``changed`` clears the previous choices).
        @gr.render(inputs=[model, workflow])
        def render(name, picked):
            locale = request_locale()
            gr.Markdown(summary(name, locale))
            if picked:
                options = _safe(comfy_templates.options, picked, default=[])
                groups = [("", picked, options)] if options else []
            else:
                groups = template_options(name)
            entries = merged(groups)
            several = len({mode for mode, _, _ in groups if mode}) > 1

            def show(option, targets, modes):
                info = option.get("info")
                if several and modes and len(modes) < len(groups):
                    # Name the modes when an option applies to only some of them.
                    where = ", ".join(mode_label(mode, locale) for mode in modes)
                    info = f"{info} · {where}" if info else where
                control = component({**option, "info": info}, option["default"])
                _bind(control, chosen, targets)

            for option, targets, modes in entries:
                if not option.get("advanced"):
                    show(option, targets, modes)
            advanced = [entry for entry in entries if entry[0].get("advanced")]
            if advanced:
                with gr.Accordion(t("Advanced"), open=False):
                    for option, targets, modes in advanced:
                        show(option, targets, modes)

    def changed(name):
        shown = bool(model_modes(name))
        # A new model starts from Automatic and its templates' own defaults.
        return (
            gr.update(visible=shown, open=shown),
            {},
            gr.update(choices=workflow_choices(name, request_locale()), value=""),
        )

    gr.on(
        triggers=[model.change] + ([model_refresh.change] if model_refresh is not None else []),
        fn=changed,
        inputs=model,
        outputs=[panel, chosen, workflow],
        trigger_mode="always_last",
        show_progress="hidden",
        show_progress_on=[],
        api_visibility="undocumented",
    )
    return panel, chosen
