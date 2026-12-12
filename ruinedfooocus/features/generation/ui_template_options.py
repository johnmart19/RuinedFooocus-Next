"""Create's "Model options": the selected model's own ComfyUI template inputs.

The panel is built from the official template ComfyUI runs for the selected file
(`comfy_templates.options`): every input the template author promoted, labelled and
typed by the template and ComfyUI's node schema (turbo mode, magic prompt, prompt
enhancement, LoRA strength, ...). A new model's options appear without RF code.
Choices travel with the request as ``comfy_template_options``.
"""

import gradio as gr

from ruinedfooocus.core.translation_manager import translate_ui as t
from ruinedfooocus.features.generation import comfy_templates

KEY = comfy_templates.OPTIONS_KEY


def template_options(name):
    """(template id, options) for a checkpoint name; (None, []) without a template."""
    try:
        template = comfy_templates.template_for(name) if name else None
    except Exception:  # Unknown file or ComfyUI not ready: no panel.
        template = None
    return template, comfy_templates.options(template) if template else []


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


def create_ui(model, model_refresh=None):
    from ruinedfooocus.app import state as shared

    chosen = gr.State({})
    shared.add_ctrl(KEY, chosen)
    template, initial = template_options(model.value)
    with gr.Accordion(
        t("Model options"),
        open=bool(initial),
        visible=bool(initial),
        elem_id="generation-template-options",
    ) as panel:
        gr.Markdown(
            t(
                "Options of the official ComfyUI template that runs this model. "
                "They apply when Create runs the template."
            )
        )

        # Re-rendered on page load and model change; a new model starts from its
        # template's defaults (``changed`` clears the previous choices).
        @gr.render(inputs=[model])
        def render(name):
            _, options = template_options(name)
            for option in options:
                control = component(option, option["default"])
                control.change(
                    lambda new, current, key=option["name"]: {**(current or {}), key: new},
                    inputs=[control, chosen],
                    outputs=chosen,
                    queue=False,
                    show_progress="hidden",
                    api_visibility="undocumented",
                )

    def changed(name):
        _, options = template_options(name)
        # A new model starts from its template's own defaults.
        return gr.update(visible=bool(options), open=bool(options)), {}

    gr.on(
        triggers=[model.change] + ([model_refresh.change] if model_refresh is not None else []),
        fn=changed,
        inputs=model,
        outputs=[panel, chosen],
        trigger_mode="always_last",
        show_progress="hidden",
        show_progress_on=[],
        api_visibility="undocumented",
    )
    return panel, chosen
