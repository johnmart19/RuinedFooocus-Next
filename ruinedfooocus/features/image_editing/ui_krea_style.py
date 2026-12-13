"""Krea 2 style reference controls, shown for Krea 2 edits."""

import gradio as gr

from ruinedfooocus.core.translation_manager import translate_ui as t


def create_ui(base_model, selection, tool_type, model_refresh, kind_for):
    from ruinedfooocus.app import state as shared
    from ruinedfooocus.features.image_editing.krea_style import DEFAULT_LORA
    from ruinedfooocus.features.image_editing.ui_guidance import family_for_checkpoint

    def active(name, tool, kind):
        return family_for_checkpoint(name) == "Krea2" and kind_for(tool, kind) == "edit"

    shown = active(base_model.value, selection.value, tool_type.value)
    saved = shared.settings.default_settings
    style_name = saved.get("krea_style_lora") or DEFAULT_LORA
    get_names = getattr(getattr(shared, "models", None), "get_names", lambda _category: ())
    with gr.Group(visible=shown) as panel:
        style_lora = gr.Dropdown(
            label=t("Krea2 style LoRA"),
            choices=sorted(set((DEFAULT_LORA, style_name, *(get_names("loras") if shown else ())))),
            value=style_name,
            allow_custom_value=True,
            info=t(
                "Required model-only style adapter. Missing registered files are prepared on Run."
            ),
        )
        strength = gr.Slider(
            label=t("Krea2 style strength"),
            minimum=-10,
            maximum=10,
            step=0.05,
            value=saved.get("krea_style_strength", 1.0),
        )
    shared.add_ctrl("krea_style_lora", style_lora)
    shared.add_ctrl("krea_style_strength", strength)
    gr.on(
        triggers=[base_model.change, selection.change, tool_type.change]
        + ([model_refresh.change] if model_refresh is not None else []),
        fn=lambda name, tool, kind: gr.update(visible=active(name, tool, kind)),
        inputs=[base_model, selection, tool_type],
        outputs=panel,
        trigger_mode="always_last",
        show_progress="hidden",
        api_visibility="undocumented",
    )
