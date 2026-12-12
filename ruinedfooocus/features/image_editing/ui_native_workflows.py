"""Contextual controls for native multi-stage and source-image workflows."""

import gradio as gr
from ruinedfooocus.features.generation.sdxl_refiner import FIELDS as REFINER_FIELDS
from ruinedfooocus.features.generation.bernini_image import FIELDS as BERNINI_FIELDS

from ruinedfooocus.core.translation_manager import localize, request_locale
from ruinedfooocus.core.translation_manager import translate_ui as t


FIELDS = (
    "model_recipe_path",
    "clip_layer_source",
    "model_recipe_sha256",
    "model_recipe_overrides",
    *REFINER_FIELDS,
    *BERNINI_FIELDS,
)


def local_choices(names, current):
    choices = list(names)
    if current and current not in choices:
        choices.append(
            (localize("Saved: {name} · Unavailable", request_locale(), name=current), current)
        )
    return choices


def create_ui(base_model, *, preset_selection=None, main_model=None, model_refresh=None):
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.image_editing.ui_guidance import family_for_checkpoint
    from ruinedfooocus.features.image_editing.image_guidance import effective_preset_checkpoint
    from ruinedfooocus.features.models.yaml_recipes import FAMILIES, discover_local_recipes

    defaults = shared.settings.default_settings
    family = family_for_checkpoint(base_model.value)
    controls = {}

    recipe_choices = discover_local_recipes(shared.path_manager)
    saved_recipe = (defaults.get("model_recipe_path") or "") if family in FAMILIES else ""
    if saved_recipe and saved_recipe not in {value for _, value in recipe_choices}:
        recipe_choices.append((t("Saved recipe · Unavailable"), saved_recipe))
    with gr.Accordion(
        t("Local checkpoint recipe"),
        open=False,
        visible=family in FAMILIES,
    ) as recipe:
        controls["model_recipe_path"] = gr.Dropdown(
            label=t("YAML recipe"),
            choices=[(t("None"), "")] + recipe_choices,
            value=saved_recipe,
            info=t(
                "Optional prediction and CLIP-layer settings for an ordinary Stable Diffusion checkpoint."
                " To accept an edited file, choose None and select it again."
            ),
        )
        controls["clip_layer_source"] = gr.Dropdown(
            label=t("CLIP layer settings"),
            choices=[(t("Current clip skip"), "request"), (t("Selected recipe"), "recipe")],
            value=defaults.get("clip_layer_source", "request") if saved_recipe else "request",
            interactive=bool(saved_recipe),
            info=t("Editing Clip skip or choosing a PNG preset restores Current clip skip."),
        )
        refresh_recipes = gr.Button(t("Refresh local recipes"), size="sm")
    controls["model_recipe_sha256"] = gr.State(
        defaults.get("model_recipe_sha256") if saved_recipe else None
    )
    controls["model_recipe_overrides"] = gr.State(
        defaults.get("model_recipe_overrides") if saved_recipe else None
    )

    from ruinedfooocus.features.generation.ui_sdxl_refiner import create_ui as create_refiner_ui

    controls.update(
        create_refiner_ui(
            base_model,
            preset_selection=preset_selection,
            main_model=main_model,
            model_refresh=model_refresh,
        )
    )
    from ruinedfooocus.features.generation.ui_bernini_image import create_ui as create_bernini_ui

    controls.update(
        create_bernini_ui(
            base_model,
            preset_selection=preset_selection,
            main_model=main_model,
            model_refresh=model_refresh,
        )
    )
    for key, component in controls.items():
        shared.add_ctrl(key, component)

    identity = [controls["model_recipe_sha256"], controls["model_recipe_overrides"]]
    controls["model_recipe_path"].input(
        lambda: (None, None),
        outputs=identity,
        queue=False,
        show_progress="hidden",
        api_visibility="undocumented",
    )
    controls["model_recipe_path"].change(
        lambda path: gr.update(interactive=bool(path), **({} if path else {"value": "request"})),
        inputs=controls["model_recipe_path"],
        outputs=controls["clip_layer_source"],
        show_progress="hidden",
        api_visibility="undocumented",
    )

    def refresh_recipe_choices(current):
        choices = [(t("None"), "")] + discover_local_recipes(shared.path_manager)
        if current and current not in {value for _, value in choices}:
            choices.append((t("Selected recipe · Unavailable"), current))
        return gr.update(choices=choices, value=current), gr.skip(), gr.skip(), gr.skip()

    refresh_recipes.click(
        refresh_recipe_choices,
        inputs=controls["model_recipe_path"],
        outputs=[controls["model_recipe_path"], *identity, controls["clip_layer_source"]],
        show_progress="hidden",
        api_visibility="undocumented",
    )
    clip_skip = shared.get_ctrl("clip_skip")
    if clip_skip is not None:
        clip_skip.input(
            lambda: "request",
            outputs=controls["clip_layer_source"],
            queue=False,
            show_progress="hidden",
            api_visibility="undocumented",
        )
    if preset_selection is not None:
        preset_selection.change(
            lambda preset: "request" if preset else gr.skip(),
            inputs=preset_selection,
            outputs=controls["clip_layer_source"],
            queue=False,
            show_progress="hidden",
            api_visibility="undocumented",
        )

    model = main_model if main_model is not None else base_model

    def context(name, preset=None):
        checkpoint = (
            effective_preset_checkpoint(
                name, preset, shared.settings.default_settings.get("preset_mode", 7)
            )
            if preset_selection is not None
            else name
        )
        if checkpoint is None:
            return [gr.update() for _ in range(5)]
        family = family_for_checkpoint(checkpoint)
        return [gr.update(visible=family in FAMILIES)] + (
            [gr.skip()] * 4 if family in FAMILIES else ["", "request", None, None]
        )

    gr.on(
        triggers=[model.change]
        + ([preset_selection.change] if preset_selection is not None else [])
        + ([model_refresh.change] if model_refresh is not None else []),
        fn=context,
        inputs=[model, preset_selection] if preset_selection is not None else [model],
        outputs=[
            recipe,
            controls["model_recipe_path"],
            controls["clip_layer_source"],
            *identity,
        ],
        trigger_mode="always_last",
        show_progress="hidden",
        show_progress_on=[],
        api_visibility="undocumented",
    )
    return controls
