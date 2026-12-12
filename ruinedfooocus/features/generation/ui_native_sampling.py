"""Contextual parameters for native still-image schedules and dual-model guidance."""

import gradio as gr

from ruinedfooocus.core.translation_manager import translate_ui as t
from ruinedfooocus.features.generation.native_sampling import (
    plan_from_recipe,
    negative_model_choices,
)


def is_ideogram46(selected):
    return selected is not None and selected.family == "Ideogram46"


def panel_label(selected):
    # Ideogram 4.6's own options get a plain name and open where they are shown.
    return t("Ideogram 4.6 options") if is_ideogram46(selected) else t("Native sampling")


def create_ui(base_model, model_refresh=None):
    from ruinedfooocus.app import state as shared

    def plan(name):
        return plan_from_recipe(
            shared.performance_settings.model_recommendations.family_details(name)
        )

    def choices(name, selected):
        return (
            [(t("Automatic"), None)]
            + [(value, value) for value in negative_model_choices(shared.models, name)]
            if selected is not None and selected.guider == "DualModelGuider"
            else [(t("Automatic"), None)]
        )

    def runs_template(name):
        # The model's own ComfyUI template carries these options (Model options).
        from ruinedfooocus.features.generation.comfy_templates import template_roles

        return template_roles(name) is not None

    initial = None if runs_template(base_model.value) else plan(base_model.value)
    parameters = dict(initial.parameters) if initial is not None else {}
    defaults = shared.settings.default_settings
    available = choices(base_model.value, initial)
    saved_negative = defaults.get("native_negative_model")
    if saved_negative not in {value for _, value in available}:
        saved_negative = None
    with gr.Accordion(
        panel_label(initial),
        open=is_ideogram46(initial),
        visible=initial is not None,
        elem_id="generation-native-sampling",
    ) as panel:
        negative = gr.Dropdown(
            label=t("Unconditional checkpoint"),
            choices=available,
            value=saved_negative,
            visible=initial is not None and initial.guider == "DualModelGuider",
        )
        magic = gr.Checkbox(
            label=t("Magic prompt"),
            info=t(
                "Ideogram 4.6 rewrites your prompt into its detailed caption first. Turn off to use your exact words."
            ),
            value=bool(defaults.get("ideogram_magic_prompt", False))
            and initial is not None
            and initial.family == "Ideogram46",
            visible=initial is not None and initial.family == "Ideogram46",
        )
        from ruinedfooocus.features.generation import ideogram_magic_prompt as ideogram

        is_46 = initial is not None and initial.family == "Ideogram46"
        with gr.Group(visible=is_46) as snapback_group:
            snapback_controls = [
                gr.Checkbox(
                    label=t("Snapback"),
                    info=t(
                        "When editing with Ideogram 4.6, keep the original pixels wherever the edit changed little."
                    ),
                    value=defaults.get(ideogram.SNAPBACK_ENABLED, True) is not False,
                )
            ]
            for key, label, info, (_, native, low, high) in zip(
                (field[0] for field in ideogram.SNAPBACK_FIELDS),
                (t("Snapback change threshold"), t("Snapback blur"), t("Snapback feather")),
                (
                    t(
                        "Pixels whose blurred colour moved less than this (0-255) keep the original."
                    ),
                    t("Blur applied to the difference before the threshold."),
                    t("Width in pixels of the blend between kept and edited areas."),
                ),
                ideogram.SNAPBACK_FIELDS,
                strict=True,
            ):
                snapback_controls.append(
                    gr.Number(
                        label=label,
                        info=info,
                        value=defaults.get(key, ideogram.SNAPBACK_DEFAULTS[native]),
                        minimum=low,
                        maximum=high,
                    )
                )
            snapback_controls.append(
                gr.Checkbox(
                    label=t("Snapback shade matching"),
                    info=t("Match the edited area's shading to its surroundings."),
                    value=defaults.get(ideogram.SNAPBACK_SHADE, True) is not False,
                )
            )
        gr.Markdown(t("Leave schedule parameters empty to use the model's defaults."))
        controls = []
        for key, label, minimum, maximum in (
            ("alpha", t("Schedule alpha"), 0.01, 50),
            ("beta", t("Schedule beta"), 0.01, 50),
            ("mu", t("Schedule mean"), -10, 10),
            ("std", t("Schedule standard deviation"), 0.1, 5),
        ):
            control = gr.Number(
                label=label,
                value=defaults.get("native_schedule_" + key) if key in parameters else None,
                minimum=minimum,
                maximum=maximum,
                visible=key in parameters,
            )
            shared.add_ctrl("native_schedule_" + key, control)
            controls.append(control)
    shared.add_ctrl("native_negative_model", negative)
    shared.add_ctrl("ideogram_magic_prompt", magic)
    for key, control in zip(
        (
            ideogram.SNAPBACK_ENABLED,
            *(field[0] for field in ideogram.SNAPBACK_FIELDS),
            ideogram.SNAPBACK_SHADE,
        ),
        snapback_controls,
        strict=True,
    ):
        shared.add_ctrl(key, control)
    previous = gr.State(base_model.value)

    def context(name, previous_name, negative_name, *values):
        *values, magic_value = values
        selected = None if runs_template(name) else plan(name)
        parameters = dict(selected.parameters) if selected is not None else {}
        available = choices(name, selected)
        if negative_name not in {value for _, value in available}:
            negative_name = None
        return [
            gr.update(
                visible=selected is not None,
                label=panel_label(selected),
                open=is_ideogram46(selected),
            ),
            gr.update(
                visible=selected is not None and selected.guider == "DualModelGuider",
                choices=available,
                value=negative_name,
            ),
            *[
                gr.update(visible=key in parameters, value=value if key in parameters else None)
                for key, value in zip(("alpha", "beta", "mu", "std"), values, strict=False)
            ],
            name,
            gr.update(
                visible=selected is not None and selected.family == "Ideogram46",
                value=bool(magic_value)
                and selected is not None
                and selected.family == "Ideogram46",
            ),
        ]

    gr.on(
        triggers=[base_model.change]
        + ([model_refresh.change] if model_refresh is not None else []),
        fn=context,
        inputs=[base_model, previous, negative, *controls, magic],
        outputs=[panel, negative, *controls, previous, magic],
        trigger_mode="always_last",
        show_progress="hidden",
        show_progress_on=[],
        api_visibility="undocumented",
    )
    # Recipes that sample with BasicGuider (Ideogram 4.6 and others) have no negative
    # pass: a negative prompt or a style's negative part would be silently unused, so
    # hide the box and its auto option and title the section by what remains.
    names = shared.state.get("ctrls_name", []) if hasattr(shared, "state") else []

    def control(key):
        return shared.state["ctrls_obj"][names.index(key)] if key in names else None

    negative_prompt, auto_negative = control("negative"), control("auto_negative")
    section = getattr(negative_prompt, "parent", None)
    while section is not None and not isinstance(section, gr.Accordion):
        section = getattr(section, "parent", None)

    def uses_negative(name):
        from ruinedfooocus.features.generation.comfy_templates import template_roles

        taken = template_roles(name)
        if taken is not None:
            return "negative" in taken
        selected = plan(name)
        return selected is None or selected.guider != "BasicGuider"

    negative_outputs = [item for item in (negative_prompt, auto_negative) if item is not None]
    if negative_outputs:
        shown = uses_negative(base_model.value)
        for item in negative_outputs:
            item.visible = shown
        if section is not None:
            section.label = t("Negative prompt and seed") if shown else t("Seed")

        def negative_visibility(name):
            shown = uses_negative(name)
            updates = [gr.update(visible=shown) for _ in negative_outputs]
            if section is not None:
                updates.append(
                    gr.update(label=t("Negative prompt and seed") if shown else t("Seed"))
                )
            return updates

        gr.on(
            triggers=[base_model.change]
            + ([model_refresh.change] if model_refresh is not None else []),
            fn=negative_visibility,
            inputs=[base_model],
            outputs=negative_outputs + ([section] if section is not None else []),
            trigger_mode="always_last",
            queue=False,
            show_progress="hidden",
            api_visibility="undocumented",
        )
    # Separate from the panel's context event so its inputs and outputs keep their order.
    gr.on(
        triggers=[base_model.change]
        + ([model_refresh.change] if model_refresh is not None else []),
        fn=lambda name: gr.update(
            visible=not runs_template(name) and getattr(plan(name), "family", None) == "Ideogram46"
        ),
        inputs=[base_model],
        outputs=[snapback_group],
        trigger_mode="always_last",
        show_progress="hidden",
        show_progress_on=[],
        api_visibility="undocumented",
    )
    return panel
