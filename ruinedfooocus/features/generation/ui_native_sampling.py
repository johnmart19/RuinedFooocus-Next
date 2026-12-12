"""Contextual parameters for native still-image schedules and dual-model guidance."""

import gradio as gr

from ruinedfooocus.core.translation_manager import translate_ui as t
from ruinedfooocus.features.generation.native_sampling import (
    plan_from_recipe,
    negative_model_choices,
)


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

    initial = plan(base_model.value)
    parameters = dict(initial.parameters) if initial is not None else {}
    defaults = shared.settings.default_settings
    available = choices(base_model.value, initial)
    saved_negative = defaults.get("native_negative_model")
    if saved_negative not in {value for _, value in available}:
        saved_negative = None
    with gr.Accordion(t("Native sampling"), open=False, visible=initial is not None) as panel:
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
        selected = plan(name)
        parameters = dict(selected.parameters) if selected is not None else {}
        available = choices(name, selected)
        if negative_name not in {value for _, value in available}:
            negative_name = None
        return [
            gr.update(visible=selected is not None),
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
    # Ideogram 4.6 samples with BasicGuider and no negative pass, so a pasted
    # negative prompt (and a style's negative part) is silently unused; say so there.
    names = shared.state.get("ctrls_name", []) if hasattr(shared, "state") else []
    negative_prompt = (
        shared.state["ctrls_obj"][names.index("negative")] if "negative" in names else None
    )

    def negative_note(name):
        selected = plan(name)
        if selected is not None and selected.guider == "BasicGuider":
            return t(
                "This model does not use a negative prompt. Describe what you want in the prompt instead."
            )
        return ""

    if negative_prompt is not None:
        negative_prompt.info = negative_note(base_model.value) or None
        gr.on(
            triggers=[base_model.change]
            + ([model_refresh.change] if model_refresh is not None else []),
            # An empty string clears the note; None would mean no change.
            fn=lambda name: gr.update(info=negative_note(name)),
            inputs=[base_model],
            outputs=[negative_prompt],
            trigger_mode="always_last",
            queue=False,
            show_progress="hidden",
            api_visibility="undocumented",
        )
    # Separate from the panel's context event so its inputs and outputs keep their order.
    gr.on(
        triggers=[base_model.change]
        + ([model_refresh.change] if model_refresh is not None else []),
        fn=lambda name: gr.update(visible=getattr(plan(name), "family", None) == "Ideogram46"),
        inputs=[base_model],
        outputs=[snapback_group],
        trigger_mode="always_last",
        show_progress="hidden",
        show_progress_on=[],
        api_visibility="undocumented",
    )
    return panel
