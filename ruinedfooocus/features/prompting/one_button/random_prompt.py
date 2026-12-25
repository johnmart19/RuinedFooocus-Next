"""A One Button prompt from a preset and the options changed on top of it."""

from .one_button_presets import OneButtonPresets

# Request option -> the name a saved preset uses for it.
PRESET_KEYS = {
    "insanity_level": "insanitylevel",
    "subject_type": "subject",
    "artist": "artist",
    "image_type": "imagetype",
    "image_mode_chance": "imagemodechance",
    "gender": "chosengender",
    "subtype_object": "chosensubjectsubtypeobject",
    "subtype_humanoid": "chosensubjectsubtypehumanoid",
    "subtype_concept": "chosensubjectsubtypeconcept",
    "given_subject": "givensubject",
    "smart_subject": "smartsubject",
    "given_outfit": "givenoutfit",
    "given_type_of_image": "giventypeofimage",
    "prefix": "prefixprompt",
    "suffix": "suffixprompt",
    "antistring": "antistring",
}


def preset_values(options):
    """The chosen preset's values with the changed options on top."""
    values = dict(OneButtonPresets().get_obp_preset(options.get("preset") or "Standard"))
    for option, key in PRESET_KEYS.items():
        if options.get(option) is not None:
            values[key] = options[option]
    return values


def random_prompt(options, checkpoint=None):
    """One random prompt in the format the checkpoint reads."""
    import ruinedfooocus.app.state as shared

    from .build_dynamic_prompt import build_dynamic_prompt
    from .prompt_formats import AUTO, engine_mode, finalize, format_for
    from .wording import typed_pieces

    name = options.get("preset") or "Standard"
    # A named preset applies its own values inside the generator; a changed option
    # therefore builds as Custom on top of the preset's values.
    changed = any(options.get(option) is not None for option in PRESET_KEYS)
    value = preset_values(options).get
    fmt = format_for(options.get("model_type") or AUTO, checkpoint)
    enhance = options.get("prompt_enhance") or shared.settings.default_settings.get(
        "OBP_promptenhance", "none"
    )
    subject = (options.get("subject") or "").strip() or None
    prompt = build_dynamic_prompt(
        insanitylevel=value("insanitylevel"),
        forcesubject=value("subject"),
        artists=value("artist"),
        imagetype=value("imagetype"),
        antivalues=value("antistring"),
        prefixprompt=value("prefixprompt"),
        suffixprompt=value("suffixprompt"),
        givensubject=value("givensubject"),
        smartsubject=value("smartsubject"),
        giventypeofimage=value("giventypeofimage"),
        imagemodechance=value("imagemodechance"),
        gender=value("chosengender"),
        subtypeobject=value("chosensubjectsubtypeobject"),
        subtypehumanoid=value("chosensubjectsubtypehumanoid"),
        subtypeconcept=value("chosensubjectsubtypeconcept"),
        advancedprompting=False,
        overrideoutfit=value("givenoutfit"),
        base_model=engine_mode(fmt),
        OBP_preset=OneButtonPresets.CUSTOM_OBP if changed else name,
        prompt_enhancer=enhance,
        subject_override=subject,
    )
    return finalize(prompt, fmt, typed_pieces(subject or value("givensubject") or ""))
