import re
import random

from ruinedfooocus.features.prompting.sdxl_styles import (
    apply_style,
    load_styles,
)
from ruinedfooocus.features.prompting.one_button.build_dynamic_prompt import (
    build_dynamic_negative,
    build_dynamic_prompt,
)
from ruinedfooocus.app.state import path_manager


def process_metadata(gen_data):
    if gen_data.get("_metadata_prompt"):
        return gen_data
    from ruinedfooocus.features.gallery.image_metadata import read_metadata

    if read_metadata(gen_data.get("prompt")) is None:
        return gen_data
    from ruinedfooocus.app.state import models
    from ruinedfooocus.features.generation.request_metadata import capture_sampling_replay

    gen_data.update(capture_sampling_replay(gen_data, models, _literal_boundary=False))
    return gen_data


def get_promptlist(gen_data):
    from ruinedfooocus.features.gallery.image_metadata import read_metadata
    from ruinedfooocus.features.prompting.prompt_batches import split_prompt_batch

    if gen_data.get("_metadata_prompt") or read_metadata(gen_data["prompt"]) is not None:
        return [gen_data["prompt"]]
    return split_prompt_batch(gen_data["prompt"])


def without_separator(before, after):
    """The text around an empty wildcard choice without its comma and doubled space."""
    if not before.strip() or before.rstrip().endswith(","):
        after = after.lstrip(" \t,")
    elif before.endswith(" "):
        after = after.lstrip(" \t")
    if not after.strip() or after[:1] in "\r\n":
        before = before.rstrip(" \t,")
    return before, after


def process_wildcards(wildcard_text, directory=None, *, _stack=()):
    from ruinedfooocus.features.prompting.wildcards import wildcard_files, wildcard_choices

    if directory is None:
        directory = path_manager.paths.get("path_wildcards")
    placeholders = re.findall(r"__([\w-]+?(?::(?:(?!__).)+?)?)__", wildcard_text)
    if not placeholders:
        return wildcard_text
    for placeholder in placeholders:
        if placeholder in _stack:
            raise ValueError("Recursive wildcard: " + " -> ".join((*_stack, placeholder)))

    placeholder_choices = {}  # Store random choices for each placeholder
    files = wildcard_files(directory)

    for placeholder in placeholders:
        # One Button Prompt wildcards are expanded separately below.
        if placeholder.startswith("onebutton"):
            continue

        if placeholder not in placeholder_choices:
            file_path = files.get(placeholder)
            if file_path is not None:
                words = wildcard_choices(file_path)
                if not words:
                    raise ValueError(f"Wildcard file has no choices: {file_path}")
                placeholder_choices[placeholder] = words
            else:
                # Left as written in the prompt; the log names it so a typo is found.
                print(
                    f"Unknown wildcard __{placeholder}__: no {placeholder}.txt in the wildcard folders."
                )
                placeholder_choices[placeholder] = None

    for placeholder in placeholders:
        random_choice = ""

        # Some one button prompt specials
        if placeholder.startswith("onebutton"):
            subjectoverride = ""
            placeholdersplit = placeholder.split(":", 1)
            if len(placeholdersplit) > 1:
                subjectoverride = placeholdersplit[1]

            if placeholder.startswith("onebuttonprompt"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    givensubject=subjectoverride,
                    advancedprompting=False,
                    base_model="SDXL",
                )
            elif placeholder.startswith("onebuttonsubject"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    advancedprompting=False,
                    base_model="SDXL",
                )
            elif placeholder.startswith("onebuttonhumanoid"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    forcesubject="human - all",
                    advancedprompting=False,
                    base_model="SDXL",
                )
            elif placeholder.startswith("onebuttonmale"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    forcesubject="human - all",
                    gender="male",
                    advancedprompting=False,
                    base_model="SDXL",
                )
            elif placeholder.startswith("onebuttonfemale"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    forcesubject="human - all",
                    gender="female",
                    advancedprompting=False,
                    base_model="SDXL",
                )
            elif placeholder.startswith("onebuttonanimal"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    forcesubject="animal - all",
                    advancedprompting=False,
                    base_model="SDXL",
                )
            elif placeholder.startswith("onebuttonobject"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    forcesubject="object",
                    advancedprompting=False,
                    base_model="SDXL",
                )
            elif placeholder.startswith("onebuttonlandscape"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    forcesubject="landscape - all",
                    advancedprompting=False,
                    base_model="SDXL",
                )
            elif placeholder.startswith("onebuttonconcept"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    forcesubject="concept - all",
                    advancedprompting=False,
                    base_model="SDXL",
                )
            elif placeholder.startswith("onebuttonartist"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    onlyartists=True,
                    artists=subjectoverride or "all",
                    advancedprompting=False,
                    base_model="SDXL",
                )
            elif placeholder.startswith("onebutton1girl"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    forcesubject="human - all",
                    gender="female",
                    advancedprompting=False,
                    base_model="Anime Model",
                )
            elif placeholder.startswith("onebutton1boy"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    forcesubject="human - all",
                    gender="male",
                    advancedprompting=False,
                    base_model="Anime Model",
                )
            elif placeholder.startswith("onebuttonfurry"):
                random_choice = build_dynamic_prompt(
                    insanitylevel=5,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    forcesubject="animal - all",
                    advancedprompting=False,
                    base_model="Anime Model",
                )
            # failover
            else:
                random_choice = build_dynamic_prompt(
                    insanitylevel=3,
                    imagetype="subject only mode",
                    givensubject=subjectoverride,
                    advancedprompting=False,
                    base_model="SDXL",
                )

        # Regular wildcards
        else:
            if placeholder_choices[placeholder] is None:
                continue
            random_choice = random.choice(placeholder_choices[placeholder])

        if "__" in random_choice:
            random_choice = process_wildcards(
                random_choice, directory, _stack=(*_stack, placeholder)
            )
        before, _, after = wildcard_text.partition(f"__{placeholder}__")
        if not random_choice:
            before, after = without_separator(before, after)
        wildcard_text = before + random_choice + after

    return wildcard_text


def lora_trigger_words(gen_data, prompt):
    """The words the chosen and typed LoRAs need that the prompt lacks, and the clothes it
    replaces, for the negative prompt (lora_notes.py)."""
    import ruinedfooocus.app.state as shared
    from ruinedfooocus.features.models.lora_names import merge_loras
    from ruinedfooocus.features.models.lora_notes import (
        automatic_words,
        maker_words,
        replaced_clothes,
    )
    from ruinedfooocus.features.models.selection import clean_trigger_words

    chosen = [{"name": row[1].split(" - ", 1)[-1]} for row in gen_data.get("loras") or ()]
    typed, prompt, _ = parse_loras(prompt, "")
    loras = merge_loras(chosen, typed, shared.models.get_names("loras") if typed else [])
    missing, replaced, places = [], [], gen_data.get("lora_places") or {}
    for lora in loras:
        path = shared.models.get_file("loras", lora["name"])
        info = shared.models.get_models_by_path("loras", path, fetch=False) if path else None
        groups = clean_trigger_words((info or {}).get("trainedWords"))
        looks, outfit = maker_words(shared.models, lora["name"], groups) if path else ([], "")
        free = lora["name"] in (gen_data.get("lora_own_clothes") or ())
        if place := places.get(lora["name"]):
            # A character with its own part of the picture has its own text.
            own = place["prompt"]
            place["words"] = ", ".join(automatic_words(own, groups, looks, outfit, free))
            continue
        missing += automatic_words(prompt, groups, looks, outfit, free)
        replaced += replaced_clothes(prompt, groups, outfit, free)
    return ", ".join(dict.fromkeys(missing)), ", ".join(dict.fromkeys(replaced))


def process_prompt(style, prompt, negative, gen_data=None):
    if gen_data is None:
        gen_data = {}
    from ruinedfooocus.features.image_editing.edit_prompt import render_prompt

    rendered = render_prompt(prompt, gen_data)
    if gen_data.get("_metadata_prompt") and not gen_data.get("_apply_prompt_processing"):
        return rendered, negative
    gen_data["raw_prompt"] = prompt
    gen_data["raw_negative"] = negative
    prompt = rendered
    enhanced = False

    def enhance_once(text, model_type="", preset_focus=""):
        nonlocal enhanced
        if enhanced:
            return text
        if not model_type:
            # A style's enhancement writes in the format the model reads (tags for
            # SDXL and Anima, a sentence for Flux, Qwen, Krea ...).
            from ruinedfooocus.features.prompting.one_button.prompt_formats import (
                AUTO,
                format_for,
            )

            model_type = format_for(AUTO, gen_data.get("base_model_name"))
        from ruinedfooocus.features.prompting.prompt_enhancement import enhance_prompt

        def check_cancelled():
            from ruinedfooocus.app.async_worker import check_interrupt

            check_interrupt(gen_data)

        result = enhance_prompt(text, model_type, preset_focus, check_cancelled=check_cancelled)
        enhanced = True
        return result

    if gen_data.get("random_prompt"):
        # One Button writes every image's prompt, in place of what is typed.
        from ruinedfooocus.features.prompting.one_button.random_prompt import random_prompt

        prompt = random_prompt(gen_data["random_prompt"], gen_data.get("base_model_name"))

    # styles
    available_styles = load_styles()
    from ruinedfooocus.features.prompting.style_catalog import resolve_inline_styles

    styles, prompt = resolve_inline_styles(prompt, style, available_styles)
    keywords, replaced = (
        lora_trigger_words(gen_data, prompt)
        if any(str(name).removeprefix("Style: ") == "LoRA keywords" for name in styles)
        else ("", "")
    )
    if replaced:
        negative = f"{negative}, {replaced}" if (negative or "").strip() else replaced
    provenance = {}
    p_txt, n_txt = apply_style(
        styles,
        prompt,
        negative,
        keywords,
        enhancer=enhance_once,
        provenance=provenance,
    )
    gen_data["style_provenance"] = provenance

    # wildcards
    if "__" in p_txt:
        p_txt = process_wildcards(p_txt)
    if "__" in (n_txt or ""):
        n_txt = process_wildcards(n_txt)

    # apply auto negative prompt if enabled
    if "auto_negative" in gen_data and gen_data["auto_negative"]:
        n_txt = build_dynamic_negative(
            positive_prompt=p_txt, existing_negative_prompt=n_txt, base_model="SDXL"
        )
    return p_txt, n_txt


def parse_loras(prompt, negative):
    """Extract <lora:name> and <lora:name:weight> tags; names are resolved later.

    The weight is optional (1.0). A malformed weight leaves the tag as text.
    """
    from ruinedfooocus.features.models.lora_names import parse_loras as parse_inline_loras

    return parse_inline_loras(prompt, negative)
