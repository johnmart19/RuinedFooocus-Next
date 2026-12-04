"""Image-to-Prompt studio and caption-to-prompt actions over the serial worker."""

import hashlib
import json
from pathlib import Path

import gradio as gr
from PIL import Image, ImageOps

from ruinedfooocus.core.paths import asset_path
from ruinedfooocus.core.translation_manager import localize, request_locale, translate_ui
from ruinedfooocus.features.prompting.image_to_prompt import (
    ANIME_VISION_LABEL,
    DEFAULT_STYLE,
    ENGINE_CHOICES,
    PROMPT_STYLES,
    installed_vision_models,
)
from ruinedfooocus.features.prompting.prompt_preview import undo_preview
from ruinedfooocus.features.prompting.ui_draft_fence import fence_event


def _vision_model_choices():
    choices = [(translate_ui("Auto (best installed)"), "Auto")]
    try:
        for label, path in installed_vision_models():
            choices.append((label, path))
    except Exception:
        pass
    return choices


# Engines that can use the anime tagger for names (the tagger engine always does).
TAGGER_ENGINES = ("auto", "vlm", "florence", "florence-large")


def _anime_vision_missing():
    from ruinedfooocus.features.prompting.image_to_prompt import anime_vision_missing

    try:
        return anime_vision_missing()
    except Exception:
        return []


def _save_anime_tagger(enabled):
    from ruinedfooocus.app.state import settings

    settings.default_settings["describe_anime_tagger"] = bool(enabled)
    try:
        settings.save_settings()
    except OSError:
        pass  # The current describe request still uses the checkbox value.


def download_anime_vision(progress=gr.Progress()):
    """Download the optional anime vision model through the app's verified downloader."""
    from ruinedfooocus.app.state import path_manager
    from ruinedfooocus.features.prompting.image_to_prompt import anime_vision_missing

    try:
        missing = anime_vision_missing(path_manager)
        for key in missing:
            filename = key.rsplit("/", 1)[-1]

            def report(received, total, speed, filename=filename):
                amount = f"{received / 2**30:.2f} / {total / 2**30:.2f} GB" if total else ""
                progress(received / total if total else None, desc=f"{filename} {amount}")

            progress(
                None, desc=localize("Preparing {filename}", request_locale(), filename=filename)
            )
            path_manager.prepare_file(key, progress=report).result()
    except Exception as error:
        return (
            localize("Download failed: {detail}", request_locale(), detail=error),
            gr.update(visible=True),
            gr.update(),
        )
    choices = _vision_model_choices()
    return (
        translate_ui("Anime vision model installed. Auto now uses it for prose styles."),
        gr.update(visible=False),
        gr.update(choices=choices, visible=len(choices) > 1),
    )


def _char_count_markdown(text):
    count = len(text or "")
    return localize("*{count:,} characters*", request_locale(), count=count) if count else ""


def _is_placeholder_path(image):
    if not isinstance(image, (str, Path)):
        return False
    text = str(image).strip()
    if not text:
        return True
    try:
        path = Path(text)
        placeholder = asset_path("init_image.png")
        return path.resolve() == placeholder.resolve() or (
            path.is_file()
            and placeholder.is_file()
            and path.stat().st_size == placeholder.stat().st_size
            and hashlib.sha256(path.read_bytes()).digest()
            == hashlib.sha256(placeholder.read_bytes()).digest()
        )
    except OSError:
        return False


def _has_describable_image(image, input_image=None, selected_kind=None, direct_upload=None):
    if direct_upload is not None:
        return True
    if selected_kind == "input":
        return input_image is not None
    if isinstance(image, Image.Image):
        return True
    if isinstance(image, (str, Path)):
        return bool(str(image).strip()) and not _is_placeholder_path(image)
    return False


def describe_image(
    current,
    image,
    native_source=None,
    *,
    engine=None,
    style=None,
    extra_instructions="",
    vision_model=None,
    detail="standard",
    anime_tagger=True,
):
    from ruinedfooocus.app.state import settings
    from ruinedfooocus.features.gallery.actions import source_path, source_record
    from ruinedfooocus.features.gallery.editing_workflow import working_source
    from ruinedfooocus.features.image_processing.interrogate import looks, queued_caption

    if not isinstance(image, (str, Path, Image.Image)):
        raise gr.Error("Choose or upload an image to describe.", print_exception=False)
    record = None
    if isinstance(image, Image.Image):
        from ruinedfooocus.features.image_processing.native_image_formats import MAX_PIXELS

        if getattr(image, "n_frames", 1) != 1 or image.width * image.height <= 0:
            raise gr.Error("Choose a single still image to describe.", print_exception=False)
        pixels = ImageOps.exif_transpose(image).copy()
        area = pixels.width * pixels.height
        if area > MAX_PIXELS:
            # Large photos and scans are valid; describers work at a fraction of this
            # size, so scale to the pixel limit instead of refusing the image.
            scale = (MAX_PIXELS / area) ** 0.5
            pixels = pixels.resize(
                (max(1, int(pixels.width * scale)), max(1, int(pixels.height * scale))),
                Image.Resampling.LANCZOS,
            )
    else:
        path = Path(image)
        if _is_placeholder_path(path):
            raise gr.Error("Choose or upload an image to describe.", print_exception=False)
    if native_source is not None and not isinstance(image, Image.Image):
        from ruinedfooocus.features.image_processing.native_image_outputs import (
            capture_original_source,
        )

        captured = capture_original_source(dict(main_view=image, _native_main_source=native_source))
        if isinstance(captured.get("main_view"), (str, Path)):
            raise gr.Error("The original image changed. Select it again.", print_exception=False)
        record, pixels = native_source, captured["main_view"].copy()
    elif not isinstance(image, Image.Image):
        record = source_record(path)
        pixels, _ = working_source(record)
    kind = engine or settings.default_settings.get("interrogator", "florence")
    if kind not in looks:
        raise gr.Error("Choose an image description engine in Settings.", print_exception=False)
    extra_kwargs = {}
    if style is not None:
        extra_kwargs["style"] = style
    if extra_instructions:
        extra_kwargs["extra_instructions"] = extra_instructions
    if vision_model and vision_model != "Auto":
        extra_kwargs["vision_model"] = vision_model
    if detail and detail != "standard":
        extra_kwargs["detail"] = detail
    if anime_tagger is False:
        extra_kwargs["anime_tagger"] = False
    description = queued_caption(pixels, kind, gr, **extra_kwargs)
    if record is not None:
        source_path(record)
    if not isinstance(description, str) or not description.strip():
        raise gr.Error(
            "The image description was empty. Your prompt is unchanged.", print_exception=False
        )
    return description, (current, description), gr.update(interactive=True)


def add_describe_controls(
    prompt,
    image_source,
    native_source=None,
    *,
    input_source=None,
    source_kind=None,
    allow_upload=False,
    run_event=None,
    embedded_source=False,
    id_prefix="describe",
    tool_selection=None,
):
    previous = gr.JSON(None, visible=False)
    describe_upload = None
    style_picker = None
    engine_picker = None
    vision_picker = None
    detail_picker = None
    extra_box = None
    result_box = None
    result_meta = None
    append_btn = None
    generate_btn = None

    if allow_upload:
        from ruinedfooocus.app.state import settings

        if not embedded_source:
            # One translated text per component: the browser translates a value that
            # holds a single marker and shows a second one raw.
            gr.Markdown("### " + str(translate_ui("Image to Prompt")))
            gr.Markdown(
                translate_ui(
                    "Upload an image or use the current canvas image to generate a structured prompt."
                )
            )
            describe_upload = gr.Image(
                label=translate_ui("Image to describe"),
                height=240,
                type="pil",
                image_mode="RGBA",
                format="png",
                elem_id=f"{id_prefix}-image-input",
                buttons=["download", "fullscreen"],
            )
        style_picker = gr.Radio(
            label=translate_ui("Prompt style"),
            info=translate_ui(
                "Output format for the generated prompt (tags, detailed prose, concise, cinematic, or FLUX/DiT)."
            ),
            choices=[(translate_ui(label), value) for label, value in PROMPT_STYLES],
            value=DEFAULT_STYLE,
            elem_classes=["rf-chips"],
            elem_id=f"{id_prefix}-prompt-style",
        )
        default_engine = settings.default_settings.get("interrogator", "auto")
        if default_engine not in {value for _, value in ENGINE_CHOICES}:
            default_engine = "auto"
        vision_choices = _vision_model_choices()
        with gr.Row():
            engine_picker = gr.Dropdown(
                label=translate_ui("Engine"),
                info=translate_ui(
                    "Auto tags anime with the anime tagger and writes prose with a local "
                    "Vision LLM, falling back to Florence-2."
                ),
                choices=[(translate_ui(label), value) for label, value in ENGINE_CHOICES],
                value=default_engine,
                interactive=True,
                elem_id=f"{id_prefix}-engine",
            )
            vision_picker = gr.Dropdown(
                label=translate_ui("Vision model"),
                info=translate_ui(
                    "Local GGUF Vision model used when describing images with the Vision LLM engine."
                ),
                choices=vision_choices,
                value="Auto",
                interactive=True,
                visible=default_engine in ("auto", "vlm") and len(vision_choices) > 1,
                elem_id=f"{id_prefix}-vision-model",
            )
        anime_toggle = gr.Checkbox(
            label=translate_ui("Recognize anime characters"),
            info=translate_ui(
                "Names the character and series with the PixAI anime tagger "
                "(1.3 GB, downloaded once)."
            ),
            value=bool(settings.default_settings.get("describe_anime_tagger", True)),
            visible=default_engine in TAGGER_ENGINES,
            elem_id=f"{id_prefix}-anime-tagger",
        )
        anime_vision_missing = bool(_anime_vision_missing())
        # The note and its action appear and hide together, only for engines that use it.
        with gr.Column(
            visible=anime_vision_missing and default_engine in ("auto", "vlm"),
            elem_id=f"{id_prefix}-anime-vision",
        ) as anime_vision_row:
            anime_vision_status = gr.Markdown(
                translate_ui(
                    "Optional: an anime vision model writes much better prose for anime "
                    "images. Auto uses it once installed."
                )
                + f" ({ANIME_VISION_LABEL})",
                elem_id=f"{id_prefix}-anime-vision-status",
            )
            with gr.Row(elem_classes=["rf-actions", "rf-actions-compact"]):
                anime_vision_btn = gr.Button(
                    translate_ui("Download anime vision model"),
                    size="sm",
                    elem_id=f"{id_prefix}-anime-vision-download",
                )
        with gr.Accordion(translate_ui("Prompt options"), open=False):
            extra_box = gr.Textbox(
                label=translate_ui("Extra instructions (optional)"),
                placeholder=translate_ui(
                    "e.g. Focus on outfit, pose, and lighting; ignore background"
                ),
                lines=1,
                elem_id=f"{id_prefix}-extra-instructions",
            )
            detail_picker = gr.Radio(
                label=translate_ui("Vision detail"),
                info=translate_ui(
                    "Image resolution sent to the Vision LLM. High detail captures small text and details at higher VRAM/time cost."
                ),
                choices=[
                    (translate_ui("Standard (1024 px)"), "standard"),
                    (translate_ui("High detail (2048 px)"), "high"),
                ],
                value="standard",
                elem_classes=["rf-chips"],
                elem_id=f"{id_prefix}-vision-detail",
            )
        initial_has_image = _has_describable_image(
            getattr(image_source, "value", None),
            getattr(input_source, "value", None) if input_source is not None else None,
            getattr(source_kind, "value", None) if source_kind is not None else None,
            getattr(describe_upload, "value", None) if describe_upload is not None else None,
        )
        with gr.Row(elem_classes=["rf-actions", "rf-actions-compact"], equal_height=True):
            describe = gr.Button(
                translate_ui("Generate prompt"),
                variant="primary",
                size="sm",
                interactive=initial_has_image,
                elem_id=f"{id_prefix}-generate-prompt",
            )
            append_btn = gr.Button(
                translate_ui("Append to prompt"),
                size="sm",
                interactive=False,
                elem_id=f"{id_prefix}-append-prompt",
            )
            undo = gr.Button(translate_ui("Undo description"), size="sm", interactive=False)
        result_box = gr.Textbox(
            label=translate_ui("Generated prompt"),
            placeholder=translate_ui(
                "Click 'Generate prompt' above. You can edit, copy, or send it straight to Generate."
            ),
            lines=5,
            max_lines=10,
            buttons=["copy"],
            elem_id=f"{id_prefix}-result-prompt",
        )
        result_meta = gr.Markdown("", elem_id=f"{id_prefix}-result-meta")
        if run_event is not None:
            generate_btn = gr.Button(
                translate_ui("Generate image"),
                variant="primary",
                size="md",
                interactive=False,
                elem_id=f"{id_prefix}-generate-image",
            )
    else:
        initial_has_image = _has_describable_image(
            getattr(image_source, "value", None),
            getattr(input_source, "value", None) if input_source is not None else None,
            getattr(source_kind, "value", None) if source_kind is not None else None,
        )
        with gr.Row(elem_classes=["rf-actions", "rf-actions-compact"], equal_height=True):
            describe = gr.Button(
                translate_ui("Describe image"), size="sm", interactive=initial_has_image
            )
            undo = gr.Button(translate_ui("Undo description"), size="sm", interactive=False)

    inputs = [prompt, image_source] + ([native_source] if native_source is not None else [])
    inputs += [input_source] if input_source is not None else []
    inputs += [source_kind] if source_kind is not None else []
    if allow_upload:
        if describe_upload is not None:
            inputs += [describe_upload]
        inputs += [
            engine_picker,
            style_picker,
            extra_box,
            vision_picker,
            detail_picker,
            anime_toggle,
        ]

    def describe_current(current, image, *context):
        values = iter(context)
        native = next(values) if native_source is not None else None
        uploaded = next(values) if input_source is not None else None
        selected = next(values) if source_kind is not None else None
        direct_upload = next(values) if describe_upload is not None else None
        engine = next(values) if allow_upload else None
        style = next(values) if allow_upload else None
        extra = next(values) if allow_upload else ""
        vision_model = next(values) if allow_upload else None
        detail = next(values) if allow_upload else "standard"
        if allow_upload:
            anime = next(values)
        else:
            from ruinedfooocus.app.state import settings

            anime = settings.default_settings.get("describe_anime_tagger", True)
        if direct_upload is not None:
            image, native = direct_upload, None
        elif selected == "input":
            image, native = uploaded, None
        description, history, undo_update = describe_image(
            current,
            image,
            native,
            engine=engine,
            style=style,
            extra_instructions=extra,
            vision_model=vision_model,
            detail=detail,
            anime_tagger=bool(anime),
        )
        if allow_upload:
            extra_outputs = [
                description,
                _char_count_markdown(description),
                gr.update(interactive=True),
            ]
            if generate_btn is not None:
                extra_outputs.append(gr.update(interactive=True))
            # The panel has its own result box: the user's prompt changes only when
            # they choose Append or Generate, and Undo keeps pointing at their text.
            return (gr.skip(), gr.skip(), gr.skip(), *extra_outputs)
        return description, history, undo_update

    image_contexts = (image_source,)
    if input_source is not None:
        image_contexts += (input_source,)
    if describe_upload is not None:
        image_contexts += (describe_upload,)

    outputs = [prompt, previous, undo]
    if allow_upload:
        outputs += [result_box, result_meta, append_btn]
        if generate_btn is not None:
            outputs.append(generate_btn)

    fence_event(
        describe.click,
        describe_current,
        prompt=prompt,
        inputs=inputs,
        outputs=outputs,
        history_output=1,
        image_contexts=image_contexts,
        discard_context_stale=True,
        api_visibility="undocumented",
        concurrency_id="image_description",
        concurrency_limit=1,
        show_progress_on=describe,
    )
    if source_kind is not None:
        source_kind.change(
            fn=None,
            inputs=[],
            outputs=[],
            js=f"() => {{ const node = document.getElementById({json.dumps(image_source.elem_id)}); if (node?.rfPromptContext) node.rfPromptContext.revision++; return []; }}",
            queue=False,
            api_visibility="private",
        )

    describe_sync_inputs = [image_source]
    if input_source is not None:
        describe_sync_inputs.append(input_source)
    if source_kind is not None:
        describe_sync_inputs.append(source_kind)
    if describe_upload is not None:
        describe_sync_inputs.append(describe_upload)

    def sync_describe_button(image, *rest):
        values = iter(rest)
        uploaded = next(values) if input_source is not None else None
        selected = next(values) if source_kind is not None else None
        direct = next(values) if describe_upload is not None else None
        return gr.update(interactive=_has_describable_image(image, uploaded, selected, direct))

    gr.on(
        triggers=[component.change for component in describe_sync_inputs],
        fn=sync_describe_button,
        inputs=describe_sync_inputs,
        outputs=describe,
        queue=False,
        show_progress="hidden",
        api_visibility="private",
    )

    def undo_description(current, saved):
        try:
            return undo_preview(current, saved), None, gr.update(interactive=False)
        except ValueError as error:
            raise gr.Error(str(error), print_exception=False) from error

    fence_event(
        undo.click,
        undo_description,
        prompt=prompt,
        inputs=[prompt, previous],
        outputs=[prompt, previous, undo],
        history_input=1,
        api_visibility="undocumented",
        queue=False,
        show_progress="hidden",
    )

    if allow_upload:

        def _sync_vision_picker(engine):
            choices = _vision_model_choices()
            missing = bool(_anime_vision_missing())
            return (
                gr.update(visible=engine in ("auto", "vlm") and len(choices) > 1, choices=choices),
                gr.update(visible=engine in TAGGER_ENGINES),
                gr.update(visible=missing and engine in ("auto", "vlm")),
            )

        engine_picker.change(
            _sync_vision_picker,
            inputs=[engine_picker],
            outputs=[vision_picker, anime_toggle, anime_vision_row],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        anime_toggle.change(
            _save_anime_tagger,
            inputs=[anime_toggle],
            outputs=[],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        anime_vision_btn.click(
            download_anime_vision,
            inputs=[],
            outputs=[anime_vision_status, anime_vision_btn, vision_picker],
            concurrency_id="anime_vision_download",
            concurrency_limit=1,
            show_progress_on=anime_vision_btn,
            api_visibility="private",
        )
        result_change_outputs = [result_meta, append_btn]
        if generate_btn is not None:
            result_change_outputs.append(generate_btn)

        def on_result_change(text):
            has_text = bool((text or "").strip())
            updates = [_char_count_markdown(text), gr.update(interactive=has_text)]
            if generate_btn is not None:
                updates.append(gr.update(interactive=has_text))
            return tuple(updates)

        result_box.change(
            on_result_change,
            inputs=[result_box],
            outputs=result_change_outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

        def append_generated_prompt(current, generated):
            addition = (generated or "").strip()
            if not addition:
                raise gr.Error("Generate a prompt first.", print_exception=False)
            base = (current or "").strip()
            combined = f"{base}, {addition}" if base else addition
            return combined, (current, combined), gr.update(interactive=True)

        append_btn.click(
            append_generated_prompt,
            inputs=[prompt, result_box],
            outputs=[prompt, previous, undo],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

        if generate_btn is not None and run_event is not None:

            def apply_and_generate(current, generated, counter):
                text = (generated or "").strip() or (current or "").strip()
                if not text:
                    raise gr.Error("Generate or enter a prompt first.", print_exception=False)
                if tool_selection is not None:
                    return text, "None", (counter or 0) + 1
                return text, (counter or 0) + 1

            gen_outputs = (
                [prompt, tool_selection, run_event]
                if tool_selection is not None
                else [prompt, run_event]
            )
            generate_btn.click(
                apply_and_generate,
                inputs=[prompt, result_box, run_event],
                outputs=gen_outputs,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )

    return describe, undo
