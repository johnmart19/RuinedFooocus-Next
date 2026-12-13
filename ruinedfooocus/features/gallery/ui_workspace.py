"""One artifact-backed editor over the existing Create controls and worker."""

from concurrent.futures import CancelledError
from contextlib import contextmanager
import logging
import os
from pathlib import Path
from uuid import uuid4

import gradio as gr

from ruinedfooocus.app.resource_lifecycle import latest_ui_requests, ui_request_owner
from ruinedfooocus.core.translation_manager import (
    localize,
    request_locale,
    resolve_locale,
    translate_ui as t,
)
from ruinedfooocus.features.gallery import editor_session
from ruinedfooocus.features.gallery.editing_workflow import open_editor, working_source
from ruinedfooocus.features.gallery.ui_guided_results import GuidedResultActions


class EditorWorkspace:
    """The state holds opaque P3 references; text/model/source widgets stay shared."""

    ACTIONS = (
        "generate",
        "prompt-edit",
        "inpaint",
        "remove-background",
        "select-background",
        "generate-background",
        "compose",
        "upscale",
        "depth-map",
        "restore-seedvr2",
        "adjust-image",
    )
    # Power-ups tools that read the selected image itself rather than the canvas.
    QUICK_TOOLS = ("Face landmarks", "Whole-body pose", "Detect objects", "Segment by points")
    BACKGROUND_STEPS = {
        "remove-background": "remove-background",
        "select-background": "background",
        "generate-background": "background",
        "compose": "compose",
    }
    SOURCE_REFERENCES = {
        "reference_images": [],
        "reference_adapter_image": None,
        "control_inpaint_image": None,
        "control_inpaint_mask": None,
        "_editor_guide_handoff": None,
    }

    def __init__(self, *, store=None):
        self.store = store
        self.context = gr.State(None)
        self.source_input = gr.State("placeholder")
        self.preview_signature = gr.State(None)
        self.output_explicit = gr.State(False)
        self.upscale_target = gr.State(None)
        self.version = gr.Number(1, visible=False, precision=0)
        self.destination = gr.Textbox("create", visible=False, interactive=False)
        self.latest_generated = gr.State(None)
        self.channel = f"editor-workspace-{self.context._id}"
        self.chat_open_events = []
        self.controls = {}
        self.run_controls = {}
        self.navigation = []
        self.version_js = "(...values) => { window.__rfEditorRequest=(window.__rfEditorRequest||1)+1; values[values.length-1]=window.__rfEditorRequest; return values; }"
        with gr.Column(elem_id="editor-sources", elem_classes=["rf-when-editor"], min_width=0):
            with gr.Row(elem_id="editor-source-actions", elem_classes=["rf-actions"]):
                self.open_current = gr.Button(t("Open current image"), size="sm", interactive=False)
                self.open_latest = gr.Button(t("Latest generated"), size="sm")
                self.choose_gallery = gr.Button(t("Choose from Gallery"), size="sm")
            self.notice = gr.Markdown(elem_id="editor-source-notice", container=False)
            with gr.Group(visible=False, elem_id="editor-gallery-picker") as self.picker:
                self.picker_records = gr.State([])
                self.picker_selected = gr.State(None)
                self.picker_version = gr.Number(0, precision=0, visible=False)
                self.picker_gallery = gr.Gallery(
                    label=t("Choose an original image"),
                    columns=4,
                    height="clamp(12rem, 32dvh, 24rem)",
                    preview=False,
                    # One click opens the image; an enlarged preview would hide the grid.
                    allow_preview=False,
                    object_fit="contain",
                    buttons=[],
                )
                with gr.Row(elem_classes=["rf-actions", "rf-actions-compact"]):
                    self.picker_previous = gr.Button(
                        t("Previous"), size="sm", min_width=72, scale=0, interactive=False
                    )
                    self.picker_page = gr.Number(
                        1, label=t("Page"), minimum=1, precision=0, min_width=72, scale=0
                    )
                    self.picker_total = gr.Markdown()
                    self.picker_next = gr.Button(
                        t("Next"), size="sm", min_width=72, scale=0, interactive=False
                    )
                with gr.Row(elem_classes=["rf-actions", "rf-actions-compact"]):
                    self.picker_open = gr.Button(
                        t("Open selected image"), size="sm", interactive=False, visible=False
                    )
                    self.picker_close = gr.Button(t("Close picker"), size="sm")
                self.picker_notice = gr.Markdown()
        self.panel = gr.Accordion(t("Image workspace"), open=True, elem_id="editor-workspace")
        with self.panel:
            with gr.Row(elem_classes=["rf-actions", "rf-actions-compact"]):
                self.undo = gr.Button(t("Undo"), size="sm", interactive=False)
                self.redo = gr.Button(t("Redo"), size="sm", interactive=False)
                self.reopen = gr.Button(t("Reopen image history"), size="sm", interactive=False)
                self.use_selection = gr.Button(
                    t("Use result as selection mask"), size="sm", visible=False
                )
            self.guided_results = GuidedResultActions(self.use_selection)
            # The backend action. Users choose it through the task, the background
            # step and its source below; code paths may also set it directly.
            self.action = gr.Radio(
                choices=[(value, value) for value in self.ACTIONS],
                value="prompt-edit",
                visible=False,
                elem_id="editor-image-action-value",
            )
            self.task = gr.Radio(
                label=t("Image action"),
                elem_id="editor-image-action",
                elem_classes=["rf-chips"],
                choices=[
                    (t("Edit with a prompt"), "prompt-edit"),
                    (t("Inpaint selected area"), "inpaint"),
                    (t("Replace background"), "background"),
                    (t("Upscale selected image"), "upscale"),
                    (t("Guided workflow"), "workflow"),
                    # Runs the tool chosen in Power-ups on the selected image.
                    (t("Power-up tool"), "generate"),
                ],
                value="prompt-edit",
            )
            self.background_step = gr.Radio(
                label=t("Background step"),
                elem_id="editor-background-step",
                elem_classes=["rf-chips"],
                choices=[
                    (t("1. Cut out the subject"), "remove-background"),
                    (t("2. Choose a background"), "background"),
                    (t("3. Place the subject"), "compose"),
                ],
                value="remove-background",
                visible=False,
            )
            self.background_source = gr.Radio(
                label=t("Background from"),
                elem_id="editor-background-source",
                choices=[
                    (t("An image file"), "select-background"),
                    (t("A prompt"), "generate-background"),
                ],
                value="select-background",
                visible=False,
            )
            # The active cursor; None when no guided workflow is running.
            self.workflow = gr.State(None)
            with gr.Group(visible=False, elem_id="editor-workflow") as self.workflow_panel:
                self.workflow_preset = gr.Radio(
                    label=t("Workflow"),
                    elem_id="editor-workflow-preset",
                    elem_classes=["rf-chips"],
                    choices=[
                        (t("New background, then refine and upscale"), "background-replacement"),
                        (t("Refine and upscale"), "portrait-enhancement"),
                    ],
                    value="background-replacement",
                )
                self.workflow_background = gr.Radio(
                    label=t("New background from"),
                    elem_id="editor-workflow-background",
                    choices=[(t("An image file"), "select"), (t("A prompt"), "generate")],
                    value="select",
                )
                self.workflow_progress = gr.Markdown(
                    self.workflow_view(None, "background-replacement", "select")[0],
                    elem_id="editor-workflow-progress",
                )
                with gr.Row(elem_classes=["rf-actions", "rf-actions-compact"]):
                    self.workflow_start = gr.Button(
                        t("Start workflow"), size="sm", variant="primary"
                    )
                    self.workflow_skip = gr.Button(
                        t("Skip: the subject is already cut out"), size="sm", visible=False
                    )
                    self.workflow_end = gr.Button(t("End workflow"), size="sm", visible=False)
            self.task_help = gr.Markdown(
                self.task_guidance("prompt-edit"), elem_id="editor-task-help"
            )
            self.prompt_processing = gr.Checkbox(
                label=t("Apply current styles and negative processing"),
                value=False,
            )
            self.denoise = gr.Slider(
                label=t("Edit strength"),
                minimum=0.01,
                maximum=1.0,
                step=0.01,
                value=0.3,
                visible=True,
            )
            with gr.Accordion(t("Action inputs"), open=True) as self.action_inputs:
                self.mask_switch = gr.Button(
                    t("Paint a mask"), size="sm", visible=False, elem_id="editor-mask-switch"
                )
                self.mask = gr.File(
                    label=t("Selection mask (grayscale)"),
                    type="filepath",
                    visible=False,
                    elem_classes=["rf-compact-file"],
                )
                self.mask_choice = gr.Radio(
                    [(t("Union mask"), "union"), (t("Instance mask"), "instance")],
                    value="union",
                    label=t("Mask selection"),
                    visible=False,
                )
                self.mask_index = gr.Number(
                    0, label=t("Instance index"), precision=0, minimum=0, visible=False
                )
                self.mask_count = gr.Number(
                    1, label=t("Instance count"), precision=0, minimum=1, maximum=64, visible=False
                )
                self.invert = gr.Checkbox(
                    label=t("Invert selection mask"), value=False, visible=False
                )
                self.background = gr.File(
                    label=t("Background image"),
                    type="filepath",
                    visible=False,
                    elem_classes=["rf-compact-file"],
                )
                self.framing = gr.Radio(
                    [(t("Preserve frame"), "preserve"), (t("Pad"), "pad"), (t("Crop"), "crop")],
                    label=t("Image framing"),
                    value="preserve",
                    elem_id="editor-framing",
                )
                self.preview = gr.Button(t("Check resources"), size="sm", interactive=False)
            from ruinedfooocus.features.gallery.ui_paint import PaintCanvas

            self.paint = PaintCanvas()

    @classmethod
    def resolve_action(cls, task, step, source):
        """The backend action for what the user chose."""
        if task != "background":
            return task
        if step == "background":
            return (
                source
                if source in ("select-background", "generate-background")
                else ("select-background")
            )
        return step if step in ("remove-background", "compose") else "remove-background"

    @staticmethod
    def workflow_title(action, locale=None):
        """Short name of a guided workflow step; literal text keeps it translatable."""
        return {
            "remove-background": lambda: localize("Cut out the subject", locale),
            "select-background": lambda: localize("Choose a background image", locale),
            "generate-background": lambda: localize("Generate a background", locale),
            "compose": lambda: localize("Place the subject", locale),
            "prompt-edit": lambda: localize("Refine with a prompt", locale),
            "upscale": lambda: localize("Upscale", locale),
        }[action]()

    @staticmethod
    def workflow_help(action, locale=None):
        return {
            "remove-background": lambda: localize(
                "Cuts the subject out onto a transparent background. The cut-out model is "
                "chosen in Power-ups under Remove background. If the subject is already cut out, skip this "
                "step.",
                locale,
            ),
            "select-background": lambda: localize(
                "Choose the background picture under Action inputs, then run. The cut-out "
                "subject is kept for the next step.",
                locale,
            ),
            "generate-background": lambda: localize(
                "Describe the background in the prompt, then run. The cut-out subject is kept "
                "for the next step.",
                locale,
            ),
            "compose": lambda: localize(
                "Places the cut-out subject on the new background.", locale
            ),
            "prompt-edit": lambda: localize(
                "Describe the whole picture, subject included, in the prompt. Edit strength "
                "sets how much may change.",
                locale,
            ),
            "upscale": lambda: localize(
                "Enlarges the result with the upscaler chosen under Size and upscale.", locale
            ),
        }[action]()

    @staticmethod
    def active_workflow(cursor):
        return cursor if cursor is not None and cursor.next_action is not None else None

    @classmethod
    def workflow_actions(cls, cursor, preset, background):
        from ruinedfooocus.features.image_editing import image_workflows as workflows

        if cursor is not None:
            return workflows.cursor_actions(cursor)
        try:
            return workflows.sequence_actions(preset, background or "select")
        except ValueError:
            return workflows.sequence_actions("background-replacement")

    @classmethod
    def workflow_view(cls, cursor, preset, background, locale=None):
        """Progress text and which workflow buttons apply."""
        cursor = cls.active_workflow(cursor)
        actions = cls.workflow_actions(cursor, preset, background)
        position = cursor.position if cursor is not None else None
        steps = []
        for index, action in enumerate(actions):
            title = cls.workflow_title(action, locale)
            if position is None or index > position:
                steps.append(f"{index + 1}. {title}")
            elif index < position:
                steps.append(f"{index + 1}. ✓ {title}")
            else:
                steps.append(f"{index + 1}. **{title}** ◀")
        if position is None:
            heading = localize(
                "Open an image, then start. Each step runs when you click Run.", locale
            )
        else:
            heading = localize(
                "Step {step} of {total}: {title}",
                locale,
                step=position + 1,
                total=len(actions),
                title=cls.workflow_title(actions[position], locale),
            )
        return (
            heading + "\n\n" + "\n".join(steps),
            cursor is not None and cursor.next_action == "remove-background",
            cursor is None,
            cursor is not None,
        )

    def current_has_alpha(self, context, request=None):
        """Whether the current image could already be a cut-out; unknown lets the engine decide."""
        if not context:
            return False
        try:
            snapshot = self.selected_store().snapshot(
                context["session_id"], owner=ui_request_owner(request)
            )
        except (KeyError, ValueError, OSError, PermissionError):
            return True
        return snapshot.current.frame.alpha != "none"

    def workflow_controls(self, cursor, preset, background, context=None, request=None):
        """Every workflow panel update, so no view depends on a State change event."""
        locale = resolve_locale(request=request)
        progress, can_skip, can_start, can_end = self.workflow_view(
            cursor, preset, background, locale
        )
        active = self.active_workflow(cursor)
        # The radios stay interactive while a workflow runs: a locked radio reaches
        # callbacks as an empty value, and the running workflow follows its own
        # captured preset, not these choices.
        return {
            self.workflow_progress: progress,
            self.workflow_background: gr.update(
                visible=(active.preset["name"] if active else preset) == "background-replacement"
            ),
            self.workflow_start: gr.update(visible=can_start),
            self.workflow_skip: gr.update(
                visible=can_skip and self.current_has_alpha(context, request)
            ),
            self.workflow_end: gr.update(visible=can_end),
        }

    @property
    def workflow_outputs(self):
        return [
            self.workflow_progress,
            self.workflow_background,
            self.workflow_start,
            self.workflow_skip,
            self.workflow_end,
        ]

    @classmethod
    def task_for_action(cls, action):
        """Task, background step and source that show a backend action."""
        if action in cls.BACKGROUND_STEPS:
            source = (
                action if action.endswith("-background") and action != "remove-background" else None
            )
            return "background", cls.BACKGROUND_STEPS[action], source
        if action in ("prompt-edit", "inpaint", "upscale"):
            return action, None, None
        # Depth map, SeedVR2 and adjustments are Power-ups tools.
        return "generate", None, None

    @staticmethod
    def edits_natively(checkpoint):
        """True when Edit with a prompt edits natively, which ignores Edit strength."""
        if not checkpoint:
            return False
        try:
            from ruinedfooocus.features.image_editing.ui import checkpoint_features

            return bool(checkpoint_features(checkpoint)["native_edit"])
        except Exception:
            # Unknown models keep the control; the run decides.
            return False

    @staticmethod
    def can_inpaint(checkpoint):
        try:
            from ruinedfooocus.features.image_editing.ui import checkpoint_features

            return bool(checkpoint_features(checkpoint)["inpaint"])
        except Exception:
            # Unknown models are left to the run's own check.
            return True

    @staticmethod
    def task_guidance(action, tool=None, locale=None):
        text = {
            "prompt-edit": t(
                "Changes the image as the prompt describes. Edit strength sets how much may change."
            ),
            "inpaint": t(
                "Changes only the selected area. Paint over it on the image, or use a selection mask."
            ),
            "upscale": t("Enlarges the image with the upscaler chosen under Size and upscale."),
            "remove-background": t(
                "Step 1 of 3: cuts the subject out and keeps it on a transparent background. "
                "Run it, then choose a background. The background model is chosen in "
                "Power-ups under Remove background."
            ),
            "select-background": t(
                "Step 2 of 3: choose the background picture below and run. "
                "The cut-out subject is kept for step 3."
            ),
            "generate-background": t(
                "Step 2 of 3: describe the background in the prompt and run. "
                "The cut-out subject is kept for step 3."
            ),
            "compose": t(
                "Step 3 of 3: places the cut-out subject on the background from step 2, "
                "or on a background picture you choose below."
            ),
        }.get(action)
        if text is not None:
            return text
        if tool and tool != "None":
            return localize("Runs the Power-ups tool on this image: {tool}.", locale, tool=tool)
        return t("Choose a tool in Power-ups; it runs on this image.")

    @staticmethod
    def action_label(action, destination="editor"):
        if destination == "create":
            return t("Generate")
        return {
            "generate": t("Run image action"),
            "prompt-edit": t("Edit image"),
            "inpaint": t("Inpaint image"),
            "remove-background": t("Remove background"),
            "select-background": t("Select background"),
            "generate-background": t("Generate background"),
            "compose": t("Compose images"),
            "upscale": t("Upscale image"),
            "depth-map": t("Create depth map"),
            "restore-seedvr2": t("Restore image"),
            "adjust-image": t("Apply adjustment"),
        }.get(action, t("Run image action"))

    def selected_store(self):
        return self.store or editor_session.default_store()

    def workflow_advanced(self, step, operation_id, snapshot):
        """Advance a guided workflow after its step was published, or explain why not."""
        from ruinedfooocus.features.image_editing.image_workflows import (
            advance_workflow,
            completed_step,
        )

        locale = request_locale()
        try:
            cursor = advance_workflow(step.cursor, completed_step(step, operation_id), snapshot)
        except ValueError as error:
            return {
                self.workflow: None,
                self.notice: localize(
                    "The guided workflow stopped: {reason} Your result was kept.",
                    locale,
                    reason=str(error),
                ),
            }
        if cursor.next_action is None:
            return {
                self.workflow: None,
                self.action: "prompt-edit",
                self.notice: localize(
                    "Guided workflow finished. Undo steps back through each step.", locale
                ),
            }
        return {self.workflow: cursor, self.action: cursor.next_action}

    def paint_source(self, context, *, request=None):
        """Recover the owned working image if the browser preview is being replaced."""
        from ruinedfooocus.features.gallery.actions import source_record

        source = self.selected_store().artifact(
            context["session_id"],
            context["source_id"],
            revision=context["revision"],
            owner=ui_request_owner(request),
        )
        image, _ = working_source(source_record(source.path))
        return image

    def run_version_js(self, destination_index):
        return (
            """(...values) => {
            const destinations = ['create', 'editor', 'library', 'models', 'chat', 'settings'];
            const current = destinations.find(name => document.getElementById(`rf-nav-${name}-button`)?.getAttribute('aria-selected') === 'true');
            if (current) values["""
            + str(int(destination_index))
            + """] = current;
            window.__rfEditorRequest = (window.__rfEditorRequest || 1) + 1;
            values[values.length - 1] = window.__rfEditorRequest;
            return values;
        }"""
        )

    @property
    def reference_outputs(self):
        return [self.controls[name] for name in self.SOURCE_REFERENCES if name in self.controls]

    @classmethod
    def reference_outputs_from(cls, get_control):
        """Resolve the public registry while the app is declaring its Run event."""
        outputs = []
        for name in cls.SOURCE_REFERENCES:
            try:
                outputs.append(get_control(name))
            except (KeyError, ValueError):
                # Optional feature controls need not exist in every composition.
                continue
        return outputs

    def clear_references(self):
        return {
            self.controls[name]: [] if isinstance(value, list) else value
            for name, value in self.SOURCE_REFERENCES.items()
            if name in self.controls
        }

    @property
    def action_buttons(self):
        return [
            self.open_current,
            self.undo,
            self.redo,
            self.reopen,
            self.preview,
            self.paint.load,
        ]

    @staticmethod
    def _is_placeholder_preview(value):
        if value is None:
            return True
        if isinstance(value, (str, Path)):
            from ruinedfooocus.core.paths import asset_path

            try:
                return Path(value).resolve() == asset_path("init_image.png").resolve()
            except OSError:
                return False
        return False

    @classmethod
    def _has_usable_source(cls, preview, input_image, source_input):
        if input_image is not None:
            return True
        if source_input == "placeholder" and cls._is_placeholder_preview(preview):
            return False
        return not cls._is_placeholder_preview(preview)

    @property
    def source_outputs(self):
        """Import/history only publish source widgets, never the full run/settings surface."""
        return list(
            dict.fromkeys(
                [
                    self.context,
                    self.source_input,
                    self.notice,
                    self.action,
                    self.mask,
                    self.background,
                    *self.reference_outputs,
                    *(
                        self.controls[name]
                        for name in (
                            "image_source",
                            "input_image",
                            "aspect_ratios_selection",
                            "custom_width",
                            "custom_height",
                        )
                        if name in self.controls
                    ),
                    *(
                        self.run_controls[name]
                        for name in ("preview", "native_source", "inpaint_toggle", "inpaint")
                        if name in self.run_controls
                    ),
                    *self.navigation,
                ]
            )
        )

    @property
    def outputs(self):
        return list(
            dict.fromkeys(
                [
                    self.context,
                    self.source_input,
                    self.notice,
                    self.action,
                    self.mask,
                    self.background,
                    *self.controls.values(),
                    self.mask_choice,
                    self.mask_index,
                    self.mask_count,
                    self.invert,
                    *self.run_controls.values(),
                    self.latest_generated,
                    *self.navigation,
                ]
            )
        )

    @staticmethod
    def public_context(snapshot, *, additional=()):
        return dict(
            session_id=snapshot.session_id,
            revision=snapshot.revision,
            source_id=snapshot.current.artifact_id,
            additional_image_ids=list(additional),
        )

    @staticmethod
    def retained_foreground(snapshot):
        """Find the subject that belongs to a background restored from history."""
        steps = {step["result_id"]: step for step in snapshot.steps}
        step = steps.get(snapshot.current.artifact_id)
        foreground = None
        for _ in steps:
            if step is None or step["operation"] in ("compose", "remove-background"):
                break
            if step["operation"] in ("select-background", "generate-background"):
                foreground = step["source_id"]
            step = steps.get(step["parent_id"])
        return foreground

    def snapshot_updates(self, snapshot, *, additional=(), navigate=False, request=None):
        record = self.selected_store().artifact(
            snapshot.session_id,
            snapshot.current.artifact_id,
            revision=snapshot.revision,
            owner=ui_request_owner(request),
        )
        from ruinedfooocus.features.gallery.actions import source_record

        image, details = working_source(source_record(record.path))
        from ruinedfooocus.features.image_processing.native_image_formats import (
            display_image,
            needs_preview,
        )

        native_source = None
        display = record.path
        if needs_preview(record.path):
            from ruinedfooocus.core.cache_contract import configured_cache_root
            from ruinedfooocus.features.image_processing.native_image_outputs import (
                NativeImageOutput,
                result_presentation,
            )

            display = str(display_image(record.path, configured_cache_root()))
            native_source = result_presentation([NativeImageOutput(record.path, display)])[2][0]
        updates = {
            **self.clear_references(),
            self.context: self.public_context(snapshot, additional=additional),
            self.source_input: "preview",
            self.notice: localize(
                "Current image revision: {revision}",
                resolve_locale(request=request),
                revision=snapshot.revision,
            ),
            self.run_controls["preview"]: gr.update(value=display, visible=True),
            self.run_controls["native_source"]: native_source,
            self.controls["image_source"]: details,
            self.controls["input_image"]: image,
            self.run_controls["inpaint_toggle"]: False,
            self.run_controls["inpaint"]: gr.update(value=None),
            self.mask: None,
            self.background: None,
        }
        if details["conversion"] != "none":
            updates[self.notice] += " · " + localize(
                "A suitable working image is prepared automatically. The original is kept.",
                resolve_locale(request=request),
            )
        # A detector that found nothing keeps the image as it was; say so, or the
        # new revision looks like a result.
        latest = next(
            (
                step
                for step in reversed(snapshot.steps)
                if step.get("result_id") == snapshot.head_id
            ),
            {},
        )
        utility = (latest.get("execution") or {}).get("image_utility_source") or {}
        if utility.get("face_count") == 0 or utility.get("mask_empty"):
            updates[self.notice] += " · " + localize(
                "No face was detected. Face landmarks find realistic faces best; try "
                "another detector range or a lower face confidence.",
                resolve_locale(request=request),
            )
        if navigate:
            updates.update(self.navigation)
        return updates

    def image_context(self, context, mode, reference=None, request=None):
        """Chat uses this same P3 session; a new image carries no source context."""
        owner = ui_request_owner(request)
        if mode in ("New image", "new", None):
            return None
        if mode in ("Uploaded image", "uploaded"):
            if reference is None:
                raise ValueError("Upload an image before selecting this source.")
            return self.public_context(self.adopt_image(reference, owner=owner))
        snapshot = (
            self.selected_store().snapshot(context["session_id"], owner=owner) if context else None
        )
        if (
            snapshot is None
            or snapshot.revision != context.get("revision")
            or snapshot.current.artifact_id != context.get("source_id")
        ):
            raise ValueError("Open the current owned image before selecting this source.")
        return dict(context)

    def persist_input(self, value):
        """Detach borrowed UI files from Gradio's reusable, timestamped cache."""
        from PIL import Image

        from ruinedfooocus.core.cache_contract import configured_cache_root

        if isinstance(value, (str, Path)):
            from ruinedfooocus.core.preparation import preparation_service
            from ruinedfooocus.features.image_processing.native_image_formats import MAX_BYTES
            from ruinedfooocus.features.models.model_identity import file_signature

            source = Path(value).resolve()
            with preparation_service.artifact_lease(source):
                signature = tuple(file_signature(source))
                if not source.is_file() or not 0 < source.stat().st_size <= MAX_BYTES:
                    raise ValueError("Choose an existing bounded still-image artifact.")
                target = configured_cache_root() / "editor-inputs" / uuid4().hex / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    with source.open("rb") as incoming, target.open("xb") as outgoing:
                        copied = 0
                        while chunk := incoming.read(1024 * 1024):
                            copied += len(chunk)
                            if copied > MAX_BYTES:
                                raise ValueError("The editor input exceeds its bounded size.")
                            outgoing.write(chunk)
                    if tuple(file_signature(source)) != signature:
                        raise ValueError("The editor source changed during capture.")
                except BaseException:
                    target.unlink(missing_ok=True)
                    raise
            return target
        if not isinstance(value, Image.Image):
            raise ValueError("Choose a still image.")
        target = configured_cache_root() / "editor-inputs" / (uuid4().hex + ".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            value.save(target)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return target

    @contextmanager
    def _staged_input(self, value):
        """Retain a fresh input only after its session admission succeeds."""
        path = self.persist_input(value)
        try:
            yield path
        except BaseException:
            path.unlink(missing_ok=True)
            raise

    def adopt_image(self, value, *, native_source=None, owner):
        from ruinedfooocus.features.gallery.actions import source_record
        from ruinedfooocus.features.image_processing.native_image_formats import image_metadata

        def adopt(path):
            record = source_record(path)
            saved = image_metadata(path).get("parameters")
            return open_editor(record, saved, owner=owner, store=self.selected_store())

        if native_source is not None:
            from ruinedfooocus.features.gallery.actions import source_path
            from ruinedfooocus.features.image_processing.native_image_outputs import (
                capture_original_source,
            )

            bound = capture_original_source(
                dict(main_view=value, _native_main_source=native_source)
            )
            if isinstance(bound.get("main_view"), (str, Path)):
                raise ValueError("The precision preview changed. Select its original image again.")
            path = source_path(native_source)
            return adopt(path)
        with self._staged_input(value) as path:
            return adopt(path)

    def bind_chat_open(self, button, result):
        """Register at Chat construction; app wiring installs it after native tabs exist."""
        if self.controls:
            self._bind_chat_open(button, result)
        else:
            self.chat_open_events.append((button, result))

    def _bind_chat_open(self, button, result):
        def open_chat(value, task_id, version, request: gr.Request = None):
            try:
                return self._source_action(
                    task_id,
                    version,
                    request,
                    lambda: self.open_result(value, request),
                    prepare=True,
                )
            except PermissionError:
                raise
            except (ValueError, OSError) as error:
                raise gr.Error(str(error)) from None

        button.click(
            open_chat,
            inputs=[result, self.run_controls["task"], self.version],
            outputs=self.source_outputs,
            js=self.version_js,
            show_progress="minimal",
            show_progress_on=self.notice,
            api_visibility="private",
        )

    def result_context(self, result, request=None):
        """Validate a typed terminal without publishing or constructing another editor."""
        payload = (result or {}).get("editor") or (result or {}).get("snapshot")
        if not isinstance(payload, dict):
            raise ValueError("This result has no owned image to open.")
        snapshot = self.selected_store().snapshot(
            payload["session_id"], owner=ui_request_owner(request)
        )
        if snapshot.revision != payload.get("revision"):
            raise ValueError("This image result was replaced. Reopen the current history.")
        if (
            payload.get("current", {}).get("artifact_id", snapshot.current.artifact_id)
            != snapshot.current.artifact_id
        ):
            raise ValueError("Select the current owned image result.")
        return self.public_context(snapshot)

    def open_result(self, result, request=None):
        context = self.result_context(result, request)
        snapshot = self.selected_store().snapshot(
            context["session_id"], owner=ui_request_owner(request)
        )
        return self.snapshot_updates(snapshot, navigate=True, request=request)

    def _source_action(self, task_id, version, request, function, *, prepare=False):
        if task_id is not None:
            return {
                self.notice: t(
                    "An image job is still running. Finish it or use Stop, then open this image again."
                )
            }
        token = latest_ui_requests.begin(ui_request_owner(request), self.channel, int(version))
        try:
            if prepare:
                result = function()
                return latest_ui_requests.publish(token, lambda: result)
            return latest_ui_requests.publish(token, function)
        except CancelledError:
            return gr.skip()
        finally:
            latest_ui_requests.finish(token)

    def bind(
        self,
        controls,
        *,
        run_request,
        stop_request,
        run_controls,
        top_tabs=None,
        create_tabs=None,
        navigation=None,
        guide_checkpoint=None,
        guide_control_plan=None,
    ):
        self.controls, self.run_controls = controls, run_controls
        self.run_request, self.stop_request = run_request, stop_request
        self.navigation = navigation or {
            tab: gr.update(selected=value)
            for tab, value in ((top_tabs, "create"), (create_tabs, "generation"))
            if tab is not None
        }

        automatic_size = controls.get("resolution_auto") or gr.State(True)

        def capture_upscale_target(destination, width, height, _version):
            return [width, height] if destination == "editor" else None

        if all(name in controls for name in ("custom_width", "custom_height")):
            gr.on(
                triggers=[controls[name].input for name in ("custom_width", "custom_height")],
                fn=capture_upscale_target,
                inputs=[
                    self.destination,
                    controls["custom_width"],
                    controls["custom_height"],
                    self.version,
                ],
                outputs=self.upscale_target,
                js=self.run_version_js(0),
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )
        if "resolution_auto" in controls:
            automatic_size.input(
                lambda automatic: None if automatic else gr.skip(),
                inputs=automatic_size,
                outputs=self.upscale_target,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )

        def mark_output_explicit():
            return True

        output_inputs = [
            controls[name].input
            for name in (
                "output_format",
                "output_bit_depth",
                "output_color_space",
                "output_crf",
                "_adjustment_hdr_precision",
            )
            if name in controls
        ]
        if output_inputs:
            gr.on(
                triggers=output_inputs,
                fn=mark_output_explicit,
                outputs=self.output_explicit,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )

        def open_current(
            path, source, native_source, automatic, task_id, version, request: gr.Request = None
        ):
            selected = None if self._is_placeholder_preview(path) else path
            if selected is None:
                selected = source
            if selected is None:
                raise gr.Error("Open a source image first.")

            def adopt():
                snapshot = self.adopt_image(
                    selected, native_source=native_source, owner=ui_request_owner(request)
                )
                updates = self.snapshot_updates(snapshot, request=request) | {
                    self.action: "prompt-edit"
                }
                if automatic:
                    updates.update(
                        {
                            controls["aspect_ratios_selection"]: "Custom...",
                            controls["custom_width"]: snapshot.current.frame.width,
                            controls["custom_height"]: snapshot.current.frame.height,
                        }
                    )
                return updates

            try:
                return self._source_action(task_id, version, request, adopt, prepare=True)
            except PermissionError:
                raise
            except (ValueError, OSError) as error:
                raise gr.Error(str(error)) from None

        self.paint.bind(self)

        self.open_current.click(
            open_current,
            inputs=[
                run_controls["preview"],
                controls["input_image"],
                run_controls["native_source"],
                automatic_size,
                run_controls["task"],
                self.version,
            ],
            outputs=self.source_outputs,
            js=self.version_js,
            show_progress="minimal",
            show_progress_on=self.notice,
            api_visibility="private",
        )

        def open_latest(record, current, task_id, version, request: gr.Request = None):
            from ruinedfooocus.features.image_processing.native_image_outputs import (
                latest_generated_result,
            )

            def adopt():
                chosen, metadata = record, (record or {}).get("metadata")
                if not chosen or latest_generated_result([chosen]) is None:
                    # Nothing finished in this session: an empty Editor opens the
                    # newest Gallery image; an open image is never replaced.
                    chosen = None if current else self._newest_gallery_record(request=request)
                    if chosen is None:
                        return {
                            self.notice: t(
                                "No completed generated image is available yet. Choose an image from Gallery."
                            )
                        }
                    from ruinedfooocus.features.gallery.actions import source_path
                    from ruinedfooocus.features.image_processing.native_image_formats import (
                        image_metadata,
                    )

                    metadata = image_metadata(source_path(chosen)).get("parameters", {})
                snapshot = open_editor(
                    chosen,
                    metadata,
                    owner=ui_request_owner(request),
                    store=self.selected_store(),
                )
                return self.snapshot_updates(snapshot, request=request) | {
                    self.action: "prompt-edit"
                }

            return self._source_action(task_id, version, request, adopt, prepare=True)

        self.open_latest.click(
            open_latest,
            inputs=[self.latest_generated, self.context, run_controls["task"], self.version],
            outputs=self.source_outputs,
            js=self.version_js,
            show_progress="minimal",
            show_progress_on=self.notice,
            api_visibility="private",
        )

        def history(context, action, task_id, version, request: gr.Request = None, *, operation):
            if not context:
                raise gr.Error("Open an image history first.")
            store, owner = self.selected_store(), ui_request_owner(request)

            def move():
                if operation == "reopen":
                    snapshot = store.reopen(context["session_id"], owner=owner)
                else:
                    snapshot = getattr(store, operation)(
                        context["session_id"], context["revision"], owner=owner
                    )
                foreground = self.retained_foreground(snapshot)
                updates = self.snapshot_updates(
                    snapshot, additional=[foreground] if foreground else [], request=request
                )
                updates.update(
                    {
                        self.mask_choice: "union",
                        self.mask_index: 0,
                        self.mask_count: 1,
                        self.invert: False,
                    }
                )
                if snapshot.selection_mask_id:
                    updates[self.context]["mask_id"] = snapshot.selection_mask_id
                    updates[self.action] = "inpaint"
                elif foreground:
                    updates[self.action] = "compose"
                elif action == "inpaint":
                    updates[self.action] = "prompt-edit"
                return updates

            try:
                return self._source_action(task_id, version, request, move)
            except PermissionError:
                raise
            except (ValueError, OSError) as error:
                raise gr.Error(str(error)) from None

        from functools import partial

        for button, operation in (
            (self.undo, "undo"),
            (self.redo, "redo"),
            (self.reopen, "reopen"),
        ):
            button.click(
                partial(history, operation=operation),
                inputs=[self.context, self.action, run_controls["task"], self.version],
                outputs=[
                    *self.source_outputs,
                    self.mask_choice,
                    self.mask_index,
                    self.mask_count,
                    self.invert,
                ],
                js=self.version_js,
                show_progress="minimal",
                show_progress_on=self.notice,
                api_visibility="private",
            )

        def use_result_as_selection(context, task_id, version, request: gr.Request = None):
            if not context:
                raise gr.Error("Open an image history first.")

            def attach():
                snapshot, mask = self.selected_store().use_result_as_mask(
                    context["session_id"],
                    context["revision"],
                    context["source_id"],
                    owner=ui_request_owner(request),
                )
                updates = self.snapshot_updates(snapshot, request=request)
                updates[self.context] = dict(
                    self.public_context(snapshot), mask_id=mask.artifact_id
                )
                updates[self.action] = "inpaint"
                updates[self.mask_choice] = "union"
                updates[self.mask_index] = 0
                updates[self.mask_count] = 1
                updates[self.invert] = False
                updates[self.notice] = t(
                    "Selection mask attached to its original image. The source pixels and alpha were preserved."
                )
                return updates

            try:
                return self._source_action(task_id, version, request, attach)
            except PermissionError:
                raise
            except (ValueError, OSError) as error:
                raise gr.Error(str(error)) from None

        if guide_control_plan is None:
            self.use_selection.click(
                use_result_as_selection,
                inputs=[self.context, run_controls["task"], self.version],
                outputs=self.outputs,
                js=self.version_js,
                api_visibility="private",
            )
        else:
            self.guided_results.bind(
                self,
                checkpoint=guide_checkpoint or controls["base_model_name"],
                control_plan=guide_control_plan,
                use_selection=use_result_as_selection,
                create_tabs=create_tabs,
            )

        def invalidate(task_id, version, request: gr.Request = None):
            # Controls are the next draft. An admitted job keeps its captured
            # inputs and terminal ownership until completion or explicit Stop.
            if task_id is not None:
                return int(version)
            token = latest_ui_requests.begin(ui_request_owner(request), self.channel, int(version))
            latest_ui_requests.finish(token)
            return int(version)

        triggers = []
        for control in dict.fromkeys(
            [
                *controls.values(),
                self.context,
                self.action,
                self.task,
                self.background_step,
                self.background_source,
                self.mask,
                self.background,
                self.framing,
                self.invert,
                self.mask_choice,
                self.mask_index,
                self.mask_count,
            ]
        ):
            event = getattr(control, "input", None)
            if event is not None:
                triggers.append(event)
        triggers.append(self.context.change)
        gr.on(
            triggers=triggers,
            fn=invalidate,
            inputs=[run_controls["task"], self.version],
            outputs=self.version,
            js=self.version_js,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

        def preview_trace(stage, **state):
            if os.environ.get("RF_EDITOR_PREVIEW_DEBUG") == "1":
                logging.getLogger(__name__).warning("Editor preview %s %s", stage, state)

        def source_changed(task_id, version, request: gr.Request = None, *, source="preview"):
            invalidate(task_id, version, request)
            if task_id is not None:
                return gr.skip()
            latest_ui_requests.cancel(ui_request_owner(request), self.channel + "-preview")
            preview_trace("source-changed", origin=source, version=version)
            return {
                **self.clear_references(),
                self.context: None,
                self.source_input: source,
                self.preview_signature: None,
                self.mask: None,
                self.background: None,
                run_controls["inpaint"]: gr.update(value=None),
            }

        def input_source_changed(task_id, version, request: gr.Request = None):
            return source_changed(task_id, version, request, source="input")

        source_events = []
        for triggers, on_source in (
            ([run_controls["preview"].upload, run_controls["gallery"].select], source_changed),
            ([controls["input_image"].upload], input_source_changed),
        ):
            source_events.append(
                gr.on(
                    triggers=triggers,
                    fn=on_source,
                    inputs=[run_controls["task"], self.version],
                    outputs=[
                        self.context,
                        self.source_input,
                        self.preview_signature,
                        self.mask,
                        self.background,
                        run_controls["inpaint"],
                        *self.reference_outputs,
                    ],
                    js=self.version_js,
                    queue=False,
                    show_progress="hidden",
                    api_visibility="private",
                )
            )

        def preview_source(
            path, native, origin, previous, task_id, version, request: gr.Request = None
        ):
            preview_trace(
                "start",
                origin=origin,
                active=task_id is not None,
                path_present=path is not None,
                version=version,
            )
            if task_id is not None or origin == "input":
                return gr.skip()
            token = latest_ui_requests.begin(
                ui_request_owner(request), self.channel + "-preview", int(version)
            )
            try:
                if path is None or origin == "placeholder":
                    return latest_ui_requests.publish(
                        token,
                        lambda: {
                            controls["input_image"]: None,
                            controls["image_source"]: None,
                            self.preview_signature: None,
                        },
                    )
                from ruinedfooocus.features.gallery.actions import source_path, source_record
                from ruinedfooocus.features.models.model_identity import file_signature

                if native is not None:
                    from ruinedfooocus.features.image_processing.native_image_outputs import (
                        capture_original_source,
                    )

                    bound = capture_original_source(
                        dict(main_view=path, _native_main_source=native)
                    )
                    if isinstance(bound.get("main_view"), (str, Path)):
                        # The preview and its source marker arrive as separate
                        # change events. Wait for a coherent pair; explicit Edit
                        # still rejects mismatched originals in adopt_image.
                        preview_trace("unmatched-native-preview", version=version)
                        return gr.skip()
                    path = source_path(native)
                signature = [str(Path(path).resolve()), *file_signature(path)]
                if signature == previous:
                    preview_trace("unchanged", version=version)
                    return gr.skip()
                image, details = working_source(source_record(path))
                if signature != [str(Path(path).resolve()), *file_signature(path)]:
                    raise ValueError("The source image changed while preparing its preview.")
                updates = latest_ui_requests.publish(
                    token,
                    lambda: {
                        controls["input_image"]: image,
                        controls["image_source"]: details,
                        self.preview_signature: signature,
                    },
                )
                preview_trace("published", version=version, width=image.width, height=image.height)
                return updates
            except CancelledError:
                preview_trace("superseded", version=version)
                return gr.skip()
            except (ValueError, OSError) as error:
                logging.getLogger(__name__).warning(
                    "Editor input preview could not be prepared: %s", error
                )
                try:
                    return latest_ui_requests.publish(
                        token,
                        lambda: {
                            controls["input_image"]: None,
                            controls["image_source"]: None,
                            self.preview_signature: None,
                        },
                    )
                except CancelledError:
                    return gr.skip()
            finally:
                latest_ui_requests.finish(token)

        gr.on(
            triggers=[
                run_controls["preview"].change,
                run_controls["native_source"].change,
                self.source_input.change,
            ],
            fn=preview_source,
            inputs=[
                run_controls["preview"],
                run_controls["native_source"],
                self.source_input,
                self.preview_signature,
                run_controls["task"],
                self.version,
            ],
            outputs=[controls["input_image"], controls["image_source"], self.preview_signature],
            js=self.version_js,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        for event in source_events:
            event.success(
                preview_source,
                inputs=[
                    run_controls["preview"],
                    run_controls["native_source"],
                    self.source_input,
                    self.preview_signature,
                    run_controls["task"],
                    self.version,
                ],
                outputs=[controls["input_image"], controls["image_source"], self.preview_signature],
                js=self.version_js,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )

        def action_context(
            action,
            destination,
            tool,
            mask_choice,
            checkpoint=None,
            context=None,
            painting=False,
            current_task=None,
            cursor=None,
            preset="background-replacement",
            background="select",
            request: gr.Request = None,
        ):
            locale = resolve_locale(request=request)
            task, step, source = self.task_for_action(action)
            guidance = self.task_guidance(action, tool, locale)
            active = self.active_workflow(cursor)
            # The guided workflow keeps its chip while the action is one of its steps;
            # another task's action leaves the workflow view. A finished step changes
            # the action and the cursor together, and this refresh can read the cursor
            # before its update lands, so any step of the workflow counts; Run still
            # accepts only the cursor's current step.
            guided = current_task == "workflow" and action in self.workflow_actions(
                active, preset, background
            )
            if guided:
                task, step, source = "workflow", None, None
                guidance = self.workflow_help(action, locale)
            if action == "inpaint" and checkpoint and not self.can_inpaint(checkpoint):
                # The model decides; offering the brush would do nothing.
                guidance = t(
                    "This image model cannot inpaint. Choose an SDXL, Flux Fill or Qwen Image "
                    "2.1 model in Main, or use Edit with a prompt."
                )
            # A native edit (Ideogram 4.6, Flux 2, Qwen Image Edit...) has no strength.
            native_edit = action == "prompt-edit" and self.edits_natively(checkpoint)
            if native_edit and not guided:
                guidance = t(
                    "Changes the image as the prompt describes. This model edits natively, "
                    "so Edit strength does not apply."
                )
            masking = action == "inpaint"
            selection_options = masking and not painting
            needs_background = action in ("select-background", "compose")
            framing = action in (
                "prompt-edit",
                "inpaint",
                "generate-background",
                "upscale",
                "compose",
            )
            return self.workflow_controls(cursor, preset, background, context, request) | {
                run_controls["run"]: gr.update(
                    value=(
                        t(tool)
                        if destination == "editor"
                        and action == "generate"
                        and tool in self.QUICK_TOOLS
                        else self.action_label(action, destination)
                    )
                ),
                self.action_inputs: gr.update(
                    visible=masking or needs_background or framing, open=True
                ),
                self.mask_switch: gr.update(
                    visible=masking and bool((context or {}).get("mask_id")),
                    value=t("Use attached mask") if painting else t("Paint a mask"),
                ),
                self.mask: gr.update(visible=masking),
                self.mask_choice: gr.update(visible=selection_options),
                self.mask_index: gr.update(visible=selection_options and mask_choice == "instance"),
                self.mask_count: gr.update(visible=selection_options and mask_choice == "instance"),
                self.invert: gr.update(visible=masking),
                self.background: gr.update(visible=needs_background),
                self.framing: gr.update(visible=framing),
                self.denoise: gr.update(visible=action == "prompt-edit" and not native_edit),
                self.task: task,
                self.background_step: gr.update(
                    visible=task == "background", **({"value": step} if step else {})
                ),
                self.background_source: gr.update(
                    visible=step == "background", **({"value": source} if source else {})
                ),
                self.task_help: guidance,
                self.workflow_panel: gr.update(visible=guided),
                # These actions never read the prompt, so its processing switch is noise.
                self.prompt_processing: gr.update(
                    visible=action
                    not in (
                        "remove-background",
                        "select-background",
                        "compose",
                        "upscale",
                        "depth-map",
                        "restore-seedvr2",
                        "adjust-image",
                    )
                ),
            }

        gr.on(
            triggers=[
                self.action.change,
                self.destination.change,
                self.mask_choice.change,
                self.context.change,
                run_controls["inpaint_toggle"].change,
                self.workflow.change,
                *([controls["cn_selection"].change] if "cn_selection" in controls else []),
                *([controls["base_model_name"].change] if "base_model_name" in controls else []),
            ],
            fn=action_context,
            inputs=[
                self.action,
                self.destination,
                controls.get("cn_selection") or gr.State(None),
                self.mask_choice,
                controls.get("base_model_name") or gr.State(None),
                self.context,
                run_controls["inpaint_toggle"],
                self.task,
                self.workflow,
                self.workflow_preset,
                self.workflow_background,
            ],
            outputs=[
                run_controls["run"],
                self.action_inputs,
                self.mask_switch,
                self.mask,
                self.mask_choice,
                self.mask_index,
                self.mask_count,
                self.invert,
                self.background,
                self.framing,
                self.denoise,
                self.prompt_processing,
                self.task,
                self.background_step,
                self.background_source,
                self.task_help,
                self.workflow_panel,
                *self.workflow_outputs,
            ],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

        preview = run_controls["preview"]
        canvas = run_controls["inpaint"]
        toggle = run_controls["inpaint_toggle"]
        tool_selection = controls.get("cn_selection")
        checkpoint_control = guide_checkpoint or controls.get("base_model_name")
        guide = self.guided_results
        detach_outputs = [
            self.context,
            controls["input_image"],
            guide.handoff,
            guide.status,
            guide.denoise,
        ]

        def brush_updates(image, checkpoint):
            from ruinedfooocus.features.image_editing.inpaint_utils import editor_payload
            from ruinedfooocus.features.image_editing.ui import checkpoint_features

            features = checkpoint_features(checkpoint)
            if features["inpaint"] and not self._is_placeholder_preview(image):
                payload = editor_payload(image, preserve_alpha=features.get("qwen_local", False))
                return {
                    canvas: gr.update(value=payload, visible=True),
                    preview: gr.update(visible=False),
                    toggle: True,
                }
            return {}

        def choose_task(
            task,
            step,
            source,
            context,
            image,
            input_image,
            source_origin,
            checkpoint,
            handoff,
            cursor=None,
            preset="background-replacement",
            background="select",
            request: gr.Request = None,
        ):
            if task == "workflow":
                active = self.active_workflow(cursor)
                action = (
                    active.next_action
                    if active is not None
                    else self.workflow_actions(None, preset, background)[0]
                )
            else:
                action = self.resolve_action(task, step, source)
            locale = resolve_locale(request=request)
            updates = self.workflow_controls(cursor, preset, background, context, request) | {
                self.action: action,
                toggle: False,
                canvas: gr.update(visible="hidden"),
                preview: gr.update(visible=True),
                self.workflow_panel: gr.update(visible=task == "workflow"),
                self.background_step: gr.update(visible=task == "background"),
                self.background_source: gr.update(
                    visible=task == "background" and step == "background"
                ),
            }
            if task == "workflow":
                updates[self.task_help] = self.workflow_help(action, locale)
            if action != "generate":
                updates.update(guide.detach(self, handoff, context, request))
            if action == "generate" and create_tabs is not None:
                updates[create_tabs] = gr.update(selected="image-tools")
            if action != "inpaint":
                return updates

            try:
                if context:
                    image = self.paint_source(context, request=request)
                elif source_origin == "input":
                    image = input_image
                brush = brush_updates(image, checkpoint)
            except (OSError, ValueError, KeyError) as error:
                gr.Warning(str(error))
                return updates

            # Initialize from this click even when the Power-ups checkbox is unmounted.
            if not brush:
                return updates
            updates.update(brush)
            if tool_selection is not None:
                updates[tool_selection] = "None"
            return updates

        gr.on(
            triggers=[
                self.task.input,
                self.background_step.input,
                self.background_source.input,
                self.workflow_preset.input,
                self.workflow_background.input,
            ],
            fn=choose_task,
            inputs=[
                self.task,
                self.background_step,
                self.background_source,
                self.context,
                preview,
                controls["input_image"],
                self.source_input,
                checkpoint_control or gr.State(None),
                guide.handoff,
                self.workflow,
                self.workflow_preset,
                self.workflow_background,
            ],
            outputs=[
                self.action,
                toggle,
                canvas,
                preview,
                self.workflow_panel,
                *self.workflow_outputs,
                self.background_step,
                self.background_source,
                self.task_help,
                *([tool_selection] if tool_selection is not None else []),
                *detach_outputs,
                *([create_tabs] if create_tabs is not None else []),
            ],
            trigger_mode="always_last",
            queue=False,
            show_progress="hidden",
            show_progress_on=[],
            api_visibility="private",
        )

        def start_workflow(context, preset, background, task_id, request: gr.Request = None):
            from ruinedfooocus.features.image_editing.image_workflows import begin_workflow

            locale = resolve_locale(request=request)
            if task_id is not None:
                raise gr.Error(localize("Wait for the running image job, or stop it.", locale))
            if not context:
                raise gr.Error(
                    localize(
                        "Open an image first: Open current image, Latest generated or Choose "
                        "from Gallery.",
                        locale,
                    )
                )
            try:
                cursor = begin_workflow(
                    self.selected_store(),
                    context["session_id"],
                    preset,
                    owner=ui_request_owner(request),
                    overrides={"background_mode": background}
                    if preset == "background-replacement"
                    else None,
                )
            except (ValueError, KeyError, PermissionError) as error:
                raise gr.Error(str(error)) from None
            if cursor.revision != context["revision"]:
                raise gr.Error(localize("The image changed. Open the current image again.", locale))
            return self.workflow_controls(cursor, preset, background, context, request) | {
                self.workflow: cursor,
                self.action: cursor.next_action,
                self.notice: localize(
                    "Guided workflow started. Run each step; Undo steps back through them.", locale
                ),
            }

        def skip_step(cursor, context, preset, background, task_id, request: gr.Request = None):
            from ruinedfooocus.features.image_editing.image_workflows import (
                skip_background_removal,
            )

            if task_id is not None or self.active_workflow(cursor) is None:
                return {self.workflow: gr.skip()}
            try:
                cursor = skip_background_removal(
                    self.selected_store(), cursor, owner=ui_request_owner(request)
                )
            except ValueError:
                raise gr.Error(
                    localize(
                        "This image is not cut out yet. Run the cut-out step instead.",
                        resolve_locale(request=request),
                    )
                ) from None
            except (KeyError, PermissionError) as error:
                raise gr.Error(str(error)) from None
            return self.workflow_controls(cursor, preset, background, context, request) | {
                self.workflow: cursor,
                self.action: cursor.next_action,
            }

        def end_workflow(context, preset, background, request: gr.Request = None):
            return self.workflow_controls(None, preset, background, context, request) | {
                self.workflow: None,
                self.notice: localize(
                    "Guided workflow ended. Your image and its history are kept.",
                    resolve_locale(request=request),
                ),
            }

        panel_inputs = [self.context, self.workflow_preset, self.workflow_background]
        panel_outputs = [self.workflow, self.action, self.notice, *self.workflow_outputs]
        self.workflow_start.click(
            start_workflow,
            inputs=[*panel_inputs, run_controls["task"]],
            outputs=panel_outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        self.workflow_skip.click(
            skip_step,
            inputs=[self.workflow, *panel_inputs, run_controls["task"]],
            outputs=panel_outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        self.workflow_end.click(
            end_workflow,
            inputs=panel_inputs,
            outputs=panel_outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

        def switch_mask(
            painting, context, checkpoint, task_id, version, request: gr.Request = None
        ):
            if not context or not context.get("mask_id"):
                return gr.skip()

            def switch():
                if painting:
                    self.selected_store().artifact(
                        context["session_id"],
                        context["mask_id"],
                        revision=context["revision"],
                        owner=ui_request_owner(request),
                    )
                    return {
                        toggle: False,
                        preview: gr.update(visible=True),
                        canvas: gr.update(value=None, visible="hidden"),
                        self.notice: t(
                            "Selection mask attached to its original image. The source pixels and alpha were preserved."
                        ),
                    }
                image = self.paint_source(context, request=request)
                brush = brush_updates(image, checkpoint)
                return brush | {self.notice: t("Paint a mask")} if brush else gr.skip()

            try:
                return self._source_action(task_id, version, request, switch, prepare=True)
            except (OSError, ValueError, KeyError) as error:
                raise gr.Error(str(error)) from None

        self.mask_switch.click(
            switch_mask,
            inputs=[
                toggle,
                self.context,
                checkpoint_control or gr.State(None),
                run_controls["task"],
                self.version,
            ],
            outputs=[toggle, preview, canvas, self.notice],
            js=self.version_js,
            show_progress="hidden",
            api_visibility="private",
        )

        def adjustment_action(action, current_type):
            utility = {
                "depth-map": "Depth map",
                "restore-seedvr2": "Restore still image (SeedVR2)",
            }.get(action)
            if utility is not None:
                return [utility, gr.skip()] + (
                    [gr.update(selected="image-tools")] if create_tabs is not None else []
                )
            if action in (
                "prompt-edit",
                "inpaint",
                "remove-background",
                "generate-background",
                "upscale",
                "compose",
                "select-background",
            ):
                # These actions are set up where they are chosen, on the Edit tab;
                # the background steps stay with their guide there.
                return ["None", gr.skip()] + (
                    [gr.update(selected="editor-tools")] if create_tabs is not None else []
                )
            if action != "adjust-image":
                return [gr.skip() for _ in adjustment_outputs]
            from ruinedfooocus.features.image_processing.still_image_utilities import (
                ADJUSTMENT_LABEL,
                ADJUSTMENT_KINDS,
                adjustment_kind,
            )

            kind = adjustment_kind(ADJUSTMENT_LABEL, current_type)
            choices = list(controls["cn_type"].choices)
            known = {value for _, value in choices}
            choices += [
                (value.capitalize(), value.capitalize())
                for value in ADJUSTMENT_KINDS
                if value.capitalize() not in known
            ]
            return [ADJUSTMENT_LABEL, gr.update(value=kind.capitalize(), choices=choices)] + (
                [gr.update(selected="image-tools")] if create_tabs is not None else []
            )

        if controls.get("cn_selection") is not None and controls.get("cn_type") is not None:
            adjustment_outputs = [controls["cn_selection"], controls["cn_type"]]
            if create_tabs is not None:
                adjustment_outputs.append(create_tabs)
            self.action.change(
                adjustment_action,
                inputs=[self.action, controls["cn_type"]],
                outputs=adjustment_outputs,
                queue=False,
                api_visibility="private",
                show_progress="hidden",
                show_progress_on=[],
            )

        legacy_tool = controls.get("cn_selection")
        if legacy_tool is not None:
            _tool_actions = {
                "Adjust image": "adjust-image",
                "RemBG": "remove-background",
                "Depth map": "depth-map",
                "Restore still image (SeedVR2)": "restore-seedvr2",
            }

            def select_tool(choice, handoff, context, request: gr.Request = None):
                return {
                    self.action: _tool_actions.get(choice, "generate"),
                    toggle: False,
                    **guide.detach(self, handoff, context, request),
                }

            legacy_tool.input(
                select_tool,
                inputs=[legacy_tool, guide.handoff, self.context],
                outputs=[self.action, toggle, *detach_outputs],
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )

        def adopt_mask(path, context, request: gr.Request = None):
            if not path:
                return gr.skip()
            if not context:
                # Run owns source and mask admission together for a fresh upload.
                bound = None
            else:
                store, owner = self.selected_store(), ui_request_owner(request)
                store.artifact(
                    context["session_id"],
                    context["source_id"],
                    revision=context["revision"],
                    owner=owner,
                )
                with self._staged_input(path) as owned_path:
                    mask = store.bind_mask(
                        context["session_id"], owned_path, context["source_id"], owner=owner
                    )
                bound = dict(context, mask_id=mask.artifact_id)
            return {
                self.context: bound,
                toggle: False,
                preview: gr.update(visible=True),
                canvas: gr.update(value=None, visible="hidden"),
                self.mask_choice: "union",
                self.mask_index: 0,
                self.mask_count: 1,
                self.invert: False,
            }

        self.mask.upload(
            adopt_mask,
            inputs=[self.mask, self.context],
            outputs=[
                self.context,
                toggle,
                preview,
                canvas,
                self.mask_choice,
                self.mask_index,
                self.mask_count,
                self.invert,
            ],
            api_visibility="private",
        )

        def sync_action_buttons(
            context, preview_value, input_value, source_origin, request: gr.Request = None
        ):
            has_source = self._has_usable_source(preview_value, input_value, source_origin)
            has_context = isinstance(context, dict) and bool(context.get("session_id"))
            can_undo = False
            can_redo = False
            if has_context:
                try:
                    snapshot = self.selected_store().snapshot(
                        context["session_id"], owner=ui_request_owner(request)
                    )
                    can_undo = snapshot.can_undo
                    can_redo = snapshot.can_redo
                except (ValueError, OSError, PermissionError, KeyError):
                    has_context = False
            return {
                self.open_current: gr.update(interactive=has_source),
                self.undo: gr.update(interactive=can_undo),
                self.redo: gr.update(interactive=can_redo),
                self.reopen: gr.update(interactive=has_context),
                self.preview: gr.update(interactive=has_context or has_source),
                self.paint.load: gr.update(interactive=has_context),
            }

        gr.on(
            triggers=[
                self.context.change,
                run_controls["preview"].change,
                controls["input_image"].change,
                self.source_input.change,
            ],
            fn=sync_action_buttons,
            inputs=[
                self.context,
                run_controls["preview"],
                controls["input_image"],
                self.source_input,
            ],
            outputs=self.action_buttons,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

        def preview_readiness(*values, request: gr.Request = None):
            try:
                return self.readiness(
                    dict(zip(self.controls, values, strict=False)), request=request
                )
            except (ValueError, OSError, PermissionError, CancelledError) as error:
                return str(error)

        self.preview.click(
            preview_readiness,
            inputs=list(controls.values()),
            outputs=self.notice,
            show_progress="minimal",
            api_visibility="private",
        )
        for button, result in self.chat_open_events:
            self._bind_chat_open(button, result)

    def _newest_gallery_record(self, *, request=None):
        """Prepare the existing cold index, then read its newest owned candidate."""
        browser = getattr(self, "_picker_browser", None)
        if browser is None:
            return None
        ticket = latest_ui_requests.peek(ui_request_owner(request), self.channel)
        locale = resolve_locale(request=request)
        try:
            browser.update_images(
                locale=locale,
                only_if_uninitialized=True,
                cancelled=ticket.cancelled,
                publish=lambda commit: latest_ui_requests.publish(ticket, commit),
            )
            records = browser.load_images(
                1,
                include_paths=True,
                include_page=True,
                page_size=1,
                locale=locale,
                cancelled=ticket.cancelled,
            )[2]
        except (OSError, ValueError):
            return None
        return dict(records[0]) if records else None

    def bind_picker(self, browser):
        """A bounded in-Editor view over the existing index, with its own browse fence."""
        self._picker_browser = browser
        import asyncio
        from ruinedfooocus.app.preparation_admission import preparation_admission
        from ruinedfooocus.features.gallery.actions import select_source, source_path

        descriptor = gr.JSON({}, visible=False)
        channel = self.channel + "-picker"
        begin_js = "(...v) => { window.__rfEditorPicker=(window.__rfEditorPicker||0)+1; v[v.length-1]=window.__rfEditorPicker; return v; }"
        page_outputs = [
            self.picker_gallery,
            self.picker_records,
            self.picker_selected,
            self.picker_page,
            self.picker_total,
            self.picker_previous,
            self.picker_next,
            self.picker_open,
            self.picker_notice,
        ]

        def page_request(page, version, request: gr.Request = None, *, delta=0, first=False):
            ticket = latest_ui_requests.begin(ui_request_owner(request), channel, int(version))
            try:
                page = int(page or 1)
            except (TypeError, ValueError, OverflowError):
                page = 1
            return {
                self.picker: gr.update(visible=True),
                descriptor: {
                    "version": ticket.version,
                    "page": 1 if first else max(1, page + delta),
                },
            }

        from functools import partial

        for trigger, page_callback in (
            (self.choose_gallery.click, partial(page_request, first=True)),
            (self.picker_page.input, page_request),
            (self.picker_previous.click, partial(page_request, delta=-1)),
            (self.picker_next.click, partial(page_request, delta=1)),
        ):
            trigger(
                page_callback,
                inputs=[self.picker_page, self.picker_version],
                outputs=[self.picker, descriptor],
                js=begin_js,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )

        async def prepare_picker(value, request: gr.Request = None, progress=gr.Progress()):
            ticket = None
            try:
                ticket = latest_ui_requests.get(
                    ui_request_owner(request), channel, value["version"], start=True
                )
                locale = resolve_locale(request=request)

                def work():
                    status = browser.update_images(
                        locale=locale,
                        only_if_uninitialized=True,
                        cancelled=ticket.cancelled,
                        progress=lambda count, parsed, reused: progress(
                            None,
                            desc=localize(
                                "Scanning Gallery: {count} files ({reused} unchanged)",
                                locale,
                                count=count,
                                reused=reused,
                            ),
                        ),
                        publish=lambda commit: latest_ui_requests.publish(ticket, commit),
                    )
                    images, text, records, page = browser.load_images(
                        value["page"],
                        include_paths=True,
                        include_page=True,
                        page_size=8,
                        locale=locale,
                        cancelled=ticket.cancelled,
                    )
                    return images, f"{text}\n\n{status}" if status else text, records, page

                future = preparation_admission.submit_work(
                    work,
                    cancelled=ticket.cancelled,
                )
                latest_ui_requests.attach(ticket, future)
                images, text, records, page = await asyncio.wrap_future(future)
                result = {
                    self.picker_gallery: gr.Gallery(
                        value=images, selected_index=None, preview=False, render=False
                    ),
                    self.picker_records: [
                        dict(record, _picker_version=ticket.version) for record in records
                    ],
                    self.picker_selected: None,
                    self.picker_page: gr.update(value=page["page"], maximum=page["pages"]),
                    self.picker_total: f"{page['page']} / {page['pages']}",
                    self.picker_previous: gr.update(interactive=page["page"] > 1),
                    self.picker_next: gr.update(interactive=page["page"] < page["pages"]),
                    self.picker_open: gr.update(interactive=False),
                    self.picker_notice: text,
                }
                return latest_ui_requests.publish(ticket, lambda: result)
            except (CancelledError, asyncio.CancelledError):
                return gr.skip()
            except (ValueError, OSError, KeyError, TypeError) as error:
                if ticket is None:
                    return gr.skip()
                message = str(error)
                try:
                    return latest_ui_requests.publish(
                        ticket,
                        lambda: {
                            self.picker_notice: message,
                            self.picker_open: gr.update(interactive=False),
                            self.picker_records: [],
                            self.picker_selected: None,
                        },
                    )
                except CancelledError:
                    return gr.skip()
            finally:
                if ticket is not None:
                    latest_ui_requests.finish(ticket)

        descriptor.change(
            prepare_picker,
            inputs=descriptor,
            outputs=page_outputs,
            concurrency_limit=2,
            trigger_mode="always_last",
            show_progress="minimal",
            show_progress_on=self.picker_notice,
            api_visibility="private",
        )

        def validate(record, request):
            if not isinstance(record, dict):
                raise gr.Error("Choose an image in this Gallery picker first.")
            try:
                ticket = latest_ui_requests.get(
                    ui_request_owner(request), channel, record.get("_picker_version")
                )
                source_path(record)
                return ticket
            except (CancelledError, ValueError, OSError):
                raise gr.Error("The image list changed. Choose the image again.") from None

        def pick(records, evt: gr.SelectData, request: gr.Request = None):
            try:
                record = select_source(records, evt.index, evt.value.get("caption"))
                ticket = validate(record, request)
                return latest_ui_requests.publish(
                    ticket,
                    lambda: {
                        self.picker_selected: record,
                        self.picker_notice: Path(record["path"]).name,
                        self.picker_open: gr.update(interactive=True),
                    },
                )
            except (CancelledError, ValueError, OSError, AttributeError, gr.Error) as error:
                return {
                    self.picker_selected: None,
                    self.picker_notice: str(error),
                    self.picker_open: gr.update(interactive=False),
                }

        picked = self.picker_gallery.select(
            pick,
            inputs=self.picker_records,
            outputs=[self.picker_selected, self.picker_notice, self.picker_open],
            show_progress="hidden",
            api_visibility="private",
        )

        def open_pick(record, task_id, version, request: gr.Request = None):
            def adopt():
                ticket = validate(record, request)
                from ruinedfooocus.features.image_processing.native_image_formats import (
                    image_metadata,
                )

                metadata = image_metadata(source_path(record)).get("parameters", {})

                def publish():
                    snapshot = open_editor(
                        record,
                        metadata,
                        owner=ui_request_owner(request),
                        store=self.selected_store(),
                    )
                    return self.snapshot_updates(snapshot, request=request) | {
                        self.action: "prompt-edit",
                        self.picker: gr.update(visible=False),
                    }

                updates = publish()
                return latest_ui_requests.publish(ticket, lambda: updates)

            return self._source_action(task_id, version, request, adopt, prepare=True)

        def open_after_pick(record, task_id, version, request: gr.Request = None):
            if record is None:
                return gr.skip()
            return open_pick(record, task_id, version, request)

        # Choosing a tile is the whole action; no second confirmation click.
        picked.success(
            open_after_pick,
            inputs=[self.picker_selected, self.run_controls["task"], self.version],
            outputs=[*self.source_outputs, self.picker],
            js=self.version_js,
            show_progress="minimal",
            show_progress_on=self.notice,
            api_visibility="private",
        )
        self.picker_open.click(
            open_pick,
            inputs=[self.picker_selected, self.run_controls["task"], self.version],
            outputs=[*self.source_outputs, self.picker],
            js=self.version_js,
            show_progress="minimal",
            show_progress_on=self.notice,
            api_visibility="private",
        )

        def close_picker(request: gr.Request = None):
            latest_ui_requests.cancel(ui_request_owner(request), channel)
            return gr.update(visible=False), None, gr.update(interactive=False)

        self.picker_close.click(
            close_picker,
            outputs=[self.picker, self.picker_selected, self.picker_open],
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )

    def bind_library(
        self,
        button,
        selected,
        metadata,
        prompt_version,
        *,
        validate_record,
        resolve_selection=None,
        visible_records=None,
    ):
        from ruinedfooocus.features.prompting.ui_draft_fence import capture_draft, publish_draft

        size_auto = self.controls.get("resolution_auto") or gr.State(True)
        selection = gr.JSON(None, visible=False)
        inputs = [
            selected,
            metadata,
            prompt_version,
            self.controls["prompt"],
            self.controls["negative"],
            self.controls["base_model_name"],
            self.controls["aspect_ratios_selection"],
            self.controls["custom_width"],
            self.controls["custom_height"],
            size_auto,
            self.run_controls["task"],
            self.version,
            selection,
            visible_records if visible_records is not None else gr.State([]),
        ]
        result = gr.JSON(None, visible=False)
        guard, capture = capture_draft(self.controls["prompt"], inputs, f"editor-open-{result._id}")
        begin = (
            "(...values) => { window.__rfEditorRequest=(window.__rfEditorRequest||1)+1; "
            f"values[{inputs.index(self.version)}]=window.__rfEditorRequest; "
            f"values[{inputs.index(selection)}]=window.ruinedFooocusGallerySelection?.read() ?? null; "
            "return (" + capture + ")(...values); }"
        )

        def open_library(
            record,
            saved,
            version,
            prompt,
            negative,
            model,
            ratio,
            width,
            height,
            automatic,
            task_id,
            publication_version,
            clicked_caption,
            records,
            draft,
            request: gr.Request = None,
        ):
            if task_id is not None:
                return {
                    self.notice: t(
                        "An image job is still running. Finish it or use Stop, then open this image again."
                    )
                }
            owner = ui_request_owner(request)
            ticket = latest_ui_requests.begin(owner, self.channel, int(publication_version))
            try:
                if resolve_selection is not None:
                    record, saved = resolve_selection(record, clicked_caption, records)
                validate_record(record, request)
                from ruinedfooocus.features.gallery.image_metadata import read_metadata

                data, warning = read_metadata(saved) or {}, ""
                original = version == "Original prompt"
                selected_prompt = data.get("raw_prompt" if original else "prompt")
                selected_negative = data.get("raw_negative" if original else "negative")
                metadata_updates = [
                    selected_prompt if isinstance(selected_prompt, str) else gr.skip(),
                    selected_negative if isinstance(selected_negative, str) else gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                    gr.skip(),
                ]
                if data.get("base_model_name"):
                    from ruinedfooocus.app import state as shared
                    from ruinedfooocus.features.gallery.actions import resolve_resource
                    from ruinedfooocus.features.models.selection import checkpoint_choices

                    try:
                        restored = resolve_resource(
                            shared.models,
                            "checkpoints",
                            data["base_model_name"],
                            data.get("base_model_hash"),
                        )
                        metadata_updates[2] = gr.update(
                            choices=checkpoint_choices(
                                shared.models.get_names("checkpoints"),
                                restored,
                                lambda name: shared.models.get_models_by_path(
                                    "checkpoints", name, fetch=False
                                ),
                            ),
                            value=restored,
                        )
                    except ValueError as error:
                        warning = str(error)
                validate_record(record, request)

                def adopt():
                    snapshot = open_editor(record, saved, owner=owner, store=self.selected_store())
                    if automatic:
                        metadata_updates[3:] = [
                            "Custom...",
                            snapshot.current.frame.width,
                            snapshot.current.frame.height,
                        ]
                    updates = self.snapshot_updates(snapshot, navigate=True, request=request)
                    if warning:
                        updates[self.notice] += "\n\n" + warning
                    updates[self.action] = "prompt-edit"
                    updates[result] = dict(
                        guard=draft,
                        updates=metadata_updates,
                        stale=None,
                        message=t(
                            "The Create draft changed while this image loaded. Your newer values were kept."
                        ),
                    )
                    return updates

                updates = adopt()
                validate_record(record, request)
                return latest_ui_requests.publish(ticket, lambda: updates)
            except CancelledError:
                return gr.skip()
            except PermissionError:
                raise
            except (ValueError, OSError) as error:
                raise gr.Error(str(error)) from None
            finally:
                latest_ui_requests.finish(ticket)

        event = button.click(
            open_library,
            inputs=[*inputs, guard],
            outputs=[*self.source_outputs, result],
            js=begin,
            show_progress="minimal",
            show_progress_on=self.notice,
            api_visibility="private",
        )
        publish_draft(
            event,
            result,
            prompt=self.controls["prompt"],
            outputs=[
                self.controls[name]
                for name in (
                    "prompt",
                    "negative",
                    "base_model_name",
                    "aspect_ratios_selection",
                    "custom_width",
                    "custom_height",
                )
            ],
        )

    def readiness(self, values, *, request=None):
        from ruinedfooocus.app import async_worker as worker
        from ruinedfooocus.features.generation.image_preparation import image_readiness

        data = self.build_request(values, request=request)
        try:
            if "_editor_selected_background" in data:
                return t("Ready: the selected background uses existing owned pixels.")
            data = worker.capture_image_data(data)
            readiness = image_readiness(data)
            return "\n\n".join(
                [
                    readiness.state,
                    *(
                        row.role + ": " + row.name + " · " + row.status
                        for row in readiness.requirements
                    ),
                    *readiness.reasons,
                ]
            )
        finally:
            editor_session.cancel_request(
                data, owner=ui_request_owner(request), store=self.selected_store()
            )

    def run(self, values, version):
        """Fence the existing stream; only a successful current terminal adopts pixels."""
        owner = ui_request_owner()
        latest_ui_requests.cancel(owner, self.channel + "-preview")
        ticket = latest_ui_requests.begin(owner, self.channel, int(version))
        task_id = None
        try:
            data = latest_ui_requests.publish(ticket, lambda: self.build_request(values))
            adopted = None
            if not values.get("_editor_context") and data.get("_editor_context"):
                adopted = self.selected_store().snapshot(
                    data["_editor_context"]["session_id"], owner=owner
                )
            selection = data.pop("_editor_selected_background", None)
            if selection is not None:
                from ruinedfooocus.features.image_editing.image_workflows import selected_background

                path, execution = selected_background(selection, self.selected_store(), owner=owner)
                snapshot = latest_ui_requests.publish(
                    ticket,
                    lambda: self.selected_store().complete(
                        selection.ticket,
                        path,
                        execution=execution,
                        owner=owner,
                        check_cancelled=ticket.cancelled.is_set,
                    ),
                )
                retained = (values.get("_editor_context") or {}).get("additional_image_ids")
                # The background is in place; placing the subject comes next.
                updates = self.snapshot_updates(
                    snapshot, additional=retained or [selection.ticket.source.artifact_id]
                ) | {self.action: "compose"}
                if selection.cursor is not None:
                    updates |= self.workflow_advanced(
                        selection, selection.ticket.operation_id, snapshot
                    )
                yield updates
                return
            with self._request_stream(data) as stream:
                for updates in stream:
                    updates = dict(updates)
                    if task_id is None and values.get("main_view") is not None:
                        updates.pop(self.run_controls["preview"], None)
                    observed_task = updates.get(self.run_controls["task"])
                    if observed_task is not None:
                        task_id = observed_task
                    if adopted is not None and task_id is not None:
                        source_updates = self.snapshot_updates(adopted)
                        # An uploaded/painted mask and manual frame belong to this
                        # captured request. Source admission must not reset them.
                        for control in (
                            self.mask,
                            self.background,
                            self.run_controls["inpaint"],
                            self.run_controls["inpaint_toggle"],
                        ):
                            source_updates.pop(control, None)
                        updates = source_updates | updates
                        adopted = None
                    if not latest_ui_requests.current(ticket):
                        if task_id is not None:
                            self.stop_request(task_id)
                        yield {
                            self.notice: t("Stopped.")
                            if ticket.reason == "stopped"
                            else t(
                                "The image or settings changed. The older result was not applied."
                            ),
                            self.run_controls["run"]: gr.update(interactive=True, visible=True),
                            self.run_controls["stop"]: gr.update(visible=False),
                            self.run_controls["progress"]: gr.update(visible=False),
                            self.run_controls["task"]: None,
                        }
                        return
                    records = updates.get(self.run_controls["artifacts"])
                    terminal = None
                    if self.run_controls["artifacts"] in updates and task_id is not None:
                        from ruinedfooocus.app import async_worker as worker

                        terminal = worker.editor_result(task_id)
                    if self.run_controls["artifacts"] in updates and not records:
                        updates = {
                            control: update
                            for control, update in updates.items()
                            if control
                            in [
                                self.run_controls[name]
                                for name in ("run", "stop", "progress", "task", "hint")
                            ]
                        }
                        previous_preview = values.get("main_view")
                        if previous_preview is not None and (
                            not isinstance(previous_preview, (str, Path))
                            or Path(previous_preview).is_file()
                        ):
                            updates[self.run_controls["preview"]] = gr.update(
                                value=previous_preview, visible=True
                            )
                    if records or terminal is not None and terminal.get("status") == "completed":
                        if terminal is not None and terminal.get("status") != "completed":
                            rejected = {
                                self.notice: t(
                                    "The image operation did not complete. Your current image was kept."
                                ),
                                self.run_controls["run"]: gr.update(interactive=True, visible=True),
                                self.run_controls["stop"]: gr.update(visible=False),
                                self.run_controls["progress"]: gr.update(visible=False),
                                self.run_controls["task"]: None,
                            }
                            previous_preview = values.get("main_view")
                            if previous_preview is not None and (
                                not isinstance(previous_preview, (str, Path))
                                or Path(previous_preview).is_file()
                            ):
                                rejected[self.run_controls["preview"]] = gr.update(
                                    value=previous_preview, visible=True
                                )
                            yield rejected
                            continue

                        def adopt_terminal(terminal=terminal, records=records, updates=updates):
                            if terminal:
                                self.result_context(terminal)
                            snapshot = (
                                self.selected_store().snapshot(
                                    terminal["snapshot"]["session_id"], owner=owner
                                )
                                if terminal
                                else self.adopt_image(
                                    records[0].get("display", records[0]["path"]),
                                    native_source=records[0]
                                    if records[0].get("precision")
                                    else None,
                                    owner=owner,
                                )
                            )
                            context = data.get("_editor_context") or {}
                            additional = context.get("additional_image_ids", ())
                            if data.get("_editor_action") == "generate-background":
                                additional = additional or [context["source_id"]]
                            elif data.get("_editor_action") in ("compose", "remove-background"):
                                additional = []
                            result = dict(updates) | self.snapshot_updates(
                                snapshot, additional=additional
                            )
                            # A finished background step leads to the next one.
                            following = {
                                "remove-background": "select-background",
                                "select-background": "compose",
                                "generate-background": "compose",
                                # The brush closes on the new image; choosing Inpaint
                                # again opens it there, fresh.
                                "inpaint": "prompt-edit",
                            }.get(data.get("_editor_action"))
                            if following is not None:
                                result[self.action] = following
                            if terminal and data.get("_editor_action") == "generate-background":
                                # That prompt described only the background; the next
                                # prompt step describes the whole picture.
                                result[self.controls["prompt"]] = ""
                            step = data.get("_image_workflow_step")
                            if terminal and step is not None and step.cursor is not None:
                                result.update(
                                    self.workflow_advanced(
                                        step, terminal.get("operation_id"), snapshot
                                    )
                                )
                            if data.get("_editor_action") == "inpaint":
                                result[self.notice] = (
                                    str(result.get(self.notice, ""))
                                    + " · "
                                    + localize(
                                        "To change another area, choose Inpaint selected area "
                                        "again.",
                                        request_locale(),
                                    )
                                )
                            return result

                        updates = latest_ui_requests.publish(ticket, adopt_terminal)
                    yield latest_ui_requests.publish(ticket, lambda updates=updates: updates)
        except (ValueError, OSError, PermissionError, CancelledError) as error:
            # A user's Stop cancels without starting a newer request, so this
            # request still owns the controls and must restore Run.
            stopped = isinstance(error, CancelledError) and ticket.reason == "stopped"
            updates = {self.notice: t("Stopped.") if stopped else str(error)}
            if stopped or (
                not isinstance(error, CancelledError) and latest_ui_requests.current(ticket)
            ):
                # The stream may already have swapped Run for Stop. A newer
                # request owns these controls, so only the current one resets them.
                updates.update(
                    {
                        self.run_controls["run"]: gr.update(interactive=True, visible=True),
                        self.run_controls["stop"]: gr.update(visible=False),
                        self.run_controls["progress"]: gr.update(visible=False),
                        self.run_controls["task"]: None,
                    }
                )
            yield updates
        finally:
            latest_ui_requests.finish(ticket)

    @contextmanager
    def _request_stream(self, data):
        stream = self.run_request(data)
        closing_exit = False
        try:
            yield stream
        except GeneratorExit:
            closing_exit = True
            raise
        finally:
            try:
                stream.close()
            except Exception:
                if not closing_exit:
                    raise
                logging.getLogger(__name__).warning(
                    "Editor stream cleanup failed while closing", exc_info=True
                )

    def _source_values(self, values, *, request=None):
        """Admit the visible/uploaded still on Run, retaining valid owned context."""
        if values.get("_editor_destination") == "create" or values.get("_editor_context"):
            return values
        uploaded = values.get("_editor_source_input") == "input"
        selected = values.get("input_image") if uploaded else values.get("main_view")
        native = None if uploaded else values.get("_native_main_source")
        if selected is None:
            selected = values.get("input_image")
            native = None
        if values.get("_editor_source_input") == "placeholder":
            selected = None
        if isinstance(selected, (str, Path)):
            from ruinedfooocus.core.paths import asset_path

            if Path(selected).resolve() == asset_path("init_image.png").resolve():
                selected = None
        if selected is None:
            if values.get("_editor_action", "generate") == "generate":
                return values
            raise ValueError("Choose or upload an image to run this action.")
        snapshot = self.adopt_image(selected, native_source=native, owner=ui_request_owner(request))
        result = dict(
            values, **self.SOURCE_REFERENCES, _editor_context=self.public_context(snapshot)
        )
        result["reference_images"] = []
        result.pop("_editor_guide_request", None)
        return result

    def build_request(self, values, *, request=None):
        """Capture one explicit P4 step; the accepted worker owns final P1/P2 binding."""
        from ruinedfooocus.features.image_editing import image_workflows as workflows
        from ruinedfooocus.features.image_editing.mask_handoffs import capture_mask_handoff

        if values.get("_editor_destination") == "create":
            guided = (
                values.get("_editor_guide_handoff") is not None
                or values.get("_editor_guide_request") is not None
            )
            # Project new-image intent without clearing the shared Editor widgets.
            values = dict(
                values,
                _editor_action="generate",
                _editor_context=None,
                editor_context=None,
                input_image=None,
                reference_images=[],
                inpaint_toggle=False,
                inpaint_view=None,
                outpaint_left=0,
                outpaint_top=0,
                outpaint_right=0,
                outpaint_bottom=0,
                qwen_union_guide=None,
                qwen_union_source=None,
                qwen_union_mask=None,
                reference_adapter_image=None,
                control_inpaint_image=None,
                control_inpaint_mask=None,
                cn_selection="None",
                cn_type=None,
                _editor_guide_handoff=None,
            )
            values.pop("_editor_guide_request", None)
            if guided:
                # The map route is transient. Keep the Editor controls intact,
                # but do not carry its selected consumer into a fresh image.
                for name in (
                    "controlnet",
                    "cn_model",
                    "cn_model_signature",
                    "cn_depth_preprocess",
                    "control_recipe",
                    "control_union_type",
                    "control_guide_denoise",
                ):
                    values.pop(name, None)
            if values.get("automatic_upscale_target") == "Input image only":
                values["automatic_upscale_target"] = "Generated image"
        action = values.get("_editor_action", "generate")
        values = self._source_values(values, request=request)
        if action != "generate" and values.get("_editor_guide_handoff") is not None:
            values = dict(values)
            handoff = values.pop("_editor_guide_handoff")
            values.pop("_editor_guide_request", None)
            context = values.get("_editor_context")
            if self.guided_results._matches(handoff, context):
                values["_editor_context"] = dict(context, additional_image_ids=[])
        if action == "generate":
            result = dict(values)
            if (
                values.get("_editor_destination") == "editor"
                and values.get("automatic_upscale_target") == "Input image only"
            ):
                # An explicit Editor tool owns the current source; the upload-only
                # route belongs to the Create viewer.
                result.update(automatic_upscale_target="Generated image", automatic_upscale="Off")
                result.pop("upscale_upload", None)
            if (
                values.get("_editor_destination") == "editor"
                and values.get("cn_selection") in (None, "", "None")
                and not values.get("inpaint_toggle")
                and values.get("_editor_guide_handoff") is None
            ):
                # The Editor changes an existing image. Without a tool this action
                # would ignore the image and generate a new one from the prompt.
                raise ValueError(
                    "Choose a tool in Power-ups for this image, or use Create for a new image."
                )
            if values.get("_editor_destination") == "editor" and values.get("_editor_context"):
                result["editor_context"] = values["_editor_context"]
                if values.get("cn_selection") in self.QUICK_TOOLS:
                    from ruinedfooocus.features.gallery.actions import source_record

                    context = values["_editor_context"]
                    source = self.selected_store().artifact(
                        context["session_id"],
                        context["source_id"],
                        revision=context["revision"],
                        owner=ui_request_owner(request),
                    )
                    image, details = working_source(source_record(source.path))
                    result.update(
                        input_image=image,
                        main_view=image.copy(),
                        image_source=details,
                        _native_main_source=None,
                    )
            return self._capture_guided_request(result, request=request)
        context = values.get("_editor_context")
        if not context:
            raise ValueError("Choose or upload an image to run this action.")
        owner, store = ui_request_owner(request), self.selected_store()
        source = store.artifact(
            context["session_id"], context["source_id"], revision=context["revision"], owner=owner
        )
        cursor = None
        active = self.active_workflow(values.get("_editor_workflow"))
        if (
            values.get("_editor_task") != "workflow"
            and active is not None
            and action == active.next_action
            and (active.session_id, active.revision) == (context["session_id"], context["revision"])
        ):
            # Running exactly the workflow's current step on its image is that step,
            # whichever image action chip is showing.
            cursor = active
        elif values.get("_editor_task") == "workflow":
            cursor = active
            if cursor is None:
                raise ValueError("Start the guided workflow first, or choose another image action.")
            if (cursor.session_id, cursor.revision) != (context["session_id"], context["revision"]):
                raise ValueError(
                    "The image changed outside the guided workflow (undo, redo or another edit). "
                    "End the workflow and start it again."
                )
            if action != cursor.next_action:
                raise ValueError("Run the guided workflow's current step, or end the workflow.")
        if action in ("depth-map", "restore-seedvr2", "adjust-image"):
            from ruinedfooocus.features.gallery.actions import source_record
            from ruinedfooocus.features.gallery.editing_workflow import build_library_request
            from ruinedfooocus.features.gallery.ui import REFERENCE_RESETS
            from ruinedfooocus.features.image_editing import ui as tools
            from ruinedfooocus.features.image_processing.still_image_utilities import (
                ADJUSTMENT_KINDS,
            )

            if action == "adjust-image":
                action = tools.tool_kind(values.get("cn_selection"), values.get("cn_type"))
                if action not in ADJUSTMENT_KINDS:
                    raise ValueError("Choose the Adjust image tool and its adjustment group.")

            return build_library_request(
                values,
                source_record(source.path),
                prompt=values.get("prompt", ""),
                negative=values.get("negative", ""),
                checkpoint=values.get("base_model_name"),
                action=action,
                resets=REFERENCE_RESETS,
                features=dict(native_edit=False, inpaint=False, qwen_local=False),
                presets=tools.controlnet.cn_options,
                custom=tools.NEWCN,
                tool_resource=values.get(
                    "native_vision_model" if action == "depth-map" else "seedvr2_model"
                ),
                editor_context=context,
                editor_store=store,
                owner=owner,
            )
        if action not in workflows.ACTIONS:
            raise ValueError("Choose a supported image action.")
        parameters = {
            key: values[key]
            for key in workflows.ACTION_FIELDS[action]
            if key in values
            and values[key] is not None
            and key not in workflows.CANVAS_EXTENSION_FIELDS
        }
        parameters.update(
            image_resize_mode=values.get("_editor_framing", "preserve"), alpha_policy="preserve"
        )
        if action != "select-background":
            width, height = (
                values.get("custom_width", source.frame.width),
                values.get("custom_height", source.frame.height),
            )
            selected_ratio = values.get("aspect_ratios_selection")
            explicit_custom_size = not values.get("resolution_auto", True) and (
                selected_ratio in (None, "", "Custom...")
            )
            if action in ("remove-background", "compose") or (
                action in ("prompt-edit", "inpaint", "generate-background")
                and parameters["image_resize_mode"] == "preserve"
                and not explicit_custom_size
            ):
                # Preserve frame keeps the source image's exact dimensions unless
                # the user explicitly typed custom target dimensions on Custom...
                width, height = source.frame.size
            elif parameters["image_resize_mode"] in ("pad", "crop") and selected_ratio not in (
                None,
                "",
                "Custom...",
            ):
                from ruinedfooocus.features.models.resolution_dropdown import dimension_value

                dim = dimension_value(selected_ratio)
                if dim and "x" in dim:
                    parts = dim.split("x", 1)
                    if all(part.isdigit() for part in parts):
                        width, height = int(parts[0]), int(parts[1])
            if int(width) != width or int(height) != height:
                raise ValueError("Choose whole-number output dimensions.")
            parameters.update(target_width=int(width), target_height=int(height))
        family = None
        if action == "prompt-edit":
            from ruinedfooocus.features.image_editing.ui_guidance import family_for_checkpoint

            family = family_for_checkpoint(values.get("base_model_name"))
            parameters["denoise"] = values.get("_editor_denoise", 0.3)
        if action == "upscale":
            upscaler = values.get("automatic_upscale")
            parameters["upscaler"] = (
                "2× General (RealESRGAN)" if not upscaler or upscaler == "Off" else upscaler
            )
            explicit_target = values.get("_editor_upscale_target")
            if values.get("resolution_auto", True) or explicit_target != [width, height]:
                # A shared generation size is not an explicit Editor target.
                # Only an Editor input event captures a matching target size.
                from ruinedfooocus.features.generation.automatic_upscale import scale_for

                factor = scale_for(parameters["upscaler"])
                parameters.update(
                    target_width=round(source.frame.width * factor),
                    target_height=round(source.frame.height * factor),
                )
        if action == "select-background":
            path = values.get("_editor_background")
            if not path:
                raise ValueError("Choose the background image for this step.")
            with self._staged_input(path) as owned_path:
                parameters["background_id"] = store.bind_image(
                    context["session_id"], owned_path, owner=owner
                ).artifact_id
        if action == "compose":
            additional = context.get("additional_image_ids") or []
            background = values.get("_editor_background")
            if additional:
                # Select/generate background already captured both roles. Its
                # upload can remain populated; it is not the foreground.
                parameters["foreground_id"] = additional[0]
            elif background:
                with self._staged_input(background) as path:
                    parameters["background_id"] = store.bind_image(
                        context["session_id"], path, owner=owner
                    ).artifact_id
            else:
                raise ValueError("Choose a background image to compose with this foreground.")
            parameters.setdefault("composition_mode", "SRC_OVER")
        mask = None
        if action == "inpaint":
            extending = False
            mask_id = context.get("mask_id")
            uploaded = values.get("_editor_mask")
            canvas = values.get("inpaint_view")
            painting = values.get(
                "inpaint_toggle", not mask_id and not uploaded and canvas is not None
            )
            if painting:
                from ruinedfooocus.features.image_editing.inpaint_utils import (
                    outpaint_margins,
                    source_and_mask,
                )

                _, selection = source_and_mask(
                    source.path,
                    canvas,
                    preserve_alpha=True,
                    allow_empty=any(outpaint_margins(values)),
                )
                if selection is None:
                    from ruinedfooocus.features.image_editing.ui_guidance import (
                        family_for_checkpoint,
                    )

                    family = family_for_checkpoint(values.get("base_model_name"))
                    extending = True
                    parameters.update(
                        (key, values[key])
                        for key in workflows.CANVAS_EXTENSION_FIELDS
                        if key in values
                    )
                    mask_id = None
                else:
                    with self._staged_input(selection) as path:
                        mask_id = store.bind_mask(
                            context["session_id"], path, context["source_id"], owner=owner
                        ).artifact_id
            elif not mask_id and uploaded:
                with self._staged_input(values["_editor_mask"]) as path:
                    mask_id = store.bind_mask(
                        context["session_id"], path, context["source_id"], owner=owner
                    ).artifact_id
            if not mask_id and not extending:
                raise ValueError(
                    "Choose an exact-frame grayscale selection mask before inpainting."
                )
            choice = "union" if painting else values.get("_editor_mask_choice", "union")
            if mask_id:
                mask = capture_mask_handoff(
                    store,
                    context["session_id"],
                    context["revision"],
                    context["source_id"],
                    mask_id,
                    owner=owner,
                    choice=choice,
                    instance_count=1 if painting else int(values.get("_editor_mask_count", 1)),
                    instance_index=int(values.get("_editor_mask_index", 0))
                    if choice == "instance"
                    else None,
                    invert=values.get("_editor_mask_invert", False),
                )
        step = workflows.capture_step(
            store,
            context["session_id"],
            context["revision"],
            action,
            parameters,
            owner=owner,
            mask=mask,
            family=family,
            cursor=cursor,
        )
        if action == "select-background":
            return {"_editor_selected_background": step, editor_session.KEY: step.ticket}
        data = dict(values) | workflows.worker_request(step, store, owner=owner)
        # The cursor travels inside the captured step; the UI copy stays in the UI.
        data.pop("_editor_workflow", None)
        data.update(
            preset_selection=None,
            _metadata_prompt=True,
            _apply_prompt_processing=bool(values.get("_editor_prompt_processing")),
            obp_assume_direct_control=False,
            obp_image_prompt=False,
            cn_selection="None",
            cn_type=None,
            _image_guidance_checkpoint=values.get("base_model_name"),
        )
        if not values.get("_editor_prompt_processing"):
            data.update(style_selection=[], auto_negative=False)
        return data

    def _capture_guided_request(self, data, *, request=None):
        """Freeze owned original and guide before worker/ticket/plan admission."""
        from ruinedfooocus.features.image_editing import guide_handoffs as guides

        handoff = data.get(guides.HANDOFF_KEY)
        if handoff is None:
            return data
        if not self.guided_results._matches(handoff, data.get("editor_context")):
            raise ValueError(
                "The original image or its editing guide changed. Adopt the guide again."
            )
        from ruinedfooocus.app import state as shared
        from ruinedfooocus.features.image_editing import controlnet
        from ruinedfooocus.features.image_editing.image_guidance import effective_preset_checkpoint
        from ruinedfooocus.features.image_editing.ui_guidance import family_for_checkpoint

        checkpoint = effective_preset_checkpoint(
            data.get("base_model_name"),
            data.get("preset_selection"),
            shared.settings.default_settings.get("preset_mode", 7),
        )
        if checkpoint is None:
            raise ValueError("Select a current compatible checkpoint before controlled editing.")
        values = dict(data, controlnet=controlnet.get_settings(data))
        return guides.capture_request(
            values,
            store=self.selected_store(),
            owner=ui_request_owner(request),
            manager=shared.path_manager,
            family=family_for_checkpoint(checkpoint),
        )
