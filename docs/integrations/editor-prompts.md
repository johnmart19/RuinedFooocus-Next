# Editor prompt conditioning

Editor **Edit with a prompt** captures the current owned image, selected model,
exact instruction, dimensions and denoise before execution. The existing
`image_components.edit_control` selects a native image-edit route when supported,
otherwise ordinary image-to-image. This does not change the selected model.

Native editors receive the exact instruction. Ordinary image models, including
SDXL/Janku and Anima, redraw from the source pixels at the selected edit strength.
Their text conditioning comes from the current prompt. Describe the desired
result for ordinary models. Inpainting uses the selected mask, source pixels
and the current prompt to redraw the selected area.

`features/image_editing/edit_prompt.py` records the route for captured
`prompt-edit` and supported inpainting. Requested `prompt`, `raw_prompt` and
the operation ticket retain the exact current text.
PNG `image_edit_prompt` metadata records the base source positive, current
instruction, up to three recent prior instructions and the actual route. Repeated
edits keep that same source description in their provenance. Prior
instructions have a combined 4,096-character budget; whole oldest entries are
dropped. Older changes remain in the current pixels and owned history.

Source descriptions longer than 16,384 characters are omitted from this metadata
with a reason. The current instruction stays intact. Earlier commands, style
choices and model references remain in lineage and history. Explicit directives
in the current prompt still apply. Optional styles and automatic negative
processing use the current Editor controls.

## Explicit image description

Prompt tools **Describe image** uses the existing queued caption service and the
image description engine selected in Settings. It follows Run's active upload
versus displayed-image choice, freezes a working pixel copy, and validates an
original file again before publishing. Precision preview markers resolve their
actual original. The startup placeholder is not a caption source.

The description replaces the prompt directly and **Undo description** restores
the previous draft while it remains current. The existing browser draft fence
also watches only the two candidate image controls; active-source changes revoke
that caption's image context even when display URLs stay identical. A newer
typed prompt or source wins over a late caption. Uploads never trigger caption
inference, and captioning does not change owned Editor history.

Focused CPU checks:

```sh
python tools/check_cpu.py test_editor_prompt_routing.py test_editor_workspace_actions.py test_library_editing_workflow.py test_image_workflow_handoffs.py test_image_workflow_modes.py test_prompt_processing.py test_metadata_guidance_replay.py test_image_request_isolation.py
python tools/check_cpu.py test_prompt_caption.py test_prompt_draft_fence.py
```

These checks cover request, prompt and metadata contracts with owned tiny images.
Actual model instruction quality, GPU generation and browser behavior require
their own acceptance evidence.
