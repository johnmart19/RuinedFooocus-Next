# Local Chat image-tool contracts

The bounded image tools are `generate_image`, `edit_image`, `process_image` and
optional `inspect_image`. The separate `propose_create_prompt` tool produces a
prompt proposal without preparing or executing an image. Schema availability follows the initialized local
model/runtime/template and the app's current selected operations. A model family
name, artifact digest or template parser does not establish model behavior,
persona accuracy, visual quality or device qualification.

The app owns **text**, **Preview** or **Run** intent. A model argument cannot
change that intent, choose another owner, change image settings, download a model
or install a runtime. Prompt-only requests use text or an independently authorized
Create prompt proposal; critique remains text. One tool
runs at a time; with **Review** on, Chat looks at the result and may make it again.

`generate_image` receives only the current visual prompt. Its validated request
clears selected source, mask, controls and editor lineage. Captured negative
prompt, size, denoise, LoRAs, alpha policy, model/components and effective-plan
data remain app-owned. `edit_image` receives a prompt, the current selected opaque
image ID and an admitted edit operation. Inpaint additionally requires the
selected mask ID; other edit operations require null for that field when it is
present. `process_image` receives the current image ID and one admitted utility.
Utilities do not claim diffusion execution. The shared editor service checks
owner, source revision, geometry, alpha and immutable artifact identity again.

`inspect_image` is available only when the app supplies a selected compatible
initialized vision reviewer. It reports actual pixel observations. Generation
metadata, filenames and inherited prompts are reference data, not vision.
Grounded attachment turns exclude image tools and retain their existing bounded
retrieval and source-provenance controls. Assistant/system/avatar stores, styles,
Random Prompt, One Button and optional rewriting keep their existing owners.

Chat attachments use a bounded parser set: `.txt`, `.md`, `.csv`, `.json`, `.docx`, `.rag`, plus
`.pdf` only when the pinned parser metadata matches. Limits are four files,
64 MB for PDF and DOCX and 256 KiB for text; choose a `.rag` manifest alone. PDF supports
up to 1,000 pages; pages go to a model with vision as pictures, so scanned pages work there.
DOCX extracts document text through the bounded standard-library XML/ZIP child.
Document parsing never prepares a model or probes a GPU.

## Using image actions in Chat

The button **Can make: ...** in the message box opens **What Chat may do**, a list of switches.

| Switch                       | What it allows                                                                                                             |
| ---------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| **Image**                    | Make and edit pictures with the settings of the Images page                                                                |
| **Draft only** (under Image) | Write the image prompt for the Images page without making the picture                                                      |
| **Video**, **3D**, **Audio** | Make each kind when asked. A switch without an installed model says so                                                     |
| **Vision**                   | Read attached pictures                                                                                                     |
| **Review**                   | Look at what Chat made and make it again when it does not fit. Needs **Image** without **Draft only**, **Video** or **3D** |

`ChatPermissionSession` (`features/chat/image_tool_requests.py`) freezes these choices for each
message. Stopping, a new message or another conversation withdraws them, so a late answer
cannot start or publish anything. The model cannot turn a switch on or choose a source it
was not given. The [user guide](../user-guide.md#chat) says how to use it.

## Boundary and worker integration

[`chat_tools.py`](../../ruinedfooocus/features/chat/chat_tools.py) exports the
strict schemas and guidance.
[`image_tool_requests.py`](../../ruinedfooocus/features/chat/image_tool_requests.py)
owns frozen `ImageToolContext`, validated `ImageToolRequest`, the single-call
stream buffer and `ImageToolContinuation`. Unknown fields, incomplete JSON,
duplicate keys, truncated or parallel calls, paths/URLs used as IDs and
incompatible source/mask operations fail before preparation or compute.
`model_profiles.initialized_image_tools` binds source-qualified transport to the
actual initialized template digest and captured runtime/resource identities.
Unloading, template overrides or unsupported source/runtime bindings disable
that advertisement; metadata access never loads a model or probes a device.

These pure contracts do not execute images on their own. The worker continuation
service is the required consumer: Chat first returns a validated continuation,
then exits its compute scope. Existing preparation admission handles the captured
image operation outside compute and resumes the same owned job. The existing
image handoff performs the operation and restores the captured Chat runtime.
Cancellation, current revision and restoration are checked before publishing a
completed editor step and one terminal tool result. The continuation's renderer
is pure; the worker owns terminal publication and history commit together.

The shared backend service calls existing image operation factories directly.
It must not queue a nested API job or make HTTP requests back into RF. Ordinary
OpenAI-compatible chat completion tools remain client-managed transport. Any
explicit RF server-executed operation route uses this separate validated boundary.
Public tool results carry call IDs, status, opaque editor references and bounded
execution metadata. Local file paths, private settings and owner authority remain
internal; the owning editor DTO and Chat result adapter redact nested paths.

## Focused checks and evidence limits

```sh
python tools/check_cpu.py
```

CPU fixtures establish input, ownership and transport contracts. They do not establish
real-model tool behavior, image quality, GPU stability or rendered UI behavior.
