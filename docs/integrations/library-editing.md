# Gallery editing and installed image tools

`features/gallery/ui_workspace.py` and `ruinedfooocus/server/routes/editor.py`
bind the [owned editor history](editor-history.md) to the React + Tauri UI
(`EditorPage.tsx`, `GalleryPage.tsx`). **Open in Editor** validates Gallery's
selection fence, adopts the original through `editing_workflow.open_editor`, and
updates the active Editor snapshot and source. Chat's deliberate Open action
uses this same controller and owned history. Prompt, negative and available saved
model are published through the existing browser draft fence. Ordinary edits
adopt source dimensions only when the existing size-auto flag permits it;
manual dimensions remain owned by their controls and full-setup target replay
stays explicit. Library has no separate edit form; its source-local request builder
serves utilities.
There is one opaque `editor_context`; it stores no prompt, model or raster copy.
P3 retains original/current/revision/history and the widgets retain current drafts.

`ruinedfooocus/server/app.py` serves all SPA pages via the Tauri v2 + React
shell (`frontend/src/`) backed by REST + WebSocket routes under `/api/v1/*`.
The six top destinations are `create`, `editor`, `gallery`, `models`, `chat`,
and `settings`. Create and Editor keep independent local views backed by shared
Zustand state (`useAppStore.ts`) so drafts and jobs survive navigation. Create
projects source-free intent at submission without clearing Editor's state.
Saved-tensor generation inputs remain available. Editor's primary action selector
and tool options share the same worker via `/api/v1/editor/sessions/{id}/run`.
Gallery source handoffs clear the previous opaque context before preparing the new source.

Settings organizes appearance, profiles/paths, hardware/runtime matrix,
connections, and maintenance categories (`SettingsPage.tsx`) with built-in search.
Its controls follow existing `/api/v1/settings` and `/api/v1/hardware` endpoints.
These FastAPI + React checks are covered by CPU API tests, separate from rendered
browser and zoom checks. Both `#root` and per-page panels inherit one theme token
contract from `frontend/src/styles/index.css`. The primary action selector updates
its visible tool options immediately. Programmatic Gallery inpaint and setup
replay restore settings cleanly through Zustand replay state.

Gallery opens on cached `images.db` rows and refreshes uninitialized or empty
indexes on a bounded background scan (`rf-gallery-initial-scan` or `/api/v1/gallery`).
Paging reads the SQLite index and serves on-demand WebP thumbnails via `/api/v1/media/file`.
Action buttons operate directly on the selected gallery record.

Grid and enlarged Gallery previews retain their 1024-pixel bound and WebP quality 82. New thumbnails use the faster encoder method 0; existing cache keys and copies
remain valid. In a private 100-entry CPU fixture, cold preparation fell from 9.92s
to 8.11s while thumbnail bytes increased 23.5%; cached opening was unchanged.
This trades compression efficiency for first-open CPU time. Image actions and
Editor handoffs still use the full original, including its alpha and metadata.

Paging retains at most two pages of prepared assets. Each visit reads the current
index and original path/stat signatures; an unchanged back page reuses its files
without re-opening source headers, encoding or hashing delivery copies. Changed
sources, cache/upload roots or a recreated index invalidate that reuse. Native
Gallery property updates serialize images once and retain the explicit selection
reset. Request/selection fences and private, no-store HTTP responses stay intact.

| Entry point                                        | Preparation and execution                                                                                                            |
| -------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Use prompt in Create                               | Original or rendered text into Create; clear old source/reference/mask state; wait for Generate                                      |
| Reuse full setup                                   | Validate saved resources and geometry; generation setup opens Create, source-bound setup opens Editor; uploads/masks remain required |
| Edit image / Inpaint / Upscale / Remove background | Open a copied selected source in Editor's existing tools; wait for Generate                                                          |
| Start image grid / Start image composition         | Seed the first ordered input from the validated original; add further images in Editor; wait for Generate                            |
| Open in Editor                                     | Adopt the exact original and saved prompt/model/target into the shared editor; Run is explicit                                       |
| Models → Use installed file in Image tools         | Revalidate the installed resource, set its operation and file atomically, open Editor/More tools; wait for Generate                  |

`gallery.editing_workflow.build_library_request` copies the current Create
controls, replaces only explicit Library intent and clears old source-dependent
inputs. It retains sampling options, active LoRAs, framing and current component
choices. A different checkpoint clears component overrides belonging to the
previous checkpoint; its own persisted component defaults remain available.
Manual output dimensions use the existing target-size plan. Upscaling and
background/depth utilities use their existing preparation and native loaders.
Rendered prompts stay literal by default. **Apply current styles and negative
processing** explicitly reuses selected styles and automatic-negative settings;
random prompt replacement remains off for the Library instruction.
The internal rendered-prompt marker prevents command dispatch, metadata-looking
JSON from changing the selected model/components, and implicit batch splitting.
Metadata payloads cannot set this private marker. Selected styles can still use
their own explicit prompt helper; unrelated One Button enhancer settings do not
prepare a helper for this Library request.

`generation.ui_request.build_ui_request` resolves input-only upscaling and PNG
preset intent for both entry points. `ui.app.generate_request` uses the existing
`append_work` → `worker.add_task` → `capture_image_data` → preparation admission
and resource-lifecycle path. Library has no second task queue, model loader or
GPU lane. Stop acts on the same request-local task ID as Create. The shared
result surfaces show new files, which enter the incremental Library index on refresh.

The workspace captures finite P4 steps through `image_workflows.capture_step`
and `worker_request`; native operations and preparation remain their existing
owners. Background selection commits an explicit no-compute step and retains
its foreground ID. Other actions use the existing worker. The final P1 plan
binding and success/history commit stay at the worker terminal boundary.
`editor_result(task_id)` is read once after the existing result event. Only a
completed current snapshot updates the same source widgets. Empty, failed,
cancelled or stale results keep the current image and draft. Native input and
context events invalidate the owner-scoped publication token and cancel the
session's active task. Two browser owners have independent tokens and histories.
Undo/redo/reopen use P3 methods and never update text/model controls.

Readiness calls the accepted request capture and passive P2 status only, then
cancels its draft ticket; it never starts preparation or a worker. Exact-frame
grayscale mask uploads bind through P3. Painted masks use the existing inpaint
working-frame adapter before being adopted as L masks. P4 owns selection versus
cutout validation, union/instance/inversion and output frame/alpha policy.

Selected records keep the authenticated owner, view and selection versions. Open
validates its record before and after work. Run rejects an old source or a changed or
missing file before compute admission. The copied pixels and brush belong to the
submission, so later UI/file mutations cannot change the captured request. References
absent from PNG metadata stay required; no previous upload is borrowed. Full setup
replay populates every restored field and clears stale references via `replayInCreate`.
The settings and destination update apply atomically. Stop uses the explicit job ID
held by the UI store and owner check.

Library inpainting uses `checkpoint_features()['inpaint']`, including current
SDXL aliases, Flux Fill, Qwen Image 2.1 and inspected native nine-channel SD1/2
contracts. Native source/mask conditioning stays with the existing pipeline.
Ordinary edits reset `native_edit_recipe` to Automatic; full setup validates and
restores the saved compatible recipe while asking for new reference uploads.

`image_editing.tool_activation` resolves callable installed upscalers, native
BiRefNet and DA3 by actual local identity and native/header contracts. It rejects
incomplete, replaced, unsupported and priority-shadowed files. Both Library and
the Hub use its operation/resource transaction. Image Tools `.input` handlers
load deliberate user defaults; `.change` handlers update presentation without
overwriting explicit resource or denoise values. Use does not start computation,
download files or persist settings.

Precision originals remain unchanged. Editing uses an explicitly described
8-bit sRGB working copy; `image_source` records original filename/SHA-256,
dimensions, source color/dtype and conversion. Browser display conversion is
separate from native export. Every Library handoff clears or replaces
`_native_main_source`, generation artifact records, original downloads and the
old result gallery in one response. An identical preview never authorizes an
older EXR/PNG16 original.

Focused CPU checks:

```sh
python tools/check_cpu.py
```

These checks cover helper behavior, FastAPI API endpoints,
exact source/alpha/mask preservation, two independent source records,
changed/deleted sources, repeat selection, native-original state invalidation and
atomic tool resources. Editor UI actions and Stop controls enforce per-owner request
isolation. They do not certify rendered browser layout, real model
execution, visual quality, GPU performance or sustained stability.
