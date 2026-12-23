# Owned editor source and history

`features/gallery/editor_session.py` owns schema 1 of a private artifact
manifest. It joins existing Create, Library, API and optional Chat image services.
Existing native loading, sampling, composition, upscaling, preparation and shared
compute admission retain execution ownership. The accepted native source pins
remain in [`app/bootstrap.py`](../../ruinedfooocus/app/bootstrap.py).

## Source and request contract

`EditorSessionStore.start(trusted_path, provenance=..., owner=...)` adopts an
existing still image. `SessionSnapshot` keeps immutable `original`, separate
`current`, `revision`, `head_id`, inherited `source_generation` and bounded
completed `steps`. Source replacement starts another session. The history store
retains no full-size pixels. `POST /api/v1/editor/sessions` opens one from the latest
result, a Gallery image or an upload; `snapshot` reads and `reopen` recovers the same
owned manifest.

`ArtifactRef` contains opaque `artifact_id`, kind, SHA-256, existing file signature
and `ImageFrame`: oriented width/height, mode, dtype, color space and alpha policy.
Internal refs include the validated path; `to_dict()` omits it. Server owner
tuples come from `resource_lifecycle.current_owner`, never job JSON; manifests
store their hash. `artifact(session_id, artifact_id, revision=..., owner=...)`
resolves a source inside that owned session. Handles cannot select arbitrary paths.

`SessionSnapshot.to_dict(public=True)` also omits explicit path/path-list fields
and path-bearing signature entries nested in inherited provenance, plans and
steps. It preserves hashes, resource names, opaque IDs and literal prompt text.
Internal `source_generation`/`steps` remain exact for replay.

Editor prompt conditioning describes literal instructions,
native edit versus ordinary image-to-image, and bounded source prompt provenance.

## Opening pictures and handing them on

**Latest generated** uses the accepted final-image record. Terminal result
presentation assigns an output role from saved producer semantics. Selected
batch index, original path and file signature identify the final image; technical
maps, masks, helpers and previews do not replace this shortcut. All files remain
in the result/Gallery surfaces, and maps retain their explicit guide actions.
Completed guides, helpers and previews also retain the active editor image head.
They are recorded as derived artifacts, so the next restoration or edit uses the
same color source automatically. Explicitly opening a guide from Gallery remains
available; producing one does not promote it to an edit source.
Without such a record, an Editor with no open image takes the first entry of the
Gallery index (newest dated output); an open image is kept.
A thumbnail, matching dimensions or filesystem sort order never selects an
original. Precision originals and alpha remain unchanged.

**Gallery**, in the Editor's toolbar, lists the 48 newest files through the existing SQLite
index and thumbnail service. Picking a picture opens a session on its original file; a video,
audio clip or 3D model opens the media editor instead.

Browsing and import preparation do not stop an accepted job. While the Editor's
task owns its terminal, source/history adoption explicitly defers and asks the
user to retry after completion or explicit **Stop**. Draft input changes apply
to the next request; the current job keeps captured inputs, history and terminal
ownership. A newer source adoption after the job completes still supersedes old
unpublished UI work. Stop and existing shared compute admission retain their
own cancellation/serialization contracts.

**Enlarge** follows the selected upscaler's scale. **Width** and **Height** other than 0 set an
explicit target.

In Gallery, **Reuse setup** reads the saved setup (`POST /api/v1/generation/replay`) and fills the
workspace that made the result; **Open in Editor** opens the original file. In the Editor, a click
on a step below the picture undoes or redoes up to it, and **More → Send to Generate** hands the
current picture, the prompts and the model to Images.

`bind_mask(session_id, path, image_id, inverted=..., owner=...)` accepts only
an 8-bit single-channel selection mask with the exact oriented source dimensions. It
records `source_image_id`, `source_frame_id`, purpose `selection-mask`, channel
`L` and explicit inversion. RGBA cutouts cannot act as masks. Generic operations
bind masks to current; `image-composite` binds one to the first additional overlay.
Same-sized masks from another image still fail image/frame identity checks.
Precision image originals remain supported; a precision mask needs an explicit
caller conversion before adoption, so later L8 processing cannot silently quantize it.

`capture(session_id, revision, operation, parameters, source_id=..., mask_id=...,
additional_image_ids=..., effective_plan=..., owner=...)` returns a frozen
`OperationTicket`. Parameters and optional P1 plan metadata are bounded JSON.
Tickets contain immutable artifact refs. Only current can be the primary source.
A newer capture invalidates an older pending ticket even at the same revision.

Shared helpers are `capture_request`, `validate_request`, `complete_request`,
`cancel_request` and `fail_request`. Public `editor_context` accepts only
`session_id`, `revision`, `source_id`, optional `mask_id` and
`additional_image_ids`. Private `_editor_operation` is a captured Python ticket,
never a deserialized public ticket. Editor jobs return exactly one image. P1 is
consumed through its captured plan's `metadata()` protocol. P2 preparation is
called by existing services only after source admission.

When Library supplies a draft ticket before final P1 capture,
`bind_effective_plan(data, plan, owner=..., store=...)` atomically binds the final
metadata and replaces that ticket. It preserves source/mask/parameters, invalidates
the old operation ID, and refuses a ticket that has started. Identical metadata
retains the existing ticket. Workflow adapters must also update their step's ticket.

## Caller and terminal boundaries

An Editor run (`POST /api/v1/editor/sessions/{id}/run`) carries `editor_context`
(session, revision, source and optional `mask_id`); the worker resolves the current
image before reading pixels. Scalar intent uses the saved-settings field contract,
including native guidance fields, `cn_strength` denoise and explicit image resize
mode. Owned inpainting requires an adopted `mask_id` before pixel preparation and
loads that mask's authoritative frame/inversion; an unrelated supplied brush is not
reused.

`image_composition.capture` preserves the ticket and workflow marker. With a
ticket, `bind_editor_inputs` reads its current/additional artifacts through the
existing `working_source` conversion, replacing unbound uploads and validating
again after loading. Ordered composition keeps native operations and its
uniform contain/pad geometry. Precision originals remain untouched; the existing
8-bit sRGB working conversion stays explicit.

API/worker integration must obtain actual input pixels from the ticket, validate
before preparation and compute, and call `validate_request(..., start=True)` at
most once. Inline uploads cannot claim an unrelated owned source. Integration
owns these boundaries in `app/api_runtime.py` and `app/async_worker.py`; this
service alone adds neither an HTTP route nor editor UI. P6 owns the controls.

`complete(ticket, result_path, execution=..., owner=..., check_cancelled=...)`
requires a durable result and revalidates owner/ticket/revision/source signatures.
`describe_frame(trusted_path)` exposes the actual result frame to the terminal
adapter without converting its pixels or inferring a geometry policy.
It never writes a source. Changed dimensions require `execution.geometry` with
`policy`, `source: [width, height]` and `result: [width, height]`. Losing alpha
requires `alpha_policy`; changing precision requires `precision_conversion`.
This records deliberate conversion rather than silently stretching or applying
alpha to an incompatible frame.

Each completed step has `operation_id`, `operation`, `source_id`, `mask_id`,
`additional_image_ids`, scalar `parameters`, optional `effective_plan`,
`parent_id`, `result_id`, `execution` and `completed_at`. Requested/rendered
prompts, negatives, seed/denoise, LoRAs, model/component IDs and size ownership
remain in inherited `source_generation`. They do not become utility execution.
Pure composition continues to clear prompt/model/sampling worker fields.

New utility PNGs retain a bounded `source_generation` recipe from the current
owned source's latest generation ancestor, separately from their actual
processing metadata. Replay restores its inert prompt/model settings through
normal installed-model resolution, uses the utility output's current dimensions,
and disables inherited automatic upscaling. It never follows an `image_source`
filename or re-executes the tool chain. Existing outputs without that recipe are
unchanged. An RGB result may discard a source alpha channel only after validating
that every source alpha value is fully opaque; the execution records this policy.

`cancel`/`fail` clear only the matching pending ticket and add no step. Source
replacement, expiry, later capture, undo/redo and duplicates reject publication.
Completion uses the existing registry cancellation lock for an active owned job.
API terminal publication must also hold its terminal/cancel lock and supply
`check_cancelled`, making publication and history one terminal decision. A
preflight no-op can skip capture/completion and retain the revision.

## Persistence, navigation and recovery

Atomic JSON writes use `core.config_io.save_json`, existing preparation artifact
leases and a process lock. Default private storage is configured cache's
`editor-sessions` leaf, exposed to authenticated owners only via `/api/v1/media/file`
and `/api/v1/editor/*`. Artifacts stay in existing trusted input/output/export locations and
their approved media routes. Leases serialize cooperating callers inside one
RF process; sharing a writable history root across RF processes is unsupported.

Defaults are 32 completed steps, 64 sessions, 136 refs/session, seven-day expiry,
128 KiB per metadata snapshot and 2 MiB per manifest. Overflow drops old refs,
never source/result files. Original/current stay pinned. Old branches or undo
predecessors can expire at the bounded boundary. Unused bound sources can fill
the ref limit, requiring a new session. Session capacity rejects new history
until expired private manifests can be removed; active histories are not evicted.

`undo`/`redo` move the head and increment revision without regeneration. Editing
an old head branches and clears redo, preserving output artifacts. `reopen`
validates refs and discards pending work rather than resuming an interrupted job.
Schema 1 has no older history format to migrate. Unknown schemas fail without
rewriting files; reopen the original as a new session for recovery. Missing,
changed or expired artifacts fail admission instead of substituting another image.

## Focused checks

```sh
python tools/check_cpu.py
```

It measures Python/FastAPI fixture work; queue wait, transfer, browser presentation and
actual model execution are outside that receipt. A measured reduction in
preparation/output count alone does not certify improved production latency.

Local PIL/PNG fixtures, native PNG16 inspection, real caller DTOs and the existing
lifecycle registry cover nondestructive lineage, reopen/metadata/odd RGBA/
precision, undo/redo/branch, two owners, source replacement, mask frames, stale
publication, failure/cancel, bounded refs, atomic failure and terminal races.
CPU checks do not establish rendered UI, model quality, performance, GPU stability
or complete HTTP journeys. Keep exact source/fixture/closure receipts with the
receiving task's evidence record.
