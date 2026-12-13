# Native LoRA hook schedules

In **Power-ups → Scheduled LoRA**, choose manual, interpolated or
strength-list keyframes, a local source, and its signed model/CLIP strengths. **Off** is the
default. It performs no LoRA inventory scan, file preparation, native hook loading
or additional encoding. Enabling the panel lists local state dictionaries; safe
native loading and actual target mapping happen on Run.

The panel is hidden for SeedVR2 restoration and registered standalone still-image utilities,
which do not consume generation hooks. Returning to an applicable generation
tool restores the panel with the scheduled-source draft unchanged.

This adds scheduled sources after the existing card and prompt LoRAs. It does
not change their add, prompt override, replacement or removal behavior. Selecting
the same file in both places deliberately adds the scheduled effect to the
static effect. The prompt remains literal. Model-only hooks work with native
still-image diffusion families when the LoRA maps to the primary model's weights.
CLIP hooks use the reviewed external text encoders, including modern ordinary
and reference callers. PhotoMaker's direct native identity encoder runs through
the native interval adapter. Families without an external CLIP retain model-only
hooks. GLIGEN box text uses the same native interval adapter. See
[CLIP conditioning](native-hook-clip-conditioning.md) for the exact caller contracts.

The primary source can be LoRA weights or a checkpoint as LoRA. An additional
named JSON list can bring the total to eight sources, each with its own strengths
and keyframes. **Copy selected LoRAs into scheduled sources** copies card names
and weights without changing the cards or prompt. See the
[finite source/node contract](native-hook-sources.md) for fields and native calls.

Manual keyframes are a bounded JSON list, for example:

```json
[
  { "start": 0, "strength": 1 },
  { "start": 0.5, "strength": 0 }
]
```

The first manual start is 0. Starts must increase, with at most 100 entries;
multipliers and base strengths accept -20 through 20. Interpolated mode uses the
native linear, ease-in, ease-out or ease-in-out generator with 2–100 keyframes,
0–10 endpoint multipliers and distinct start/end percentages. Percentages refer
to the native full denoising schedule, rather than a fraction of the remaining
steps. Each generated keyframe holds its multiplier until the next start. The
native model scheduler guarantees one step for each manual keyframe; interpolated
keyframes guarantee one step only for the first entry. Denoise, sampling steps and
the native sigma schedule determine which keyframes execute.

With **Apply keyframes to CLIP encoding** off, CLIP uses its constant signed base
strength. With it on, the native encoder creates conditioning for each keyframe
interval. Before a delayed first interpolated start, the model uses its first
multiplier while CLIP uses its base strength. The last multiplier continues to
the end. Prompt intervals, masks and existing ControlNet metadata are retained.

## How it runs

Scheduled LoRAs run inside the model's ComfyUI template (see
[ComfyUI templates engine](comfy-templates.md)). `features/image_editing/lora_hooks.py`
owns the bounded settings and the immutable `HookPlan` capture;
`generation/image_preparation.py` captures the exact checkpoint and local source
files before enqueueing, and `ui_lora_hooks.py` mounts the controls.
`comfy_templates._use_lora_hooks` turns the plan into ComfyUI's hook nodes in the
template's graph:

- one `CreateHookLora` / `CreateHookLoraModelOnly` (or `CreateHookModelAsLora` /
  `CreateHookModelAsLoraModelOnly` for a checkpoint source) per source, its
  keyframes from `CreateHookKeyframe` (manual), `CreateHookKeyframesInterpolated`
  or `CreateHookKeyframesFromFloats`, joined with `SetHookKeyframes`;
- two to eight sources combined with `CombineHooks2`, `CombineHooks4` or
  `CombineHooks8`;
- model-only schedules attach the hooks to the sampler's or guider's conditioning
  with `ConditioningSetProperties`; a schedule with a CLIP strength puts
  `SetClipHooks` (with **Apply keyframes to CLIP encoding** as `schedule_clip`) on
  the CLIP that feeds the template's text encoders.

ComfyUI's `HookGroup` and keyframe scheduling own the strength changes over the
denoising schedule. The native pipeline refuses scheduled LoRAs
(`lora_hooks.template_only`), so a request whose model has no template, or that
another option keeps on the native pipeline, reports why instead of running
without its schedule.

## API, saved settings and Library

`ImageRequest` accepts the `lora_hook_*` fields. `/capabilities` exposes
family-level model/CLIP availability; file-specific native mapping still decides
compatibility. The same pure validation serves UI saves, API calls and metadata
replay. Defaults and output metadata store names, strengths and keyframes;
private hook objects and captured plans are never serialized. Diagnostic
`native_lora_hooks` records source signatures, actual patch counts, target and
effective native keyframes. An explicitly supplied API `lora_hook_mode="off"`
overrides the captured Create defaults.

Plain Library prompt/edit/inpaint actions reset the schedule to Off while
preserving selected source pixels, alpha, denoise, size and ordinary LoRAs.
**Reuse full setup** explicitly restores saved schedule fields. Subsequent Run
captures the current local file identities again. Settings saves and full setup
replay never attach native hooks themselves.

## How to test

`python tools/check_cpu.py test_template_sources.py` covers the hook graph
(model-only and CLIP schedules, manual, interpolated and float keyframes, combined
sources); `test_native_lora_hooks.py`, `test_native_lora_hook_sources.py`,
`test_native_lora_hook_callers.py` and `test_native_lora_hooks_ui.py` cover
settings, capture, the API and the panel. On the GPU, the same seed with and
without a schedule (Anima with its turbo LoRA scheduled 1 → 0) gives clearly
different images.
