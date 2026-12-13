# Combined native hook sources

**Scheduled LoRA** accepts a primary local source plus **Additional scheduled
sources JSON**, up to eight sources in total. Leave the primary filename empty
to use only the list. Every source uses a configured relative filename, a
nonzero model or CLIP strength and bounded keyframes. The additional list inherits
the controls above unless it explicitly overrides a named setting:

```json
[
  {
    "type": "lora",
    "name": "detail.safetensors",
    "model_strength": 0.75,
    "clip_strength": 0,
    "mode": "keyframes",
    "keyframes": [
      { "start": 0, "strength": 1 },
      { "start": 0.6, "strength": 0 }
    ]
  },
  {
    "type": "checkpoint",
    "name": "alternative.safetensors",
    "model_strength": 0.25,
    "clip_strength": 0,
    "mode": "floats",
    "strengths": [0, 1, 0],
    "start": 0,
    "end": 1
  }
]
```

Other optional per-source keys are `interpolation`, `strength_start`,
`strength_end` and `count`, with the same bounds as the interpolated controls.
Unknown keys, source paths outside the configured folders, absent files, invalid
keyframes and more than eight total sources are rejected before compute.
The strength list accepts 1–100 finite numbers from -20 to 20. Native
`CreateHookKeyframesFromFloats` spaces them evenly between start/end; a one-value
list uses the first start only. Its first keyframe guarantees one native step,
and later entries guarantee zero. This is a discrete native schedule.

**Copy selected LoRAs into scheduled sources** copies the existing card order,
filenames and weights to the list, clears the primary scheduled filename and
enables manual keyframes if needed. It leaves the cards and prompt unchanged.
The copied schedule is additional to those static LoRAs. Edit the copied JSON if
different strengths or per-source schedules are desired.

## Native node mapping

The source is `features/image_editing/lora_hooks.py` plus the pure bounded
`lora_hook_sources.py`. These are calls into pinned ComfyUI
`d17e3b67206f516a278a7b4b22bd312cdb0ec2ca`, rather than an application weight
interpolator or graph editor.

`comfy_templates._hook_nodes` emits these ComfyUI nodes into the model's template:

| ComfyUI node                      | Used for                                                        |
| --------------------------------- | --------------------------------------------------------------- |
| `CreateHookLora`                  | LoRA source with a nonzero CLIP strength                        |
| `CreateHookLoraModelOnly`         | LoRA source with CLIP strength 0                                |
| `CreateHookModelAsLora`           | Checkpoint source with model and CLIP strengths                 |
| `CreateHookModelAsLoraModelOnly`  | Checkpoint source with CLIP strength 0                          |
| `CreateHookKeyframe`              | Manual start/multiplier pairs, chained in order                 |
| `CreateHookKeyframesInterpolated` | Interpolated keyframes                                          |
| `CreateHookKeyframesFromFloats`   | Strength list                                                   |
| `SetHookKeyframes`                | Each source's own keyframes, before combining                   |
| `CombineHooks2` / `4` / `8`       | Two, three or four, and five to eight sources                   |
| `SetClipHooks`                    | Schedules with a CLIP strength, on the text encoders' CLIP      |
| `ConditioningSetProperties`       | Model-only schedules, on the sampler's or guider's conditioning |

The primary checkpoint remains the target. Checkpoint sources are applied by
ComfyUI's model-as-LoRA loader (the source-minus-baseline weight difference).

Preparation preflights every captured local file before starting any transfer.
A removed captured identity is refused even when its catalogue entry has a URL;
it cannot become a replacement download. Assets that were already missing at
capture retain their existing explicit first-use acquisition behavior.

UI defaults, public API fields, output metadata and explicit full-setup replay
carry the named source list and strength generator. Plain Library actions reset
the schedule to Off. Captured plans and executable hooks are not exported.
`test_template_sources.py` covers the hook graph; the `test_native_lora_hook*`
files cover settings, capture, the API and the panel.
