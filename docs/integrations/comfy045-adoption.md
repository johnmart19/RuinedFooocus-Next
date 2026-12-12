# ComfyUI adoption contract

## Current pin

| Part               | Version                                                                                                          |
| ------------------ | ---------------------------------------------------------------------------------------------------------------- |
| ComfyUI            | [v0.48.2](https://github.com/Comfy-Org/ComfyUI/releases/tag/v0.48.2), `d17e3b67206f516a278a7b4b22bd312cdb0ec2ca` |
| ComfyUI-GGUF       | `81f36548bbe866dbf30053ff8fac6f8a49ccaa2c`                                                                       |
| Frontend package   | `comfyui-frontend-package==1.61.13`                                                                              |
| Workflow templates | `comfyui-workflow-templates==0.11.132` (core `0.3.422`, JSON `0.1.157`)                                          |
| Embedded docs      | `comfyui-embedded-docs==0.5.19`                                                                                  |
| Kitchen / AIMDO    | `comfy-kitchen==0.2.43`, `comfy-aimdo==0.6.2`                                                                    |

Bootstrap's `git_repos` owns the exact pins. RF installs the ComfyUI requirements
through the native requirements base in `packaging.package_plan.bootstrap_plan`, with
no duplicate RF overlay pin. Normal startup updates the vendor checkout, checks the
native requirements even when keeping an installed Torch bundle, and resolves the base
plus RF overlay as one frozen package plan. Skip-install and offline starts expect the
vendor and packages to be in place already. Active native work keeps its loaded source
until it finishes.

## What RF uses at this pin

- **Loaders and constructors:** `load_clip`, `load_checkpoint_guess_config`,
  `load_diffusion_model`, `load_diffusion_model_state_dict`, `load_lora_for_models`
  and the CLIP/VAE entry points.
- **Compute path:** `comfy.ops.CombinedLinear` (direct casts discard stale combined
  residency; FP8 keeps the split path), greedy repetition/presence penalties, Qwen
  generation dtype and multimodal RoPE, shared resize helpers, RT-DETR box drawing.
- **Node schemas with optional inputs RF does not need to set:** `RemoveBackground`
  `resolution` (default 1024), mask inputs on `ImageBlur`/`ImageSharpen`,
  `ResizeImageMaskNode` `multiple`, `Ideogram4Scheduler` `alpha` (RF sets 0.5 for
  Ideogram 4 and 0.25 for 4.6), and the model state of `TextGenerate`/`TextGenerateV2`.
- **BiRefNet:** built from code and run in float32 by the native background-removal
  loader.
- **Families with their own routes:** [Ideogram 4.6](ideogram46.md),
  [MiniMax H3 Image](native-minimax-image.md) (needs its captured PDD graph, the 32B
  encoder and image codec; direct loading fails before weights) and
  [WeVisOne](native-wevisone.md) detection and matting (its encoders stay in
  `text_encoders` and never fill generation CLIP slots). Qwen3-VL-2B is recognised as a
  component, not a Chat default.
- **Excluded:** `Direct3DV3` and other 3D, mesh and video nodes, and paid partner nodes.

A native registration alone does not create an RF workflow, a download entry or
hardware qualification. The [coverage audit](native-model-coverage.md#optional-pinned-source-inventory-audits)
counts what the pin registers.

## Device behaviour

CPU uses the isolated native startup and eager numeric operations; CPU imports forbid
accelerator discovery. AIMDO is an optional NVIDIA/ROCm memory controller that falls
back to legacy native loading on failure; XPU does not need it. RF's Python/wheel
admission and Torch API-floor checks apply on every platform.

## Verified at this pin

On an RX 7900 XTX through the API: Anima and Nova Anime 1024², RealESRGAN 2× upscale,
native BiRefNet background removal, the blur filter, Ideogram 4.6 at 1024² and 4K, and
SDXL through stable-diffusion.cpp. Other catalogue families have CPU coverage only.

## How to test

```text
python tools/check_cpu.py test_comfy045_release.py test_comfy_integration_update.py test_comfy_upstream_contract.py
```

`test_comfy045_release.py` checks the pin, its requirements and template identity;
`test_comfy_integration_update.py` checks RF's adaptation to this release, including
the CombinedLinear cases on small quantized CPU tensors. Replay the owning feature
with `tools/validate_feature_cherry_picks.py --feature <id> --tests`; it exports the
pin from Git objects into private storage without touching the live vendor checkout.

## How to upgrade

1. Read the release notes and the commit delta from the current tag.
2. Move the pins in bootstrap (`git_repos`) and the requirement versions above; remove
   the old ones rather than keeping both.
3. Rebuild the native snapshot and diff the node schemas RF consumes: removed or newly
   required inputs need code changes; new optional inputs need a default decision.
4. Run the [coverage audit](native-model-coverage.md#optional-pinned-source-inventory-audits)
   with `--baseline` and review every added or removed configuration and CLIP type.
   Give a new still-image family a recipe or record why it is excluded.
5. Update this page, the tests above and `docs/integrations/native-model-coverage.md`.
6. Run the focused tests, then generate with the installed models on a GPU before
   publishing.
