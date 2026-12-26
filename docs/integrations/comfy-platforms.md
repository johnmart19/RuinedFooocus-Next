# Reusing ComfyUI platform support

Embedded ComfyUI is pinned to a revision after v0.50.0, with SDForcer (`git_repos` in `app/bootstrap.py`); the
adoption contract covers its packages and new families.
Bootstrap reconciles the vendor checkout on normal startup; an active runtime must
finish before its source changes. RF reuses ComfyUI's compute path directly, including
`comfy.ops.CombinedLinear` (which keeps FP8 combined layers on their split forward path)
and `comfy.pinned_memory`; RF's warm text encoding, MOSS prefill, cancellation,
previews, patch cloning and failed-load recovery sit on top. Source and CPU checks do
not qualify model output, GPU performance or stability.

## Runtime reuse versus environment installation

Use native ComfyUI for device/dtype selection, attention, loading/offload,
sampling, model patching, allocation and cleanup where its contract fits. RF
embeds core rather than launching standalone `main.py`, so a small startup
adapter remains necessary. `ruinedfooocus/backends/comfy/comfy_compat.py` owns
that boundary; packaging policy lives in `ruinedfooocus/packaging/`.

| Contract             | Reuse and app responsibility                                                                                                                                                                                                     |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Device and precision | Use native `get_torch_device`, `unet_dtype`, text/VAE dtype and offload decisions. Do not infer accelerated arithmetic from a checkpoint's storage dtype.                                                                        |
| Memory and lifecycle | Use native `load_models_gpu` / `free_memory` and the pinned allocator setup. RF owns request cancellation, service ownership and preventing one job from unloading another service.                                              |
| Startup              | Translate RF's CLI/profile choices before importing runtime modules; reproduce only required standalone initialization and DynamicVRAM setup. Keep requested and effective state distinct.                                       |
| CPU                  | Native CPU execution is reusable. RF's `cpu_startup.py` suppresses early accelerator discovery during the serialized model-manager import, before service threads, and restores Torch APIs/module entries on success or failure. |

The [pinned model manager](https://github.com/Comfy-Org/ComfyUI/blob/42fcf290e59d10fc02f0ffeda9a2be8232402b88/comfy/model_management.py)
already owns much of this logic. RF's allocator adapter invokes the pinned
`cuda_malloc.py`; adding a second allocator implementation would duplicate it.
Compare [standalone startup](https://github.com/Comfy-Org/ComfyUI/blob/42fcf290e59d10fc02f0ffeda9a2be8232402b88/main.py)
at each pin update. Preserve app-owned failure/recovery contracts when removing
a workaround; similarity of function names is not sufficient evidence.

Native `args.cpu` is applied after XPU/MPS and optional NPU/MLU discovery, so
setting it alone does not meet RF's probe-free startup contract. The CPU import
boundary temporarily answers availability/count queries with false/zero and
refuses `torch_npu`/`torch_mlu` imports. It leaves CPU tensor execution intact.
The guarded imports include native model management, ops and attention: ops and
comfy-kitchen attention each perform additional unconditional availability
queries. These modules are then cached before normal feature imports.
Comfy-kitchen requires Torch Dynamo; initialize its callable-identity registry
before temporary wrappers so it retains original Torch functions. Preserve
decorator metadata, including MPS `__wrapped__`. Explicit CPU device setup also
leaves inherited masks unchanged. GPU startup does not use this import boundary.

Native numeric device selection applies only to its installed/requested CUDA or
HIP backend. Physical enumeration uses a bounded child process; it never clears
the live parent's masks. Inherited conflicting masks and changes after native
initialization fail before mutation. The status records inherited, requested and
effective values. Independent service children restore only masks introduced by
RF image startup and preserve the user's inherited restrictions.

The HIP boundary accounts for `HIP_VISIBLE_DEVICES`, `ROCR_VISIBLE_DEVICES` and
`GPU_DEVICE_ORDINAL`, following the [AMD isolation variable documentation](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/env_variables.html#gpu-isolation-variables)
Unrelated Vulkan, Intel and Ascend selections remain intact.
CPU regression fixtures cover these identities; they do not qualify multi-GPU
hardware or driver behavior.

## External component caller contract

Native architecture detection retains distinct names. In particular, Qwen Image 2.1 is
not an alias for Qwen Image: its Qwen3-VL encoder and 64-channel RGBA VAE use the
distinct `clip_qwen_image21` and `vae_qwen_image21` roles. Component inventory and
preparation retain those roles instead of substituting the older Qwen Image/Edit or
Anima companions.

A ComfyUI template keeps its own text encoder and VAE files when they are installed.
`features/generation/comfy_templates.py` replaces them only with:

- a file the user chose for the checkpoint (`models/component_profiles.py`), or
- the checkpoint's built-in encoder/VAE (loaded through `CheckpointLoaderSimple`), or
- RF's automatic choice (`models/image_components.py`) when the template's own file
  is missing, so an equivalent installed file is used instead of a new download.

The pure `backends/comfy/component_selection.py` contract is shared by image component
inventory and explicit downloads. A choice for a slot outside the actual architecture
is rejected with the slots the model has; a file whose header shows another encoder or VAE is
rejected with the reason (`models/component_candidates.py`).

`models/component_slots.py` says which slot a workflow's file fills, by its published name.
The inventory names its rows with it (FLUX.2 Klein: `clip_qwen3_8b`, `vae_flux2`), and the graph
finds the loader input of a choice with it, so FLUX.1's T5 or a prompt-writing encoder is not
overwritten by another file. A new encoder or VAE that ComfyUI's workflows bring needs a line there;
without one its slot is named after its place (`template_clip_0`) and compared with the workflow's
own file. For a checkpoint graph `comfy_templates._replace_checkpoint_part` adds a loader
(`rf:own-vae`, `rf:own-clip`) and points every use of the checkpoint's output to it.

API: `image_component_overrides` in a generation job maps slots to file names, `null` for
Automatic. Slots left out are automatic; without the field the saved choices count.
`models/effective_image_plan.py` binds the selected roles and file identities before
preparation; UI preferences and metadata replay use the same request contract.

The upstream contract suite executes the checked-out changed functions, and separately
imports the complete native CPU model manager in a fresh process with accelerator spies.
It does not load a checkpoint or initialize a GPU. The same isolated child executes
upstream's own FP8 split-forward regression for both float8 formats on CPU tensors.
Those numerical checks also use CPU isolation, because kitchen lazily queries hardware
for custom-op dispatch even with CPU inputs. They do not claim probe-free execution of
every later native custom operation outside the startup boundary.

## Published platform recipes are versioned inputs

| Platform       | Upstream route                                                                         | What RF must still qualify                                                                                                                                                 |
| -------------- | -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| NVIDIA current | CUDA Torch, native attention/memory; current manual recipe cu130                       | Driver, architecture of every selected GPU, OS/Python ABI and complete wheel closure                                                                                       |
| NVIDIA legacy  | Separate cu126/Python 3.12 portable                                                    | Legacy architecture/model limits and mixed-generation selection; RF's cu124/Torch 2.6 exception is below core's documented Torch 2.7 minimum and needs explicit acceptance |
| AMD Windows    | ROCm Torch with target device extras; no external HIP SDK required for wheel execution | Core's 10.0/Torch 2.13 recipe differs from RF's 10.1/2.14 and Standalone's 7.14/2.12; never combine companion packages across them                                         |
| AMD Linux/WSL  | ROCm native runtime                                                                    | Released OS/GFX/driver/runtime contract; WSL guest validation remains separate                                                                                             |
| Intel GPU      | Native `torch.xpu` Arc/Core Ultra route                                                | Actual generation/driver and wheel support; Intel vendor ID alone is insufficient. Do not add IPEX without a demonstrated need                                             |
| NPU            | Core `torch_npu` refers to Huawei Ascend                                               | It is not generic AMD XDNA or Intel NPU support; those require separate engines and compatible models                                                                      |
| CPU            | Native Torch CPU                                                                       | Explicit user selection or last compatible fallback; preserve other independent GPU services                                                                               |

References: [manual installation](https://docs.comfy.org/installation/manual_install),
[portable environments](https://docs.comfy.org/installation/comfyui_portable_windows)
and [system requirements](https://docs.comfy.org/installation/system_requirements).
Native XPU execution does not imply DynamicVRAM eligibility. The current
controller has separate NVIDIA/AMD and Torch requirements.

## Why not call another installer inside RF?

The old `Comfy-Org/desktop` is archived. Current
[Comfy-Desktop `c8890334`](https://github.com/Comfy-Org/Comfy-Desktop/tree/c8890334e952d1774c2bff2e9303602a7a813cfb)
uses [Standalone environments `fe00ec4c`](https://github.com/Comfy-Org/ComfyUI-Standalone-Environments/tree/fe00ec4cd3fa42d1566096da457d3d399b141a40),
including bundled Python and vendor-specific dependencies. Its
[Torch stack manifest](https://github.com/Comfy-Org/ComfyUI-Standalone-Environments/blob/fe00ec4cd3fa42d1566096da457d3d399b141a40/torch-index-stacks.json)
is useful comparative input, not an ABI guarantee for RF. Desktop compatibility
handling annotates some driver/architecture mismatches rather than rejecting
installation; RF still needs its stricter admission rules.

[comfy-cli `ad12ce37`](https://github.com/Comfy-Org/comfy-cli/tree/ad12ce37120c23412ae64be6202c41bbdf7b232c)
still selects `torch-directml` on AMD Windows in `command/install.py`. Its
`resolve_cuda_wheel` uses driver version without RF's all-selected-GPU and wheel
intersection. Blindly invoking it would regress the intended policy.

Maintain **one RF package-plan interface** consumed by bootstrap, Settings and future
portable packaging. It takes pinned publisher recipes and verified artifact metadata as
inputs. Reuse upstream implementations where possible; do not maintain parallel
selectors inside each UI or copy whole installers.

## Planned installer base and RF overlay

Match the pinned ComfyUI installation contract as closely as possible, with
RuinedFooocus-only additions kept separately identifiable:

1. **ComfyUI base:** the selected core revision's requirements plus one reviewed,
   versioned publisher Torch recipe for the target. Preserve upstream inputs and
   their hashes; resolve a qualified lock per platform/Python/device target.
   Prefer the core/manual recipe and record any vendor or Standalone deviation.
2. **RF overlay:** bootstrap tooling and RF application/API dependencies. Audit
   `pip/modules.txt` into shared constraints, actual additions and explicit
   compatibility exceptions. Shared packages resolve once. An RF pin must satisfy
   the base or produce a visible conflict; it cannot silently replace Torch or
   another base dependency. Exclude upstream frontend/Manager packages only after
   proving they have no embedded startup/import consumer.

The proposed pure interface is
`plan_packages(target, capability_decision, pinned_base, rf_overlay, installed_manifest, mode) -> PackagePlan`.
The exact symbol may follow existing repository conventions; its contract is
shared by bootstrap, Settings and future portable packaging. The result records
interpreter/ABI/OS, selected devices, core/base/recipe identities, requirements
digests, exact artifacts/indexes/hashes, combined transitive closure, environment,
exceptions/conflict chains and restart requirements. Planning initializes no
compute and does not install packages.

Resolve both layers before mutation. The executor consumes the frozen plan and
digest, stages the result under an environment lock, verifies that the overlay
preserved base constraints, then publishes atomically or reports restart/rollback.
Do not resolve a different set of packages between the UI preview and execution.
Offline mode requires matching cached identities. A base's documented API floor
can be stricter than an unbounded dependency line: qualify or refuse legacy
Torch combinations against the actual core, not just pip's metadata.

Capability and admission data, package planning and installer wiring, the ComfyUI pin
and its callers, and dependency provenance each have one owner, and every consumer
must show the same plan. Copying upstream code or data requires its source, revision,
license and notices; consuming a package index does not.

## Verification for a pin or platform change

A loaded Chat model stays responsive while another model downloads through the
preparation service, and **Cancel download** keeps the active model; owned server and
native children exit. Check that again after changing the pin or the preparation code.
A base-environment repair installs only missing requirements, constrained to the
existing versions, hash/size/tag-verified, followed by `pip check`.

### Checks

- Focused CPU tests for pre-import setup, CLI/profile precedence, CPU probe
  suppression, GPU identity and recipe selection. `_read_installed_torch` can
  perform GPU matrix work; classify it as active validation, not inventory.
- Pin/caller checks for native API changes, allocator/attention behavior,
  DynamicVRAM eligibility, failed load/cancel/unload and exact prompt geometry.
- Fixture matrix for current/legacy CUDA, ROCm, XPU, CPU, multiple vendors and
  incompatible Python/transitive wheels. Installer/UI decisions must agree.
- Combined-layer conflicts: FastAPI/Pillow, MCP/Pydantic,
  old Torch with Transformers/Kornia, and matching
  Torch/vision/audio/ROCm extras. Include free-threaded ABI, glibc, architecture,
  wrong index, offline identity, parallel install locks and failed-stage rollback.
  No missing base requirements, unexplained override or `--no-deps` escape hatch.
- Real device checks only for affected qualified routes. No CPU/mock evidence
  certifies hardware speed or stability, and no source NPU branch certifies an
  unavailable NPU. See the AMD controls before tuning flags.
