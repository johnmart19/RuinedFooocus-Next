# AMD runtime boundaries and optional tools

This is a source audit, not a performance report. Prefer native Torch/ComfyUI paths. A
useful upstream project does not become an application dependency merely because it is
in the ROCm organization.

## Discover the installed SDK

TheRock separates runtime/core/device/development packages. Resolve libraries
from the selected interpreter's installed distribution instead of assuming
`C:\Program Files\AMD\ROCm\7.2` matches the Torch wheel. Its
[`rocm_sdk.find_libraries(*shortnames)`](https://github.com/ROCm/TheRock/blob/main/docs/packaging/python_packaging.md)
returns installed absolute paths. Record executable/interpreter, package
versions, device extras and effective paths; don't globally overwrite `HIP_PATH`
or `PATH` for unrelated CUDA/Intel/CPU workers.

SDK `version`/`targets`/path queries are distinct from active tests. First access
to development paths or `init` may expand/link files; `rocm-sdk test` performs
installation checks that can run GPU work. Package discovery must not implicitly
run it. [TheRock release instructions](https://github.com/ROCm/TheRock/blob/main/RELEASES.md).

Use the [support
definitions](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md): buildable,
installable, sanity-tested and release-ready are separate states. TheRock release
readiness is also distinct from AMD's released-platform matrix. Check the exact
framework, Python ABI, platform and GFX artifact closure.

### Installed runtime

| Part                | Version                                                                            |
| ------------------- | ---------------------------------------------------------------------------------- |
| Image Torch         | `2.15.0+rocm10.2.0`, torchvision `0.29.2+rocm10.2.0`, no torchaudio                |
| ROCm SDK packages   | `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-<gfx>` at `10.2.0` |
| Chat llama.cpp ROCm | its own ROCm `10.0.0` SDK (upstream publishes only `rocm-10.0` builds)             |

The image wheels come from AMD's ROCm 10.2 index, which carries CPython 3.11–3.14 on
Windows and Linux and nothing for 3.10; it is the same Torch line as the CPU, CUDA 13.2
and XPU bundles. The `rocm` selector sdist is pinned by SHA-256
`1ed367cf6fcaeb183ac2cb930605320c6486888881b7d523c998f521f328f027`. AMD's
[10.2 matrix](https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html)
lists Windows 11 25H2 with AMD Software 26.11.2, whose driver-store version on an
RX 7900 XTX is `32.0.32029.2010`; an older Windows or driver means the CPU, with
the reason. RX 5000 and 6000 are not listed there but their kernels are in the wheels, so an
automatic start installs and checks them (`packaging/gpu_route.py`). AMD warns that PyTorch and llama.cpp on Ryzen APUs under WSL2 can fail with
an illegal memory access on 10.2, so RF suggests running natively there.

After installation, the installed-Torch check runs a small GPU matmul and a torchvision
NMS when a GPU is visible (on an RX 7900 XTX it reports HIP `7.17.26434`). With the GPU
hidden it passes without GPU work, so a working install is never flagged for repair. When
the check fails but Torch works on the CPU, the packages are kept and images run on the CPU
until the driver works; when Torch does not load either, the next online start installs the
packages again.

- **Image Torch:** its installed `torch/_rocm_init.py` calls the native
  `rocm_sdk.initialize_process` with a check for its own ROCm version and absolute-path library
  preloading. RF retains that initializer. `gpu_installer.installed_torch_constraints`
  protects the wheel-owned ROCm dependencies when resolving an overlay, and the
  combined `PackagePlan` checks the selected interpreter and full closure before
  mutation. RF does not select a system `HIP_PATH` directory ahead of this route.
- **Optional native Chat ROCm:** the pinned llama.cpp build uses its separate
  ROCm `10.0.0` SDK environment. On Windows, `windows_rocm_environment` queries
  `find_libraries('amdhip64', 'hipblas', 'hipblaslt')` in an interpreter, then
  prepends those directories to a child environment. The image wheel's 10.2 SDK does
  not satisfy its exact 10.0 check. Linux uses that pinned SDK's known package layout.
  The published `.active.json` SDK pointer selects staged replacements for both
  serving and the installed-runtime diagnostic; invalid/outside-cache pointers
  retain the base SDK, including malformed JSON shapes and non-string paths.
  An inherited `HIP_PATH` is not rewritten globally.
- **Missing SDK evidence:** Windows discovery with `install=False` cannot acquire
  the optional SDK. Missing metadata stays unavailable. Target/GFX detection is
  a different action: `detect_rocm_targets` can query hardware and, on an allowed
  acquisition path, prepare its isolated helper. It is not passive inventory.

The existing native SDK APIs satisfy the discovery contract; no new SDK resolver,
devel wheel or diagnostics dependency is adopted. In the inspected SDK, the
three library names above belong to host packages. Target-specific discovery can
instead invoke `offload-arch`; do not generalize this metadata-only use into a
promise that every `rocm_sdk` query is passive. `initialize_process` itself loads
libraries and remains the owning framework's runtime action.

Installed-source SHA-256 identities at 10.2.0:

```text
torch/_rocm_init.py       a75e7acdaf42e9eca5e0fb4c483e09ca1c2913461b72c4346560ffa1dacef11d
rocm_sdk/__init__.py      bc700474d400e8c512eac157ee1bf98b8a1fb013ac4a1d1a66c492915b821124
rocm_sdk/_dist_info.py    43f02d9be16ade48d45c456315b588dc5eb2dff11e8c3d362c794d8693c6e558
```

Performance on an RX 7900 XTX, one prompt and seed, second run (seconds): SDXL 10.3
(1024²), 25.7 (1536²), 55.1 (2048²); Anima v1.0 25.4 (1024²), 92.5 (1536²); Flux 3
Klein 8.6 (1024²), 47.3 (2048²).

### Upgrading ROCm

## Optional standalone development SDK

Wheel-only inference does not require a separately installed HIP SDK. For
building native code, AMD publishes a full Windows ROCm 10.1.0
[gfx110X-all SDK](https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx110X-all-10.1.0.tar.gz).
The [stable target mapping](https://github.com/ROCm/TheRock/blob/b324869fb3116353ac7eec5e6926aa3d452ac987/cmake/therock_amdgpu_targets.cmake)
includes RX 7900 XTX/gfx1100. Use a released matching artifact before deciding
to build all of ROCm from source.

Follow [versioned installation guidance](https://rocm.docs.amd.com/en/docs-10.1.0/install/rocm.html):
inspect archive paths, retain component licenses, stage into an empty owned
directory, then publish a new versioned SDK directory. Preserve previous SDKs.
The archive may use a leading `./` layout; verify entries before stripping a
component. Record download SHA256 separately from publisher verification; an
S3 ETag is not a SHA256 checksum.

Use an explicit compiler path and child-process environment to select that SDK.
Ordinary runtime setup must not modify global `HIP_PATH` or redirect the app
away from its wheel libraries.
An explicit user request to change the Windows development default is a separate
setup action: back up the existing value, verify the SDK, change only `HIP_PATH`,
preserve version-specific aliases and unrelated PATH entries, then notify new
sessions. Already-running processes retain their inherited environment. This
does not change or qualify the application's wheel-owned inference runtime.
Initialize the existing MSVC developer environment when compiling on Windows.
A minimal HIP compilation with `--offload-arch=gfx1100 --cuda-device-only` checks
the toolchain without launching a kernel. HIP output can be an offload bundle:
list/unbundle it with `clang-offload-bundler` before checking its AMDGPU target
using `llvm-readobj`. This does not qualify driver/runtime execution.

Check the exact [OS/driver matrix](https://rocm.docs.amd.com/en/docs-10.1.0/compatibility/compatibility-matrix.html)
separately. A newer OS build is not automatically a tested branch. Before any
later GPU acceptance, inspect effective loaded runtime/DLL identities: a process
PATH does not override every Windows DLL search rule. Do not replace driver or
System32 files. Source builds remain a fallback requiring the
[matching build prerequisites](https://github.com/ROCm/TheRock/blob/b324869fb3116353ac7eec5e6926aa3d452ac987/docs/development/windows_support.md).

## Loading models

`backends/comfy/file_ahead.py` applies where weights come from the system's file cache
(`comfy_compat.keep_weights_in_ram`). A file that is not in the cache is read ahead in 16
MB blocks on two threads (3.4 GB/s from an NVMe disk; page by page it was 0.6). From the
cache its weights go to the card through four pinned 4 MB buffers (9 GB/s; copying from
the mapped file 2). Chat models are read ahead too, and with **Loading chat models** on
**Auto** a model that fits the card whole uses `--load-mode none`: gpt-oss 20B is ready in
7 s instead of 11.5 from the disk and leaves no copy in RAM.

## Reuse native attention and memory handling

See [ComfyUI platform reuse](comfy-platforms.md) for the exact runtime/installer
ownership split and precision and environment controls for
the applicability of AMD's architecture-specific guidance.

Pinned ComfyUI `comfy/model_management.py` already has SDPA/AOTriton eligibility,
an active canary/fallback and a gfx11 VAE head-dimension guard. Its
`comfy/ldm/modules/attention.py` routes optional attention backends. Compare the
exact new pin and affected callers before deleting an RF workaround or adding
another global patch. Canaries remain active compute and must respect CPU mode.

ComfyUI owns startup, the SDPA/AOTriton canary and fallback, the gfx11 VAE guard,
MIOpen policy and optional attention dispatch. RF adds the gfx11 wide-head encoder
safeguard and the Windows ROCm Qwen workspace protection; recheck both against the
native code after every pin change. The FP8 combined
linear fix preserves a native split path; it does not enable native FP8 matrix
arithmetic on gfx1100. No AITER, FlashAttention or Triton replacement was added.

RF's CPU import boundary now suppresses the model manager's early optional
accelerator discovery before applying native CPU state, with exception-safe
restoration before service threads start. This is independent of the existing
CPU preference provenance and image-only versus global CPU policy. Complete
native CPU import and caller fixtures pass without accelerator probes; no AMD
operator, real-model, timeout, quality or stability acceptance follows from them.

**ComfyUI's `--use-ck-attention` means comfy-kitchen INT8 attention, not AMD
Composable Kernel.** `--enable-triton-backend` also controls comfy-kitchen.
Neither flag certifies AITER, FlashAttention's CK path or a hardware speedup.
RF (`backends/comfy/fast_attention.py`) uses it on AMD cards, with **Attention
implementation** on **Auto**, for the diffusion models it was compared on with the same
seeds: SDXL, Anima, Krea 2, Ideogram 4.6, FLUX.2 (Klein edits) and Boogu (edits, 4.6 instead of 6.7 s per step). Text encoders and all
other models keep PyTorch attention; MageFlow's edits came out wrong with it and OmniGen2
lost a word. On an RX 7900 XTX at 1024x1024 sampling is about 18 % faster for Anima, 12 %
for SDXL and 9 % for Krea 2; the attention itself takes half the time at 2K. Big calls
run in parts of 13-18 ms, like PyTorch's, so that the desktop keeps being drawn. Compare a
new family with `--use-ck-attention` and `--use-pytorch-cross-attention` before adding it.

| Project                                                                                                                                                                              | Decision and integration boundary                                                                                                                                                                                                                                                                                                                                                                                  |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| [AMD FlashAttention](https://github.com/ROCm/flash-attention#amd-rocm-support) / [AITER](https://github.com/ROCm/aiter/blob/main/setup.py)                                           | Evaluate only an opt-in, pinned environment for a demonstrated native gap. Verify OS/GFX/dtype/head dimensions and exact Torch/Triton closure. Installation can replace Triton; no unconditional requirements entry or global attention patch.                                                                                                                                                                     |
| [rocWMMA](https://github.com/ROCm/rocm-libraries/tree/develop/projects/rocwmma) / [Composable Kernel](https://github.com/ROCm/rocm-libraries/tree/develop/projects/composablekernel) | Defer direct integration. Kernel-development libraries belong behind upstream consumers until an operation-specific need is measured. A package alone adds no Python acceleration.                                                                                                                                                                                                                                 |
| [MIGraphX](https://github.com/ROCm/AMDMIGraphX)                                                                                                                                      | Graph compiler used through a qualified inference integration; not a replacement for arbitrary dynamic ComfyUI execution.                                                                                                                                                                                                                                                                                          |
| [Quark](https://quark.docs.amd.com/release-0.12/release_notes.html)                                                                                                                  | Defer app integration; reserve for separately requested export/quantization work. Version 0.12/packaging-only 0.12.post1 tests Torch 2.10/2.11 and Python 3.11–3.13, a different closure from RF's Torch 2.15/ROCm 10.2. No weight conversion is included.                                                                                                                                                         |
| [HIP EP for ONNX Runtime](https://github.com/ROCm/hip-ep)                                                                                                                            | Not used. Version 0.5.7 supports Strix Halo and the RX 9070 series/R9700; its Windows package holds no hipBLASLt files for gfx1100–gfx1102, and its published models are mostly language models, which Chat runs through llama.cpp. RF's ONNX helpers use the WebGPU add-on. Check again when a release lists gfx1100.                                                                                             |
| [comfy-kitchen, AMD build](https://github.com/lemonade-sdk/comfy-kitchen)                                                                                                            | Not installed. Release tn4 (0.2.44, ROCm 10.3) offers every function ComfyUI 0.50.0 calls and loads beside ROCm 10.2. On gfx1100 its kernels spill about half as many registers as the official 0.2.45 (3,615 against 6,783 in total), mostly in INT8 attention. On an RX 7900 XTX that did not pay off: INT8 linear layers and conv3d took about 17 % longer than with the official wheel, attention 0–19 % less. |
| [llama.cpp ROCm nightlies](https://github.com/lemonade-sdk/llamacpp-rocm)                                                                                                            | Not used. One archive per chip family (0.7–1.2 GB on Linux) on an alpha ROCm. llama.cpp paused its own Linux ROCm archive on 18 December 2026 because of a build problem; Linux ROCm stays on the pinned build until it returns.                                                                                                                                                                                   |

These decisions also protect NVIDIA and Intel installations from AMD-only
imports, DLL search paths and package substitutions. Keep the common capability
schema vendor-neutral; select an adapter only after platform and workload checks.

FlashAttention's audited installation baseline is Linux; Windows compilation
requires separate qualification. AITER's Windows fallback does not establish
full operator coverage or equivalence to its Linux acceleration paths.

## Optional diagnostics, not startup dependencies

[ROCm CLI](https://github.com/ROCm/rocm-cli/blob/main/README.md) (`rocm`) is a
separate managed local-AI launcher, not TheRock's `rocm-sdk`. It has its own
runtimes/engines; its documented default SDK is 7.14 unless 10.x is selected.
Do not silently adopt it as RF's installer. An explicit developer support action
could collect `rocm examine --json --framework skip`, with timeout and redaction.
That suppresses framework probes, not all hardware queries. Never run its
install/fix/adopt/update/serve commands from passive diagnostics.
**Decision: defer application integration.** Its own managed environment is not
needed to inspect RF's wheel metadata or resolve its runtime libraries.

[AMD SMI](https://rocm.docs.amd.com/projects/amdsmi/en/latest/index.html) is
monitoring/control infrastructure; prefer its API to scraping CLI text when a
supported installation is already present. Its
[WSL backend](https://rocm.docs.amd.com/projects/amdsmi/en/latest/how-to/amdsmi-wsl-mode.html)
is experimental and opt-in, with missing metrics; neither blanket WSL support
nor blanket WSL impossibility is accurate.
**Decision: defer a dependency or telemetry action** until a specific support
need and supported installation justify it. No SMI query is added at startup.

[ROCprofiler](https://rocmdocs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html)
is an optional active profiler. RDNA3/4 counter collection may require a changed
performance state. This is not a passive health check or permission to tune power.
**Decision: defer profiling integration.** A future measurement needs its own
bounded workload, output/retention policy, cancellation and power-state authority.

### Chat runtime diagnostic

**Settings → Hardware & Runtime → Chat → Refresh chat runtime** reads package and build metadata
only (`llama_runtime_info.runtime_metadata`); **Chat model diagnostics** shows it. The device query
`llama_runtime_info.runtime_info` is separate, and no button calls it. It runs each installed native
binary's `--version` and `--list-devices`. Each query, including Windows SDK metadata for this
action, has a 15-second timeout and 16 KiB combined stdout/stderr cap. No model is loaded or acquired by
this action. The query uses the same active SDK as native serving. Malformed SDK metadata reports an unavailable build
instead of aborting the complete refresh.

**Refresh hardware** (Processor tab) routes `/api/v1/hardware` requests safely with
owner-mode authorization without probing or mutating GPU driver state during
ordinary UI reads. The complete
device query, including discovery and SDK metadata, runs inside one owned child with a
45-second deadline and 64 KiB output limit. At most eight cached builds and 1,024
directory entries are considered; output identifies each build and backend. Nested owned processes are terminated
and reaped on cancellation, deadline or overflow. Failed/cancelled refreshes retain
the previous completed display. The bounded I/O lane grants no model/compute slot.

Explicit global CPU authority uses package/cache metadata only and never runs a
native binary or queries devices. An image-only CPU preference
does not widen into global CPU policy. Otherwise the device query is an explicit
action which may initialize a driver. It uses local files with offline Hub
flags and `install=False`/`acquire=False`; no package, bridge or model acquisition
is hidden inside the action. The runtime-choice timer reads application state,
not this probe. Real hardware responsiveness and cancellation acceptance remain
separate from the fake-query CPU tests.

Classify every diagnostic action:

- **Metadata:** package versions, wheel tags, configured and resolved paths.
- **Device queries / active work:** adapter enumeration, compute canary, model
  run, profiling. State which it is; bound time and preserve concurrent services.
- **Mutation:** install, SDK extraction, environment adoption, driver/power/TDR
  changes. Never hide these behind refresh or automatic startup.

Developer evidence records exact command/executable, Python, source and package
identities, driver/GFX, relevant environment overrides and whether any compute
ran. Redact machine identifiers and credentials. Absence of a diagnostic finding
does not establish model correctness or driver stability. No optional tools were
installed or executed during this audit.

Focused CPU evidence for the SDK path fix:

```powershell
venv/Scripts/python.exe tools/check_cpu.py
```

Fake SDK directories, missing/conflicting pointers, stale system paths, native
API child commands, malformed results, timeouts and CPU/other-vendor routes are
covered. All diagnostic/native execution and acquisition calls are mocked. No
SDK extraction, `init`, `test`, device query, model run or GPU work was performed.
Upstream TheRock packaging, rocm-cli README, AMD SMI WSL, ROCprofiler and Quark
references describe published support, which is not RF hardware
qualification.

## hipBLAS on native Windows

`comfy_compat.configure_rocm_blas` sets `TORCH_BLAS_PREFER_HIPBLASLT=0` before Torch
is imported when the selected platform is ROCm on native Windows. Torch prefers
hipBLASLt on gfx11, and on Windows its Tensile kernel library can fail to start ("Could
not initialize Tensile host"); the next half-precision batched matmul then ends in
`hipErrorLaunchFailure`, shown as an AMD driver timeout (SeedVR2 3B at scale 4 on a
512 px source reproduces it). An explicitly set value is kept; Linux and WSL are
unchanged. `torch.backends.cuda.preferred_blas_library` is ignored on Windows, so the
environment variable is the only control. After a ROCm upgrade, rerun that SeedVR2 case
before removing the setting.

## Video VAE workspaces

On native Windows ROCm, `workflow_runner.run` applies `rf_nodes.bound_video_vae`
before validation. SeedVR2 video keeps the codec's causal slicing and uses at
most 192 pixels per spatial decode tile. The cap applies only to decoders fed by
both SeedVR2 conditioning and a video input. VOID uses a separate VAE input for
conditioning so both the mask and the masked video go through `VAEEncodeTiled`
(320 pixels, 64 overlap, 16 frames, 4 overlap). Other consumers keep the original
VAE. No allocator cap or ComfyUI checkout change is needed.

Checked on RX 7900 XTX, Torch 2.15.0+rocm10.2.0, ComfyUI a75193d3fb72, with
the templates' original codecs and synthetic inputs. SeedVR2 FP16 decoded
25 frames at 1280×704 in 34.5 s with 10,226 MiB peak Torch allocation.
Windows adapter shared usage stayed below 675 MiB during 25 one-second samples.
VOID BF16 conditioned 45 frames at 672×384 in 12.8 s with 7,749 MiB peak Torch
allocation. Both returned finite tensors of the expected shape. These checks
exclude diffusion, final video export and visual quality.
