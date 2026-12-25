# Installation, runtimes and troubleshooting

Local image generation, editing and chat, using a pinned ComfyUI backend and a
shared local llama.cpp runtime. Supports AMD ROCm, NVIDIA CUDA, Intel XPU and CPU.

## Install

Git startup updates preserve tracked edits and allow unrelated untracked work;
safe checkout refuses collisions instead of overwriting local or ignored files.
Pinned backend checks run once per startup and reuse an already matching checkout.
Both launchers print a status before selecting Python and run it unbuffered.
The updater also prints a flushed status before checking the profile, packages or
Git. Application/backend fetches stop after 10 seconds without progress; failed updates report the
reason and continue with installed source. First-use backend clones stop
after 120 seconds without progress and publish only a completed checkout. Package/model
installation has its own work and compatibility checks. The
[startup contract](integrations/startup.md) has the stages and limits.
Local model lists are ready before publisher artwork work starts in the background
after the browser opens. **Models → Refresh** scans local files only and preserves
search text, model selection, prompts and active adapters. It does not retry online
artwork lookups; existing background workers deduplicate requests and retain cached
previews when a publisher is unavailable.

RuinedFooocus needs Python 3.11–3.14; a source checkout is downloaded with Git, which RF itself does not call. Python 3.15 is refused: ONNX Runtime publishes no package for it. Python 3.10 remains a deprecated compatibility path and is end-of-life. Python 3.13 is suitable for new environments with matching GPU wheels; an existing Python 3.12 environment does not need replacing for this UI stack. The launchers create a
`venv` folder, install the right PyTorch build for your GPU and start the web UI. Package installation can
download several GB. The default image model is Anima; the page
says what Generate downloads before the first image. Other models are under **Models → Download → Images**.
Optional prompt enhancement reuses the selected local Chat model. Retired GPT-2/SuperPrompt weights
remain untouched; no separate enhancement model is installed.

Chat and optional prompt enhancement default to an uncensored build of LFM3 1.7B
([AtomicChat](https://huggingface.co/AtomicChat/LFM3-1.7B-Uncensored-GGUF), Q4_K_M, about 1.1 GB);
[the original from LiquidAI](https://huggingface.co/LiquidAI/LFM3-1.7B-GGUF) can be downloaded too. In Chat, choose a model and click **Load now**, or
**Download & Load** for one you do not have; see [Chat preparation](chat-preparation.md).
Your model choice is kept between starts.
Known unsupported architectures are checked again on the worker using GGUF metadata, not just filenames.
**Models → Download → Chat** has more chat and vision models, with sizes and what each can do. Projectors are parts of a
vision model, not Chat choices.
Automatic projector pairing requires matching published weight and projector content; custom models can use an explicit pair.
Text-only calls do not load a projector. Image input or enabled persistent vision selects the vision load, and temporary image review restores the prior mode.
**Chat settings → Attached pictures → Image detail**, in Chat, offers **High detail (2048 px)** for attached images and review; **Standard** sends 1024 pixels.
Chat accepts AVIF, BMP, GIF, JPEG, PNG, TIFF, and WebP references and checks
upload and clipboard dimensions before decoding the first frame. It uses the
same 16,777,216-pixel limit as Editor. Admitted images retain their full
dimensions and alpha for editing. Vision keeps smaller images at their original
size and shrinks larger images proportionally, with transparency shown on white.
High detail uses more memory, and the model may resize it further. The image-review API accepts `image_detail: "standard"` or `"high"`.
Original pixels, framing and metadata are preserved in the source; transport uses a separate oriented RGB copy.
GPT-OSS, Qwen and custom local GGUFs work too.
Verified Chat weights share publisher sampling across Chat, API calls, prompt enhancement and image review.
Explicit request values override native server arguments, saved sampler overrides and model recommendations.
Custom or altered weights retain their embedded defaults; a matching filename alone does not establish identity.
LFM3 uses the native llama.cpp runtime; its tool calls are handled by the same application tools.
Its defaults favor quick replies and basic tools; advanced users can override the
native reasoning budget with `--reasoning-budget` in the llama.cpp server arguments.

Encoder and VAE choices are under **Images → Models → Components**. A choice is saved for that
checkpoint in the current profile and applies on the checkpoint's next load, without a restart.
**Automatic** goes back to the workflow's own file, or to the part built into the checkpoint.

- The list shows only installed files that fit the model: the encoder it reads, a VAE with its
  latent channels and layout. "Untested" marks a file whose kind cannot be read (a GGUF encoder).
  FLUX.2 Klein, Ideogram and MOSS take FLUX.2's VAE and its versions with a smaller decoder.
- A file of yours also replaces a part built into a checkpoint, such as SDXL's VAE
  (`sdxl-vae-fp16-fix`). It then serves every step: decoding, inpainting, image to image, Hires
  Fix, faces and tiles.
- SDXL and SD 3 read their built-in text encoders together. Choose a file for each of them, or
  leave them all on Automatic; with only one chosen, Generate says so.
- An encoder that only writes the prompt (MiniMax H3 Image's Qwen3.5 when editing) keeps its file.
- A file that is missing or does not fit is refused before the picture starts, with the reason.
  Files of the same shape cannot be told apart: an SD 1.5 VAE on SDXL, or an SD 3 VAE on FLUX.1,
  is accepted and gives wrong colors.
- The picture saves the files you chose. **Reuse** brings them back for that draft, also where the
  picture had Automatic.

RuinedFooocus selects [Pillow 13.0.0](https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html)
on Python 3.11 and newer, and Pillow 12.3.0 on Python 3.10.

### Windows

    git clone https://github.com/johnmart19/RuinedFooocus-Next.git RuinedFooocus
    cd RuinedFooocus
    RuinedFooocus.bat

`install_prerequisites.bat` reports whether Python, Node.js and Git are installed and,
for each missing one, asks before installing it from its publisher with winget
(`install_prerequisites.bat desktop` adds Rust and the Visual Studio C++ Build Tools;
`check` only reports). The first start builds the browser interface (`frontend/dist`)
with npm, and rebuilds it after an update changes it; offline or without Node.js it
says so and serves no interface page.

Set `PYTHON` to a python.exe, or activate a virtual environment, to use it instead of `venv`.
The order is explicit `PYTHON`, active environment, local `venv`, then creation
of a new local environment. Arguments and the application's exit code are kept.

### Linux and WSL

    git clone https://github.com/johnmart19/RuinedFooocus-Next.git RuinedFooocus
    cd RuinedFooocus
    ./RuinedFooocus.sh

On Ubuntu install `python3-venv` and `git` first. Interpreter selection follows
the same order as Windows. An explicit `PYTHON` is used directly, including when
a local `venv` exists; activate or select the intended environment before launch.
Without a selection, the shell creates a local `venv` with `python3` when needed.
To open RF to your network, use **Settings → API & Security** (or `--listen` with
`--auth user/password` for one run).

The installers (Windows `.msi` and `-setup.exe`, Linux `.deb`, `.rpm` and AppImage)
carry RF itself. On first start the app copies it to its per-user data folder
(`%LOCALAPPDATA%\com.ruinedfooocus.app\RuinedFooocus` on Windows,
`~/.local/share/com.ruinedfooocus.app/RuinedFooocus` on Linux), creates the `venv`
on Linux, and starts the backend through `entry_with_update.py`, which installs the
packages. A newer install replaces the code there and keeps the venv, models,
outputs and settings. The app's own checkout or a folder chosen with **Choose
RuinedFooocus folder** takes precedence; on Linux the whole backend process group
stops on exit.

On WSL with an AMD GPU, ROCm 10.2 is AMD's technical preview, so the first start
asks first: `./RuinedFooocus.sh` in a terminal asks once and remembers a yes
(`rocm-wsl-preview-accepted` in the data folder); `--rocm10`, `TORCH_PLATFORM=rocm10.2`
or ROCm chosen in **Settings → Hardware & Runtime** count as yes without asking.
A no is remembered too (`rocm-wsl-preview-declined`; delete it to be asked again). Without
a yes RF starts on the CPU and says how to choose ROCm. Once
ROCm is installed, starts keep it; `--rocm10` reinstalls it each time it is given. The ROCm
wheels carry the WSL bridge (`librocdxg`); RF loads it and adds the unversioned
name AMD's profiler looks for, so nothing has to be installed under `/opt/rocm`.
Checked on Ubuntu 26.04 / Python 3.14 in WSL2 with an RX 7900 XTX (gfx1100):
the install finished, the backend started and PyTorch used the GPU. AMD reports
that Ryzen APUs can fail under WSL2 on 10.2; run those natively.

### GPU backends

The launcher prefers a compatible GPU. Automatic selection falls back to CPU
when acceleration is unavailable and prints the affected feature and reason, with what to
update when Windows or the driver is too old. A GPU, driver or Linux version that its
maker does not list is tried: the packages are installed, a small calculation checks them,
and RF uses the CPU when it fails. A runtime you name yourself (`--rocm10`, `TORCH_PLATFORM`)
stops with the reason instead.
Choose CPU any time with **Use CPU for everything** in **Settings → Hardware &
Runtime** (or `--cpu` from a command line).

| GPU                                                                                             | PyTorch                        | Notes                                                                                    |
| ----------------------------------------------------------------------------------------------- | ------------------------------ | ---------------------------------------------------------------------------------------- |
| NVIDIA Maxwell–Pascal                                                                           | CUDA 12.6 / 12.4               |                                                                                          |
| NVIDIA Turing and newer                                                                         | CUDA 13.4 / 13.2 / 13.0 / 12.8 | Newest stable bundle your driver and Python support. Nightlies require `--cuda-nightly`. |
| AMD RX 7000/9000, RDNA 3.5 APUs (Windows, Linux, WSL), Instinct MI100/MI200/MI300/MI350 (Linux) | ROCm 10.2                      | reinstall in Settings → Hardware & Runtime (or `--rocm10`)                               |
| AMD RX 5000/6000, Radeon 610M/660M/680M                                                         | ROCm 10.2, tried               | In AMD's PyTorch but not in its list of tested cards; CPU if the check fails             |
| Intel Arc A/B-series, Core Ultra (Meteor/Arrow/Lunar Lake) iGPUs (Windows, Linux, WSL)          | XPU 2.15.0                     | Official `whl/xpu` wheels; Chat can use the SYCL llama.cpp build, Python 3.11+           |
| Other AMD/Intel GPUs on Windows                                                                 | CPU by default                 | DirectML has been removed                                                                |
| No supported GPU                                                                                | CPU                            | or `--cpu`                                                                               |

Maxwell and Pascal cards (including GTX 1050/1060) get CUDA 12.6/12.4 automatically;
`--legacy` forces that profile from a command line.
CPU, XPU and modern CUDA 13.2/13.4 use Torch 2.15 / torchvision 0.29.2 on Python 3.11+.
Python 3.10 retains CPU/CUDA 13.2 Torch 2.14.1; CUDA 12.6/13.0 retain their latest published 2.14.1 pair and CUDA 12.8 retains 2.11.0.
Sources: the [PyTorch 2.15 release](https://pytorch.org/blog/pytorch-2-15-release-blog/) and the official wheel indexes.
CUDA 13.4 is a stable wheel channel; its experimental Rubin coverage still requires separate hardware acceptance.
Legacy mode validates all selected GPUs, the driver and wheel tags before installation. Offline/frozen launches require an
already installed compatible legacy bundle. Small VRAM still requires model-appropriate resolution and offloading; this
profile does not make every large model fit 2–3 GB. AMD uses its separately qualified vendor bundle.
**Settings → Hardware & Runtime → Processor** shows the graphics cards and the PyTorch build in use under **Detected GPUs & accelerators**; **System report**, under **Updates and tools**, has the driver, versions and problems found.

If Dynamic VRAM reports no visible devices, check GPU selection and visibility settings.
If AIMDO rejects visible device indices, check the preceding controller messages.
ComfyUI keeps using the selected GPU with legacy memory management. Dynamic VRAM runs on
a Windows RX 7900 XTX with the ROCm 10.2 wheels and ComfyUI's `comfy-aimdo`. AMD target
selection requires device extras in the pinned Torch/vision bundle; installer
eligibility is not hardware certification. Check AMD's [released OS/GPU/driver
matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html),
especially for WSL and older Radeon hardware. Experimental build-only targets remain
outside automatic selection. A bounded Windows RX 7900 XTX run completed 75
automatic-setting image cases. All passed runtime, prompt transport and geometry checks.
Five failed semantic quality review. Selected native comparisons reproduced SDXL/Janku
object-count errors and a Qwen edit-preservation failure.

On Windows ROCm RF starts with `GPU_MAX_RESOURCE_CACHE_SIZE=0` (unless already
set). Otherwise the HIP runtime keeps freed device memory in its own cache: after
a Krea2 image job RF's process held 3.8 GB that neither PyTorch nor ComfyUI could
release, and the next chat model spilled into shared memory. To check it, run an
image job, choose **Unload all models** (Settings), then read RF's dedicated GPU memory in Task
Manager (Details → Dedicated GPU memory): it should fall below 1 GB.

### GTX 1060 3GB qualification

One PC used driver 582.78, Windows 11 / Python 3.12.10 and Ubuntu 26.04.1
WSL2 / Python 3.14.4, with separate environments and PyTorch 2.14.1+cu126.
Both normal launchers selected CUDA automatically without CPU, legacy, backend,
offline or dependency-skip forcing (llama.cpp CUDA 12.4 builds on Windows, 12.8 on
WSL). Rerun these cases after a ComfyUI, PyTorch or llama.cpp upgrade.

| Case                                          | Windows                                      | Ubuntu WSL2                      |
| --------------------------------------------- | -------------------------------------------- | -------------------------------- |
| Janku Model Defaults, recommended 1024×1024   | Completed, 109s sampling                     | Completed, 164s sampling         |
| LFM3 compact arithmetic reply                 | Passed on CUDA                               | Passed on CUDA                   |
| GPT-OSS exact `RESULT=12` reply, 2048 context | Passed, mixed CPU/CUDA                       | Passed, 8/25 layers on CUDA      |
| Native BiRefNet, 512×512 RGBA mask            | Passed on CUDA                               | Passed on CUDA                   |
| AnimeSharp 2×, 512→1024 with alpha retained   | Passed on CUDA                               | Passed on CUDA                   |
| Depth Anything 3 Small, 512×512 map           | Passed on CUDA                               | Passed on CUDA                   |
| Florence-2-base caption                       | Passed, native image-device path             | Passed, native image-device path |
| RT-DETR v4 FP32, annotated 512×512 detections | Passed on CUDA                               | Passed on CUDA                   |
| Janku image-to-image, 768×512, denoise 0.25   | Passed, framing/prompt/PNG metadata retained | Not tested                       |

The automatic Janku PNGs record 25 steps, CFG 3, Euler, normal scheduler and
ClipSkip 2, built-in encoders/VAE and no LoRA/component overrides. Online creator
card fields supply 25/3/Euler; exact-version gallery inference supplies ClipSkip 2;
the Illustrious family supplies scheduler/size. The separately tested offline
cached-example recipe infers 30/3/Euler ancestral/ClipSkip 2 when higher-priority
creator fields are unavailable. It is not a conflicting creator recommendation.
The images execute correctly but weak anime styling and an extra vessel in the
WSL case remain semantic limitations.

Automatic text-to-image evidence used `f8c3371`; image-to-image and utility
evidence used `93a0263` (unchanged native compute paths). The latter fixes background identity discovery leaving
the selected family stale: an actual UI check updated SDXL→Illustrious without
reload while preserving the prompt and manual size. Its 135-feature prerequisite
replay and 27 focused tests passed. Background CPU/OOM recovery contracts passed
25 isolated CPU tests on each OS; actual native BiRefNet completed on GPU after
allocator trimming, so the CPU recovery branch was not physically exercised.
Depth auxiliary-head and TorchScript deprecation warnings were present.

Curated payload identities (SHA-256; utility copies matched across OSes):

| Payload                                                     | SHA-256 / immutable source                                                                                                                                                        |
| ----------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| JANKU v7.777.safetensors, publisher v7.77 / version 2786084 | `88177d224ce97f60cf3e908f87902f913ed4562bd79d237f84238a4354601efb`                                                                                                                |
| LFM3-1.7B-Q4_K_M.gguf                                       | `3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4`                                                                                                                |
| gpt-oss-20b-MXFP4.gguf                                      | `65d06d31a3977d553cb3af137b5c26b5f1e9297a6aaa29ae7caa98788cde53ab`                                                                                                                |
| birefnet.safetensors                                        | `9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154`                                                                                                                |
| 2x-AnimeSharpV4_Fast_RCAN_PU.safetensors                    | `b641c9eb10b43f26538177aa8f0fef8b9fc2a153afd1431d0a062a84c49ce6d0`                                                                                                                |
| depth_anything_3_small.safetensors                          | `9c0a53d157c5b315d4c82908a43d93eeaa3a9ac3de9d15c2b4242ef46b5508ad`                                                                                                                |
| rt_detr_v4-x-hgnet_fp32.safetensors                         | `1ba4a7794c2f8b176327c887ba38fbe0f977049cbef149960288aa923d0239f3` ([Comfy-Org revision](https://huggingface.co/Comfy-Org/RT-DETR/tree/83a30ba5a7843e3947622fcca04085cea84e2932)) |
| florence-community/Florence-2-base                          | Hub revision `00921df66db728a9ceb750f5eca43e5c203a2051`                                                                                                                           |

This is a finite execution qualification, not all-feature or extended stability
certification. SAM point segmentation lacked a local supported SAM3/SAM31 asset;
no large/gated segmentation weights were acquired. Full Canny/depth/recolour/
sketch ControlLoRA generation, custom ControlNet/T2I adapters, reference adapters,
LoRA/embeddings, inpainting and cropped-face restoration remain unqualified;
the corresponding conditioning/adapter assets or a suitable face fixture were
absent. A depth-map pass does not qualify depth-conditioned diffusion. Native
instruction editing is not a Janku capability. No video/training/driver work was
included. GPT's existing partial was recovered with a verified range helper;
ordinary interrupted-download resume with the installed Hub SDK remains a known
unfixed limitation, distinct from successful model execution.

Set `TORCH_PLATFORM` (for example `cu128`, `rocm10.2`, `cpu`) to override detection, or
choose what runs images, Chat and background removal under **Settings → Hardware & Runtime →
Processor → Supported on this PC** (see [Settings](settings.md)). Chat models run on the native
llama.cpp server. Auto tries cached compatible vendor GPU builds first, then Vulkan
independently of the image runtime. Select explicit ROCm, CUDA, SYCL or CPU under
**Settings → Hardware & Runtime** where supported. SYCL is offered, and tried by Auto,
only on the Intel GPUs that XPU supports (Arc, Core Ultra); on older Iris Xe it crashes
while listing devices. If an older profile selects SYCL on Iris Xe, Chat stops
before launching the managed runtime. Choose **Auto** or **Vulkan** in Hardware
& Runtime. On an Intel integrated GPU without XPU (Iris Xe, UHD) Auto uses the
CPU build: there it generates replies faster than Vulkan (see
[Integrated GPUs](#integrated-gpus)). When no compatible GPU is available,
Auto logs the reasons and uses CPU. If a runtime fails during execution, the error stays
visible for diagnosis. The official ROCm 10.0 build runs on Windows, Linux and WSL. RF pins llama.cpp b13701;
Linux ROCm uses b13468, the last build upstream published for Linux ROCm (Muse
Glimmer 1.5 vision needs the newer build, so it is unavailable on Linux ROCm). On WSL the Vulkan builds need
Mesa's Dozen (`dzn`) Vulkan driver to see the GPU. Automatic prefers Vulkan on
Windows/Linux independently of the installed PyTorch build: on an RX 7900 XTX
(Qwen3.5 9B Q4_K_M, flash attention) Vulkan generated 122.9 tokens/s and
ROCm 120.6, ROCm read prompts 10 % faster (3329 against 3031 tokens/s), and the ROCm
build is a 445 MB download that also needs the ROCm runtime libraries. After an
update, builds no backend selects any more are removed
(`llama_update.prune_unused_builds`). Native llama.cpp binaries and SDKs use a separate cache and do not replace
PyTorch. New native caches record publisher archive digests and extracted-file hashes. To
use your own llama-server, set `LLAMA_SERVER` to its path. To switch PyTorch later,
click **Install on restart** beside another image backend in that list, or start with `TORCH_PLATFORM` set or with `--rocm10`,
`--cuda-nightly` or `--cpu`. WSL host adapters appear as inventory information; their
presence does not qualify a Linux guest runtime. Use a guest-specific recipe, matching
host driver and explicit guest visibility evidence. Earlier RX 7900 XTX WSL execution
evidence does not certify other devices or bundles. After installing XPU it checks that
PyTorch sees the Intel GPU and explains which driver is missing if not. Create an empty
`reinstalltorch` file in the RuinedFooocus folder to reinstall it on the next start (or
`reinstall` to reinstall all packages), or an empty `freezetorch` file to stop the
launcher from changing PyTorch (for example after installing it yourself). Deleting the
`venv` folder gives a completely fresh install. The launchers replace the old portable
setup helpers and Conda environment file; reinstall/freeze marker files are created
locally.

The Windows portable ZIP (`tools/build_windows_portable.py`) bundles the source ZIP,
python.org's official Python 3.12.10 in a `python` folder (checked against nuget.org's
published SHA-512), and the built Tauri desktop app as `RuinedFooocus.exe` (pass
`--desktop-exe` to pick a specific binary or `--no-desktop-exe` to omit it), alongside
`RuinedFooocus.bat` for browser launches. The launcher prefers that Python over a
`venv`, so neither Python nor Git needs to be installed. The first start installs the
PyTorch build for the detected GPU into it (about 7 GB with AMD ROCm); the folder keeps
working after it is moved. A source ZIP without that folder still requires Python.
Neither bundles models.
Set `RF_DATA_DIR` to keep settings, model paths, outputs and runtime caches in a separate writable folder.
Reinstall/freeze markers can go there too; existing markers in the application folder remain supported.
Git updates run only in a source checkout and skip local edits; upgrade a source ZIP by replacing application
files while keeping user data, including the `python` folder of a portable build. GPU packages are not
bundled because they depend on the device (and exceed GitHub's 2 GiB release-file limit); a Linux
portable build does not exist yet.

Use `--skip-dependency-install` to launch with packages you manage yourself. Source updates remain enabled;
use `--offline` to also disable startup updates and downloads. Explicit reinstall/repair requests remain
pending while dependency installation is disabled. The old package-skip spelling remains a hidden alias.

If you see **"MetadataIncompleteBuffer"**, a model file is incomplete or damaged; download it again. **Models → Installed → Inspect & check weights** can check a checkpoint for damage.

## After a power cut

RF writes its settings, accounts, notes and records whole or not at all. A settings file
that is damaged anyway is kept beside the original as `name.damaged-<time>`, and RF starts
with its defaults. A damaged Gallery index is made again from your files. Results are sent
to the disk as soon as they are saved. Unfinished downloads come back paused: **Resume**
goes on from what is there. A job that was running is over; the page says so. A document
search model of Chat that was damaged is downloaded again with the next question.

When the drive of the output folder is full or read-only, a finished picture, video, sound
or 3D model is saved to RF's own `outputs` or, when that cannot take it either, to
`%LOCALAPPDATA%\RuinedFooocus-results` (Linux: `~/.local/share/RuinedFooocus-results`). The
page shows it and says where it is; the Gallery lists it once you move it to the output folder.

## Runtime behavior notes

### Combined package planning

`packaging/package_plan.py` exposes immutable `PackageLayer` and `PackagePlan`
records. Bootstrap reads requirements from the exact pinned ComfyUI Git revision
and combines them with the reviewed Torch recipe and RF/API overlay. The
[overlay classification](../pip/modules.layers.json) identifies shared bounds,
RF additions and legacy exceptions; it does not replace upstream requirements.
AMD's source-only Python SDK selector is built from pinned source before the
wheel-only resolution. Its provenance and the resulting wheel are recorded.
The resolver report supplies exact URLs, SHA256 values, wheel tags,
Requires-Python and transitive dependencies. `plan_packages` applies the shared
capability contract and rejects combined conflicts, wrong vendor sources, ABI
or host/guest mismatches and unqualified legacy core API exceptions.

AMD's `rocm` selector is built from a SHA256-pinned source archive, retained by
content hash and included in the combined package plan. Native Torch and SDK
packages still use publisher wheels. AMD's `rocm/pytorch/whl-next` download
redirect is accepted alongside its `rocm/whl-next` index. Each detected GFX
target selects its own Torch and torchvision device extras.

`execute_plan` consumes that digest and interpreter/environment identity under
a cross-process lock. It downloads the entire hash-locked closure before any
main-environment mutation and installs those local files without consulting a
mutable index. Native imports are checked before acquisition and again before
application. A staging failure leaves the environment intact; pip installation
itself is in-place and cannot promise rollback after a partial failure. The next start
completes an install that was cut off; `--repair` (in the desktop app **Repair and
restart**) installs everything again. On Windows without long paths, a folder too deep for
the packages is refused before the download. This is not portable-environment qualification.
Bootstrap tooling needed to run this resolver is a separate prerequisite phase.
An absent AMD detection helper uses its own hash-locked prerequisite environment;
it does not install AMD-only tooling into every RF environment. Offline startup
cannot acquire that helper. Unchanged installed Torch companions and wheel-owned
vendor SDK packages are pinned while resolving RF additions; this preservation
is package acquisition, not a new GPU execution qualification.

PyTorch package plans accept the official index's `download-r2.pytorch.org`
artifact host for the same selected `/whl/` channel. Other hosts and channels
remain rejected; every wheel still requires its recorded SHA256 identity.

Optional native ROCm library reinstalls publish a new environment and active
pointer only after dependency and required-library checks. They retain the prior
SDK directory, so a running native server's DLLs are not overwritten. A failed
stage leaves the previous pointer intact.

Windows acquisition evidence is read from CIM display-driver and OS metadata;
no compute runs in that inspection. The audited ROCm 10.2 Radeon/Ryzen route uses
Windows 11 25H2 and AMD Software 26.11.2
([release notes](https://www.amd.com/en/resources/support-articles/release-notes/rn-rad-win-26-11-2.html)),
whose driver-store version on an RX 7900 XTX is 32.0.32029.2010. An older Windows or driver
means the CPU, with the reason; so does a card without kernels in AMD's PyTorch.
See the [ROCm matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html).
Newer drivers and Windows versions, and cards outside the matrix whose kernels the wheels
carry, are installed as a trial and validated afterwards. WSL guest visibility can use an existing `rocminfo` when OpenCL's
`clinfo` is absent. The XPU 2.14 route checks its
listed Arc/Core Ultra families, Windows 11 and driver 32.0.101.8801 or later from
[Intel's versioned prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-14.html).
On Linux a distribution, kernel or driver package outside the matrix (Mint, Fedora, the
driver built into the kernel) is a trial as well; without `/dev/kfd`, or with an updated
driver that waits for a restart, RF uses the CPU and says so.
Hardware & Runtime offers XPU installation only for a detected Intel GPU in the supported
device families. Chat can independently use a compatible Vulkan device.

### Integrated GPUs

RF recognises integrated Intel and AMD graphics from the PCI device ID and name
(`ruinedfooocus/packaging/integrated_gpu.py`), on Windows, Linux and through WSL,
and marks them **Integrated, shared memory** under **Settings → Hardware &
Runtime**. torchruntime's PCI database lags new chips (in December 2026 it was
missing 33 current Intel IDs, among them Meteor Lake, Arrow Lake, Lunar Lake,
Panther Lake, newer Alder/Raptor Lake and Battlemage), so
`hardware_inventory.scan_gpus` keeps every GPU the scan finds: an unlisted one
takes its name from Windows (`Win32_VideoController`) or `lspci`, plus the Intel
code name where the device ID decides XPU support. Both the installer's PyTorch
choice and the runtime backend choices use this scan. What **Automatic** does
with them:

| Integrated GPU                                                                | Image generation with Automatic                                                                                     |
| ----------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| Intel Arc graphics of Core Ultra (Meteor, Arrow, Lunar, Panther Lake)         | PyTorch XPU                                                                                                         |
| Other Intel HD 500, UHD, Iris and Iris Xe graphics (Gen9 / Skylake and newer) | OpenVINO for Anima, SDXL and PixelDiT (with model-only LoRAs) and their VAE decode, PyTorch CPU for everything else |
| Intel graphics before Gen9                                                    | CPU (OpenVINO's GPU plugin does not support them)                                                                   |
| AMD Radeon integrated graphics (680M, 780M, 880M, 8060S...)                   | ROCm where AMD supports the GFX target, otherwise CPU; OpenVINO's GPU plugin is Intel-only                          |

A discrete NVIDIA or AMD card keeps its own route. With Automatic on an Intel
iGPU, the next online start installs the OpenVINO wheel and asks it for the GPU;
the log then says _Automatic uses OpenVINO on … for Anima, SDXL and PixelDiT, CPU otherwise_, or why
it stays on the CPU (no driver, offline without the wheel). Other models stay on
PyTorch CPU because the general OpenVINO path is slower than the CPU on
integrated graphics; choosing **OpenVINO (Intel)** explicitly applies it to
every model anyway. On these Intel iGPUs, Chat's Automatic uses the llama.cpp CPU
build, and audio.cpp uses its Vulkan build even though PyTorch runs on the CPU.

Verified on an i5-1135G7 (Iris Xe `8086:9a49`, Lenovo OEM driver 31.0.101.5522,
20 GB RAM, Windows 11): PyTorch XPU 2.15 and the llama.cpp SYCL build both stop with
an access violation while listing devices, so RF keeps both off there. Intel's
newest driver for 11th–14th gen (32.0.101.7095) is still below XPU's minimum
32.0.101.8801. A fresh `RuinedFooocus.bat` install picks CPU PyTorch and builds
the interface; Anima at 768×768 takes about 140 s per sampling step on the CPU.
With Automatic, Anima base at 512×512 and 12 steps took 161.5 s for the first
image (58 s of it preparing the GPU model once) and 99.7 s for the next, about
7.3 s per step for both GPU predictions. With the turbo LoRA (8 steps, CFG 1,
one 3.6 s GPU prediction per step) and the VAE decoder on the GPU, a 512×512
image takes **34.7 s** once prepared; free RAM stayed above 3.5 GB.

SDXL base 1.0 (FP16 checkpoint) on the same laptop with Automatic:

| Size      | Steps, CFG | First image (with preparation) | Next images | Per GPU prediction | VAE decode |
| --------- | ---------- | -----------------------------: | ----------: | -----------------: | ---------: |
| 512×512   | 12, 7      |                        157.9 s |      37.7 s |             1.45 s |      4.1 s |
| 1024×1024 | 20, 7      |                        504.3 s |     265.5 s |              6.2 s |     17.3 s |

Free RAM fell to 1.1 GB while the 1024×1024 model was prepared and stayed above
2.7 GB afterwards. The other image models that fit this laptop, at 512×512:

| Model                     | Steps, CFG | Next images | Per GPU prediction | Notes                                   |
| ------------------------- | ---------- | ----------: | -----------------: | --------------------------------------- |
| SDXL Turbo (FP16)         | 4, 1       |      13.2 s |              1.6 s | official template's `SDTurboScheduler`  |
| Anima Preview 3           | 12, 4      |     106.8 s |        about 4.0 s | as Anima base                           |
| PixelDiT 1.3B (pixel DiT) | 12, 4      |     123.3 s |              4.4 s | FP32 (FP16 overflows); no VAE; CPU 11 s |

PixelDiT's GPU prediction matches PyTorch within 0.001 %; it pads every prompt
to 300 tokens, so one saved model serves all prompts.

The other current ComfyUI image models do not fit a 20 GB laptop with an iGPU:
FLUX.1/.2/3, Qwen-Image 2.x/2512, HiDream, Krea 2, Ideogram 4, Chroma, ERNIE,
MiniMax, MOSS, Lens, LongCat, Ovis, Kandinsky 5, Boogu and Capybara have 8–20B
denoisers (several only as INT8 "convrot" files OpenVINO cannot read); Z-Image,
FLUX.2 Klein 4B, Mage-Flow, Cosmos Predict2, NewBie, OmniGen2 and PixArt need
Qwen-VL, Qwen3-4B, Gemma 3 or T5-XXL text encoders of 8–16 GB in RAM on the CPU.
SD 3.5 Medium and Lumina 2 (NetaYume) are not accelerated either: ComfyUI's SD
3.5 model has no hook for a replacement denoiser and its T5-XXL alone takes about
14.5 GB of RAM; Lumina 2's Gemma text encoder stays in RAM at about 8 GB, its
prompt length (and so the saved model) changes with every prompt, and preparing
it next to that encoder ran a 20 GB laptop out of memory.

Chat on the same laptop, Qwen3.5-4B Q4_K_M with RF's official llama.cpp builds
(`llama-bench`, tokens per second):

| Build                         | Prompt (pp512) | Reply (tg128) |
| ----------------------------- | -------------: | ------------: |
| CPU, 4 or 8 threads           |          54–59 |           6.8 |
| Vulkan, all layers on the GPU |             99 |           3.8 |
| Vulkan, weights on the CPU    |             75 |           5.9 |

Replies dominate a chat turn, so Automatic uses the CPU build there: a 200-token
reply through RF took 29.7 s (6.7 tokens/s) once the model was loaded. Kokoro
82M (Q8_0) on audio.cpp's Vulkan build speaks 14.5 s of audio in about 7.3 s,
twice real time; the CPU build needs about 14.5 s.
The sidebar memory meter shows an integrated GPU's dedicated plus shared memory,
labelled **Shared GPU memory**.

On Windows or Linux x64 with an Intel GPU, **OpenVINO (Intel)** under **Settings →
Hardware & Runtime → Processor → Supported on this PC** adds an optional OpenVINO wheel on the next online restart. ComfyUI
runs on PyTorch CPU, and every ComfyUI workflow (images, video, 3D, Editor
tools) compiles the models that feed its samplers and guiders for the Intel
GPU; operations OpenVINO cannot run stay in PyTorch. The first generation of a
model takes longer while it compiles. If a compiled run fails, it is repeated
once on CPU. An explicit CPU launch or the profile's global CPU setting
disables OpenVINO. It is offered only for Intel GPUs that OpenVINO's GPU plugin
supports (Gen9 and newer).

For **Anima** and **SDXL** (including Illustrious, Pony and NoobAI checkpoints)
on a shared-memory Intel GPU, use a BF16 or FP16 safetensors checkpoint or
diffusion model loaded directly, one image at a time; for Anima turn on **Turbo mode**
(the turbo LoRA, 8 steps, CFG 1) for the fastest result. RF maps the denoiser
weights from disk and prepares a static OpenVINO denoiser for the exact input
shapes of the first call, with any model-only LoRAs of fixed strength merged in.
A sampling node between loader and sampler (`ModelSamplingDiscrete` for
v-prediction models, for example) stays in place. For an all-in-one checkpoint,
RF then loads only its text encoders and VAE, so the CPU never holds a second
copy of the denoiser. The VAE decoder runs on the GPU as well, in FP32 (FP16
decodes Anima's VAE wrongly and overflows SDXL's). The text encoders and the
sampler remain on CPU. At CFG above 1, each step needs two GPU predictions.

Preparing a model needs free RAM of about 1.5 times its denoiser's weights
(about 7.7 GB for SDXL); with less, the job stops with that message instead of
swapping. If a GPU run fails, it is repeated once on CPU only when twice the
model file fits in free RAM, because CPU PyTorch holds the weights as FP32;
with merged LoRAs, a call the saved model cannot take also redoes the job on CPU.
Look for the execution device and prediction times in the log.

The first run exports and compiles the model. Reuse the same size for later
prompts. A different resolution, embedding shape or checkpoint needs a new
cache entry, and so does each LoRA combination. A saved denoiser takes about
7–11 GB of disk with its compiled GPU kernels; preparing it runs in two helper
processes (trace, then the first GPU compile), whose memory Windows gets back
when they exit. RF keeps the two most recently
used entries (and two VAE decoders) and deletes older ones. Clear them all with
**Maintenance → GPU kernel caches** while idle. LoRAs with linked strengths,
explicit weight conversions and other intermediate model nodes keep the general
OpenVINO path. That path was slow on Iris Xe (16 minutes
for four 512×512 Anima steps) and may exceed available RAM.

Native Linux metadata uses physical KFD/DRM PCI identities, the released
distro/kernel rows and loaded-versus-installed module source identity. AMD's
vendor-driver branches and documented APU inbox-driver route remain distinct;
Intel additionally needs its matching userspace compute runtime. Unknown rows
remain unknown rather than borrowing a neighboring release. In WSL, `clinfo`
is a separate explicit acquisition-time device query, never a passive Settings
refresh; ambiguous identical adapters remain unbound. ROCm 10.2 WSL is a
[technical preview](https://rocm.docs.amd.com/en/latest/about/release-notes.html)
requiring explicit selection. Source/CPU fixtures do not certify these platforms.

Before guest ROCm exists, WSL can obtain GFX identities from the Windows driver's
`clinfo.exe`. Host architecture and `/dev/dxg` permit acquiring compatible wheels;
guest execution must then pass validation with the installed runtime. Debian 13
WSL is an application preview available through explicit `--rocm10` selection.
Native Linux retains its separate OS, kernel and driver requirements. On
apt-based systems, the shell launcher can install missing Python, venv and
`libgomp1` prerequisites with administrator access. Offline launches require
these packages to be present already.

### Shared capability decisions

`packaging/runtime_support.py` provides pure `RuntimeTarget`, `RuntimeArtifact`
and `RuntimeCandidate` records plus `capability_decision` and `select_capability`.
Backend family/engine, exact platform and versioned recipe identity remain
separate: for example, saved `cuda` can resolve to platform `cu126` and a pinned
legacy recipe. Catalogues retain the family while installation receives the
exact platform. An abstract CUDA/ROCm family alone cannot select a wheel route.
Callers supply the actual interpreter ABI/wheel tags, native or WSL environment,
versioned recipe and exact artifact metadata, dependency closure, adapter/driver
support and current runtime evidence. Planning performs no imports of Torch,
device enumeration, package installation or model loading. Active helpers such
as `inspect_installed_cuda` are separate explicit validation operations.

A decision distinguishes unknown or unavailable support, an installable route, installed
but unverified evidence, usable runtime, workload qualification and active execution.
Wheel availability, publisher-validated Python versions and native plugin payload
availability are separate facts. Missing transitive artifacts, incompatible wheel tags
and conflicting pins block eligibility; dependency markers referencing missing target
metadata remain unresolved until that metadata is supplied, rather than borrowing host
values or skipping pins; unverified evidence never becomes usable. Native executable
recipes do not inherit Python wheel restrictions.

Passive hardware inventory preserves multiple identical cards and separates
host from guest records. Product PCI IDs are not physical runtime identities.
An ordinal fallback is explicitly unstable and requires runtime rebinding;
stable bus or Windows instance identities are retained when available. Host
presence does not prove WSL guest availability. `gpu_inventory` also distinguishes
an unreadable scan from an empty inventory. Passive reads do not run
`nvidia-smi`, load a model or perform kernel checks. GPU and NPU records cannot
substitute for one another; core `torch_npu` refers to Huawei Ascend.

Auto selection evaluates every qualified GPU route before CPU, and a requested GPU
failure stays visible. `cpu_selection_scope` records origin and scope before bootstrap
mutates `args.cpu`: explicit `--cpu` and the saved global switch apply globally; saved
image CPU and `TORCH_PLATFORM=cpu` apply to the image runtime. CLI/environment choices
retain precedence over saved preferences. No selection rewrites saved model,
quantization or unavailable backend choices.

`support_matrix.support_rows(decisions=...)` renders these exact decisions and
reasons. Older vendor-only callers display **Candidate** or **Installed
(unverified)** rather than claiming execution support. Capability-aware choice
catalogues accept `decisions=`. Installer/bootstrap, model-specific qualification
and Settings composition must supply their own exact recipe/evidence inputs;
the pure API alone does not certify those consumers or physical hardware.

Focused mocked checks:

```sh
python tools/check_cpu.py
```

These cover ABI/dependency failures, stale evidence, mixed and duplicate adapters,
host/guest boundaries, CPU scope and GPU/NPU separation. Linux RDNA3.5 APU memory
and V620 SR-IOV applicability fixtures reject RX 7900 XTX/gfx1100; they do not
apply system tuning. No device execution or real-model qualification is implied.

- Automatic CUDA allocation follows the pinned ComfyUI policy; explicit allocator environment settings and CLI choices take precedence. WSL ROCm retains its expandable-allocation safeguard.
- Ordinary background cutouts use native straight alpha to avoid darkening soft edges twice. Explicit cutout, matting and foreground-decontamination options keep their native behavior; existing transparency is retained unless removal is forced.
- Image-to-image preserves source proportions by default. Explicit API output sizes use uniform fitting and neutral padding; cropping requires `image_resize_mode: "crop"`. In Images, **From image → Size of the result** offers the same choices. Inpaint masks follow the same transform, with unpainted padding.
- Native image edits can repaint fine details and lighting. For small refinements, use **From image → Image to image & ControlNet** with a low **Strength**. Exact object counts and lettering remain model-dependent; matching a prompt in metadata does not establish visual accuracy. Standalone API upscaling retains uploaded PNG text, EXIF and ICC metadata, using ComfyUI's native alpha handling.
- **Settings → Hardware & Runtime → Images → Precision and speed (attention, compiler)** has precision, attention, upcasting and native compiler/graph choices. Auto follows ComfyUI. CLI choices take priority. Flash requires its package. CK is Comfy Kitchen attention. CPU ignores saved FP16/BF16 precision overrides.
- On CUDA or ROCm, choose **Sage** under **Attention implementation** and restart, or launch with `--use-sage-attention`. Online startup installs missing SageAttention and Triton wheels when dependency installation is enabled. Existing packages take priority. If setup or import fails, RF logs the reason and uses Auto for that launch.
- **Text encoder after encoding** (same tab, under **Memory (reserved VRAM, offloading, loading models)**) applies from the next image without a
  restart. Auto takes text encoders off the graphics card once the prompt is encoded
  when less than half of the card is free for the run, so sampling has the GPU to
  itself; the next prompt loads the encoder back. On Windows the AMD driver pages
  overflowing GPU memory into shared system memory instead of reporting
  out-of-memory, which made a 3840×2160 Ideogram 4.6 image take 513 s with 3 GB
  spilled; with the encoder offloaded it took 251.6 s with no spill, and 1024×1024
  images took 13.6–15.7 s including the reload (RX 7900 XTX). **Keep on
  GPU** leaves them there unless ComfyUI itself needs the room; **Offload after encoding** applies to
  every encoder.

WSL native ROCm Chat with LFM3 also passed. NVIDIA, Intel and native-Linux hardware
require separate qualification.

### Repeated and cancelled uploads

`/api/v1/media/upload` stores each upload with a unique ID under `cache/uploads/`
(`upload_folder`). Duplicate submissions create distinct bounded files under the
configured 64 MiB limit so Windows does not fail with `WinError 183`/`WinError 32`.

When a browser cancels an upload, the request ends without a log entry and the partial
file is removed. Both launchers install this through the `UploadGuard` middleware.
Stray `tmp…` files in `cache/uploads` are ordinary cache files and can be deleted.
