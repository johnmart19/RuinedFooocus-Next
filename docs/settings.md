# Settings and profiles

Choose a section on the left, or type in **Search settings...** to find a setting and open its
section. A change is saved as soon as you make it; there is no Save button. Settings that are
read at start-up take effect after a restart (see [When a choice applies](#when-a-choice-applies)).

Images and Chat hold the controls for the current task; Settings holds lasting preferences.
**Images → Main → Output format & defaults → Save current defaults** saves the current model, sampling
preset, size, image number, seed, styles, LoRAs, automatic negative prompt and output format for the next launch.

## Where to look

| Section               | Controls                                                                                                                                                                                                                       |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Appearance & Language | Theme, language, text scale                                                                                                                                                                                                    |
| Profiles & Storage    | Settings profiles and next-launch profile, model and output folders, archive folders, metadata comment                                                                                                                         |
| Hardware & Runtime    | Detected GPUs, Supported on this PC, Use CPU for everything, ComfyUI compute and memory, Local Chat runtime (llama.cpp), context and speed, reasoning defaults, Documents and RAG, Sculta mesh tools, native component updates |
| Connections & Keys    | Civitai API key, Hugging Face token, backend connection, downloads at once and speed limit, start-up port, offline start                                                                                                       |
| API & Security        | API, MCP, network access, sign-in, accounts, API keys, connections                                                                                                                                                             |
| Model Library         | Every model file, what it belongs to, and cleanup                                                                                                                                                                              |
| Maintenance           | Cache sizes and cleanup, PyTorch reinstall, unload all models                                                                                                                                                                  |

Model files are under **Models → Installed** and new ones under **Models → Download**.

Native advanced choices default to **Auto**. Unsupported choices are explained;
selecting a label does not prove the installed hardware supports that operation.

Setting **Image device** to CPU affects ComfyUI after a restart and leaves Chat
and background removal as they are. **Use CPU for everything** or the
`--cpu` launch option puts all three on the CPU. Neither
needs another PyTorch build.

**Hardware & Runtime** lists only the options that suit the detected GPUs and
the operating system (Windows, WSL or Linux). **Supported on this PC** shows every
option of each component with its state: _Installed_, _Available_ (supported here
but not installed yet) or _Not available_ with the reason, for example
"Needs an NVIDIA GPU" or "Native Linux only". Installed states come from package
metadata and saved install records; viewing the table never loads a model or
probes a device.

**Set as main** chooses the option RF uses; **Main** marks the current one. **Show unsupported options for other
GPUs/OS** adds the rest of the list.

| Group              | Choices (shown when the hardware supports them)                                                                                | Install                |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------ | ---------------------- |
| Image generation   | CUDA (NVIDIA), ROCm (AMD), XPU (Intel), OpenVINO (Intel), CPU                                                                  | **Install on restart** |
| Chat & prompt LLM  | llama.cpp: CPU, Vulkan, CUDA, ROCm (AMD), SYCL (Intel); xllamacpp: CPU, Vulkan, CUDA 12.8, CUDA 13.2, ROCm 7.2 (Linux and WSL) | **Install**            |
| Background removal | GPU or CPU                                                                                                                     |                        |

**Native Component Updates** (Hardware & Runtime) chooses which versions of ComfyUI,
ComfyUI-GGUF and llama.cpp RF runs: **Tested versions**, **Latest stable releases**
(default) or **Latest from GitHub**. Updates apply at the next online start; a version
that fails RF's checks is rolled back automatically. `--native-channel` overrides the
setting for one start. See [Native component updates](integrations/native-updates.md).

On WSL the GPUs are read from the Windows host, because WSL itself shows only a
virtual display adapter.

## Settings profiles

A profile is a complete set of settings and folders. **Profiles & Storage → Settings Profiles** lists them:

- Click a profile to switch to it now.
- **Use next** starts RF with that profile the next time; it is then marked **Next**. An explicit
  `--settings <name>` on a launcher takes priority.
- Type a **New profile name** and click **Create** to make a copy of the current settings and folders.
- The ✕ deletes a profile. The default profile and the one in use cannot be deleted.

**Connections & Keys → Default server port** sets the port for the next start; `--port` takes priority.

The writable root defaults to the clone directory. `RF_DATA_DIR` selects another
root; the default profile is `settings/settings.json`, named profiles are
`settings/<name>/settings.json`, and each profile has its own `paths.json`.
`settings/startup.json` records the optional next-launch selection. Legacy
relative model folders keep their old resolution rules. Unknown custom settings
are retained, and UTF-8 files with or without a byte-order mark are accepted.

Sizes you name in Images are kept in `image_sizes.json` beside
the current profile's `settings.json`, separately for each model family.
`settings/resolutions.json` sizes are read too. Choosing a size turns off
**Follow model recommended size**; tick it to follow the model again.

The [model folder guide](model-folders.md) lists the folders and what belongs in them.
**Profiles & Storage → Model & Output Folders** shows each folder and changes it; see
[Choosing folders](paths.md).

Settings and paths are saved as a recoverable pair: an undo journal is written
before either file changes. Failed or process-interrupted saves restore the exact prior
files before the next read, subject to successful recovery I/O. This is not a
guarantee against storage corruption or sudden power loss. A successful save publishes the new in-memory values
and notification only after disk commit. Do not delete a pending recovery journal.
Concurrent application processes writing the same profile are unsupported; use
separate profiles for separate servers.

## When a choice applies

- Text scale, language and theme apply at once and are remembered in that browser; the theme is
  also kept in the profile. See [Themes](themes.md).
- Start-up options, the image device and most ComfyUI compute options need a
  restart. **Text encoder after
  encoding** is the exception: it applies from the next image.
- **Advanced llama.cpp options** (Hardware & Runtime) set flash attention, KV cache
  precision, memory mapping and extra command-line arguments; Auto suits most PCs.
- **Metadata comment** (Profiles & Storage) is saved in every image's metadata.
- Local Chat runtime changes apply the next time a Chat model loads.
- Repair, package replacement and cache cleanup are explicit maintenance actions,
  never a hidden consequence of changing a normal UI checkbox.

Explicit CLI choices override saved values; documented environment overrides such
as `TORCH_PLATFORM`, `LLAMA_SERVER` and `RF_OFFLINE` retain their authority (precedence:
explicit CLI flags > `TORCH_PLATFORM` / `LLAMA_SERVER` > saved profile > automatic
selection). **Use CPU for everything** forces CPU for image generation after a
restart and for Chat and background removal on their next load, while keeping your
individual component backend selections intact so turning it off restores them.
Switching to a different GPU PyTorch build (`cuda` or `rocm`) only installs on an
online restart after clicking **Install on restart**. Native **Auto** follows
the pinned ComfyUI policy. **Detected GPUs & Accelerators** shows the PyTorch build in use, and
**Raw hardware diagnostics** at the end of the page holds the remaining details.
Active runtime information distinguishes requested
profile values, CLI overrides and initialized state. Effective CPU operation
suppresses saved FP16/BF16 overrides; explicit precision flags remain explicit.
Zero and false are real values, not missing preferences. A blank optional numeric
override means automatic only where the control says so.

Native Chat **Auto** prefers usable cached vendor GPU builds, then Vulkan on
Windows and Linux. Its choice is independent of the image PyTorch build. WSL needs a
guest Vulkan driver. Explicit Chat CPU selection disables weight, KV, operation
and projector offload even when a tracked GPU wheel is already cached. Changing
an imported xllamacpp backend requires a restart. Offline loads validate the
selected backend and interpreter identity; package presence alone is insufficient.
When Auto finds no usable GPU it warns in the terminal and uses CPU. xllamacpp
checks its actual devices before loading a model, and backend replacement after
import requires a restart.

Package installation resolves the pinned ComfyUI base, the matching Torch
companions and RF additions together before replacing packages. An incompatible
Python ABI, missing wheel, unsupported driver or dependency conflict stops the
change. Existing reinstall requests remain pending after a failed plan. Package
acquisition/staging failures preserve the current environment; a failure during
in-place pip application requires restart and repair rather than a promised
automatic rollback.

Set Chat's context under **Context and speed → Context window**; **Auto** picks the largest that fits
the GPU. Chat's own **Sampling → Max tokens** limits a reply.

**Hardware & Runtime → Local Chat Runtime (llama.cpp) → Enable MoE CPU cache sharing** starts
enabled. **MoE CPU cache share (0-1)** beside it is the fraction, 0.5 at first. Changes apply when Chat
loads its model again. **Refresh chat runtime** reads the current state into **Chat model
diagnostics** without loading a model. Explicit native
arguments or environment values take precedence.
The managed llama.cpp runtime supports this option. xllamacpp keeps the
preference saved but inactive. See the
[MoE cache contract](integrations/llama-moe-cache.md) for supported conditions.

## Reasoning preferences

**Hardware & Runtime → Reasoning defaults** sets the mode (Auto, Off, On) and the effort (Auto, Low, Medium, High)
for Chat, and separately for prompt rewriting. **Auto** leaves the choice to the model's template.
Chat's **Sampling → Reasoning** sets the effort for the conversation.
See [assistants and reasoning](chat-assistants.md) for exact support limits.

## Backend connection

**Connections & Keys → Backend Connection & API** connects the app to an RF backend on another PC: enter its
**Backend URL** and **Session / API Token** and click **Connect**. **Open Console Logs** shows what the backend prints.

The local API and MCP are under [API & Security](#api--security), which lists their addresses with copy buttons. The
API's reference is at `/api/docs` and its schema at `/api/openapi.json`; [API, MCP and Chat tools](api-and-mcp.md)
has examples.

## Cache storage

**Settings → Maintenance → Cache Storage & Actions** lists what can be cleared, with its size;
**Refresh cache sizes** reads the sizes again.

**Clear** beside a line resets, for example, the model hash records, the Gallery index,
the Gallery thumbnails or the start-up verification. Hashes are made again from the local files. After
clearing the Gallery index, use **Refresh** in Gallery; images
and their saved settings remain in their files. Index files can keep their disk
space until SQLite reuses it. Clearing the start-up verification does not install packages.
**Clean temporary caches** clears temporary uploads and thumbnails in one go.

**Gallery thumbnails** are made again when you browse Gallery. The app prunes recognized
thumbnail copies toward 256 MiB and 2,048 files, with cleanup deferred while a copy
is in use. Clearing this category preserves original images and metadata.

It can also clear, as whole folders:

| Category                            | What                                                            | Comes back                         |
| ----------------------------------- | --------------------------------------------------------------- | ---------------------------------- |
| Temporary files                     | `tmp`, `conversions`, `comfy-output`, `3d-posters`              | made again when needed             |
| GPU kernel caches                   | `gpu-kernels` (MIOpen, Triton, Inductor, CUDA)                  | rebuilt; the next runs slower once |
| Download chunk cache                | `downloads/hf-xet`                                              | not needed by installed models     |
| Caption models (Hugging Face cache) | `huggingface-hub`, `torch-hub` (Florence-2, BLIP, anime tagger) | downloaded again when next used    |
| Model catalogue lists               | `popular/popular-models`                                        | fetched again when browsing online |

Temporary files, kernel caches and caption models are refused while a job runs or
waits. RF keeps these caches in its own `cache` folder: at start-up it points
`HF_XET_CACHE`, `HF_HUB_CACHE`, `TORCH_HOME`, the MIOpen/Triton/Inductor/CUDA
kernel caches and `TMP`/`TEMP` there (a variable you set yourself is kept; the
Hugging Face login in `HF_HOME` stays where it is), and removes day-old temp files.
Because `tmp` is also the temp folder of the programs RF starts (pip, llama.cpp,
audio.cpp), clearing it keeps files written in the last 10 minutes and files a
running program has open; those count as kept, not as errors.

**Logs** clears only the `*.log` files RF's helpers write, all under `cache`:
`audio.cpp/server.log` (it moves to `server.log.1` past 20 MB, so at most two are
kept), `llama.cpp/server-<port>.log` (a week of them is kept automatically) and
Hugging Face's download logs in `downloads/hf-xet/logs`. A log still being written
is kept. The Maintenance page reads the sizes when you open it.
Step previews and batch preview grids are written to `cache/native-image-previews`,
not to outputs.

Active or queued entries are skipped. Legacy hash records, artwork, uploaded
inputs, Chat sources, resumable downloads, Inbox state, installed runtimes,
models, outputs and profiles are retained.

## Offline and access

**Connections & Keys → Startup & Server Defaults** holds three start-up choices:

- **Start in offline mode**: no network at start-up, like `--offline`.
- **Skip startup dependency checks**: no package installation, like
  `--skip-dependency-install`. Repair requests stay pending meanwhile.
- **Automatically update RuinedFooocus**: updates RF from Git at start-up, in a
  source checkout. Off by default; offline start-up takes priority.

## API & Security

**Settings → API & Security** decides who can reach RF:

- **Server & network:** turn on the OpenAI-compatible API (`/v1`), the MCP server
  (`/mcp`, needs the API) and **Allow other devices on your network**, and set the
  port. These apply after a restart; the page offers **Restart backend** in the
  desktop app and lists the addresses to use, with copy buttons.
- **Tools:** one table of every action RF offers and where: Chat's model, MCP
  clients and the API, by the name each uses (for example Chat's `inspect_image`
  is MCP's `review_image` and `POST /v1/images/review`). Video, 3D and audio tools
  appear once a model for them is installed. [API, MCP and Chat tools](api-and-mcp.md)
  describes each for agents and programs.
- **Sign-in:** **Ask for sign-in in the browser** makes every browser sign in with
  an account. After five wrong passwords for one name from one address (twenty
  for any names), that address waits five minutes. Browser sign-ins end after a
  week unused or a month. **Also lock this desktop app at start** asks the desktop window for
  an owner password each time it opens. Both need an owner account. Network access
  is refused at start until sign-in is on, unless `--auth`/`RF_UI_AUTH` is given.
- **Accounts:** owners can use everything; guests get only the Images workspace,
  where they pick any installed model, LoRA or embedding and generate (no Gallery,
  Models page, Chat or Settings, and no file paths). The server holds guests to the
  same: they make images only, open only the files they uploaded or generated
  (never your outputs, uploads or Gallery), and see only their own jobs. Change passwords, switch roles, block or delete
  accounts; blocking or changing an account signs its browsers out. The last owner
  can't be removed while sign-in is on. Passwords are stored as PBKDF2 hashes.
- **API keys:** each key is shown once and kept only as a hash. Without a key,
  only this computer can use the API and MCP; once any key exists, every client
  must send `Authorization: Bearer <key>`. Deleting the last key closes them to
  other computers again at once. Each key lists
  when, from where and how often it was used.
- **Active connections:** **Connected now** lists every open live connection
  (desktop app, signed-in browsers) and drops it as soon as it disconnects.
  **Recent requests** lists everything that used RF in the last 15 minutes,
  including API and MCP clients, with request counts. Signed-in browsers have
  **Sign out**, and network clients **Block address**.
- **Blocked addresses:** every request and live connection from a blocked IP is
  refused (403) and its sign-ins end at once; this computer can't be blocked.

Network access saved here only starts when it is safe: sign-in must be on with an
owner account, and with the API on, an API key must exist. Otherwise RF starts
for this PC only and says why in the console. `--listen` on the command line is
refused with the same message instead. Windows may ask to allow RF through its
firewall the first time another device connects. Each API or MCP request counts
once in a key's use count.

Accounts, keys and blocked addresses are kept in the profile's `access.json`,
beside `settings.json`, and are never exported with a profile.

## Civitai API key and Hugging Face token

Some Civitai files are given only to signed-in accounts. Paste a Civitai API key
under **Connections & Keys → Civitai API key** to download them. The key is saved in
the current profile's `secrets.json`, is never shown again in the UI or returned by
the API, and is sent only to `civitai.com`. Files marked _needs login_ are checked
again after you save a key. Early Access files still need to be unlocked on Civitai.

Gated Hugging Face models (such as FLUX.2 Klein 9B) require a Hugging Face token
after you accept the model licence on `huggingface.co`. Paste the token under
**Connections & Keys → Hugging Face token**; it is stored in the profile's
`secrets.json`, never returned by the API, and sent only to `huggingface.co`.

## Repairing a failed install

If the desktop app shows **Backend failed to start** after a package install,
**Repair and restart** reinstalls every package and starts the backend again (the
same as `launch.py --repair`); it takes several minutes. Problems reported by
`pip check` for packages RF does not install (left over from older versions or
added by hand) are listed in the log but do not stop startup.

A crash or power cut during an install can leave package files zero-filled or cut
short. Repair first checks every installed package's files against the hashes pip
recorded, removes damaged packages and half-removed `~` folders, and reinstalls them
at their own version. If such damage stops startup before the backend can run, RF
does this once on its own and restarts (a full repair only when a package could not be
reinstalled directly); this takes a few minutes.

See [runtime support](runtime-and-troubleshooting.md) for platform-specific flags
and [development](development.md) for private-profile validation.

## Launch options

Most choices are in Settings. These work for one start, on `RuinedFooocus.bat`, `./RuinedFooocus.sh` or `launch.py`.

| Option                                                 | What it does                                                                            |
| ------------------------------------------------------ | --------------------------------------------------------------------------------------- |
| `--settings NAME`                                      | Start with this settings profile                                                        |
| `--language CODE`                                      | Language of the backend's messages                                                      |
| `--port N`, `--nobrowser`                              | Another port (default 7860); do not open a browser tab                                  |
| `--listen`, `--auth user/password`                     | Open the interface to your network. Needs a login: `--auth` or an account               |
| `--guest`                                              | Generation only: no Gallery, Settings, Chat or owner API                                |
| `--api`, `--api-key KEY`                               | OpenAI-compatible API. The key is required beyond this computer; `RF_API_KEY` works too |
| `--mcp`                                                | MCP server at `/mcp`; needs `--api` and uses its keys                                   |
| `--offline`                                            | No updates or downloads                                                                 |
| `--skip-dependency-install`                            | Use the installed packages as they are                                                  |
| `--repair`                                             | Reinstall every package and runtime                                                     |
| `--cpu`                                                | CPU for everything                                                                      |
| `--rocm10`                                             | Install or repair ROCm 10 for an AMD card                                               |
| `--cuda-nightly`                                       | CUDA nightly builds for an NVIDIA card                                                  |
| `--legacy`                                             | CUDA 12.6 or 12.4 for older NVIDIA cards                                                |
| `--native-channel pinned`, `stable` or `latest`        | Versions of ComfyUI and ComfyUI-GGUF for this start                                     |
| `--cuda-device N`, `--default-device N`                | Use only this graphics card, or prefer it                                               |
| `--oneapi-device-selector`                             | Choose the Intel device                                                                 |
| `--preview-method`                                     | Decoder for the live preview                                                            |
| `--clean-cache`                                        | Clear the old cache first                                                               |
| `--backend-only`, `--session-token`, `--frontend-dist` | For the desktop app and other front ends                                                |

ComfyUI's own memory options also work, such as `--lowvram`, `--novram`, `--fp32-vae` and `--cpu-vae`. Public tunnels
(`--share`) are not supported.
