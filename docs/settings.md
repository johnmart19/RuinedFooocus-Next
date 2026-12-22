# Settings and profiles

Settings keeps its search, navigation, fields and save actions together at a
readable width on large displays, while using the available width on phones.
Search lists matching fields and actions. Choose a result to open its category
and collapsed groups, scroll to it and focus the exact control. Search and
navigation keep the edited form; they do not save it or run an install/maintenance
action. Cache, hash, Library index and size searches include Maintenance.

Create and Chat contain controls for the current task. Settings stores persistent
preferences. **Create → Save current defaults** saves the current model, prompt,
styles, LoRAs, sampling and size; it does not save uploads or a generated image.
Clear an active PNG preset before saving those defaults.

## Where to look

| Section               | Controls and scope                                                                                                                                                                                              |
| --------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Appearance & Language | Theme and colour palette, UI language, text scale                                                                                                                                                               |
| Profiles & Storage    | Settings profiles and next-launch profile, model and output folders                                                                                                                                             |
| Hardware & Runtime    | Detected GPUs, Supported on this PC, Use CPU for everything, ComfyUI compute and VRAM (preload, precision, attention, reserve), Local Chat runtime (llama.cpp, MoE CPU share), native component update channels |
| Connections & Keys    | Backend connection, startup port, offline mode, API access, Civitai API key, Hugging Face token                                                                                                                 |
| Maintenance           | Cache sizes and cleanup, PyTorch reinstall, unload all models                                                                                                                                                   |

Installed checkpoints, components and LoRAs/embeddings are under **Models → Installed**;
the catalogue and download status under **Models → Download**; every ComfyUI task with
the models that can do it under **Models → By task**.

Native advanced choices default to **Auto**. Unsupported choices are explained;
selecting a label does not prove the installed hardware supports that operation.

Choosing **Image backend → CPU** affects ComfyUI after a restart and keeps Chat
and background-removal choices independent. **Use CPU for everything** or the
explicit `--cpu` launch option forces all three components onto CPU. Neither
choice requires replacing an installed CUDA or ROCm PyTorch build to run on CPU.

**Hardware & Runtime** lists only the options that suit the detected GPUs and
the operating system (Windows, WSL or Linux). **Supported on this PC** shows every
option of each component with its state: _Installed_, _Available_ (supported here
but not installed yet) or _Not available_ with the reason, for example
"Needs an NVIDIA GPU" or "Native Linux only". Installed states come from package
metadata and saved install records; viewing the table never loads a model or
probes a device.

Install actions refresh this table automatically.

| Component         | Choices (shown when the hardware supports them)             | Install                            |
| ----------------- | ----------------------------------------------------------- | ---------------------------------- |
| ComfyUI (PyTorch) | CUDA (NVIDIA), ROCm (AMD), XPU (Intel), CPU                 | **Install / switch on next start** |
| llama.cpp         | CPU, Vulkan, CUDA, ROCm (AMD), SYCL (Intel)                 | **Install now**                    |
| xllamacpp         | CPU, Vulkan, CUDA 12.8, CUDA 13.2, ROCm 7.2 (Linux and WSL) | **Install xllamacpp now**          |

**Native component updates** (Hardware & backends) chooses which versions of ComfyUI,
ComfyUI-GGUF and llama.cpp RF runs: **Tested versions**, **Latest stable releases**
(default) or **Latest from GitHub**. Updates apply at the next online start; a version
that fails RF's checks is rolled back automatically. `--native-channel` overrides the
setting for one start. You can still check for and install a llama.cpp update
manually. See [Native component updates](integrations/native-updates.md).

On WSL the GPUs are read from the Windows host, because WSL itself shows only a
virtual display adapter.

## Save and select a profile

**Save** writes the current profile. **Save as profile** writes a named copy of
the edited form. **Use next launch** selects an already saved profile. An explicit
`--settings <name>` on a launcher remains authoritative. The save status identifies
the running profile separately from the saved one; saving does not replace a
running worker's model or restart the application.

The profile summary separates **Running profile**, **Save target** and
**Next launch**, with an **Unsaved changes** indicator. Profile status and actions
follow the Settings categories in normal page flow. Scroll to the end of Settings
to save; the action bar does not cover the form. Each browser keeps its own Save target: another
browser's **Save as profile** does not redirect this browser's **Save**. A successful
save records the submitted form, so edits made while saving remain dirty. A failed
save leaves the form and dirty indicator intact. Draft comparison stays in browser
memory and is not copied to browser storage. Reloading the page loads saved values.
The **Profile name** field is the proposed **Save as profile** or **Use next launch**
name; typing it alone does not change **Save target**.
Settings keeps a server-held base for that session and merges the latest saved pair
from its own profile. Unknown settings and path keys survive; an unrelated profile
saved by another browser is not used as its source.

Set **Default listen port** to 0 for automatic selection. Explicit `--port` remains
authoritative; 0 is saved as unset, never as port zero.

The writable root defaults to the clone directory. `RF_DATA_DIR` selects another
root; the default profile is `settings/settings.json`, named profiles are
`settings/<name>/settings.json`, and each profile has its own `paths.json`.
`settings/startup.json` records the optional next-launch selection. Legacy
relative model folders keep their old resolution rules. Unknown custom settings
are retained, and UTF-8 files with or without a byte-order mark are accepted.

Named sizes saved in Create use `image_sizes.json` beside
the current profile's `settings.json`, with separate entries for each model family.
They are user choices, outside the bundled recommendation resources. Legacy
`settings/resolutions.json` sizes remain readable; an existing profile's numeric
size and `resolution_auto` intent survive refresh. Choosing Custom or a size
disables automatic following. **Use model recommended size** explicitly restores
it. Fresh profiles follow applicable publisher dimensions, then the documented
family recipe; unknown models show an identified generic fallback. Size recipes
and benchmark/hardware qualification are separate facts.

The [model folder guide](model-folders.md) lists canonical names and legacy
aliases. Diffusion model folders extends image-model discovery beyond Checkpoint
folders; Text encoder folders keeps the `path_clip` profile key. New profiles use
`models/text_encoders`, while existing `models/clip` values keep their priority.

In **Profiles & Storage → Paths**, **Select folder** opens an in-page browser for
the server's filesystem. Use **Open path**, **Parent folder** or **Open subfolder**,
then **Use folder** to update the draft. Multiple-folder controls also offer
**Add folder**, **Remove folder**, **Move up** and **Move down** to set discovery
priority. **Advanced path** allows direct entry. **Open host dialog** opens a
desktop chooser when a local owner session and the host desktop support it;
otherwise use the in-page browser. A remote browser chooses folders on the app's
host, and WSL paths use the Linux server namespace. Folder browsing requires
owner access. Selecting a folder does not move files; Save and restart apply
the changed paths.

Settings and paths are committed as a recoverable pair: an undo journal is written
before either file changes. Failed or process-interrupted saves restore the exact prior
files before the next read, subject to successful recovery I/O. This is not a
guarantee against storage corruption or sudden power loss. A successful save publishes the new in-memory values
and notification only after disk commit. Do not delete a pending recovery journal.
Concurrent application processes writing the same profile are unsupported; use
separate profiles for separate servers.

## When a choice applies

- Text size, the browser language selection and an available theme apply in that browser immediately.
  Text size's Reset to default value restores 100% immediately and remembers it in that browser.
  Save stores the selected theme in the profile for later launches. See [Themes](themes.md).
- The local metadata preference applies after saving, while explicit offline
  startup still wins.
- Startup defaults, paths, image device and native compute options need a
  restart. Saving does not mutate an initialized backend. **Text encoder after
  encoding** is the exception: it applies from the next image.
- **Advanced llama.cpp options** (Hardware & Runtime) set flash attention, KV cache
  precision, memory mapping and extra command-line arguments; Auto suits most PCs.
- **Metadata comment** (Profiles & Storage) is saved in every image's metadata.
- Local Chat runtime/model changes apply on the next appropriate model load;
  active conversations are not silently replaced by browsing settings.
- Repair, package replacement and cache cleanup are explicit maintenance actions,
  never a hidden consequence of changing a normal UI checkbox.

Explicit CLI choices override saved values; documented environment overrides such
as `TORCH_PLATFORM`, `LLAMA_SERVER` and `RF_OFFLINE` retain their authority (precedence:
explicit CLI flags > `TORCH_PLATFORM` / `LLAMA_SERVER` > saved profile > automatic
selection). **Use CPU for everything** forces CPU for image generation after a
restart and for Chat and background removal on their next load, while keeping your
individual component backend selections intact so turning it off restores them.
Switching to a different GPU PyTorch build (`cuda` or `rocm`) only installs on an
online restart after clicking **Install / switch on next start**. Native **Auto** follows
the pinned ComfyUI policy. The ComfyUI Compute & VRAM group in Hardware & Runtime shows the active image
backend, device and PyTorch build above its editable preferences. **Runtime
diagnostics** holds the remaining build details and requested policies separately;
saved form changes do not rewrite these initialized-state facts.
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

Chat context and output limits can be cleared to use the verified model defaults.
Saving and reopening the page preserves blanks, explicit `0` context and `-1`
output limits; new requests use the saved values. Existing loaded contexts are
not resized while a request is running.

**Hardware & Runtime → Local Chat Runtime (llama.cpp) → Enable MoE CPU cache sharing** sits
beside Chat GPU layers. It starts enabled; **MoE cache share options** contains
the numeric fraction from 0 to 1, initially 0.5. This default is RF policy.
The status separates the form, saved profile and initialized Chat runtime.
Save to keep changes, then reload Chat; **Refresh MoE status** reads existing
runtime state without loading a model or probing a device. Explicit native
arguments or environment values take precedence over the RF preference.
The managed llama.cpp runtime supports this option. xllamacpp keeps the
preference saved but inactive. See the
[MoE cache contract](integrations/llama-moe-cache.md) for supported conditions.

## Reasoning preferences

Chat's **Sampling** panel sets the reasoning effort for the conversation (Auto by
default). Saved Chat and prompt-rewrite reasoning defaults are kept in the profile
and used by the backend, but Settings does not show controls for them yet.

**Keep saved rewrite behavior** retains earlier profiles' model-specific policy
and **Saved rewrite effort**. Selecting Auto explicitly adopts the initialized
template's default. Saving another setting does not migrate the legacy policy.
Chat's **Use saved preference** follows those defaults on the next request.
Choosing **Auto** explicitly uses the initialized template default instead.
Conversation overrides stay local to that browser and do not rewrite the saved
profile or another conversation.
See [assistants and reasoning](chat-assistants.md) for exact support limits.

## Local API workspace

**Settings → Connections & Keys** shows whether the owner API is mounted for the
current launch, its local base URL, and whether requests require a bearer key.
It lists the public Chat and image model IDs and shows the model selected by
each default alias alongside any initialized runtime model. An initialized
image model can be offloaded. Use **Refresh connections** after changing model
selection or loading a model. The same view shows whether MCP is running and
provides a copyable Streamable HTTP endpoint when it is enabled.

Open the API reference or OpenAPI schema for endpoint details. The copyable
Python examples use the standard library and cover Chat streaming, image
generation and masked editing. Substitute a listed model ID if the default
alias is unavailable. Bearer examples show `YOUR_API_KEY` for local replacement.
API and MCP startup choices remain under **Advanced local connections**.

## Cache storage

Open **Settings → Maintenance → Cache storage** and choose **Refresh cache sizes**.
The panel identifies the configured model/Library cache and, when different, the
uploads/runtime cache. Sizes are bounded snapshots taken on request.

**Clear selected cache** can reset local model hash records, the Library index,
Gallery thumbnails or startup environment verification. Hashes regenerate from local files. After
clearing the Library index, use **Refresh images** in Library; original images
and saved metadata remain in their files. Index files can retain allocated disk
space until SQLite reuses it. Startup verification runs under the usual startup
and offline policy; clearing its marker does not install packages.

**Library thumbnails** regenerate when browsing Gallery. The app prunes recognized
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

Automatic application source updates are off by default. Enable **Automatically
update RuinedFooocus** in **Profiles & Storage → Startup preferences**, save the
profile, and restart to apply the preference. It stays enabled for that profile
until you turn it off. Offline startup takes priority.

**Use installed packages** and `--skip-dependency-install` skip dependency
installation. `--offline` also disables network startup work. Existing repair
requests stay pending when installation is disabled.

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
  (never your outputs, uploads or Library), and see only their own jobs. Change passwords, switch roles, block or delete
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
