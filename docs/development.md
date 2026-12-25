# Development and validation

Start from the actual checkout, branch and existing edits. Preserve other work,
original models, outputs and user data. Use the checkout's virtual environment
and the backend pins in `ruinedfooocus/app/bootstrap.py`.

The [architecture map](architecture.md) locates each feature's UI, service and
native integration. Keep feature code beside its UI and data contracts. Shared
code belongs in `core` only when it has real cross-feature callers. ComfyUI owns
native loading, sampling, LoRA application, upscaling and memory management;
application adapters add request identity, cancellation, metadata and recovery.
Similar names are not evidence that an adapter can be deleted.

The [tool index](../tools/README.md) records each maintained CLI/helper and its
consumer, dependencies, side effects and checks. [Tool contracts](integrations/tools.md)
cover API examples, safe read-only audits and explicit inference tools.

## Focused CPU checks

Use the active checkout interpreter (Windows: `venv\Scripts\python.exe`; Linux:
`venv/bin/python`) for these commands:

```sh
python tools/check_cpu.py
python tools/check_cpu.py test_server_api.py
```

To check a change without running the whole suite (about 740 tests, under two minutes
on a desktop CPU), select the tests it can affect:

```sh
python tools/check_cpu.py # all smoke tests
python tools/check_cpu.py test_<feature>.py # one file
```

The runner hides every GPU before torch loads and fails any test that initializes
one, discovers `tests/` with the given file names (all `test_*.py` without
arguments) and gives each invocation private writable data (`RF_DATA_DIR`), Hugging
Face offline mode and RF's own `--offline` flag, so background refreshes stay off
the network; a test that needs online behaviour patches `state.models.offline` and
mocks the external call. It does not install dependencies, start the app or run
image generation. A test can still have its own side effects: inspect newly
selected suites and mock external work.

Use changed-feature tests plus direct callers. Record source revision or changed
file hashes, dependency versions, command, test count and failures. Reuse earlier
proof only when its relevant sources and dependencies still match. CPU mocks do
not certify model semantics, GPU stability, or rendered browser behavior.

Many fixtures restore `sys.modules` with `patch.dict`, which also removes any
module first imported while the patch was active. Import a module a test patches
(for example `utility_device`) at the top of the test file, not inside a test:
otherwise a later test patches the dropped copy while the code under test loads
a fresh one. In new tests prefer a `stand_in_module` helper (as in
`tests/test_template_options.py`) over `patch.dict(sys.modules, ...)`.

### Startup and first jobs

The interface initializes the native memory configuration and model folders before
accepting work. The worker imports the pipeline selected by the first job in that
service. An explicit image preload only reads the model's files into free RAM, in the
background (`app/warm_start.py`). Keep model
and pipeline loading in the owning service so opening the UI or using Chat alone avoids
unrelated work.

Measure process start to the local URL in fresh processes with the same settings
and flags, then measure browser readiness separately. An offline CPU run through
`entry_with_update.py` isolates interface startup from source updates, package
installation and GPU initialization. Use Python's `-X importtime` on a separate
run to attribute import cost.

## Documentation is part of a feature

Each worker updates the guide owned by its feature, or records why the existing
guide remains accurate. Do this alongside code and focused checks, not as an
unowned final cleanup. Link technical backend contracts from
[integrations](integrations/README.md); user actions belong in the user/settings
guides and source ownership in architecture. Avoid duplicating the same status
in a guide, plan, agent instructions and checkpoint.

A useful feature handoff documents:

- UI entry point, source owner, request/data flow and exact native API used.
- Persisted versus requested versus initialized state, apply/restart timing,
  cancellation, concurrency ownership, recovery and compatibility migration.
- Supported OS/device/Python/package closure, optional acquisition, offline and
  explicit CPU behavior. Separate source support from hardware qualification.
- Primary upstream source/release or API version, access date, relevant
  Context7 library ID when used, and the decision to reuse, adapt or defer it.
- Reproducible focused commands and evidence locations, including source/model/
  artifact identities and what is still unverified. No secrets or huge logs.

Summarize the APIs used rather than copying upstream documentation. Validate
Context7 examples against the installed/pinned version. A missing library topic
justifies a narrow lookup; it does not require each worker to repeat the whole
research pass. Keep developer implementation details out of ordinary UI help.
If behavior is only planned, label it as planned. Do not document it as shipped.

Record owner-confirmed non-blocking follow-ups in the issues index
using its bounded template. Keep one source-bound topic per card, with evidence,
impact, owner, next finite action and acceptance. Active acceptance failures remain
current work; an issue card does not close their gate or authorize continued research.

## Commits

Keep each commit to one feature and end it with the single trailer
`Assisted-by: LLM (Coding - <model name>)`. Before pushing run
`venv\Scripts\python.exe tools\check_cpu.py`, `tools\check_translations.py`,
`tools\format_code.py --check`, and in `frontend\` `npm.cmd run lint` and
`npm.cmd run build`. Push to the `tauri` branch; never force-push.

Turn on the pre-commit hook once per checkout:
`venv\Scripts\python.exe tools\format_code.py --install-hook`. Before each commit it
runs Ruff (format and lint) and Prettier on the staged files, and the translation check
when UI or translation files are staged, and blocks the commit on a failure: the same
checks the `Lint` workflow runs after the push. `tools\format_code.py --staged` runs
it by hand. New files are checked once staged, so `git add` before formatting.

## Testing on the GPU

Run a private backend with its own settings profile and drive it with an
automated or embedded browser, never the user's own browser session:

```powershell
venv\Scripts\python.exe launch.py --backend-only --nobrowser --skip-dependency-install --settings <your-profile> --port 7884
```

Ask before downloads over a few GB and long GPU runs. A run should not spill VRAM
into system RAM: when a step is slow, check `\GPU Adapter Memory(*)\Shared Usage`
(note that on Windows WDDM this counter also includes pinned host RAM `HostBuffer`
allocations for intentionally offloaded weights, so compare against pinned memory or
the DXCore budget to isolate real driver paging).
Delete your own profile folder afterwards and stop only the processes you started.

## Dependency updates

Dependabot proposes Python and formatter updates per supported Python version.
See [dependency updates](integrations/dependency-updates.md) for the tracks, groups
and how to validate a proposal.

The `Audit` GitHub workflow checks the pinned dependencies for known
vulnerabilities, weekly and whenever a pin or lock file changes: `pip-audit` on
`requirements_versions.txt` and `requirements_api_versions.txt`, and `npm audit` on
the frontend and `tools/format` lock files. Locally, `pip-audit --path
venv/Lib/site-packages` audits the installed environment instead. Torch and ROCm
wheels come from vendor indexes it cannot look up, and `pip/modules.txt` holds
version ranges, so neither is audited.

## Deeper checks

These are not part of CI, because their findings need reading: most are not bugs.
Run them after a large change or while cleaning up.

- **Pyright** (`node tools/format/node_modules/pyright/index.js`, configured in
  `pyproject.toml`). In basic mode it reports about 1200 errors, nearly all from
  untyped dicts and optional values. Read the rare kinds: `reportCallIssue` with
  "Argument missing" or "Expected N positional arguments", `reportUnboundVariable`,
  `reportRedeclaration` and attribute errors on RF's own classes.
- **Vulture** (`pip install vulture`, then `vulture ruinedfooocus tools --exclude
"ruinedfooocus/backends/vendor,*/one_button/*,*/.venv/*" --min-confidence 60`) for
  unused code. FastAPI routes, Pydantic validators, ComfyUI node overrides and
  callback parameters are used indirectly and show up as false positives.
- **Knip** (`npx knip` in `frontend/`) for unused frontend files, exports and
  dependencies.
- **oxlint's wider categories** (`npx oxlint src -D correctness -D suspicious -D
perf` in `frontend/`). `react-in-jsx-scope` does not apply to React 19's JSX.

## Formatting and browser checks

Formatting tools are isolated in `tools/format`; do not reinstall the application
to format a source file. Use a supported Node LTS, version 22 or newer, with npm 9
or newer for the v3 lockfile. This Node floor also covers the native JavaScript
fixtures using `structuredClone`, `Array.at` and `node:buffer`'s `File`.
Create the dedicated formatter environment once (Windows):

```powershell
venv/Scripts/python.exe -m venv tools/format/.venv
tools/format/.venv/Scripts/python.exe -m pip install -r tools/format/requirements.txt
npm ci --prefix tools/format --ignore-scripts
tools/format/.venv/Scripts/python.exe tools/format_code.py --check
```

On Linux/WSL, use `venv/bin/python` and `tools/format/.venv/bin/python` for the
corresponding interpreters. Ruff's install pin must satisfy the `pyproject.toml`
required version (a floor); regenerate the npm lockfile after changing Prettier's exact
pin. Vendored sources, model data, user files, Tauri's generated schemas and the
draco decoder are excluded from formatting (`.prettierignore`).
The `Lint` GitHub workflow runs `tools/format_code.py --check` (Ruff and Prettier,
from those same pins) on pushes to `main` and `tauri` and on pull requests that
change Python, Markdown, JSON, JavaScript, CSS, HTML or YAML files. It runs no CPU
tests, so run the focused `check_cpu.py` tests locally before pushing.

## Frontend & Tauri desktop checks

The desktop frontend lives in `frontend/` (React 19, TypeScript, Vite, Tailwind CSS v4) with the Tauri v2 Rust shell in `frontend/src-tauri/`.

```powershell
cd frontend
npm.cmd run lint
npm.cmd test
npm.cmd run typecheck
npm.cmd run build
cd src-tauri
cargo check
cargo build
```

When launching the backend standalone for headless, LAN, or browser verification, pass `--backend-only`:

```powershell
venv\Scripts\python.exe launch.py --cpu --offline --skip-dependency-install --backend-only --port 7860
```

Models artwork polling runs on demand and in the Download view (`ModelsPage.tsx`);
tab changes in the React app unmount inactive views cleanly. Downloads stream progress
over `/api/v1/ws` into Zustand (`useAppStore.ts`). See [desktop app status](tauri-migration.md).

Check Markdown links and the documented UI routes after label changes.

Run browser acceptance on a separate CPU/offline profile (`--settings _verify_ui_profile`)
with automatic model preload disabled, then remove the temporary profile folder afterward.
Do not reuse a user's active session or overwrite their profile. Check Create, Editor,
Gallery, Models, Chat and Settings at desktop and mobile sizes, custom `RfSelect` popups,
keyboard navigation and draft preservation. Never click Generate for a navigation-only check.

## Building the desktop app locally

`build_desktop.bat` (Windows) or `./build_desktop.sh` (Linux) builds what a release
ships into `dist/`: on Windows the MSI and setup.exe (carrying RF and its own Python)
and the portable zip with `RuinedFooocus.exe`; on Linux the `.deb`, `.rpm` and
AppImage; plus a `SHA256SUMS` file. Both run `tools/build_desktop.py` (options:
`--out`, `--no-portable`), the same steps as the release workflow. They need Node.js
22+, Rust (stable) and Git; on Windows also the Visual Studio C++ Build Tools
("Desktop development with C++", for Rust's MSVC linker and the Windows SDK), which
the script checks with `vswhere`; on Linux Tauri's libraries (`libwebkit2gtk-4.1-dev
libappindicator3-dev librsvg2-dev patchelf libxdo-dev libssl-dev build-essential
file`). The app files come from the current commit, so commit before building.

## Releases

A release is a `DD.MM.YYYY` tag on the branch being released, with its notes in
`update_log.md` and the version in `version.py` (the desktop app's own semver is
in `frontend/package.json`, `src-tauri/Cargo.toml` and `tauri.conf.json`). Create
the release with its notes (`gh release create <tag> --target <branch>`); the tag
starts `.github/workflows/desktop-release.yml`, which builds `RuinedFooocus.exe`,
the MSI and NSIS installers, the portable zip with the app, the source zip and
`SHA256SUMS-windows.txt` on Windows and attaches them to the release. Run the workflow by
hand (`gh workflow run desktop-release.yml --ref <branch>`) to build without
releasing; the files are then a workflow artifact.

## Source distribution

```sh
python tools/build_source_archive.py --output dist/RuinedFooocus-source.zip
```

Build only after committing. Verify the archive's revision metadata and Git blob
contents, including docs and translations. The ZIP retains the tracked model
folder README up to 16 KiB; placement markers are excluded. Weights, local
model bundles, settings, environments and private evidence are excluded.
Portable GPU runtime qualification is separate. See
[runtime support](runtime-and-troubleshooting.md).

## Styles and their pictures

A style is a row in `ruinedfooocus/resources/defaults/styles.default` (name, prompt with
`{prompt}`, negative prompt), a translated name in every locale and a line in
`tools/data/style_previews.txt`: `style | model | what the picture shows`. The model letter
picks the one that draws this style best; `tools/make_style_previews.py` lists them with
their publisher's settings.

1. Start the app, then run
   `python tools/make_style_previews.py --url http://127.0.0.1:7860 --missing --out tmp/cards --originals tmp/full`.
2. Look at every original at full size. Redraw it when anatomy, faces or words are wrong:
   change the subject or the model in the list, delete the card and run step 1 again. Put
   words in quotes and say "the only text is"; otherwise end with "no text".
3. Pick from several candidates with `--keep SLUG:N8 ... --originals tmp/full --out tmp/cards`: it
   also writes the recipe of the card (final prompt, model, seed, settings) to
   `tools/data/style_cards.json`. `--again --only "Style: ..."` draws a card from its recipe.
4. Copy the cards to `ruinedfooocus/resources/assets/style_previews` and run
   `python tools/check_cpu.py test_style_previews.py`.

## Finding mistakes before the code runs

`python tools/check_types.py` runs Pyright over the backend in about 40 seconds and reports a
missing attribute, a wrong call or an undefined name that is not in
`tools/data/type_baseline.txt`. Run it after backend changes; `--update` accepts the current
findings, so look at each new one first. It needs Node.js and installs nothing in the project.

Read settings files a user can edit with `core.config_io.load_json`, which keeps a damaged
file aside and goes on with defaults, and answers from the internet with `answer_json`.

## Startup time

On Windows with an RX 7900 XTX and a warm disk, native Python startup + FastAPI
server readiness is separate from Tauri desktop shell initialization. Wait for
`RF_SERVER_READY` when verifying headless `--backend-only` launches cleanly.
Areas to guard during startup work:

- **One SPA / backend startup.** Keep `create_server_app` fast and probe-free
  (`tools/check_cpu.py` imports and exercises `create_server_app` without loading
  weights or probing GPUs). Defer heavy ComfyUI or `llama.cpp` runtime imports until
  the worker receives a job or model load.
- **Remembered PyTorch validation.** `packaging/runtime_support.py` validates
  the installed bundle by importing torch in a child process, about five seconds
  each time, and startup asked twice. A ROCm or CPU bundle that validated is
  remembered in `cache/torch-probe.json` under the identity of the installed
  torch and torchvision records, so reinstalling or repairing them validates
  again. CUDA is not remembered because its probe also exercises the driver.
  When the GPU is visible, the ROCm probe also runs a small matmul and a
  torchvision NMS on it, so a driver or vision build the device cannot run
  fails validation right after installation; a hidden GPU keeps the package-only
  check rather than requesting a repair. On an RX 7900 XTX with Torch
  `2.15.0+rocm10.2.0` the whole probe takes about six seconds.

- **Remembered answers.** `core/remembered.py` keeps what only changes with RF, ComfyUI,
  its templates or a model file in `cache/startup-answers.json`; any such change forgets
  it, so the first start after an update takes longer. Use `@remembered` for a function of
  plain values that the first page needs, and keep a final "no" as well: five workflows
  that write only text were converted again at every start, which loaded all of ComfyUI's
  nodes. The nodes the first job needs load in the background once the page is up.
- **Workspace requests.** Bootstrap reuses its installed checkpoint list for prompt
  suggestions. It checks media workflows only for the requested families and keeps
  chat roles and vision widths by file signature. The UI asks for bootstrap with
  `include_prompt_models=false` and reads `/api/v1/prompting/model-availability`
  when Prompt Tools opens. Compare those two responses together against a full
  bootstrap. GGUF readers reuse a large vocabulary's byte length only after
  checking the opened file and its path for changes. Model configuration remembers
  the ControlNet canvas, Canny and Hires Fix sampler checks. Calling `workflow()`
  directly from these checks can pull all built-in nodes into the first request.
  Check encoder compatibility before those nodes load as well as afterwards.
- **PyTorch's compiler.** `backends/comfy/compiler_later.py` answers the few uses of
  `torch._dynamo` while ComfyUI loads. On a cold cache the server imports the native
  detector in that context before starting workers, since both torchvision and
  SeedVR otherwise load the compiler. Warm starts skip this import.
- **Package checks.** `requirements_still_met` reads the package list again only when a
  requirements file or an installed package changed.

"Ready" is not "usable", and neither is a page that shows: Generate waits for
`GET /api/v1/generation/model-config`, which comes after `GET /api/v1/bootstrap`. Time all
three. On an RX 7900 XTX beside a running game (offline start, warm disk): ready after 8 s,
page after 9 s, Generate after 9 to 11 s; before the remembered answers, Generate took 22 s.
After a change there, compare every answer of a start with and without
`cache/startup-answers.json`: they must be equal.

To see where a launch spends its time, sample the main thread rather than trace
it: a tracing profiler multiplies the cost of import-heavy code and points at
the wrong places.

## Benchmarks

Use the app's interpreter:

`startup` launches `launch.py` on a free port and reports, per phase, the
seconds until the runtime loads, the interface is built, the port listens and
the page and its configuration answer. `generate` needs an app started with
`--api`; it times `/v1/images/generations` per model, reports the first image
(which includes loading the model) apart from later ones, and on Windows samples
the server process's dedicated GPU memory and busiest GPU engine from the
system counters. Record the CPU load next to any timing: on a shared machine,
other programs changed CPU results by an order of magnitude.

Measured on an RX 7900 XTX (ROCm, 1024x1024, the model's default steps, seed
1234, models used one after another in one session, three images each):

| Model                  | First image | Later images |
| ---------------------- | ----------- | ------------ |
| Anima Mayhem 2.9B fp16 | 47 s        | 37-39 s      |
| JANIMA 2.9B bf16       | 35 s        | 30 s         |
| Flux 3 Klein INT8      | 16.5 s      | 9.7 s        |
| MOSS Image INT8        | 77 s        | 65-66 s      |
| Krea 2 BSS INT8        | 29 s        | 17-22 s      |

Switching models must release the previous one. ComfyUI's `execution.py` runs a cleanup
after every node when Dynamic VRAM is on; the embedded app runs the same cleanup after
every job and before a model is replaced (`backends/comfy/native_step.py`), otherwise
`comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT` keeps a layer of the old model and
its whole Dynamic VRAM pool (after Anima then JANIMA the GPU holds 9.4 GB with the
cleanup, 14.9 GB without), and by the fifth model Windows pages GPU memory.

To find what holds GPU memory, list `comfy_aimdo.model_vbar.ModelVBAR`
instances with `gc.get_objects()` after a job, compare their `loaded_size()`
with `comfy.model_management.current_loaded_models`, and follow
`gc.get_referrers()` from any pool no model owns.

Interface and API latency can be measured directly via FastAPI middleware or Chrome DevTools
network traces against `--backend-only` runs. Model list refreshes in `ModelsPage.tsx`
use explicit user refreshes, filter queries, and cached preview routes (`/api/v1/media/file`).
