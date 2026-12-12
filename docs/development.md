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
python tools/check_cpu.py test_feature_cherry_pick_manifest.py test_cpu_check_runner.py
python tools/check_cpu.py test_prompt_formats.py test_wildcard_catalog.py
```

To check a change without running the whole suite (about 4,700 tests, 15–20 minutes),
select the tests it can affect:

```sh
python tools/affected_tests.py                      # list, comparing with origin/main
python tools/affected_tests.py --run --timeout 2400  # run them through check_cpu.py
python tools/affected_tests.py --base HEAD~1 --head HEAD
```

It selects changed tests, tests that name a changed module (dotted path, file path or
`from package import module`, which also covers tests that extract pipeline source),
tests that name a changed resource or tool file, and tests that scan every source
file when application code changed. Against the regressions the full suite caught
for the Ideogram 4.6 work it missed none. Run the full suite only for cross-cutting
changes such as the worker, shared state or startup; a feature's own replay
(`validate_feature_cherry_picks.py --feature <id> --tests`) runs its declared tests.

The runner shares the feature validator's GPU-initialization/probe guard, expands
filenames before discovery to exclude video modules and gives each invocation
private writable data with Hugging Face offline mode. It does not install
dependencies, start the app or run image generation. A test can still have its
own side effects: inspect newly selected suites and mock external work. Broader
CPU discovery is explicit (`"test_*.py"`), not the default after each edit.

Use changed-feature tests plus direct callers. Record source revision or changed
file hashes, dependency versions, command, test count and failures. Reuse earlier
proof only when its relevant sources and dependencies still match. CPU mocks do
not certify model semantics, GPU stability, or rendered browser behavior.

Many fixtures restore `sys.modules` with `patch.dict`, which also removes any
module first imported while the patch was active. Import a module a test patches
(for example `utility_device`) at the top of the test file, not inside a test:
otherwise a later test patches the dropped copy while the code under test loads
a fresh one. For the same reason the runner imports `torch.distributed.tensor`
before discovery; `torch.testing.assert_close` loads it lazily, and loading it a
second time fails because torch registers its operator library only once.

### Startup and first jobs

The interface initializes the native memory configuration and model folders
before accepting work. The worker imports the pipeline selected by the first
job in that service. The optional image engine does not import the native
generation pipeline unless routing falls back to it. An explicit image preload
still runs on the image worker at startup. Keep model and pipeline loading in the
owning service so opening the UI or using Chat alone avoids unrelated work.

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

Record owner-confirmed non-blocking follow-ups in the [issues index](issues/README.md)
using its bounded template. Keep one source-bound topic per card, with evidence,
impact, owner, next finite action and acceptance. Active acceptance failures remain
current work; an issue card does not close their gate or authorize continued research.

## Feature commits

Each cohesive commit adds `tools/features/<id>.json`, registered through
`tools/feature_commits.json`. Give it the exact unique commit subject, actual
prerequisite IDs and its focused test filenames. Installer features remain
separate. Test additions travel with the feature that can run them; composition
tests belong with the complete UI, not an artificially widened low-level closure.

```sh
python tools/validate_feature_cherry_picks.py --feature <id> --tests --output <report.json>
```

This replays only the declared closure on the recorded upstream base and checks
imports, bundled resources and selected CPU tests. A passing full checkout alone
cannot establish prerequisite independence.

Replays share `tmp/feature-picks-cache`: an ordered list of source commits that an
earlier run already applied is reused, so a later feature replays only its new
commits (about 30 s of cherry-picks become under a second). Contracts and tests
still run for every feature. A second concurrent run, or `--fresh`, uses its own
disposable scratch checkout; check its resolved path and junctions before removing
it. `--test-timeout SECONDS` (default 900) fails a hung CPU test run instead of
blocking the replay.

Closure checks fail unresolved eager imports, including class bodies, and report
unresolved function-body integration imports in `deferred_imports` with their
source locations and scopes. Selected caller tests still own the runtime
dependencies they exercise. Audit the complete candidate with the strict default
`python_contracts(candidate_root)` before publication; every intended local
import, including deferred references, must resolve there.

Native CPU fixtures use exact Git objects, never a vendor working tree. Features
that precede bootstrap declare `native_comfy_revision` or `native_gguf_revision`
alongside their existing `native_comfy` or `native_gguf` flag. A declared revision
must be a full lowercase commit ID and match the consumer's bootstrap pin whenever
bootstrap is present. Missing bootstrap and an undeclared pin cannot fall back to
the vendor HEAD.

A test that builds the real interface (`test_ui_wiring.py`, `test_ui_events.py`)
imports the whole backend. Its feature sets `native_trees` together with both
native flags: the replay then places the complete pinned ComfyUI and GGUF loader
trees under `repositories/` for that feature's tests and removes them afterwards.

End every commit message with the single trailer `Assisted-by: LLM`, preserve
other authors' credit, and verify the pushed tip.
Prefer normal pushes. History replacement needs a verified rollback reference
and an exact force-with-lease against the freshly observed remote.

## Dependency updates

Dependabot proposes Python and formatter updates per supported Python version.
See [dependency updates](integrations/dependency-updates.md) for the tracks, groups
and how to validate a proposal.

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
pin. Vendored sources, model data and user files are excluded from formatting.
The `Ruff` GitHub workflow runs `ruff check` and `ruff format --check` with that
same pin on pushes to `main` and pull requests that change Python files; it runs
no CPU tests, so run the focused `check_cpu.py` tests locally before pushing.

Hidden navigation/view callbacks use `show_progress_on=[]`; native Gradio then
tracks no output progress IDs, including metadata projections reached by startup
value changes. Full-progress view callbacks target their existing leaf controls
rather than layout containers. Scope every binding, including refresh wrappers.
Full feedback uses an existing status or control leaf. Values, errors,
input validation and processing of existing shared tracker entries are unchanged.

`ui/progress_policy.py` runs once before launch: an event still on Gradio's
default full overlay that updates four or more controls, or two or more when it
fires on input, change, select, expand, collapse, focus or blur, switches to the
minimal indicator, so a slow reply never darkens a group of controls. A deliberate
choice (`show_progress="hidden"`/`"minimal"` or a `show_progress_on` spot) is
kept. `tools/check_ui_wiring.py` reports any event the policy would still change,
so prefer giving a new event its own status spot.

Models artwork polling starts in the visible Download tab of an online session.
Visited Gradio panels stay mounted, so tab changes also stop their artwork timer.
Model download progress uses its own timer.

Check Markdown links and the documented UI routes after label changes.

Run browser acceptance on a separate CPU/offline profile with automatic model
preload disabled. Do not reuse a user's active session or overwrite their profile.
Check Create, Chat, Library and Settings at desktop and mobile sizes, long labels,
keyboard navigation and draft preservation. Never click Generate for a
navigation-only check.

Control help observes native hint/label changes and inserted or removed subtrees;
unrelated streaming text must not rescan existing controls. The Node DOM contract
in `tests/test_control_help.js` runs through `test_html_templates.py`; real browser
interaction and responsiveness still need their own acceptance evidence.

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

## Startup time

Measured on Windows with an RX 7900 XTX and a warm disk on 2026-11-20: 46 seconds
from process start to a listening port before, about 20 after. Three things made
the difference, and each is easy to undo by accident:

- **One interface build.** Closing any `with gr.Blocks()` context makes Gradio
  compute the configuration of every component and construct a new web
  application. The interface re-enters such contexts about 25 times while it is
  assembled, which cost 11.5 seconds. `ui/gradio_frontend.py` defers that work
  (`defer_interface_build`) until `launch()`, which builds both once;
  `resume_interface_build` must run before `launch()`. Code that needs
  `Blocks.config` or `Blocks.app` while the interface is being assembled will
  see an empty configuration and no application.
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
- **Imports on first use.** `rembg` and its compiler stack took 1.7 seconds at
  every launch; `rembg_pipeline.py` now imports it when a background is removed.
  Create and Editor fill their sampler and scheduler menus from the reviewed
  native snapshot when it matches the installed sampler source. A source mismatch
  or missing snapshot uses the live registry. Generation still uses the native
  sampler implementation.

To see where a launch spends its time, sample the main thread rather than trace
it: a tracing profiler multiplies the cost of import-heavy code and points at
the wrong places.

## Benchmarks

`tools/benchmark_app.py` measures an installation without changing it. Use the
app's interpreter:

```sh
python tools/benchmark_app.py startup --runs 3 --data-dir <profile> -- --offline
python tools/benchmark_app.py generate --base-url http://127.0.0.1:7860 --model anima --runs 4
```

`startup` launches `launch.py` on a free port and reports, per phase, the
seconds until the runtime loads, the interface is built, the port listens and
the page and its configuration answer. `generate` needs an app started with
`--api`; it times `/v1/images/generations` per model, reports the first image
(which includes loading the model) apart from later ones, and on Windows samples
the server process's dedicated GPU memory and busiest GPU engine from the
system counters. Record the CPU load next to any timing: on a shared machine,
other programs changed CPU results by an order of magnitude on 2026-11-20.

Measured on an RX 7900 XTX (ROCm, 1024x1024, the model's default steps, seed
1234, models used one after another in one session, three images each):

| Model                  | 2026-11-20: first / later | 2026-11-21: first / later |
| ---------------------- | ------------------------- | ------------------------- |
| Anima Mayhem 2.9B fp16 | 41 s / 36-43 s            | 47 s / 37-39 s            |
| JANIMA 2.9B bf16       | 37 s / 32-33 s            | 35 s / 30 s               |
| Flux 3 Klein INT8      | 32 s / 9.5-11 s           | 16.5 s / 9.7 s            |
| MOSS Image INT8        | 72 s / 62-63 s            | 77 s / 65-66 s            |
| Krea 2 BSS INT8        | 37 s / 103-108 s          | 29 s / 17-22 s            |

On 2026-11-20 each model change left the previous model's weights on the GPU,
so by the fifth model 24 of 24 GB were in use and Windows paged GPU memory;
Krea 2 alone ran at 15 s. ComfyUI's `execution.py` runs a cleanup after every
node when Dynamic VRAM is on; the embedded app never ran it, so
`comfy.model_management.LARGEST_AIMDO_CASTED_WEIGHT` kept a layer of the old
model and, through it, that model's whole Dynamic VRAM pool. The worker now
runs the same cleanup after every job and before a model is replaced
(`backends/comfy/native_step.py`): after Anima then JANIMA the GPU holds
9.4 GB instead of 14.9 GB.

To find what holds GPU memory, list `comfy_aimdo.model_vbar.ModelVBAR`
instances with `gc.get_objects()` after a job, compare their `loaded_size()`
with `comfy.model_management.current_loaded_models`, and follow
`gc.get_referrers()` from any pool no model owns.

Interface callbacks are measured on the server: wrap
`gradio.blocks.Blocks.process_api` in a scratch launcher to record each
callback's name, trigger and duration, then load the page. On 2026-11-20 a
fresh page load cost 80 callbacks and 19.1 s of server time; most of it came
from the model preview timer, which treated every new page as stale and
re-rendered the model and LoRA lists. It now starts from the revision and
selected-model metadata the page was built with: 65 callbacks and 7.7 s.
