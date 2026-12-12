# Dependency updates

Dependabot proposes Python and formatter updates weekly from
[`.github/dependabot.yml`](../../.github/dependabot.yml). The application's own
manifests stay where the installers read them:

| Manifest                        | Consumer                                                   |
| ------------------------------- | ---------------------------------------------------------- |
| `requirements_versions.txt`     | Early bootstrap, wheel-only and hash-locked                |
| `requirements_api_versions.txt` | `--api` extras; shares FastAPI/multipart pins with modules |
| `pip/modules.txt`               | Application overlay resolved with the pinned ComfyUI       |
| `tools/format/requirements.txt` | Formatter venv (Ruff, pip-audit, py-spy)                   |
| `tools/format/package.json`     | Prettier and Pyright, with `package-lock.json`             |

## One Python version per track

RuinedFooocus supports CPython 3.10–3.14. Some packages carry one pin per Python
range, for example `pillow==12.3.0; python_version < "3.11"` beside
`pillow==13.0.0; python_version >= "3.11"`.

Dependabot resolves each configured entry with a single Python version: it reads
`.python-version` from the entry folder and skips every requirement line whose
`python_version` marker excludes that version. Each folder under
`.github/dependabot/` contains only that file and a `requirements.txt` that
includes the shared manifests with `-r`, so the proposals land in the real files:

| Track          | Updates                                                  |
| -------------- | -------------------------------------------------------- |
| `python-3.10`  | Every unmarked pin, and every pin limited to Python 3.10 |
| `python-3.11`  | Only packages that have a separate pin starting at 3.11  |
| `python-3.12`  | Only packages that have a separate pin starting at 3.12  |
| `format-tools` | The formatter venv requirements (Python 3.12)            |

An unmarked pin is installed by every supported Python, so the lowest one
decides which release it may move to. Later tracks use `allow` lists: an unmarked
pin updated from Python 3.11 could pick a release that no longer installs on 3.10.
When a package's new release drops Python 3.10, split its pin by marker; the
`python-3.11` track then owns the newer line. `test_dependabot_config.py` fails
until the allow lists match the markers, adds or removes tracks as needed, and
rejects two lines for one package with the same requirement text (Dependabot
finds the line to change by that text; merge them into one unmarked pin instead).

Every pip entry uses `versioning-strategy: increase-if-necessary`. A range such
as `kornia>=0.8.3,<=0.9.2` keeps its lower bound for older Torch and NumPy 1.x
stacks; only the upper bound moves when a release falls outside it. Exact pins
move to the new release.

Dependabot checks each release's `Requires-Python` against the track's Python.
It does not check that the release publishes a wheel for that Python or for
Windows and Linux, and it does not resolve the whole set together with ComfyUI
or Torch; the startup package plan does that, so validate a proposal before
merging.

## Groups and exclusions

Each Python track groups packages that must move together, then puts the
remaining minor and patch releases in one compatible group. Major releases
outside a named group arrive as separate pull requests.

- `bootstrap`: pip, wheel, setuptools, packaging, pygit2, cffi, pycparser and
  torchruntime. Dependabot rewrites the wheel hashes from PyPI (source archive
  hashes may be added; `--only-binary=:all:` still installs wheels only). Check
  that the closure is complete before merging.
- `interface`: Gradio and the FastAPI, multipart, Pydantic and websockets
  releases it runs on.
- `huggingface`: Transformers, tokenizers, safetensors, Accelerate, Diffusers
  and timm.
- `http`: Requests, urllib3 and charset-normalizer.

Packages that ComfyUI's `requirements.txt` pins exactly (`comfy-kitchen`,
`comfy-aimdo`, the frontend and template packages) are not listed in
`pip/modules.txt`; they move with the ComfyUI revision, and the package plan lets
ComfyUI's exact pins win if both name one. Pydantic stays at or below 2.12.5 while
Gradio's MCP extra caps it.

Ruff's `required-version` in `pyproject.toml` is a floor, so a Ruff update from
Dependabot stays valid; reformat in the same pull request when its output changes.

## Wheel check

[`tools/check_wheels.py`](../../tools/check_wheels.py) closes that gap for
installability. For every pin and every supported Python its marker selects, it
checks PyPI for a wheel that installs on Windows x64 and on manylinux x86_64; a
range is checked at its newest allowed release. It also reports an exact pin of
a yanked release, which pip still installs. The `Dependency wheels` workflow runs
it on every pull request that changes a manifest and weekly. When a release drops
a Python's wheels but keeps its `Requires-Python`, add an `ignore` rule for those
versions to that track; onnxruntime above 1.23.2 is ignored on `python-3.10`.

## Validating a proposal

Check out the branch and run the focused checks for the packages it changes, plus
`test_dependabot_config.py`, `test_early_bootstrap_lock.py`,
`test_api_requirement_pins.py` and `test_formatting.py`. For runtime packages,
install into a disposable copy of the venv with
`venv/Scripts/python.exe -m pip install -r pip/modules.txt` and run the full CPU
suite before merging.
