# Tools

Run every tool with the app's own interpreter (`venv/Scripts/python.exe` on Windows,
`venv/bin/python` elsewhere).

| Tool                                                   | Purpose                                                                                                                                    |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------ |
| `check_cpu.py [test_x.py ...]`                         | Smoke tests with private data and no GPU access (all `tests/test_*.py` by default); `--jobs 2` runs them in parts and prints only failures |
| `format_code.py [--check]`                             | Ruff and Prettier formatting of tracked source                                                                                             |
| `check_translations.py`                                | Check UI text extraction and the shipped translation catalogues                                                                            |
| `check_docs.py`                                        | Check links, files, options and menu directions in the guides against the app                                                              |
| `check_wheels.py`                                      | Check every pinned package publishes a wheel for each supported Python                                                                     |
| `update_template_classes.py`                           | Rebuild `resources/comfy_template_classes.json` from the installed ComfyUI template data                                                   |
| `comfy_coverage.py [--json f] [--only id ...]`         | Check every ComfyUI template option end to end on CPU (see below)                                                                          |
| `ui_fixture_server.py [--port 7890] [--locale de]`     | Serve the built frontend against fixture API responses; nothing runs (see below)                                                           |
| `audiocpp_coverage.py [--json f] [--markdown f]`       | The same for audio.cpp's declared models and tasks                                                                                         |
| `split_model_registry.py`                              | Verify the model registry resources against their source digest                                                                            |
| `check_model_links.py [--workers 8]`                   | Check that every bundled catalogue download still resolves (headers only); lists dead links                                                |
| `generate_readme_art.py`                               | Regenerate the readme illustrations in `.github/assets`; `--app URL` draws the running app                                                 |
| `build_source_archive.py`, `build_windows_portable.py` | Release archives (source ZIP, Windows portable ZIP)                                                                                        |
| `api_examples.py`, `api_search.py`, `api_*.sh`         | Examples for the app's REST and OpenAI-compatible API                                                                                      |

`comfy_coverage.py` needs Node for the page's payload code (`comfy_payloads.ts`;
`--no-node` skips it and the report says so) and reads installed checkpoints under
`models/` (`--no-models` skips them). Each template's default graph goes through
ComfyUI's own validation one output at a time (an output that validates does not
hide another's errors). It exits 1 on any conversion error, link type mismatch,
missing required input, option or payload failure, switch or choice input left
unlisted, or audit blind spot. A missing local file (model weights, a template's
example image or video) is counted under `skipped checks`, not as a failure.

The run checks itself: every listed switch is removed from the option list in turn
and must come back as omitted, and one required input is removed from a graph that
validates and must be reported. Its checks are graph builds, not live runs.

`ui_fixture_server.py` imports nothing of the app (no model, ComfyUI or GPU). It
answers the API from fixtures, blocks and records every job, Editor run, download
or install, and draws labelled placeholder media. `/__fixture/set?route_delay=1500`,
`route_fail=1`, `config_fail=<workflow>` or `config_delay=` delay or fail those
replies; `/__fixture/log` lists requests and counts blocked ones (`live`).

`tools/format/` holds the pinned formatter dependencies.
