# Tools

Run every tool with the app's own interpreter (`venv/Scripts/python.exe` on Windows,
`venv/bin/python` elsewhere).

| Tool                                                   | Purpose                                                                                  |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| `check_cpu.py [test_x.py ...]`                         | Smoke tests with private data and no GPU access (all `tests/test_*.py` by default)       |
| `format_code.py [--check]`                             | Ruff and Prettier formatting of tracked source                                           |
| `check_translations.py`                                | Check UI text extraction and the shipped translation catalogues                          |
| `check_wheels.py`                                      | Check every pinned package publishes a wheel for each supported Python                   |
| `update_template_classes.py`                           | Rebuild `resources/comfy_template_classes.json` from the installed ComfyUI template data |
| `split_model_registry.py`                              | Verify the model registry resources against their source digest                          |
| `generate_style_previews.py`                           | Render the style preview thumbnails                                                      |
| `generate_readme_art.py`                               | Regenerate the readme illustrations in `.github/assets`                                  |
| `build_source_archive.py`, `build_windows_portable.py` | Release archives (source ZIP, Windows portable ZIP)                                      |
| `api_examples.py`, `api_search.py`, `api_*.sh`         | Examples for the app's REST and OpenAI-compatible API                                    |

`tools/format/` holds the pinned formatter dependencies; `tools/native/amd_fsr/` holds
the AMD FSR node sources used by Hires fix.
