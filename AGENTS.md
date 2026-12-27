# RuinedFooocus

Desktop app for local pictures, video, music, 3D and chat. Work happens on `tauri`; `main` is
the older Gradio app and is not developed. [Architecture](docs/architecture.md) says which
folder owns a feature, [development](docs/development.md) how to build, test and release,
[integrations](docs/integrations/README.md) how the native runtimes behave. Open them when a
task needs them.

## Checks

Use the checkout's interpreter, `venv/Scripts/python.exe` (Linux: `venv/bin/python`); a global
Python lacks the pinned packages.

- `python tools/check_cpu.py test_<feature>.py`: the tests for what you changed, once.
- `python tools/check_cpu.py`: all of them, once before pushing.
- `python tools/check_types.py`: after backend changes. Read a finding before accepting it with
  `--update`: accepted findings are not reported again, so a real error among them stays hidden.
- In `frontend/`: `npm run lint`, `npm test`, `npx tsc --noEmit -p .`.

Don't benchmark or repeat passing checks unless asked. For a bug that is hard to reproduce or a
risky change, check as much as it takes. Mocked tests say nothing about picture, sound or GPU
results: say which of those you really ran.

## This computer is in use

- Other sessions and agents share this checkout and `tmp/`. Leave edits, files and processes you
  did not make alone, and stage only your own files.
- Run one heavy job at a time (generation, full tests, a build): together they make the PC
  unusable for its owner. Beside a game, slow GPU work down instead of stopping it.
- `models/`, `outputs/` and `settings/` belong to the user. Start test servers with their own
  `RF_DATA_DIR`, as the `verify` skill does, and never use the user's browser session.
- Downloads and installs that a task needs are fine from official sources, after checking free
  space and the checksum. Accepting a licence is up to the user.

## What the code does not tell you

- Importing RF modules parses `sys.argv`, and importing `ruinedfooocus.app.bootstrap` starts the app.
- Some modules and callbacks are found by names built at runtime (`depth_utilities._module`,
  ComfyUI's calls on the server stand-in). Search for those before deleting code as unused.
- ComfyUI, llama.cpp and audio.cpp are pinned. Check an API against the pinned version, and use
  what they offer before writing a sampler or memory manager of our own.
- Cards with 3 GB count as much as those with 24 GB, so no feature may depend on one large model:
  suggest what fits, and let the user choose another.
- Every visible text exists in 16 languages ([localization](docs/localization.md)).
- The repository is public. Keep out private prompts, tokens, full URLs with their query, and the
  names of specific LoRAs or characters, also in tests and comments.
- Guides and comments describe the present state and the reason for it, not how it used to be.
  Update the guide a change makes wrong.

## Commits and releases

- One finished change per commit, pushed to `tauri`, ending with exactly one trailer:
  `Assisted-by: LLM (Coding - <model name>)`.
- Let the GitHub checks finish before pushing again: a newer push cancels them.
- Releases, tags and force-pushes only when the user asks for that one in the conversation.

## Working with others

Do what was asked; list other work worth doing at the end. Judge what another agent reports or
objects to by the code, not by its confidence. Tell the user results in everyday words, with
what was not checked.
