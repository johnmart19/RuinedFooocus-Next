# RuinedFooocus

Desktop app for local pictures, video, music, 3D and chat. Work happens on `tauri`; `main` is
the older Gradio app and is not developed. [Architecture](docs/architecture.md) says which
folder owns a feature, [development](docs/development.md) how to build, test and release,
[integrations](docs/integrations/README.md) how the native runtimes behave. Open them when a
task needs them.

## How to work

Finish the task, including the faults you find in what you touch, and decide reversible things
yourself. Ask only when the answer changes what you build, or for something that cannot be undone.
Larger work that you notice elsewhere goes in the final report.

Report in everyday words what changed for the user and what was not checked. Judge what another
agent reports or objects to by the code, not by its confidence.

## Checks

Match the check to the change:

| Change                         | Check                                                                    |
| ------------------------------ | ------------------------------------------------------------------------ |
| Python                         | `python tools/check_cpu.py test_<feature>.py`, `tools/check_types.py`    |
| Page                           | in `frontend/`: `npm run lint`, `npm test`, `npx tsc --noEmit -p .`      |
| Something the user sees        | the `verify` skill, once for the finished change                         |
| Speed, quality, model prompts  | measure before and after on a real model; tests with stand-ins show none |
| Before pushing code            | `python tools/check_cpu.py --jobs 2`: all tests, about three minutes     |
| Guides, comments, instructions | the pre-commit hook is enough                                            |

Use `venv/Scripts/python.exe` (Linux: `venv/bin/python`); a global Python lacks the pinned
packages. A result stays valid until its code changes, so do not repeat it. Read a type finding
before accepting it with `--update`: accepted findings are not reported again, so a real error
among them stays hidden.

## This computer is in use

- Other sessions share this checkout and `tmp/`: stage only your own files, and leave edits, files
  and processes of others alone.
- One heavy job at a time (generation, all tests, a build), since together they make the PC
  unusable for its owner. Read, write and run small checks meanwhile. Beside a game, slow GPU work
  down instead of stopping it.
- `models/`, `outputs/` and `settings/` belong to the user. A test server gets its own
  `RF_DATA_DIR`; use the installed models read-only when a check needs them.
- Download and install what a task needs from official sources, after checking free space and the
  checksum. Accepting a licence is up to the user.

## What the code does not tell you

- Importing RF modules parses `sys.argv`, and importing `ruinedfooocus.app.bootstrap` starts the app.
- Some modules and callbacks are found by names built at runtime (`depth_utilities._module`,
  ComfyUI's calls on the server stand-in). Search for those before deleting code as unused.
- ComfyUI, llama.cpp and audio.cpp are pinned. Check an API against the pinned version, and use
  what they offer before writing a sampler or memory manager of our own.
- Cards with 3 GB count as much as those with 24 GB, so no feature may depend on one large model:
  suggest what fits, and let the user choose another.
- The default chat model was trained on the wording of Chat's tools and their rules
  (`features/chat/chat_tools.py`, `image_tool_requests.py`, `media_tools.py`): reword them only for
  a fault, and compare its tool choices before and after.
- Every visible text exists in 16 languages ([localization](docs/localization.md)).
- The repository is public. Keep out private prompts, tokens, full URLs with their query, and the
  names of specific LoRAs or characters, also in tests and comments.
- Guides and comments describe the present state and the reason for it, not how it used to be.
  Update the guide a change makes wrong.

## Commits and releases

- One finished change per commit, ending with exactly one trailer:
  `Assisted-by: LLM (Coding - <model name>)`.
- Commit as you go and push to `tauri` when the work is done. Only the last push needs a look at
  its GitHub checks: they cover the whole tree, and a newer push cancels older runs.
- Releases, tags and force-pushes only when the user asks for that one in the conversation.
