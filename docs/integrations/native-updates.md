# Native component updates

RF updates ComfyUI, ComfyUI-GGUF and Chat's llama.cpp at startup according to one
channel. The setting is **Settings → Hardware & backends → Native component updates**;
`--native-channel` or the `RF_NATIVE_CHANNEL` environment variable override it for one
start.

| Channel                       | ComfyUI                       | ComfyUI-GGUF                   | llama.cpp (Chat)                                                     |
| ----------------------------- | ----------------------------- | ------------------------------ | -------------------------------------------------------------------- |
| `pinned` (Tested versions)    | `git_repos` hash in bootstrap | `git_repos` hash in bootstrap  | the build pinned in `backends/llama/releases/`                       |
| `stable` (default)            | newest `vX.Y.Z` tag           | newest `vYY-MM-DD` release tag | the numbered build at the commit of the latest stable GitHub release |
| `latest` (Latest from GitHub) | head of the default branch    | head of the default branch     | the newest numbered build                                            |

xllamacpp stays on its tested pin.

## What happens at startup

Code: `ruinedfooocus/packaging/native_channels.py` (decisions) and
`native_sources.py` (git, verification, rollback), called from `app/bootstrap.py`.

1. **Check** (online starts with dependency installation, at most every 6 hours per
   channel): fetch both repositories, resolve each target and check it out. Offline
   and `--skip-dependency-install` starts keep the current checkouts.
2. **Packages:** the package plan uses the checked-out ComfyUI revision. ComfyUI's
   own exact pins (for example `comfy-kitchen`, the frontend and template packages)
   win over RF's overlay (`package_plan.defer_to_core`).
3. **Verify** a revision pair that has not been verified before: ComfyUI must import
   on the CPU. A failure restores the last working revisions and records the rejected
   pair so it is not tried again.

Model support comes from the updated ComfyUI and its workflow template package: the
template-to-model map rebuilds itself (see [ComfyUI templates](comfy-templates.md)).
RF's graph edits use the nodes listed in `backends/comfy/required_nodes.py`;
`test_required_nodes.py` checks the list stays complete.

A checkout with local changes is never updated.

## How to test

```text
python tools/check_cpu.py test_required_nodes.py test_template_classes.py
```

## Updating the tested pins

When a release has been tested on a GPU, move the `git_repos` hashes in
`app/bootstrap.py` and run a few templates (SDXL, Anima, one GGUF model) through Create.
