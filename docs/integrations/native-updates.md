# Native component updates

RF updates its native components at startup according to one channel. The setting is
**Settings → Hardware & backends → Native component updates**; `--native-channel` or
the `RF_NATIVE_CHANNEL` environment variable override it for one start.

| Channel                       | ComfyUI                       | ComfyUI-GGUF                   | llama.cpp (Chat)                                                     |
| ----------------------------- | ----------------------------- | ------------------------------ | -------------------------------------------------------------------- |
| `pinned` (Tested versions)    | `git_repos` hash in bootstrap | `git_repos` hash in bootstrap  | the build pinned in `backends/llama/releases/`                       |
| `stable` (default)            | newest `vX.Y.Z` tag           | newest `vYY-MM-DD` release tag | the numbered build at the commit of the latest stable GitHub release |
| `latest` (Latest from GitHub) | head of the default branch    | head of the default branch     | the newest numbered build                                            |

stable-diffusion.cpp and xllamacpp stay on their tested pins: each runtime needs a
per-machine acceptance run (stable-diffusion.cpp) or a binding audit (xllamacpp) for
every new build.

## What happens at startup

Code: `ruinedfooocus/packaging/native_channels.py` (decisions) and
`native_sources.py` (git, verification, rollback), called from `app/bootstrap.py`.

1. **Check** (online starts with dependency installation, at most every 6 hours per
   channel): fetch both repositories, resolve each target and check it out. Offline
   and `--skip-dependency-install` starts keep the current checkouts.
2. **Packages:** the package plan uses the checked-out ComfyUI revision. ComfyUI's
   own exact pins (for example `comfy-kitchen`, `comfy-aimdo`, the frontend and
   template packages) always win over RF's overlay (`package_plan.defer_to_core`), so
   RF never blocks a ComfyUI update that moves them.
3. **Verify** a revision pair that has not been verified before:
   - regenerate the native snapshot with `tools/update_native_snapshot.py
--native-pin --gguf-pin` into `cache/native-snapshots/<comfy>-<gguf>-<rf>.json`,
     where `<rf>` fingerprints RF's own inputs (generator, recipes, coverage data),
     so a new RF recipe regenerates it too;
   - compare it with the bundled snapshot: a removed or changed required node schema
     rejects the update. Required nodes are RF's loaders and outputs plus every node
     RF's template graph edits insert (`backends/comfy/required_nodes.py`;
     `test_required_nodes.py` keeps that list complete and the bundled snapshot in
     step with it);
   - import ComfyUI and its built-in nodes on the CPU in a child process (about 20 s).
4. **Rollback:** a failed check restores the last working revisions, records the
   rejected revision with its reason, and reconciles packages again. A rejected
   revision is not tried again; the next release is.

The tested pins use the bundled `features/models/native_snapshot.json` and are never
verified at startup. State lives in `cache/native-updates.json`: channel, last check,
and per repository the current, last working and rejected revisions. The Settings
status line reads the same file. llama.cpp keeps its own verified install, digest
check and **Use pinned llama.cpp build** rollback (see [llama.cpp SDK](native-llama-sdk.md)).

## Requirements and limits

- Snapshot generation runs the `git` command-line tool. Without it the check fails and
  RF stays on the last working revision (the tested pins on a fresh install).
- The checks catch import failures and changes to the native schemas RF consumes. A
  behaviour change inside an unchanged schema passes them; report such regressions
  and switch to **Tested versions** meanwhile.
- A checkout with local changes is never updated.

## How to test

```text
python tools/check_cpu.py test_native_channels.py test_startup_options.py test_package_plan.py test_llama_update.py test_native_image_snapshot.py
```

`test_native_channels.py` covers channel precedence, release-tag ordering, resolution
in a real temporary git repository, rejected-revision fallback, the update → verify →
rollback flow, the package-plan deferral and the llama.cpp mapping. For a real
revision, add a git worktree of ComfyUI at the revision and run the generator with
`--native-pin` and `--compare ruinedfooocus/features/models/native_snapshot.json`.

## Updating the tested pins

When a release has been tested, move the `git_repos` hashes in `app/bootstrap.py` and
`ACCEPTED_COMFY_PIN`/`ACCEPTED_GGUF_PIN` in `features/models/native_snapshot.py`
together, regenerate and promote the bundled snapshot (see
[native image snapshot](native-image-snapshot.md)), and follow the
[ComfyUI adoption](comfy045-adoption.md) upgrade steps.
