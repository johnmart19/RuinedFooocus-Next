# Choosing folders

Open **Settings → Profiles & Storage → Model & output folders**. Each kind of file has its own row: outputs,
checkpoints, diffusion models, LoRAs, Chat models and Autodetect. Models have a line for each media they are for:
**Images**, **Video**, **Audio** and **3D**. **More folders (VAE, text encoders, ControlNet, upscalers, cache)** opens
the rest.

**Change one folder**, for example the one for image checkpoints: click **Change** on the **Images** line under
Checkpoints and choose a folder that exists. The desktop app opens the system's folder window; in a browser, or with RF on
another PC, you type the path. The choice is saved to the current profile at once and the model lists are read again.
Files are never moved or deleted: models in the folder you replaced are listed again when you add it back.

| Button                          | What it does                                                                       |
| ------------------------------- | ---------------------------------------------------------------------------------- |
| Folder                          | Opens the folder (desktop app, with RF on this PC)                                 |
| **+**                           | Uses one more folder for that media; all are searched, new files go into the first |
| Arrow                           | Moves a folder up                                                                  |
| **x**                           | Stops using a folder                                                               |
| Round arrow                     | Goes back to RF's own folder                                                       |
| **Add a folder for every kind** | Uses one folder for all media, with `images`, `video`, `audio` and `3d` inside     |

A line for a folder that is not there, such as an unplugged drive, reads **Not found**. Restart RF after changing the
cache folder. If the drive of the outputs or cache folder is away at start, RF uses its own `outputs` or `cache` until
the next start and keeps your setting; the log says so.

**Archive folders** are extra folders Gallery shows. **Browse** adds one from the folder window, or type a path
and click **Add**; the bin button removes it from the list and keeps its files.

**Sort models into media folders automatically** moves model files into Images, Video, Audio and 3D folders. It leaves
folders chosen for one media alone. See
[Model folders](model-folders.md).

## Host paths and relative paths

Paths refer to the machine running RuinedFooocus, including when the browser is
on a phone or another computer.

| Field                                | Relative path base                                                                    |
| ------------------------------------ | ------------------------------------------------------------------------------------- |
| Model roots, inbox, geometry, output | `modules/` below the writable data root, preserving the existing legacy path contract |
| Wildcards                            | Writable data root                                                                    |
| Archive roots                        | Server process working directory                                                      |

For example, with data root `D:\RuinedFooocus`, a model value
`../models/checkpoints` refers to `D:\RuinedFooocus\models\checkpoints`.
The default wildcard value `wildcards` refers to `D:\RuinedFooocus\wildcards`.
An absolute path avoids working-directory dependence for archives.

Windows uses drive paths such as `D:\Models` or UNC paths. A WSL/Linux server
uses Linux paths such as `/mnt/d/Models`; Windows paths are not translated.

Changing folders needs an owner session (`require_owner_mode`).
Guests cannot read or modify `/api/v1/settings/paths`.

## Implementation and validation

`ruinedfooocus/server/routes/settings.py` (`/api/v1/settings/paths`) reads the folders
(`folders`, the lines of the page, from `features/models/folder_settings.py`; `resolved_paths`,
`editable_paths` and `archive_folders`) and saves changes into the active profile's
`paths.json` through `shared.path_manager`. A changed key takes a folder, a list, or `null` for its default; a folder
that does not exist is refused. The route registers the folders with ComfyUI and rescans the models. On desktop,
`frontend/src/api/client.ts:pickFolder` opens
Tauri's native directory dialog (`@tauri-apps/plugin-dialog`); web sessions prompt
for a path. The rows are `frontend/src/components/settings/FolderRows.tsx`.

Resolution uses `core.paths.legacy_model_path` for model paths and matches
`features.prompting.wildcards.wildcard_roots`.

Focused CPU checks use private data:

```powershell
venv/Scripts/python.exe tools/check_cpu.py
```
