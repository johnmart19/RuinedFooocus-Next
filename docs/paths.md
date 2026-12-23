# Choosing folders

Open **Settings → Profiles & Storage → Model & Output Folders**. Each row shows a folder RuinedFooocus uses:
outputs, checkpoints, diffusion models, LoRAs, Chat models and the inbox. **More folders (VAE, text encoders, ControlNet,
upscalers, cache)** opens the rest.

Click the folder button of a row and choose another folder. The desktop app opens the system's folder window; in a
browser you type the path. The choice is saved to the current profile at once and the model lists are read again.
Restart RF so that every running part uses the new folder. Changing a folder does not move or delete files.

**Several folders for one type.** Checkpoints, LoRAs, embeddings and some other types can use several folders: **+** adds
one, the arrow moves one up and **x** stops using it (its files stay). All are searched; new files go into the first.

**Archive Gallery Folders** are extra folders Gallery shows. **Browse** adds one from the folder window, or type a path
and click **Add**; the bin button removes it from the list and keeps its files.

**Sort models into media folders automatically** moves model files into Images, Video, Audio and 3D folders. See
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
(`resolved_paths`, `editable_paths`, `archive_folders`) and saves changes into the active profile's
`paths.json` through `shared.path_manager`, then registers them with ComfyUI and rescans the models. On desktop,
`frontend/src/api/client.ts:pickFolder` opens
Tauri's native directory dialog (`@tauri-apps/plugin-dialog`); web sessions prompt
for a path. The page is `frontend/src/pages/SettingsPage.tsx`.

Resolution uses `core.paths.legacy_model_path` for model paths and matches
`features.prompting.wildcards.wildcard_roots`.

Focused CPU checks use private data:

```powershell
venv/Scripts/python.exe tools/check_cpu.py
```
