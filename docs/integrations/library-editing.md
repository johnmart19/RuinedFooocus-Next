# Gallery

The Gallery lists the files in the outputs folder and the archive folders: images, videos,
audio and 3D models. The page is `frontend/src/pages/GalleryPage.tsx`, its API is
`ruinedfooocus/server/routes/gallery.py` (`/api/v1/gallery`), and
`features/gallery/index_store.py` keeps the index in SQLite.

## What it does

Results are grouped by day (not when sorted by file name) with their prompt as the title. The foot of the page names the
**Output folder**.

| Control                                                    | Result                                                                                                                                                                            |
| ---------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **All**, **Images**, **Videos**, **3D**, **Music & audio** | Filters by kind. The folder list, shown when there is more than one folder, chooses the outputs or an archive folder; the search looks through names, prompts and models          |
| **Refresh**                                                | Looks for files added outside RF and reads the page again; an empty Gallery offers the same as **Rescan outputs folder**                                                          |
| Double-click, **Full screen**, **Slideshow**               | A large viewer with the other results in a strip below                                                                                                                            |
| **Open in Editor**                                         | Opens the file in the matching editor. The original is not changed: see [editor history](editor-history.md)                                                                       |
| **Reuse setup**                                            | Puts the result's workflow, model, prompt and settings into the workspace that made it                                                                                            |
| **Save a copy**, **Show in folder**                        | The file itself. **Copy**, beside the prompt, copies the prompt                                                                                                                   |
| **Delete**                                                 | Asks, then moves the file to the Recycle Bin (the trash on Linux), with the settings file kept beside a video. On a drive without one, the question says that it is gone for good |

Previews in the grid are at most 1024 pixels on the long side
(`features/gallery/thumbnails.py`) and disposable. Opening, editing and saving use the
original file with its transparency and settings.

A PNG carries its settings inside; other files have a settings file beside them.
A file without readable settings can still be opened and edited, but not reused.

## Test

```sh
python tools/check_cpu.py test_server_api.py
```
