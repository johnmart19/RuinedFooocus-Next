# Where RF's models come from

RF reads each kind of model from the source that keeps it current, and keeps its
own bundled list only where no such source exists.

| Kind | Source | Updates with |
|---|---|---|
| Image, video and 3D workflows and every file they load (diffusion models, text encoders, VAEs, LoRAs, ControlNets) | ComfyUI's template package (`comfyui_workflow_templates`), read by `features/models/comfy_template_catalogue.py`. Models → Download → **Recommended** lists it; a job downloads what its workflow is missing. | The ComfyUI update channel (Settings → Hardware & Runtime) |
| Audio models (speech, music, sound, recognition) | audio.cpp's own model catalogue, read by `backends/audiocpp/` | audio.cpp updates |
| Community image and video models and LoRAs | Civitai, live (Models → Download → Civitai) | Every visit |
| Chat models beyond the recommended ones | Hugging Face, live (Models → Download → Chat → Hugging Face) | Every visit |
| Recommended chat models, their vision projectors, the default chat model, the RAG embedding model | RF's catalogue (`resources/model_catalogue/llm*.json`, `manifests/`) with verified metadata (`resources/model_metadata/`) | RF releases |
| Utility tools: upscalers, background removal, depth, detection and segmentation, face restoration and landmarks, ControlNet models for SDXL | RF's catalogue (`upscalers.json`, `background_removal.json`, `geometry_estimation.json`, `faceswap.json`, `native_mediapipe_face.json`, `native_extended_*.json`, `controlnet.json`) | RF releases |
| Fallback text encoders and VAEs for a family whose workflow does not name its own | RF's catalogue (`clip.json`, `vae.json`, `native_image_components.json`) | RF releases |
| Template models chosen by file name, and recognising a dropped file by its hash | RF's older copies of template models (`native_core_*`, `native_modern_*`, `native_extended_sd3`, `native_extended_sdxlrefiner`) | RF releases; to be replaced by the template package (see Open work in [tauri-migration](tauri-migration.md)) |

No updatable source lists the files of RF's own tools, so RF keeps those lists.
Copies of template files that nothing else read are gone (the synced template
list, the retired SDXL checkpoints).

## Keeping RF's lists alive

Each catalogue entry pins one revision, so a download stays byte-identical. A pin
dies only when a publisher rewrites its repository's history. Before a release,
check every link (it reads headers only):

```powershell
venv/Scripts/python.exe tools/check_model_links.py
```

To re-pin a dead entry:

1. Set its catalogue `url` to the new revision.
2. In its `resources/model_metadata` artifact record, set the publisher's new
   SHA-256 and size (from `https://huggingface.co/api/models/<repo>?blobs=true`),
   `pinned_url` and `checked_utc`.
3. Set `download_identity` to `model_registry.download_identity(entry)`, and the
   shard's digest in `index.json` to `metadata_digest(shard)`.

`tests/test_model_metadata.py` checks the digests.
