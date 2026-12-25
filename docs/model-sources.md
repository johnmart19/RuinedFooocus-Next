# Where RF's models come from

RF reads each kind of model from the source that keeps it current, and keeps its
own bundled list only where no such source exists.

| Kind                                                                                                                                        | Source                                                                                                                                                                                                                        | Updates with                                                       |
| ------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| Image, video and 3D workflows and every file they load (diffusion models, text encoders, VAEs, LoRAs, ControlNets)                          | ComfyUI's template package (`comfyui_workflow_templates`), read by `features/models/comfy_template_catalogue.py`. Models → Download → **Recommended** lists it; a job downloads what its workflow is missing.                 | The ComfyUI update channel (Settings → Hardware & Runtime)         |
| Audio models (speech, music, sound, recognition)                                                                                            | audio.cpp's own model catalogue, read by `backends/audiocpp/`                                                                                                                                                                 | audio.cpp updates                                                  |
| Community image and video models and LoRAs                                                                                                  | Civitai, live (Models → Download → Civitai)                                                                                                                                                                                   | Every visit                                                        |
| Chat models beyond the recommended ones                                                                                                     | Hugging Face, live (Models → Download → Chat → Discover)                                                                                                                                                                      | Every visit                                                        |
| Recommended chat models, their vision projectors, the default chat model, the RAG embedding model                                           | RF's catalogue (`resources/model_catalogue/llm.json`, `llm_vision.json`, `manifests/`) with verified metadata (`resources/model_metadata/`); the download itself follows the publisher's current file on Hugging Face (below) | RF releases for the list; the Hugging Face repository for the file |
| Utility tools: upscalers, background removal, depth, detection and segmentation, face restoration and landmarks, ControlNet models for SDXL | RF's catalogue (`upscalers.json`, `background_removal.json`, `geometry_estimation.json`, `faceswap.json`, `native_mediapipe_face.json`, `native_extended_*.json`, `controlnet.json`)                                          | RF releases                                                        |
| Default text encoders and VAEs of RF's component slots (`image_components.IMAGE_COMPONENTS`)                                                | RF's catalogue (`clip.json`, `vae.json`, `native_image_components.json`): only the files `resource_defaults.RESOURCE_DEFAULTS` names (and the SD 15 VAE Lotus depth uses)                                                     | RF releases                                                        |
| Image models RF still verifies itself: Qwen Image 2.1 turbo and GGUF, Ideogram 4.6, MiniMax H3, Bernini                                     | RF's catalogue (`qwen_image21.json`, `gated_ideogram46.json`, `native_minimax_image.json`, `bernini_image.json`)                                                                                                              | RF releases                                                        |

No updatable source lists the files of RF's own tools, so RF keeps those lists.
RF keeps no copies of template model files; a slot default that a template also
lists stays because the slot names it.

## Template models by name

A model picked by file name that is not installed (the default model on a new
install, an API job naming a file) downloads from the template that lists it:
`model_identity.template_source(name)` returns the template's Hugging Face URL and
folder, and ComfyUI's class of the file from the template class map. Preparation pins
the file to its current commit, size and SHA-256 (`comfy_template_catalogue.resolve`),
downloads it, and checks that the file's header has that class
(`image_preparation._prepare_template_primary`).

A file dropped into the Model Inbox is sorted by its header first; a file the header
does not place goes to the folder its template keeps it in
(`model_inbox._template_category`).

## Dropped connections resume

A download that loses its connection (a TLS record error, a timeout, a stream
that ends early) resumes from the bytes it has (`preparation.retry_transient`).
Each attempt that adds bytes starts the count again; six failures in a row
without new bytes end it, after waits of 2, 4, 8, 16 and 32 s. Each retry is
logged with its cause. Hugging Face downloads go through `huggingface_hub`'s
`httpx2` client, whose transport errors count as network faults.

What is downloaded also stays when the server refuses (401, 403, 429, 5xx), when the
drive fills up, and when a network answers with its own sign-in web page instead of the
file. A partial file is sent to the disk every 64 MB. When the PC has started again since
it was written, its last 128 MB are looked at first: zeros that a power cut left in place
of data are cut off and fetched again (`preparation.trim_lost_tail`). A file the drive has
no room for is refused before it starts. An audio.cpp model that failed goes on from its
`.staging-<model>` folder with the next try; its engine and Sculta's use the same transfer. llama.cpp's archive goes on from
`repositories/llama.cpp/.downloads/<sha256>.part`, asked for only from GitHub and its two
release hosts.

After the start `core/leftovers.py` removes unfinished copies nobody has touched for a day
(`.checkpoint-*`, `.rf-inbox-*`, `tmp*.part`, an engine's `.staging-*`), and unfinished
audio model downloads after 14 days.

## Chat downloads follow the publisher

A chat file (`path_llm`, `path_vision`) about to be downloaded is resolved live by
`features/chat/live_sources.py`, hooked into `PathManager.preparation_request`:

- One `https://huggingface.co/api/models/<repo>?blobs=true` call gives the
  repository's current commit and each file's LFS size and SHA-256. RF downloads
  that commit and verifies that hash; a file renamed upstream with unchanged bytes
  is found by its pinned SHA-256.
- The listing is cached for 24 hours in `<cache>/model-sources/huggingface/`, with
  every hash each filename has had. Offline (`--offline`, `RF_OFFLINE`,
  `HF_HUB_OFFLINE`, Settings' local metadata) or with the Hub unreachable, the last
  listing seen is used, then the pinned link. A failed lookup waits ten minutes
  before the next try. A listing without an LFS hash is never used.
- An installed file keeps verifying offline: against the pinned size and hash,
  or against the recorded publisher file of its size.
- When the publisher has replaced the file, the download is allowed (it is their
  current file) and logged. Its verified metadata then matches by repository and
  filename instead of bytes (`updated_source_artifact`, used by
  `verified_local_artifact`): the model keeps its reviewed sampling and thinking
  profile, its annotation carries the new size and SHA-256 with
  `identity_evidence: same_repository_filename_updated`, and Chat's source evidence
  reads "reviewed_update". Exact-bytes tweaks (Qwen3 1.7B, LFM2.5 candidates) do
  not apply to updated bytes.

A chat model that reads images pairs with its projector through the `mmproj` field
of its `llm.json` row, which names a `vision/...` row in `llm_vision.json`; its
verified record lists the projector's record under `companions.image`, and the
projector record sits in `artifacts/vision_projector.json`.

A model the publisher splits into parts (`name-00001-of-00002.gguf`) has one row
per part. The first part's row lists the others in `parts` and carries `mmproj`.
RF lists the model once, by its first part, with the size of all parts. A download
from the Models page, or loading it in Chat, fetches every missing part into the
first part's folder, where llama.cpp looks for them. It counts as installed only
when every part is there (`features/chat/gguf_split.py`). Qwen4-35B-A3B is such a
model: its second part (11.5 GB, the same in every quant) holds the n-gram table.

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
