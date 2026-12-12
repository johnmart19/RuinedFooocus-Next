# Remaining acceptance inventory

These cases have source code and CPU tests but no accepted real-model, semantic or
hardware result. This guide is not permission to run models: GPU runs need scope from
the current request. Product scope is in [image and optional Chat scope](image-chat-scope.md).

## Evidence every run records

Every run records the application HEAD and changed-file hashes, the native pin,
Python/package/build/backend identities, platform and device, model and component
SHA-256 and size, input SHA-256, the complete request, the command or UI route, output
hashes, elapsed time and the evidence path. Record **source/native contract**, **app
transport/geometry**, **semantic/visual**, **performance** and **stability** as separate
results. A successful HTTP response, a provider list, an installation canary or a
correct output size does not pass another level.

Use only small or quantized assets that are already installed; a missing file blocks
the case rather than starting a download. Keep failed outputs: a case is not rerolled
until it passes.

## Open cases

| ID  | Area                                  | Verified                                                                                                                 | Open, and how to verify                                                                                             |
| --- | ------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| C01 | Chat grounding on two documents       | Text/CSV/JSON, `.rag` and native API JSON/SSE on CPU                                                                     | One xllamacpp query needing both files; cited source IDs and lines are right; removal and cancel revoke the turn    |
| C02 | PDF and DOCX attachments              | Isolated extraction and JSON/SSE callers ([document ingestion](document-ingestion.md))                                   | Real model grounding on an extracted document                                                                       |
| C03 | Direct visual Chat                    | Native SmolVLM 256M with projector on WSL ([WSL execution](wsl-model-acceptance.md))                                     | The same image and question on embedded xllamacpp with the same projector                                           |
| C04 | GPU embeddings                        | MiniLM (`1110a243…`, 91,567,511 bytes) indexing on WSL GPU                                                               | Windows Auto device indexing and query; explicit CPU stays on CPU without probing an accelerator                    |
| C05 | Context and session/profile isolation | Excerpt budget and ownership on CPU ([Chat preparation](../chat-preparation.md))                                         | Small-window answer, two browser owners, profile and model switch with no document leakage                          |
| C06 | Visible text with reasoning Off       | Reasoning control and template capture on CPU                                                                            | A template that supports Off returns a useful visible answer and a truthful reasoning state                         |
| C08 | Chat API examples                     | Native CPU grounding; source IDs in JSON and the first SSE chunk                                                         | Copied examples against the running app: Unicode, quotes, newlines, auth, cancel and `[DONE]`                       |
| C09 | Private API activity view             | Job states, privacy and lifecycle on CPU ([API activity](api-activity.md))                                               | Rendered UI and API journey; summaries hold no request content, filenames, keys or errors                           |
| R01 | Installed runtime refresh             | 45 s / 64 KiB whole-refresh and 15 s / 16 KiB query bounds with fake queries                                             | Real device-query responsiveness and cancel                                                                         |
| R02 | Native Vulkan updater                 | CPU updater install, version, reply and rollback in a private cache ([SDK](native-llama-sdk.md))                         | Vulkan candidate install, device reply and rollback, keeping the active runtime                                     |
| R03 | Hugging Face / Xet interrupted resume | Loopback HTTP resume transferred 2 of 12 MiB                                                                             | One real interrupted transfer of a required pinned file: byte delta, staging, final size and digest                 |
| R04 | Chat → image → Chat on one GPU        | Vulkan Chat stays responsive during another model's download and cancel                                                  | Sequential Chat, image, Chat with captured RAM/VRAM, unload and reuse                                               |
| R05 | 3 GB and 6 GB GPUs                    | Recorded WSL and Pascal deployments                                                                                      | Needs matching hardware; an allocation estimate or AMD result does not substitute                                   |
| B01 | Bria on Windows ML MIGraphX           | Model SHA-256 `5b486f08…79958`; earlier attempts timed out before provider assignment                                    | Provider assignment, alpha and RGB output, quality, time, memory and recovery ([ONNX providers](onnx-providers.md)) |
| B02 | MIGraphX discovery on WSL             | HIP GPU present; ONNX Runtime does not list the WSL device ([details](gpu-background-removal.md#wsl-migraphx-discovery)) | Blocked upstream; recheck when the provider contract changes                                                        |
| I01 | Qwen 2.1 with ten references          | Base, Turbo INT8 and Q4 run                                                                                              | Failed: outputs counted eight and fourteen objects. Compare one matched native/app case                             |
| I02 | Qwen alpha-edge edit                  | Pixels outside the mask are preserved exactly                                                                            | Failed: background and edge artifacts. Judge edge quality separately from outside-mask equality                     |
| I03 | Prompt enhancer and transparency      | Preview, Apply and Undo                                                                                                  | Failed: the enhancer adds checkerboard instructions; the user's prompt must not be rewritten silently               |
| I04 | Native outpaint seam                  | Geometry, replay and browser controls on CPU                                                                             | Full output with fixed input, mask, padding, prompt and seed; review the seam                                       |
| I05 | Joy edit at 40 steps                  | Six-step 384×512 edit runs                                                                                               | 40 steps hit the 180 s client timeout; run one request with server lifecycle evidence                               |
| N01 | Removing a LoRA from a warm model     | Conditioning matches; a cold reload matches                                                                              | Warm pixels differ: compare native and app with the same strengths, warm and cold                                   |
| N03 | Edits across six source geometries    | Orientation, alpha and size preserved                                                                                    | Review each output individually, not as a contact sheet                                                             |
| N04 | Qwen dark bottom band                 | Transport passes; whole-canvas restoration checked on CPU                                                                | Failed visually: compare raw native VAE output with the app's restored output                                       |
| N05 | Lettering in edits                    | Geometry passes                                                                                                          | Failed: lettering defects                                                                                           |
| N06 | Upscale with a prompt                 | Output dimensions pass                                                                                                   | Failed: prompt semantics are not applied; separate native scale from a semantic edit                                |
| M01 | Inbox sorting across filesystems      | Startup fixtures and 61 CPU checks; publisher lookup and cross-volume move mocked                                        | Live digest lookup and a real cross-filesystem move with its sidecar                                                |

The Chat default ([AtomicChat LFM3](atomic-lfm3-default.md)) is a maintainer choice whose
quality is not qualified; the other candidates' results are in the
[qualification record](local-llm-qualification.md). Native BiRefNet is accepted on an RX
7900 XTX on Windows, Ubuntu and Debian ([background removal](gpu-background-removal.md));
that does not cover Bria, CUDA or long-run stability.

## Running a case

1. Record the identities listed above before the run.
2. Run the case once on each compatible engine or route. Allow one retry only after
   a diagnosed app defect, and keep both outputs.
3. Review each output individually, record server completion or cancellation and the
   device used, and clean up the processes you started.
4. Report unavailable hardware and upstream limits as blocked, not as passed.

CPU coverage for these areas: `python tools/check_cpu.py test_chat_api_attachments.py
test_document_attachments.py test_api_activity.py test_runtime_info_refresh.py`.
