# Integration contracts

These guides are for developers and advanced users. Each one states what is
implemented, how to use it, how to test it and how to upgrade the parts it owns.
Ordinary use belongs in the [user guides](../README.md).

## Writing and updating a guide

- Describe the current behaviour only. Remove superseded behaviour instead of
  recording what it changed from; Git history keeps the past.
- Cover the APIs RF actually uses, why the adapter exists, its owner, inputs and
  outputs, failure behaviour and the focused test command. Do not copy whole
  upstream API references.
- Keep measured results only with what they were measured on (hardware, runtime,
  artifact identity). A newer upstream revision does not inherit them.
- Update the guide in the same commit as the code. See [Development](../development.md).
- Before changing a dependency, read its current upstream documentation. Context7's
  ONNX Runtime Python ID is `/websites/onnxruntime_ai_api_python`; confirm what it
  returns against the installed runtime.

## Scope, dependencies and tools

| Topic                                                              | Guide                                                     |
| ------------------------------------------------------------------ | --------------------------------------------------------- |
| Product boundary: image generation/editing and optional local Chat | [Image and Chat scope](image-chat-scope.md)               |
| Still-image codecs and the optional Chat dependency closure        | [Image and Chat dependencies](image-chat-dependencies.md) |
| Weekly dependency proposals, groups and validation                 | [Dependency updates](dependency-updates.md)               |
| Startup dependency receipts                                        | [Dependency cache](dependency-cache.md)                   |
| Locked bootstrap artifacts                                         | [Bootstrap artifact lock](bootstrap-artifact-lock.md)     |
| CLI and API tools, their dependencies and side effects             | [Developer tools](tools.md)                               |

## Startup, platforms and runtimes

| Topic                                                              | Guide                                                      |
| ------------------------------------------------------------------ | ---------------------------------------------------------- |
| Startup progress and bounded source updates                        | [Startup](startup.md)                                      |
| Measured startup timings                                           | [Startup timings](startup-timings.md)                      |
| Reusing ComfyUI runtime APIs and installation recipes              | [ComfyUI platforms](comfy-platforms.md)                    |
| Run official ComfyUI templates through ComfyUI's executor          | [ComfyUI templates engine](comfy-templates.md)             |
| Update channels: tested, latest stable or latest native components | [Native component updates](native-updates.md)              |
| Pinned ComfyUI version, its packages and native families           | [ComfyUI adoption](comfy045-adoption.md)                   |
| ROCm wheels, native attention and optional AMD tools               | [AMD runtime](amd-runtime.md)                              |
| AMD precision, atomics, visibility and CU controls                 | [AMD controls](amd-controls.md)                            |
| Linux GPU JIT prerequisites                                        | [Linux GPU JIT](linux-gpu-jit.md)                          |
| ONNX provider families, eligibility and recovery                   | [ONNX providers](onnx-providers.md)                        |
| Optional stable-diffusion.cpp backend                              | [stable-diffusion.cpp](sdcpp.md)                           |
| Installing stable-diffusion.cpp                                    | [stable-diffusion.cpp installation](sdcpp-installation.md) |
| WSL Chat and image-utility workloads                               | [WSL model execution](wsl-model-acceptance.md)             |
| Persistent native runtime storage                                  | [Native runtime storage](native-runtime-storage.md)        |
| Recovery after application storage is removed                      | [Storage recovery](storage-recovery.md)                    |
| Confirmed folder maintenance and reset                             | [Maintenance reset](maintenance-reset.md)                  |

## Models, catalogue and downloads

| Topic                                                      | Guide                                                                                                                              |
| ---------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Registry resources, download identities and qualification  | [Model registry](model-registry-schema.md)                                                                                         |
| Family geometry and sampling defaults, overrides           | [Family defaults](model-defaults.md)                                                                                               |
| Which native families RF runs, and why others are excluded | [Native model catalogue](native-model-catalogue.md)                                                                                |
| Pinned native coverage and the coverage audit              | [Native model coverage](native-model-coverage.md)                                                                                  |
| Core, modern and extended catalogue sources                | [Core](native-core-image-catalogue.md), [modern](native-modern-image-catalogue.md), [extended](native-extended-image-catalogue.md) |
| Checkpoint file formats                                    | [Native model formats](native-model-formats.md)                                                                                    |
| GGUF image checkpoints                                     | [Native GGUF](native-gguf-integration.md)                                                                                          |
| Bounded GGUF header reads                                  | [GGUF header inspection](gguf-header-inspection.md)                                                                                |
| Local YAML recipes                                         | [YAML recipes](native-yaml-recipe-contract.md)                                                                                     |
| Ready-to-use utility components                            | [Utility defaults](native-utility-defaults.md)                                                                                     |
| Verified source metadata of downloads                      | [Prepared sources](prepared-native-source.md)                                                                                      |
| Read-only download state                                   | [Transfer state](transfer-state.md)                                                                                                |
| Current file identity and model presentation               | [File identity](current-header-liveness.md)                                                                                        |
| SenseNova shard bundles                                    | [SenseNova bundles](native-sensenova-bundles.md)                                                                                   |
| WeVisOne encoder downloads                                 | [WeVisOne acquisition](native-wevisone-acquisition.md)                                                                             |
| First-use image files                                      | [Image preparation](image-preparation.md)                                                                                          |
| Model library cards and component choices                  | [Model library UI](model-library-ui.md)                                                                                            |
| Card preview labels                                        | [Card previews](card-preview-rendering.md)                                                                                         |
| Compact model and profile controls                         | [Compact controls](compact-model-profile-controls.md)                                                                              |
| Download link audit                                        | [Download audit](../download-audit.md)                                                                                             |
| Families without GPU acceptance                            | [Remaining acceptance](remaining-acceptance.md)                                                                                    |

## Model families and generation

| Topic                                                       | Guide                                                                                                                      |
| ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Ideogram 4.6: recipe, magic prompt, editing, Snapback, 4K   | [Ideogram 4.6](ideogram46.md)                                                                                              |
| FLUX 3 components and defaults                              | [FLUX 3](flux3-native-defaults.md)                                                                                         |
| MiniMax H3 Image                                            | [MiniMax H3](native-minimax-image.md)                                                                                      |
| Bernini-R still editing                                     | [Bernini-R](bernini-image.md)                                                                                              |
| Qwen Layered RGBA generation                                | [Qwen Layered](native-qwen-layered.md)                                                                                     |
| Cascade source images, Stage C guidance, Stage B companions | [Source](native-cascade-source.md), [guidance](native-cascade-stage-guidance.md), [companions](native-stage-companions.md) |
| SDXL base to refiner handoff                                | [SDXL refiner](native-sdxl-refiner.md)                                                                                     |
| Zeta pixel-space sources                                    | [Zeta pixel sources](native-zeta-pixel-source.md)                                                                          |
| Special schedules and output groups                         | [Specialized sampling](native-specialized-sampling.md)                                                                     |
| Special image workflows                                     | [Special workflows](native-special-image-workflows.md)                                                                     |
| Krea 2 style references                                     | [Krea style](native-krea-style.md)                                                                                         |
| Image-prompt adapters                                       | [Reference adapters](native-reference-adapters.md)                                                                         |
| Named model patches and control recipes                     | [Model patches](native-model-patches.md)                                                                                   |
| Scheduled LoRA strengths                                    | [LoRA hooks](native-lora-hooks.md)                                                                                         |
| Hook CLIP conditioning and combined hook sources            | [Conditioning](native-hook-clip-conditioning.md), [sources](native-hook-sources.md)                                        |
| GLIGEN text boxes and hypernetwork attention                | [Layout and attention](native-layout-attention.md)                                                                         |
| Exact image targets and native pixel upscaling              | [Exact image targets](exact-image-targets.md)                                                                              |
| SD4x diffusion upscaling                                    | [SD4x](native-sd4x-contract.md)                                                                                            |
| SeedVR2 still restoration                                   | [SeedVR2](native-seedvr2-restoration.md)                                                                                   |

## Saved tensors and replay

| Topic                                      | Guide                                                          |
| ------------------------------------------ | -------------------------------------------------------------- |
| Latent and conditioning inputs and exports | [Tensor generation files](native-tensor-generation-io.md)      |
| Numeric tensor files with rebuilt patches  | [Tensor patch contexts](native-tensor-patch-contexts.md)       |
| Saved workflow tensor contexts             | [Tensor workflow contexts](native-tensor-workflow-contexts.md) |
| Saved latent composition                   | [Latent composition](native-latent-composition.md)             |
| Paired approximate codecs                  | [Approximate codecs](native-approximate-codecs.md)             |
| Imported request intent                    | [Request intent](request-metadata-intent.md)                   |
| Image facts snapshot                       | [Image snapshot](native-image-snapshot.md)                     |

## Editing and image tools

| Topic                                                   | Guide                                                                                                                                                       |
| ------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Editor source and history                               | [Editor history](editor-history.md)                                                                                                                         |
| Editor prompt conditioning                              | [Editor prompts](editor-prompts.md)                                                                                                                         |
| Gallery editing and installed image tools               | [Library editing](library-editing.md)                                                                                                                       |
| Masks and guided workflows                              | [Image workflows](image-workflows.md)                                                                                                                       |
| Ordered edits and SD inpainting                         | [Ordered editing](native-ordered-image-editing.md)                                                                                                          |
| Boogu image editing                                     | [Boogu edit](native-boogu-edit.md)                                                                                                                          |
| Depth, normal and face-map guided editing               | [Map-guided editing](map-guided-editing.md), [owned guides](owned-guide-editing.md)                                                                         |
| Queued capture, Editor publication and Chat image tools | [Shared image operations](shared-image-operations.md)                                                                                                       |
| Adjust image: transform, mask and color                 | [Adjustments](native-image-adjustments.md), [geometry](native-image-geometry.md), [masks](native-image-mask-tools.md), [color](native-image-color-tools.md) |
| Curves and GLSL effects, filters, histograms            | [Curves](native-image-curves-effects.md), [filters](native-image-filters.md), [histograms](native-image-histogram.md)                                       |
| Grids, masks and alpha composition                      | [Composition](native-image-composition.md)                                                                                                                  |
| High-precision still files                              | [Image formats](native-image-formats.md)                                                                                                                    |
| Detection, SAM segmentation, WeVisOne matting           | [Vision](native-vision-utilities.md), [SAM](native-sam-segmentation.md), [WeVisOne](native-wevisone.md)                                                     |
| Depth maps, landmarks, pose and albedo                  | [Depth Anything 3](native-depth-map.md), [geometry utilities](native-still-geometry-utilities.md)                                                           |
| Background removal on the GPU                           | [Background removal](gpu-background-removal.md)                                                                                                             |
| Captioning                                              | [Captioning](captioning.md)                                                                                                                                 |
| Utility devices and CPU fallback reasons                | [Device policy](native-image-utility-device-policy.md), [fallback reasons](auxiliary-device-fallback-reasons.md)                                            |
| Image viewer controls                                   | [Image viewer](image-viewer.md)                                                                                                                             |
| Portable media paths                                    | [Media paths](portable-media-paths.md)                                                                                                                      |

## Chat

| Topic                                                   | Guide                                                                                                                                    |
| ------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| Default Chat candidate on both engines                  | [Local LLM qualification](local-llm-qualification.md)                                                                                    |
| AtomicChat compact default                              | [AtomicChat default](atomic-lfm3-default.md)                                                                                             |
| Chat catalogue, destinations and transfers              | [Chat model catalogue](chat-model-catalogue.md)                                                                                          |
| Chat image tools                                        | [Chat image tools](chat-image-tools.md)                                                                                                  |
| Private document ingestion                              | [Document ingestion](document-ingestion.md)                                                                                              |
| llama.cpp load placement, SDK, source audits, MoE cache | [Load](native-llama-load.md), [SDK](native-llama-sdk.md), [source audits](native-llama-source-audit.md), [MoE cache](llama-moe-cache.md) |

## UI, API and runtime state

| Topic                                                   | Guide                                                                    |
| ------------------------------------------------------- | ------------------------------------------------------------------------ |
| Preparation, Library transactions and request ownership | [Concurrency](concurrency.md)                                            |
| Bounded child operations                                | [Child operations](bounded-child-operations.md)                          |
| Cache identities, retention and Maintenance             | [Cache contract](cache-contract.md)                                      |
| Private API activity                                    | [API activity](api-activity.md)                                          |
| Settings search and profile state                       | [Settings transport](settings-html-transport.md)                         |
| Gradio stream state and progress display                | [Gradio completion](gradio-frontend-completion.md)                       |
| Prompt and Generate layout, prompt drafts               | [Layout](prompt-action-layout.md), [drafts](prompt-draft-publication.md) |
| Source ownership and UI-to-backend routes               | [Architecture](../architecture.md)                                       |
