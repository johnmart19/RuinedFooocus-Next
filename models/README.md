# Model folders

Models are kept by what they make, then by type:

- `images/` — image models and their LoRAs, embeddings, text encoders, VAEs,
  ControlNets, model patches, upscalers, Diffusers bundles and other image tools
- `video/` — video models and their LoRAs, encoders, VAEs, upscalers and frame
  interpolation
- `audio/` — audio models for ComfyUI, and audio.cpp's packages in `audio_cpp`
- `3d/` — 3D models and their tools
- `chat/` — Chat's models: `llm` (llama.cpp), `vision` (image projectors) and
  `rag_embeddings` (document search)
- `autodetect/` — drop any model file here, under any name: RF works out its type
  and media and moves it to the right folder

Each type is searched in every media folder, so a file shared by several models
needs only one copy. Downloads from the Models page go to the right folder by
themselves. No model weights are bundled. See the
[folder guide](../docs/model-folders.md) for the details and custom folders.
