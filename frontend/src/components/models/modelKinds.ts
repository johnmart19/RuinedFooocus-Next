const KIND_LABELS: Record<string, string> = {
  checkpoints: "Image model",
  diffusion_models: "Image model",
  loras: "LoRA",
  embeddings: "Embedding",
  vae: "VAE",
  text_encoders: "Text encoder",
  controlnets: "ControlNet",
  clip_vision: "CLIP vision",
  upscalers: "Upscaler",
  model_patches: "Model patch",
  hypernetworks: "Hypernetwork",
  audio_encoders: "Audio encoder",
  llm: "Chat model",
  chat: "Chat model",
  audio_cpp: "Audio.cpp model",
};

const MODEL_LABELS: Record<string, string> = {
  images: "Image model",
  video: "Video model",
  "3d": "3D model",
  audio: "Audio model",
};

/** What an installed file is ("LoRA", "Video model"), by its kind and its tab. */
export const kindLabel = (kind: string, media: string): string =>
  (["checkpoints", "diffusion_models"].includes(kind) && MODEL_LABELS[media]) ||
  KIND_LABELS[kind] ||
  kind;
