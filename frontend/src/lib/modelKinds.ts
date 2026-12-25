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
  audio_cpp: "audio.cpp model",
  frame_interpolation: "Frame interpolation",
  chat_vision: "Vision part",
  chat_speed: "Speed-up part",
  tools: "Tool model",
};

const MODEL_LABELS: Record<string, string> = {
  images: "Image model",
  video: "Video model",
  "3d": "3D model",
  audio: "Audio model",
};

/** What a model's part is, by its folder. */
export const PART_LABELS: Record<string, string> = {
  clip: "Text encoder",
  text_encoders: "Text encoder",
  vae: "VAE",
  clip_vision: "CLIP vision",
  audio_encoders: "Audio encoder",
};

/** An installed file's name to read: no ending, and spaces for underscores, except where
 * they belong to a quantization ("Q4_K_M") or a version ("V-4_7"). */
export const fileTitle = (name: string, kind: string): string => {
  const title = name.replace(/\.(gguf|safetensors|ckpt|pt|pth|onnx|bin)$/i, "");
  return /^(llm|chat|audio_cpp)/.test(kind) ? title : title.replace(/_/g, " ");
};

/** What an installed file is ("LoRA", "Video model"), by its kind and its tab. */
export const kindLabel = (kind: string, media: string): string =>
  (["checkpoints", "diffusion_models"].includes(kind) && MODEL_LABELS[media]) ||
  KIND_LABELS[kind] ||
  kind;

/** The type filter's names, in the order they are offered. */
const PLURALS: Record<string, string> = {
  checkpoints: "Checkpoints",
  chat: "Chat models",
  audio_cpp: "audio.cpp models",
  loras: "LoRAs",
  embeddings: "Embeddings",
  text_encoders: "Text Encoders",
  vae: "VAE",
  controlnets: "ControlNets",
  model_patches: "Model patches",
  hypernetworks: "Hypernetworks",
  clip_vision: "CLIP vision",
  audio_encoders: "Audio encoders",
  upscalers: "Upscalers",
  frame_interpolation: "Frame interpolation",
  chat_vision: "Vision parts",
  chat_speed: "Speed-up parts",
  tools: "Tool models",
};

const MODEL_PLURALS: Record<string, string> = {
  video: "Video models",
  "3d": "3D models",
  audio: "Audio models",
};

/** The types among these models with how many there are of each. */
export function kindChoices(models: Array<{ kind: string }>, media: string) {
  const counts = new Map<string, number>();
  for (const { kind } of models) counts.set(kind, (counts.get(kind) ?? 0) + 1);
  const order = Object.keys(PLURALS);
  const place = (kind: string) => (order.includes(kind) ? order.indexOf(kind) : order.length);
  return [...counts]
    .sort(([a], [b]) => place(a) - place(b))
    .map(([value, count]) => ({
      value,
      count,
      label: (value === "checkpoints" && MODEL_PLURALS[media]) || PLURALS[value] || value,
    }));
}

const EMBEDDED = "Embedded in checkpoint";

/** What a part's state is called. */
export const partState = (status = ""): string =>
  status === EMBEDDED ? "Inside the model file" : status;

/** The files a part can use, as a list to choose from. A chosen file that is gone stays in
 * it, or the list would show Automatic for a choice that stops the next picture. */
export function partChoices(
  files: Array<{ name: string; compatibility?: string }>,
  chosen: string | null | undefined,
  t: (text: string) => string,
): Array<{ value: string; label: string }> {
  const fitting = files.filter((file) => file.compatibility !== "incompatible");
  return [
    { value: "", label: t("Automatic (default)") },
    ...(chosen && !fitting.some((file) => file.name === chosen)
      ? [{ value: chosen, label: `${chosen} (${t("Missing")})` }]
      : []),
    ...fitting.map((file) => ({
      value: file.name,
      label: file.compatibility === "unknown" ? `${file.name} (${t("untested")})` : file.name,
    })),
  ];
}

/** Said under a text encoder that needs its companion chosen too (SDXL's CLIP-L and CLIP-G). */
export const PARTS_TOGETHER =
  "This model reads its text encoders together: choose a file for each, or set them all to Automatic.";

/** A part's file, unless it is inside the model's own. */
export const partFile = (row: { status?: string; filename?: string }): string =>
  row.status === EMBEDDED ? "" : (row.filename ?? "");
