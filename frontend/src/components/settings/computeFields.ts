/** ComfyUI's options in words. The server's own label and text are used for the rest. */
export const COMPUTE_TEXT: Record<string, { label: string; hint: string }> = {
  image_preview_method: {
    label: "Live preview",
    hint: "The picture you see while an image is made. Latent2RGB is fast and rough, TAESD is sharper.",
  },
  image_smart_memory: {
    label: "Smart memory",
    hint: "Keeps models on the graphics card between images. Off moves them to RAM sooner: more free graphics memory, a slower next image.",
  },
  image_pinned_memory: {
    label: "Pinned memory",
    hint: "Sets RAM aside for faster copies to the graphics card. Off leaves that RAM to other programs.",
  },
  image_mmap: {
    label: "Memory-mapped model files",
    hint: "Reads model files straight from the disk as they are needed. Disabled reads them into RAM first.",
  },
  image_allocator: {
    label: "GPU allocator",
    hint: "How PyTorch asks an NVIDIA card for memory. Auto suits almost every PC.",
  },
  image_unet_precision: {
    label: "Image network precision",
    hint: "The number format of the image model. FP8 needs the least memory and can cost quality; FP32 needs the most.",
  },
  image_text_precision: {
    label: "Text encoder precision",
    hint: "The number format of the model that reads your prompt. Smaller needs less memory.",
  },
  image_vae_precision: {
    label: "VAE precision",
    hint: "The number format of the last step, which turns the result into pixels. FP16 can give black images; FP32 avoids that.",
  },
  image_attention: {
    label: "Attention implementation",
    hint: "How the heaviest calculation runs. Split and Quad need less memory. Sage is installed at the next start.",
  },
  image_attention_upcast: {
    label: "Attention upcasting",
    hint: "Calculates one step more exactly. Enable it if images come out black.",
  },
  image_fast_mode: {
    label: "Fast matrix optimizations",
    hint: "ComfyUI's untested shortcuts (--fast): faster on some cards, with small changes in the picture.",
  },
  image_compiler: {
    label: "Native model compiler",
    hint: "Lets ComfyUI prepare a model for your card where it can, which makes it faster. Turn it off if a model fails to run.",
  },
  image_cuda_graphs: {
    label: "Native CUDA graphs",
    hint: "Part of the model compiler, for NVIDIA cards only.",
  },
  image_deterministic: {
    label: "Exactly repeatable pictures",
    hint: "The same seed and settings give the same picture more reliably. Pictures take longer.",
  },
  image_vae_device: {
    label: "Decode pictures on the processor",
    hint: "The last step (VAE) runs on the processor: it saves graphics memory and is much slower.",
  },
};

/** Settings that are on or off, with the values they are saved as. */
export const COMPUTE_SWITCHES: Record<string, { on: string; off: string }> = {
  image_deterministic: { on: "Enabled", off: "Auto" },
  image_smart_memory: { on: "Auto", off: "Disabled" },
  image_pinned_memory: { on: "Auto", off: "Disabled" },
  image_compiler: { on: "Auto", off: "Disabled" },
  image_cuda_graphs: { on: "Auto", off: "Disabled" },
  image_vae_device: { on: "CPU", off: "Auto" },
};

/** Set by "Supported on this PC", so they have no row of their own. */
export const MATRIX_KEYS = ["image_device", "image_backend", "rembg_backend"];

export const MEMORY_KEYS = [
  "image_text_encoder_residency",
  "image_dynamic_vram",
  "image_smart_memory",
  "image_vae_device",
  "image_async_offload",
  "image_fast_disk",
  "image_mmap",
  "image_pinned_memory",
  "image_allocator",
];

/** ComfyUI reads these when it starts. */
export const RESTART_KEYS = [
  "image_backend",
  "image_device",
  "cpu_everywhere",
  "image_reserve_vram",
  "image_vram_headroom",
  "image_preview_method",
  ...MEMORY_KEYS.filter((key) => key !== "image_text_encoder_residency"),
  "image_unet_precision",
  "image_text_precision",
  "image_vae_precision",
  "image_attention",
  "image_attention_upcast",
  "image_fast_mode",
  "image_compiler",
  "image_cuda_graphs",
  "image_deterministic",
];

/** Display names for values stored in lowercase or in capitals. */
export const COMPUTE_VALUE_LABELS: Record<string, string> = {
  auto: "Auto",
  cpu: "CPU",
  cuda: "CUDA",
  rocm: "ROCm",
  xpu: "XPU",
  openvino: "OpenVINO",
  none: "Off",
  taesd: "TAESD",
  latent2rgb: "Latent2RGB",
};
