/** ComfyUI's task tags in the app's own words, which are translated. */
const TASKS: Record<string, string> = {
  "Text to Image": "Text to image",
  "Image Edit": "Edit",
  "Image Upscale": "Upscale",
  "Remove Background": "Remove background",
  "Style Reference": "Style reference",
  Outpainting: "Outpaint",
  Inpainting: "Inpaint",
  "Layer Decompose": "Layers",
  "Style Transfer": "Style transfer",
  "Depth Estimation": "Depth estimation",
  "Image to Video": "Image to video",
  "Text to Video": "Text to video",
  "Video to Video": "Video to video",
  "Video Edit": "Video edit",
  "Lip Sync": "Lip sync",
  "Character Replacement": "Character replacement",
  "Frame Interpolation": "Frame interpolation",
  "Text to Audio": "Text to audio",
  "Text to Music": "Text to music",
  FLF2V: "From the first and last picture",
};

export const taskName = (tag: string): string => TASKS[tag] ?? tag;
