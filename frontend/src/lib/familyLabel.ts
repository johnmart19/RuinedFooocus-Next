/** Model families as people write them. RF identifies a model by ComfyUI's class name
 * (Krea2, MiniMaxH3Image, WAN22_T2V); badges and menus show this instead. */
const NAMES: Record<string, string> = {
  ACEStep: "ACE-Step",
  ACEStep15: "ACE-Step 1.5",
  AuraFlow: "AuraFlow",
  CosmosI2V: "Cosmos",
  CosmosT2V: "Cosmos",
  CosmosI2VPredict2: "Cosmos Predict 2",
  CosmosT2IPredict2: "Cosmos Predict 2",
  Fibo2: "Fibo 2",
  Flux: "FLUX.1",
  FluxInpaint: "FLUX.1 Fill",
  FluxSchnell: "FLUX.1 schnell",
  Flux2: "FLUX.2",
  Flux2Klein9B: "FLUX.2 Klein 9B",
  Flux2Klein4B: "FLUX.2 Klein 4B",
  Flux3: "FLUX.3",
  GenmoMochi: "Mochi",
  HiDream: "HiDream",
  HiDreamO1: "HiDream O1",
  Hunyuan3Dv2: "Hunyuan3D 2.0",
  Hunyuan3Dv2mini: "Hunyuan3D 2 mini",
  Hunyuan3Dv2_1: "Hunyuan3D 2.1",
  HunyuanDiT: "HunyuanDiT",
  HunyuanDiT1: "HunyuanDiT 1.0",
  HunyuanImage21: "Hunyuan Image 2.1",
  HunyuanImage21Refiner: "Hunyuan Image 2.1 Refiner",
  HunyuanVideo15: "Hunyuan Video 1.5",
  Ideogram4: "Ideogram 4",
  Ideogram46: "Ideogram 4.6",
  JoyImage: "JoyImage",
  Krea2: "Krea 2",
  LTXAV: "LTX Video + audio",
  LTXV: "LTX Video",
  LongCatImage: "LongCat Image",
  Lumina2: "Lumina 2",
  MOSSImage: "MOSS Image",
  MiniMaxH3: "MiniMax H3",
  MiniMaxH3Image: "MiniMax H3 Image",
  MiniMaxMusic3: "MiniMax Music 3",
  Omnigen2: "OmniGen2",
  PixArtAlpha: "PixArt Alpha",
  PixArtSigma: "PixArt Sigma",
  QwenImage: "Qwen Image",
  QwenImage21: "Qwen Image 2.1",
  RT_DETR_v4: "RT-DETR v4",
  SAM3: "SAM 3",
  SAM31: "SAM 3.1",
  SD15: "SD 1.5",
  SD20: "SD 2.0",
  SD3: "SD 3",
  "SDXL 1.0": "SDXL",
  SDXLRefiner: "SDXL Refiner",
  SeedVR2: "SeedVR2",
  SenseNovaU15: "SenseNova U1.5",
  StableAudio: "Stable Audio",
  StableAudio3: "Stable Audio 3",
  // One class for both; Pixal3D builds on TRELLIS.2.
  Trellis2: "Pixal3D / TRELLIS.2",
  TripoSplat: "TripoSplat",
  YuE2: "YuE 2",
  ZImage: "Z-Image",
  ZImagePixelSpace: "Z-Image (pixel space)",
};

export function familyLabel(family: string | null | undefined): string {
  const name = String(family ?? "").trim();
  if (!name) return "";
  if (NAMES[name]) return NAMES[name];
  const wan = name.match(/^WAN(\d)(\d)_(.+)$/);
  if (wan) return `Wan ${wan[1]}.${wan[2]} ${wan[3].replace(/_/g, " ")}`;
  // Written for people already ("Wan 2.2 5B", Civitai's "SDXL 1.0"), or one word.
  if (/\s/.test(name)) return name;
  return name.replace(/_/g, " ").replace(/([a-z])([A-Z][a-z])/g, "$1 $2");
}
