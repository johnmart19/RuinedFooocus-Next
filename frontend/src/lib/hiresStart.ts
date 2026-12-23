/** Hires fix's starting values. An enlarged latent has to be redrawn a lot (a serious mouth
 * became a smile); a picture enlarged by an upscaler needs little, and the face stays. */
export const LATENT_DENOISE = 0.55;
export const UPSCALER_DENOISE = 0.3;
const GOOD = [
  "2× General (RealESRGAN)",
  "4× General (RealESRGAN)",
  "4× UltraSharp",
  "2× Anime sharp (AnimeSharp V4 Fast)",
  "4× Anime (RealESRGAN)",
];

type Hires = { hiresUpscaler: string; hiresDenoise: number };

/** Another upscaler with its own amount, unless the amount was set by hand. */
export function withHiresUpscaler(now: Hires, hiresUpscaler: string): Hires {
  const own = (name: string) => (name === "Latent" ? LATENT_DENOISE : UPSCALER_DENOISE);
  return {
    hiresUpscaler,
    hiresDenoise:
      now.hiresDenoise === own(now.hiresUpscaler) ? own(hiresUpscaler) : now.hiresDenoise,
  };
}

/** What switching Hires fix on starts with: an installed upscaler, else the latent. */
export function hiresStart(
  now: Hires,
  choices: string[],
  downloads: Record<string, unknown> | undefined,
): Hires {
  const untouched = now.hiresUpscaler === "Latent" && now.hiresDenoise === LATENT_DENOISE;
  const best = GOOD.find((name) => choices.includes(name) && !downloads?.[name]);
  return withHiresUpscaler(now, untouched && best ? best : now.hiresUpscaler);
}
