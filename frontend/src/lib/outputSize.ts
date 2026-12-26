/** The largest picture the server writes (core/picture_limits.py). */
export const MAX_SIDE = 32768;
export const MAX_PIXELS = 64 * 1024 * 1024;

export interface OutputSize {
  width: number;
  height: number;
  /** In millions of 1024 × 1024 blocks, as the limit counts. */
  megapixels: number;
  /** The enlarged picture was above the limit and is fitted into it. */
  limited: boolean;
}

/** How much an upscaler enlarges, or null when it is not known. */
export function upscaleFactor(
  factors: Record<string, string[]> | undefined,
  upscaler: string,
): number | null {
  const found = Object.entries(factors ?? {}).find(([, names]) => names.includes(upscaler));
  return found ? Number(found[0]) : null;
}

/** The size of the saved picture: in the same proportions, never above the limit. */
export function outputSize(width: number, height: number, factor: number): OutputSize {
  const [w, h] = [Math.round(width * factor), Math.round(height * factor)];
  const scale = Math.min(1, MAX_SIDE / Math.max(w, h), Math.sqrt(MAX_PIXELS / (w * h)));
  const size = scale === 1 ? [w, h] : [Math.floor(w * scale), Math.floor(h * scale)];
  return {
    width: size[0],
    height: size[1],
    megapixels: Math.round((size[0] * size[1]) / 1024 ** 2),
    limited: scale < 1,
  };
}
