import type { MediaRange } from "../api/types.ts";

/** The number of frames nearest to `seconds` that the model takes (Wan: 1, 5, 9...). */
export function framesFor(seconds: number, fps: number, range: MediaRange): number {
  const step = range.step || 1;
  const low = range.min ?? 1;
  const high = range.max ?? Infinity;
  const wanted = Math.min(high, Math.max(low, seconds * fps));
  const frames = low + Math.round((wanted - low) / step) * step;
  return frames > high ? frames - step : frames;
}

/** Frames as seconds, to a tenth. */
export const secondsOf = (frames: number, fps: number): number =>
  Math.round((frames / fps) * 10) / 10;
