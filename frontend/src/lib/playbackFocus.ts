// One sound at a time: what starts to play stops what played before.
let stopCurrent: (() => void) | null = null;

/** Call when playing starts; `stop` silences it once something else plays. */
export function claimPlayback(stop: () => void) {
  if (stopCurrent !== stop) stopCurrent?.();
  stopCurrent = stop;
}

/** Call when it goes away, so nothing is kept of it. */
export function releasePlayback(stop: () => void) {
  if (stopCurrent === stop) stopCurrent = null;
}
