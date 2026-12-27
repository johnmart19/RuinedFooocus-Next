// Preview gain only. Never apply it to a download or a rendered file.
const key = "rf.previewVolume";
const listeners = new Set<() => void>();

function load() {
  try {
    const value = JSON.parse(localStorage.getItem(key) ?? "null");
    if (Number.isInteger(value?.level) && value.level > 0 && value.level <= 100)
      return { level: Number(value.level), muted: value.muted === true };
  } catch {
    /* Private storage may be disabled. */
  }
  return { level: 100, muted: false };
}

let current = load();
export const playbackVolume = () => current;
export const playbackGain = () => (current.muted ? 0 : current.level / 100);
export function subscribeVolume(listener: () => void) {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
export function changeVolume(level: number) {
  if (!Number.isFinite(level)) return;
  const next = Math.round(Math.max(0, Math.min(level, 100)));
  current = { level: next || current.level, muted: next === 0 };
  try {
    localStorage.setItem(key, JSON.stringify(current));
  } catch {
    /* Keep in memory. */
  }
  for (const listener of listeners) listener();
}
