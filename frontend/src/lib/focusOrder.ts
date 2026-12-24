/** Where Tab goes inside a dialog, or null when the browser's own step stays inside it. */
export function nextStop<T>(stops: T[], active: T | null, back: boolean): T | null {
  if (!stops.length) return null;
  const at = active === null ? -1 : stops.indexOf(active);
  if (back) return at <= 0 ? stops[stops.length - 1] : null;
  return at === -1 || at === stops.length - 1 ? stops[0] : null;
}
