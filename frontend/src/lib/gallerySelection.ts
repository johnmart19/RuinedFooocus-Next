import type { GalleryItem } from "../api/types.ts";

// The large viewer belongs to a selection. Closing the drawer closes both.
export type GallerySelection = { item: GalleryItem; focused: boolean } | null;

/** Reconcile the selection at response time, even if it changed during the request. */
export function selectionOnPage(
  selection: GallerySelection,
  items: GalleryItem[],
): GallerySelection {
  if (!selection) return null;
  const item = items.find((row) => row.path === selection.item.path);
  return item ? { ...selection, item } : null;
}

/** Several files checked for one action. Only files of the shown page: nobody deletes what
 * they cannot see. */
export type Picks = ReadonlySet<string>;

/** A click on a file, or with `anchor` (Shift) everything from there up to it. */
export function pick(
  picks: Picks,
  items: Array<Pick<GalleryItem, "path">>,
  path: string,
  anchor: string | null,
): Picks {
  const next = new Set(picks);
  const from = anchor === null ? -1 : items.findIndex((item) => item.path === anchor);
  const to = items.findIndex((item) => item.path === path);
  if (from >= 0 && to >= 0) {
    for (const item of items.slice(Math.min(from, to), Math.max(from, to) + 1)) next.add(item.path);
  } else if (!next.delete(path)) next.add(path);
  return next;
}

/** The checked files that are still on the page. */
export function picksOnPage(picks: Picks | null, items: Array<Pick<GalleryItem, "path">>) {
  return picks && new Set(items.map((item) => item.path).filter((path) => picks.has(path)));
}
