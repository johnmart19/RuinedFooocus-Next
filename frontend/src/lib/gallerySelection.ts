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
