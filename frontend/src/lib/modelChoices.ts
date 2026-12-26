export interface Choice {
  template: string;
  title: string;
  family: string;
  page: string | null;
  installed: boolean;
  /** Runs on Generate; not one that only changes something given. */
  can_create?: boolean;
  edit_only?: boolean;
  missing_bytes: number | null;
  vram_bytes: number | null;
}

/** Up to three models to start with, one of each family: those the card holds first, the
 * smaller download before the larger. One of unknown size is no honest offer. */
export function firstChoices(
  items: readonly Choice[],
  gpu: number | null,
): Array<Choice & { fits: boolean | null }> {
  const known = items
    .filter((item) => item.can_create && !item.edit_only && !item.installed)
    .filter((item) => item.missing_bytes && item.vram_bytes)
    .map((item) => ({ ...item, fits: gpu === null ? null : item.vram_bytes! <= gpu * 0.95 }))
    .sort((a, b) =>
      a.fits !== b.fits
        ? Number(b.fits) - Number(a.fits)
        : a.fits === false
          ? a.vram_bytes! - b.vram_bytes!
          : a.missing_bytes! - b.missing_bytes!,
    );
  const seen = new Set<string>();
  return known
    .filter((item) => {
      const family = item.family || item.template;
      return !seen.has(family) && Boolean(seen.add(family));
    })
    .slice(0, 3);
}
