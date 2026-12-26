export interface Choice {
  template: string;
  title: string;
  family: string;
  page: string | null;
  installed: boolean;
  /** What it gives and needs, in plain words. */
  about?: string[];
  /** The tasks ComfyUI names ("Image to Video"). */
  tasks?: string[];
  /** Runs on Generate; not one that only changes something given. */
  can_create?: boolean;
  edit_only?: boolean;
  /** The model to start with, where the card holds it. */
  suggested?: boolean;
  missing_bytes: number | null;
  vram_bytes: number | null;
  /** The same model in smaller files, asked for by its purpose. */
  small?: { purpose: string; missing_bytes: number; vram_bytes: number | null } | null;
}

/** The smaller files where the card does not hold the full ones. */
const forCard = (item: Choice, gpu: number | null): Choice & { purpose?: string } =>
  gpu !== null && item.small?.missing_bytes && (item.vram_bytes ?? 0) > gpu * 0.95
    ? { ...item, ...item.small }
    : item;

/** A better model than those installed: the suggested one, not here yet, that the card holds. */
export const betterChoice = (items: readonly Choice[], gpu: number | null) =>
  firstChoices(items, gpu).find((item) => item.suggested && item.fits);

/** Up to three models to start with, one of each family: the suggested one where the card holds
 * it, then what else it holds, the smaller download before the larger. One of unknown size is
 * no honest offer. */
export function firstChoices(
  items: readonly Choice[],
  gpu: number | null,
): Array<Choice & { fits: boolean | null; purpose?: string }> {
  const known = items
    .filter((item) => item.can_create && !item.edit_only && !item.installed)
    .map((item) => forCard(item, gpu))
    .filter((item) => item.missing_bytes && item.vram_bytes)
    .map((item) => ({ ...item, fits: gpu === null ? null : item.vram_bytes! <= gpu * 0.95 }))
    .sort((a, b) =>
      a.fits !== b.fits
        ? Number(b.fits) - Number(a.fits)
        : a.fits && Boolean(a.suggested) !== Boolean(b.suggested)
          ? Number(Boolean(b.suggested)) - Number(Boolean(a.suggested))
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

/** One line on what a model does: RF's sentences, else the tasks its workflow names. A bare
 * "Video" beside "Text to Video" says nothing more. */
export function describeChoice(item: Choice, t: (text: string) => string): string {
  if (item.about?.length) return item.about.map((text) => t(text)).join(" ");
  const tasks = item.tasks ?? [];
  return tasks
    .filter((task) => !tasks.some((other) => other !== task && other.endsWith(` ${task}`)))
    .map((task) => t(task))
    .join(" · ");
}
