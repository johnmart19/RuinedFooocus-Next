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
  /** What it makes: "image", "video", "audio" or "3d". */
  kind?: string;
  /** How often ComfyUI's users ran it. */
  usage?: number;
  /** Runs on Generate; not one that only changes something given. */
  can_create?: boolean;
  edit_only?: boolean;
  /** What the Editor changes with it ("image"): it works on something given. */
  editor_kind?: string | null;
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

const MAKES: Record<string, RegExp> = {
  image: /^Text to Image$/,
  video: /^(Text|Image) to Video$/,
  audio: /^Text to (Music|Audio)$/,
  "3d": /^(Text|Image) to 3D$/,
};

/** Makes this kind of thing from words or a picture: not a depth map, a cover or a motion
 * transfer, which are no way to begin. ComfyUI tags a depth map of a picture "Text to Image". */
const startsSimply = (item: Choice) =>
  !(item.kind === "image" && item.editor_kind) &&
  Boolean(item.tasks?.some((task) => MAKES[item.kind ?? ""]?.test(task)));

/** How widely a model is used, in powers of two: a few runs more or less say nothing. */
const reach = (item: Choice) => Math.round(Math.log2((item.usage ?? 0) + 1));

/** Up to three models to start with, one of each family: the suggested one where the card holds
 * it, then what else it holds, the widely used before the rarely used (the smallest are mostly old
 * and weak), then the smaller download. What it does not hold comes last, the least demanding
 * first. One of unknown size is no honest offer. */
export function firstChoices(
  items: readonly Choice[],
  gpu: number | null,
): Array<Choice & { fits: boolean | null; purpose?: string }> {
  const known = items
    .filter((item) => item.can_create && !item.edit_only && !item.installed)
    .map((item) => forCard(item, gpu))
    .filter((item) => item.missing_bytes && item.vram_bytes)
    .map((item) => ({ ...item, fits: gpu === null ? null : item.vram_bytes! <= gpu * 0.95 }))
    .sort((a, b) => {
      if (a.fits !== b.fits) return Number(b.fits) - Number(a.fits);
      if (a.fits === false) return a.vram_bytes! - b.vram_bytes!;
      return (
        (a.fits ? Number(Boolean(b.suggested)) - Number(Boolean(a.suggested)) : 0) ||
        (a.fits ? reach(b) - reach(a) : 0) ||
        a.missing_bytes! - b.missing_bytes!
      );
    });
  const simple = known.filter(startsSimply);
  const seen = new Set<string>();
  return (simple.length ? simple : known)
    .filter((item) => {
      const family = item.family || item.template;
      return !seen.has(family) && Boolean(seen.add(family));
    })
    .slice(0, 3);
}

/** One line on what a model does: RF's sentences, else the tasks its workflow names. A bare
 * "Video" beside "Text to Video" says nothing more, nor does a task the title names. */
export function describeChoice(item: Choice, t: (text: string) => string): string {
  if (item.about?.length) return item.about.map((text) => t(text)).join(" ");
  const tasks = item.tasks ?? [];
  return tasks
    .filter((task) => !tasks.some((other) => other !== task && other.endsWith(` ${task}`)))
    .map((task) => t(task))
    .filter((task) => !item.title.toLowerCase().includes(task.toLowerCase()))
    .join(" · ");
}
