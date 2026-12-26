/** What a first image model is for. */
export type Purpose = "text" | "photo" | "anime" | "quick";

const PURPOSES: Array<{ id: Purpose; hint: string }> = [
  { id: "quick", hint: "A first try in seconds." },
  { id: "anime", hint: "Drawn, in anime style." },
  { id: "photo", hint: "Looks like a real photo." },
  { id: "text", hint: "Best at writing the words you ask for." },
];

/** A size's shape in one word, or null for a text that names no size. */
export function sizeShape(label: string): string | null {
  const size = /^(\d+)x(\d+)/.exec(label);
  if (!size) return null;
  const ratio = Number(size[1]) / Number(size[2]);
  if (ratio > 0.95 && ratio < 1.05) return "Square";
  if (ratio >= 1.6) return "Wide, for banners";
  if (ratio > 1) return "Landscape";
  return ratio <= 0.625 ? "Tall, for phones" : "Portrait";
}

interface Version {
  model: string;
  /** The files that are not on this PC yet. */
  files: Array<{ name: string; bytes: number }>;
  bytes: number;
  /** The graphics memory a picture needs, estimated. */
  vram_bytes?: number | null;
  /** Whether the graphics card has that much; null: unknown. */
  fits: boolean | null;
}

interface Starter extends Version {
  name: string;
  /** The same model in smaller files, for a card that does not hold the full ones. */
  small?: Version | null;
  license: string;
  license_url: string;
}

export interface Starters {
  items: Record<Purpose, Starter>;
  free_disk: number | null;
  offline: boolean;
}

export const gigabytes = (bytes: number): string => {
  const size = bytes / 1024 ** 3;
  return `${size < 10 ? size.toFixed(1) : Math.round(size)} GB`;
};

/** Whether the smaller files are the better offer: the card holds only them, or neither. */
export const smallFirst = (starter: Starter): boolean =>
  starter.fits === false && Boolean(starter.small);

/** The files that are offered at first. */
export const offered = (starter: Starter): Version =>
  smallFirst(starter) && starter.small ? starter.small : starter;

/** How far a starter's download is, in percent, or null when none runs. */
export function starterProgress(
  starter: Version,
  downloads: ReadonlyArray<{ filename: string; status: string; received_bytes: number }>,
): number | null {
  const names = new Set(starter.files.map((file) => file.name));
  const own = downloads.filter((item) => names.has(item.filename));
  if (!own.some((item) => item.status === "downloading")) return null;
  const received = own.reduce((sum, item) => sum + (item.received_bytes || 0), 0);
  return Math.min(99, Math.floor((received / Math.max(1, starter.bytes)) * 100));
}

/** The first models to offer, smallest first: those the graphics card holds, else the
 * smallest alone. A model it cannot hold takes minutes for every picture. */
export function startersFor(starters: Starters) {
  const sorted = PURPOSES.filter(({ id }) => starters.items[id]).sort(
    (a, b) => offered(starters.items[a.id]).bytes - offered(starters.items[b.id]).bytes,
  );
  const fitting = sorted.filter(({ id }) => offered(starters.items[id]).fits !== false);
  return fitting.length ? fitting : sorted.slice(0, 1);
}
