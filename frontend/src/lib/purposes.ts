/** What a new picture should be; the server names the installed model for each. */
export type Purpose = "text" | "photo" | "anime" | "quick";

export const PURPOSES: Array<{ id: Purpose; label: string; hint: string }> = [
  { id: "text", label: "Banner, poster", hint: "Best at writing the words you ask for." },
  { id: "photo", label: "Photo", hint: "Looks like a real photo." },
  { id: "anime", label: "Anime", hint: "Drawn, in anime style." },
  { id: "quick", label: "Quick", hint: "A first try in seconds." },
];

/** The purposes an installed model serves, without repeating a model for two of them. */
export function offeredPurposes(models: Partial<Record<Purpose, string>> | undefined) {
  return PURPOSES.filter((purpose) => models?.[purpose.id]);
}

/** The size a banner starts with: wide, and drawn in about half a minute. */
export const BANNER_SIZE = { aspectRatio: "Custom...", width: 2752, height: 1536 } as const;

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

export interface Starter {
  name: string;
  model: string;
  /** The files that are not on this PC yet. */
  files: Array<{ name: string; bytes: number }>;
  bytes: number;
  /** Whether the graphics card holds the model; null: unknown. */
  fits: boolean | null;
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

/** How far a starter's download is, in percent, or null when none runs. */
export function starterProgress(
  starter: Starter,
  downloads: ReadonlyArray<{ filename: string; status: string; received_bytes: number }>,
): number | null {
  const names = new Set(starter.files.map((file) => file.name));
  const own = downloads.filter((item) => names.has(item.filename));
  if (!own.some((item) => item.status === "downloading")) return null;
  const received = own.reduce((sum, item) => sum + (item.received_bytes || 0), 0);
  return Math.min(99, Math.floor((received / Math.max(1, starter.bytes)) * 100));
}
