import type { GalleryItem } from "@/api/types";
import { toolResult } from "@/lib/editorTools";
import { modelName } from "@/lib/modelName";

/** Tools whose results carry the tool's id instead of a model. */
const TOOLS: Record<string, string> = {
  upscale: "Upscale",
  "face-landmarks": "Face landmarks",
  "mesh:face": "Redraw the face",
  "mesh:paint": "Match the picture's colours",
  "mesh:rig": "Auto-rig humanoid (add skeleton)",
  "mesh:unwrap": "Unwrap UVs",
  "mesh:render": "Render studio preview",
  "mesh:decimate": "Optimize (decimate and bake)",
};

/** The tool that made a result ("Remove background"), or "" when a model did. */
export const toolName = (model: unknown): string =>
  toolResult(String(model ?? "")) || TOOLS[String(model ?? "")] || "";

/** A model's file name without folder and extension. */
export const shortModel = (model: unknown): string =>
  (modelName(model).split(/[\\/]/).pop() ?? "").replace(
    /\.(safetensors|gguf|ckpt|pt|pth|sft)$/i,
    "",
  );

/** When a result was made, from RF's own file and folder names; null when they do not say. */
export function madeAt(item: GalleryItem): { date: Date; hasTime: boolean } | null {
  const full = item.filename.match(/^(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})/);
  if (full) {
    const [year, month, day, hour, minute, second] = full.slice(1).map(Number);
    return { date: new Date(year, month - 1, day, hour, minute, second), hasTime: true };
  }
  const folder = item.relative_path.match(/(?:^|[\\/])(\d{4})-(\d{2})-(\d{2})(?=[\\/])/);
  if (!folder) return null;
  const [year, month, day] = folder.slice(1).map(Number);
  return { date: new Date(year, month - 1, day), hasTime: false };
}

/** Intl with the app's language, or English when the browser does not know it. */
const format = (locale: string, date: Date, options: Intl.DateTimeFormatOptions) =>
  new Intl.DateTimeFormat([locale, "en"], options).format(date);

export function madeText(item: GalleryItem, locale: string): string {
  const made = madeAt(item);
  if (!made) return "";
  return format(locale, made.date, {
    dateStyle: "medium",
    ...(made.hasTime ? { timeStyle: "short" } : {}),
  });
}

/** "18:03": a tile stands under its day already. */
export function madeTime(item: GalleryItem, locale: string): string {
  const made = madeAt(item);
  return made?.hasTime ? format(locale, made.date, { timeStyle: "short" }) : "";
}

/** "Today", "Yesterday" or "Monday, 21 December 2026" in the app's language. */
function dayLabel(date: Date, locale: string): string {
  const midnight = (value: Date) =>
    Date.UTC(value.getFullYear(), value.getMonth(), value.getDate()) / 86_400_000;
  const ago = midnight(date) - midnight(new Date());
  if (ago === 0 || ago === -1) {
    const text = new Intl.RelativeTimeFormat([locale, "en"], { numeric: "auto" }).format(
      ago,
      "day",
    );
    return text.charAt(0).toLocaleUpperCase(locale) + text.slice(1);
  }
  return format(locale, date, { weekday: "long", day: "numeric", month: "long", year: "numeric" });
}

/** The page's results by day, in their order. A file without a date stays with its
 * neighbours: the list is sorted by time. */
export function byDay(items: GalleryItem[], locale: string) {
  const days: Array<{ label: string; items: GalleryItem[] }> = [];
  for (const item of items) {
    const made = madeAt(item);
    const label = made ? dayLabel(made.date, locale) : (days.at(-1)?.label ?? "");
    const last = days.at(-1);
    if (last && (last.label === label || !last.label)) {
      last.label ||= label;
      last.items.push(item);
    } else days.push({ label, items: [item] });
  }
  return days;
}

/** What a result is called: its prompt, else the tool that made it, else its date. */
export function itemTitle(item: GalleryItem, t: (text: string) => string, locale: string): string {
  const tool = toolName(item.model);
  return item.prompt || (tool && t(tool)) || madeText(item, locale) || item.filename;
}
