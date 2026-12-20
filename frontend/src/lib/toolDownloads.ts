import type { ToolDownload } from "@/api/types";
import { formatSize } from "@/lib/formatSize";

/** "name — Download (1.7 GB · ~2.6 GB VRAM est.)" for a model a tool could use. */
export function downloadLabel(
  row: Pick<ToolDownload, "label" | "bytes" | "vram_bytes">,
  t: (text: string, vars?: Record<string, string | number>) => string,
): string {
  if (row.bytes == null) return `${row.label} — ${t("Download")}`;
  const size = formatSize(row.bytes);
  return row.vram_bytes == null
    ? `${row.label} — ${t("Download ({size})", { size })}`
    : `${row.label} — ${t("Download ({size} · ~{vram} VRAM est.)", {
        size,
        vram: formatSize(row.vram_bytes),
      })}`;
}

/** "36.1 GB to download · ~16.7 GB VRAM (estimated)", or "" while sizes are unknown. */
export function downloadCost(
  bytes: number | null | undefined,
  vram: number | null | undefined,
  t: (text: string, vars?: Record<string, string | number>) => string,
): string {
  if (!bytes) return "";
  return vram
    ? t("{size} to download · ~{vram} VRAM (estimated)", {
        size: formatSize(bytes),
        vram: formatSize(vram),
      })
    : t("{size} to download", { size: formatSize(bytes) });
}
