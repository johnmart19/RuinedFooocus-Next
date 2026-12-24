import type { ToolDownload } from "@/api/types";
import { formatSize } from "@/lib/formatSize";

/** "name — Download (1.7 GB)" for a model a tool could use: choosing it downloads it, so
 * its size is said; everything else about it is on the Models page. */
export function downloadLabel(
  row: Pick<ToolDownload, "label" | "bytes">,
  t: (text: string, vars?: Record<string, string | number>) => string,
): string {
  if (row.bytes == null) return `${row.label} — ${t("Download")}`;
  return `${row.label} — ${t("Download ({size})", { size: formatSize(row.bytes) })}`;
}
