import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";

/** "12.9 GB · ~6.1 GB VRAM": what a model takes on disk and on the GPU. */
export function useNeeds() {
  const { t } = useI18n();
  return (bytes: number | null | undefined, vram: number | null | undefined) =>
    [formatSize(bytes), vram == null ? "" : t("{vram} VRAM", { vram: `~${formatSize(vram)}` })]
      .filter(Boolean)
      .join(" · ");
}
