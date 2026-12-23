import { useEffect, useRef } from "react";
import { ChevronLeft, ChevronRight, Pause, Play, X } from "lucide-react";
import type { GalleryItem } from "@/api/types";
import { ItemView } from "@/components/gallery/ItemView";
import { itemTitle } from "@/components/gallery/itemText";
import { RfSelect } from "@/components/RfSelect";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** The page's results one after another, on black. The Gallery owns the timer and keys. */
export function Slideshow({
  items,
  index,
  paused,
  intervalMs,
  onStep,
  onPause,
  onInterval,
  onClose,
}: {
  items: GalleryItem[];
  index: number;
  paused: boolean;
  intervalMs: number;
  onStep: (by: number) => void;
  onPause: () => void;
  onInterval: (ms: number) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const dialogRef = useRef<HTMLDivElement>(null);
  const item = items[index];

  // Focus moves into the slideshow, and back to what opened it.
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    dialogRef.current?.focus({ preventScroll: true });
    return () => opener?.focus?.({ preventScroll: true });
  }, []);

  const title = itemTitle(item, t, locale);
  const plays = item.kind === "audio" || item.kind === "midi" || item.kind === "3d";
  return (
    <div
      ref={dialogRef}
      role="dialog"
      aria-modal="true"
      aria-label={t("Slideshow")}
      tabIndex={-1}
      onClick={onClose}
      className="fixed inset-0 z-50 flex cursor-pointer flex-col bg-black outline-none"
    >
      <div
        onClick={(e) => e.stopPropagation()}
        className="flex shrink-0 cursor-default items-center gap-2 border-b border-[var(--rf-border)] bg-[var(--rf-bg-panel)] px-3 py-2"
      >
        <p className="min-w-0 flex-1 truncate text-sm">
          <span className="mr-2 text-[var(--rf-text-dim)] tabular-nums">
            {index + 1} / {items.length}
          </span>
          {title}
        </p>
        <span className="rf-hint hidden lg:block">
          {t("Arrow keys: browse. Space: pause. Escape: close.")}
        </span>
        <IconButton icon={ChevronLeft} label={t("Previous")} onClick={() => onStep(-1)} />
        <IconButton
          icon={paused ? Play : Pause}
          label={paused ? t("Resume") : t("Pause")}
          onClick={onPause}
        />
        <IconButton icon={ChevronRight} label={t("Next")} onClick={() => onStep(1)} />
        <RfSelect
          size="sm"
          ariaLabel={t("Seconds per picture")}
          value={String(intervalMs)}
          onChange={(value) => onInterval(Number(value) || 5000)}
          options={[
            { value: "3000", label: "3 s" },
            { value: "5000", label: "5 s" },
            { value: "10000", label: "10 s" },
          ]}
          className="min-w-[4.25rem]"
        />
        <IconButton icon={X} label={t("Close (Esc)")} onClick={onClose} />
      </div>
      <div className="flex min-h-0 flex-1 items-center justify-center p-4">
        {plays ? (
          <div
            onClick={(e) => e.stopPropagation()}
            className="flex w-full cursor-default justify-center"
          >
            <ItemView item={item} place="slideshow" alt={title} />
          </div>
        ) : (
          <ItemView item={item} place="slideshow" alt={title} />
        )}
      </div>
    </div>
  );
}
