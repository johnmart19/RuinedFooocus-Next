import { useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Maximize, Minimize, Minimize2 } from "lucide-react";
import { isTauri } from "@/api/client";
import type { GalleryItem } from "@/api/types";
import { TilePicture } from "@/components/gallery/GalleryTile";
import { ItemView } from "@/components/gallery/ItemView";
import { itemTitle } from "@/components/gallery/itemText";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** The large viewer: the selected result fills the page, with full screen, and the
 * other results in a strip below to switch between them. */
export function GalleryStage({
  item,
  items,
  onSelect,
  onClose,
}: {
  item: GalleryItem;
  items: GalleryItem[];
  onSelect: (item: GalleryItem) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const stageRef = useRef<HTMLDivElement | null>(null);
  const stripRef = useRef<HTMLDivElement | null>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const index = items.findIndex((i) => i.path === item.path);
  const title = itemTitle(item, t, locale);

  useEffect(() => {
    const onChange = () => {
      const active = document.fullscreenElement === stageRef.current;
      setFullscreen(active);
      if (!active) void setWindowFullscreen(false);
    };
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);

  // Keep the selected thumbnail in view in the strip.
  useEffect(() => {
    stripRef.current
      ?.querySelector(`[data-path="${CSS.escape(item.path)}"]`)
      ?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [item.path]);

  const toggleFullscreen = async () => {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
      return;
    }
    // The desktop window fills the screen too, not only the page inside it.
    await setWindowFullscreen(true);
    await stageRef.current?.requestFullscreen().catch(() => setWindowFullscreen(false));
  };

  return (
    <div className="flex h-full flex-col gap-3">
      <div className="flex items-center gap-1">
        <h2 className="rf-heading min-w-0 truncate" title={title}>
          {title}
        </h2>
        <span className="rf-hint ml-1 shrink-0 tabular-nums">
          {index + 1} / {items.length}
        </span>
        <div className="ml-auto flex shrink-0 items-center gap-1">
          <IconButton
            icon={ChevronLeft}
            label={t("Previous")}
            disabled={index <= 0}
            onClick={() => onSelect(items[index - 1])}
          />
          <IconButton
            icon={ChevronRight}
            label={t("Next")}
            disabled={index < 0 || index >= items.length - 1}
            onClick={() => onSelect(items[index + 1])}
          />
          <IconButton
            icon={Maximize}
            label={t("Full screen")}
            onClick={() => void toggleFullscreen()}
          />
          <button
            type="button"
            onClick={onClose}
            aria-label={t("Back to the grid")}
            title={t("Back to the grid")}
            className="rf-btn-secondary flex min-h-8 cursor-pointer items-center gap-1.5 px-2.5 text-xs"
          >
            <Minimize2 className="h-4 w-4" />
            <span className="hidden xl:inline">{t("Back to the grid")}</span>
          </button>
        </div>
      </div>
      <div
        ref={stageRef}
        className={`relative flex min-h-0 flex-1 items-center justify-center overflow-hidden rounded-xl ${
          fullscreen ? "bg-black p-0" : "bg-[var(--rf-bg-input)]"
        }`}
      >
        <ItemView item={item} place="stage" alt={title} />
        {fullscreen && (
          <button
            type="button"
            onClick={() => void document.exitFullscreen()}
            className="rf-btn-secondary absolute top-3 right-3 flex min-h-8 cursor-pointer items-center gap-1.5 px-2.5 text-xs"
          >
            <Minimize className="h-4 w-4" />
            {t("Exit full screen")}
          </button>
        )}
      </div>
      <div ref={stripRef} className="flex shrink-0 gap-2 overflow-x-auto p-0.5 pb-1">
        {items.map((other) => {
          const name = itemTitle(other, t, locale);
          return (
            <button
              key={other.path}
              data-path={other.path}
              type="button"
              onClick={() => onSelect(other)}
              title={name}
              aria-label={name}
              aria-pressed={other.path === item.path}
              data-selected={other.path === item.path}
              className="rf-card flex h-16 w-16 shrink-0 cursor-pointer items-center justify-center"
            >
              <TilePicture item={other} compact />
            </button>
          );
        })}
      </div>
    </div>
  );
}

/** In the desktop app, the window itself goes full screen with the page. */
async function setWindowFullscreen(on: boolean) {
  if (!isTauri()) return;
  try {
    const { getCurrentWindow } = await import("@tauri-apps/api/window");
    await getCurrentWindow().setFullscreen(on);
  } catch {
    // Without the permission the page still fills the window.
  }
}
