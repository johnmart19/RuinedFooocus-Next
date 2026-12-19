import { useEffect, useState } from "react";
import { Loader2, X } from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import type { GalleryItem } from "@/api/types";
import type { GalleryKind } from "@/lib/handoff";
import { useI18n } from "@/i18n/useI18n";

/** Pick a file of one kind from the Gallery. */
export function GalleryPickerDialog({
  kind,
  onPick,
  onClose,
}: {
  kind: GalleryKind;
  onPick: (item: GalleryItem) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const [items, setItems] = useState<GalleryItem[] | null>(null);

  useEffect(() => {
    let alive = true;
    apiFetch<{ items: GalleryItem[] }>(`/api/v1/gallery?page_size=48&kind=${kind}`)
      .then((res) => alive && setItems(res.items || []))
      .catch(() => alive && setItems([]));
    return () => {
      alive = false;
    };
  }, [kind]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
      onClick={onClose}
    >
      <div
        role="dialog"
        aria-label={t("Choose from Gallery")}
        className="rf-elevated rounded-2xl max-w-3xl w-full max-h-[80vh] flex flex-col border border-[var(--rf-border)] overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-4 py-3 border-b border-[var(--rf-border)] flex items-center justify-between text-xs font-semibold">
          <span>{t("Choose from Gallery")}</span>
          <button
            type="button"
            onClick={onClose}
            aria-label={t("Close")}
            className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="p-4 overflow-y-auto flex-1">
          {items === null ? (
            <div className="py-12 flex justify-center text-[var(--rf-text-muted)]">
              <Loader2 className="w-5 h-5 animate-spin" />
            </div>
          ) : items.length === 0 ? (
            <div className="py-12 text-center text-xs text-[var(--rf-text-dim)]">
              {t("No matching files found in Gallery.")}
            </div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2.5">
              {items.map((item) => (
                <button
                  key={item.path}
                  type="button"
                  onClick={() => onPick(item)}
                  className="rf-panel rounded-lg p-2 text-left hover:border-[var(--rf-accent)] transition-colors space-y-1.5 cursor-pointer"
                >
                  {item.thumbnail_url ? (
                    <img
                      src={mediaUrl(item.thumbnail_url)}
                      alt={item.filename}
                      className="w-full aspect-square object-cover rounded"
                    />
                  ) : (
                    <div className="w-full aspect-square rounded bg-[var(--rf-bg-input)] flex items-center justify-center text-xs text-[var(--rf-text-dim)] uppercase">
                      {kind}
                    </div>
                  )}
                  <div className="text-[0.6875rem] truncate">{item.filename}</div>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
