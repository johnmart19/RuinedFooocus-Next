import { useEffect, useEffectEvent, useRef, useState } from "react";
import { CircleAlert, Images, Loader2, X } from "lucide-react";
import { apiFetch } from "@/api/client";
import type { GalleryItem } from "@/api/types";
import { TilePicture } from "@/components/gallery/GalleryTile";
import { itemTitle, madeText } from "@/components/gallery/itemText";
import { EmptyState } from "@/components/ui/EmptyState";
import { IconButton } from "@/components/ui/IconButton";
import { useDialogFocus } from "@/hooks/useDialogFocus";
import { useI18n } from "@/i18n/useI18n";
import { sourceKind, type GalleryKind } from "@/lib/handoff";
import { useAppStore } from "@/stores/useAppStore";

/** Pick a file of one kind from the Gallery. */
export function GalleryPickerDialog({
  kind,
  title: heading,
  onPick,
  onClose,
}: {
  kind: GalleryKind;
  /** Instead of "Choose from Gallery". */
  title?: string;
  onPick: (item: GalleryItem) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const pushToast = useAppStore((s) => s.pushToast);
  const [items, setItems] = useState<GalleryItem[] | null>(null);
  const [error, setError] = useState("");
  const [page, setPage] = useState(1);
  const [pages, setPages] = useState(1);
  const dialogRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    let alive = true;
    apiFetch<{ items: GalleryItem[]; pages?: number }>(
      `/api/v1/gallery?page_size=48&page=${page}&kind=${sourceKind(kind)}`,
    )
      .then((res) => {
        if (!alive) return;
        // A file made meanwhile moves the others: none is shown twice.
        setItems((shown) => {
          const known = new Set(shown?.map((item) => item.path));
          return [...(shown ?? []), ...(res.items || []).filter((item) => !known.has(item.path))];
        });
        setPages(res.pages ?? 1);
      })
      .catch((err: unknown) => {
        if (!alive) return;
        const reason = err instanceof Error ? err.message : String(err);
        if (page > 1) {
          // What is shown stays, and "More" asks again.
          pushToast("error", reason);
          setPage(page - 1);
          return;
        }
        setItems([]);
        setError(reason);
      });
    return () => {
      alive = false;
    };
  }, [kind, page, pushToast]);

  const onKey = useEffectEvent((event: KeyboardEvent) => {
    if (event.key !== "Escape") return;
    event.preventDefault();
    event.stopPropagation();
    onClose();
  });
  useDialogFocus(dialogRef);
  useEffect(() => {
    // Capture: the picker answers Escape before the page below it.
    const listener = (event: KeyboardEvent) => onKey(event);
    window.addEventListener("keydown", listener, true);
    return () => window.removeEventListener("keydown", listener, true);
  }, []);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      onClick={onClose}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-label={heading ?? t("Choose from Gallery")}
        tabIndex={-1}
        className="rf-elevated flex max-h-[80vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl outline-none"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-[var(--rf-border)] py-2 pr-2 pl-4">
          <h2 className="rf-heading">{heading ?? t("Choose from Gallery")}</h2>
          <IconButton icon={X} label={t("Close (Esc)")} onClick={onClose} />
        </div>
        <div className="flex-1 overflow-y-auto p-4">
          {items === null ? (
            <p
              role="status"
              className="flex justify-center gap-2 py-12 text-sm text-[var(--rf-text-muted)]"
            >
              <Loader2 className="h-4 w-4 animate-spin" />
              {t("Loading...")}
            </p>
          ) : error ? (
            <EmptyState
              icon={CircleAlert}
              title={t("Failed to load Gallery.")}
              description={error}
            />
          ) : items.length === 0 ? (
            <EmptyState icon={Images} title={t("No matching files found in Gallery.")} />
          ) : (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4">
              {items.map((item) => {
                const title = itemTitle(item, t, locale);
                return (
                  <button
                    key={item.path}
                    type="button"
                    onClick={() => onPick(item)}
                    title={title}
                    className="rf-card flex cursor-pointer flex-col text-left"
                  >
                    <span className="flex aspect-square w-full items-center justify-center overflow-hidden bg-[var(--rf-bg-input)]">
                      <TilePicture item={item} />
                    </span>
                    <span className="block w-full min-w-0 p-2">
                      <span className="block truncate text-xs font-medium">{title}</span>
                      <span className="rf-hint block truncate">
                        {madeText(item, locale) || item.filename}
                      </span>
                    </span>
                  </button>
                );
              })}
              {page < pages && (
                <button
                  type="button"
                  onClick={() => setPage(page + 1)}
                  className="rf-btn-secondary col-span-full min-h-9 cursor-pointer"
                >
                  {t("More")}
                </button>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
