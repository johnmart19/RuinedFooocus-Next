import { useEffect, useRef } from "react";
import { X } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";

/** A full-window image view. Escape or a click outside the image closes it, and
 * focus returns to what opened it. Escape is consumed here, so it never also
 * stops a running job. */
export function Lightbox({ url, alt, onClose }: { url: string; alt: string; onClose: () => void }) {
  const { t } = useI18n();
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    closeRef.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopPropagation();
      onClose();
    };
    // Capture: the topmost layer answers Escape before anything below it.
    window.addEventListener("keydown", onKey, true);
    return () => {
      window.removeEventListener("keydown", onKey, true);
      opener?.focus?.();
    };
  }, [onClose]);

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={alt}
      className="fixed inset-0 z-50 bg-black/85 flex items-center justify-center p-6"
      onClick={onClose}
    >
      <button
        ref={closeRef}
        type="button"
        onClick={onClose}
        aria-label={t("Close")}
        title={t("Close (Esc)")}
        className="absolute top-4 right-4 p-2 rounded-lg bg-[var(--rf-surface)] text-[var(--rf-text)] cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)]"
      >
        <X className="w-5 h-5" />
      </button>
      <img
        src={url}
        alt={alt}
        className="max-w-full max-h-full object-contain rounded-lg"
        onClick={(e) => e.stopPropagation()}
      />
    </div>
  );
}
