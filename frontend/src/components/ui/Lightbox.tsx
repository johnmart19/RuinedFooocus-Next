import { useEffect, useEffectEvent, useRef } from "react";
import { ChevronLeft, ChevronRight, X, type LucideIcon } from "lucide-react";
import { MediaImage } from "@/components/media/MediaImage";
import { useI18n } from "@/i18n/useI18n";

/** A full-window image view. Escape or a click outside the image closes it, and
 * focus returns to what opened it. Escape is consumed here, so it never also
 * stops a running job. With onPrevious and onNext, the arrow keys and two buttons
 * walk through the pictures. */
export function Lightbox({
  url,
  alt,
  onClose,
  onPrevious,
  onNext,
}: {
  url: string;
  alt: string;
  onClose: () => void;
  onPrevious?: () => void;
  onNext?: () => void;
}) {
  const { t } = useI18n();
  const dialogRef = useRef<HTMLDivElement>(null);

  const onKey = useEffectEvent((event: KeyboardEvent) => {
    if (event.key === "Tab") {
      // Focus stays on this layer's buttons.
      const buttons = [...(dialogRef.current?.querySelectorAll("button") ?? [])];
      const at = buttons.indexOf(document.activeElement as HTMLButtonElement);
      const next = (at + (event.shiftKey ? -1 : 1) + buttons.length) % buttons.length;
      buttons[next]?.focus();
    } else if (event.key === "Escape") onClose();
    else if (event.key === "ArrowLeft" && onPrevious) onPrevious();
    else if (event.key === "ArrowRight" && onNext) onNext();
    else return;
    event.preventDefault();
    event.stopPropagation();
  });

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    dialogRef.current?.querySelector<HTMLButtonElement>("[data-close]")?.focus();
    // Capture: the topmost layer answers its keys before anything below it.
    const listener = (event: KeyboardEvent) => onKey(event);
    window.addEventListener("keydown", listener, true);
    return () => {
      window.removeEventListener("keydown", listener, true);
      opener?.focus?.({ preventScroll: true });
    };
  }, []);

  return (
    <div
      ref={dialogRef}
      role="dialog"
      aria-modal="true"
      aria-label={alt}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/90 px-16 py-6"
      onClick={onClose}
    >
      <LightboxButton
        icon={X}
        label={t("Close (Esc)")}
        onClick={onClose}
        className="top-4 right-4"
        data-close
      />
      {onPrevious && (
        <LightboxButton
          icon={ChevronLeft}
          label={t("Previous")}
          onClick={onPrevious}
          className="top-1/2 left-4 -translate-y-1/2"
        />
      )}
      {onNext && (
        <LightboxButton
          icon={ChevronRight}
          label={t("Next")}
          onClick={onNext}
          className="top-1/2 right-4 -translate-y-1/2"
        />
      )}
      <div className="flex max-h-full max-w-full" onClick={(event) => event.stopPropagation()}>
        <MediaImage
          src={url}
          alt={alt}
          className="max-h-[calc(100dvh-3rem)] max-w-full rounded-lg object-contain"
          missingClassName="rounded-xl bg-[var(--rf-bg-panel)] px-10 py-8"
        />
      </div>
    </div>
  );
}

function LightboxButton({
  icon: Icon,
  label,
  onClick,
  className,
  ...rest
}: {
  icon: LucideIcon;
  label: string;
  onClick: () => void;
  className: string;
}) {
  return (
    <button
      type="button"
      onClick={(event) => {
        event.stopPropagation();
        onClick();
      }}
      aria-label={label}
      title={label}
      className={`rf-btn-secondary absolute grid h-10 w-10 cursor-pointer place-items-center ${className}`}
      {...rest}
    >
      <Icon className="h-5 w-5" />
    </button>
  );
}
