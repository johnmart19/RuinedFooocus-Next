import { useEffect, useRef, type ReactNode } from "react";
import { X } from "lucide-react";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";

/** A dialog of the Models page: Escape or a click outside closes it, focus stays
 * inside and returns to what opened it. */
export function ModelDialog({
  title,
  onClose,
  footer,
  wide = false,
  children,
}: {
  title: string;
  onClose: () => void;
  footer: ReactNode;
  wide?: boolean;
  children: ReactNode;
}) {
  const { t } = useI18n();
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    (ref.current?.querySelector<HTMLElement>("[data-autofocus]") ?? ref.current)?.focus();
    return () => opener?.focus?.({ preventScroll: true });
  }, []);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4"
      onClick={onClose}
    >
      <div
        ref={ref}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        tabIndex={-1}
        onClick={(event) => event.stopPropagation()}
        onKeyDown={(event) => {
          // An open menu inside answers Escape first.
          if (event.key === "Escape" && !event.defaultPrevented) {
            event.preventDefault();
            event.stopPropagation();
            onClose();
            return;
          }
          if (event.key !== "Tab") return;
          const stops = [
            ...event.currentTarget.querySelectorAll<HTMLElement>(
              "button:not(:disabled), input:not(:disabled), a[href]",
            ),
          ];
          const edge = event.shiftKey ? stops[0] : stops.at(-1);
          if (document.activeElement !== edge && document.activeElement !== ref.current) return;
          event.preventDefault();
          (event.shiftKey ? stops.at(-1) : stops[0])?.focus();
        }}
        className={`rf-elevated flex max-h-[85vh] w-full flex-col overflow-hidden rounded-2xl outline-none ${
          wide ? "max-w-3xl" : "max-w-lg"
        }`}
      >
        <div className="flex items-center justify-between gap-2 border-b border-[var(--rf-border)] py-2 pr-2 pl-4">
          <h2 className="rf-heading">{title}</h2>
          <IconButton icon={X} label={t("Close (Esc)")} onClick={onClose} />
        </div>
        <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-4 text-sm">
          {children}
        </div>
        <div className="flex justify-end gap-2 border-t border-[var(--rf-border)] px-4 py-3">
          {footer}
        </div>
      </div>
    </div>
  );
}
