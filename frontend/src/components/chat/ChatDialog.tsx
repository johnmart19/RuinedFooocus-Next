import { useEffect, useRef, type ReactNode } from "react";
import { createPortal } from "react-dom";
import { X } from "lucide-react";
import { IconButton } from "@/components/ui/IconButton";
import { useDismiss } from "@/components/chat/useDismiss";
import { useI18n } from "@/i18n/useI18n";

/** A window over the page: title and Close on top, the content, then its buttons. */
export function ChatDialog({
  title,
  description,
  onClose,
  keepOnOutsideClick = false,
  className = "max-w-lg",
  footer,
  children,
}: {
  title: string;
  description?: ReactNode;
  onClose: () => void;
  /** Typed text must not be lost to a click beside the window. */
  keepOnOutsideClick?: boolean;
  className?: string;
  footer?: ReactNode;
  children: ReactNode;
}) {
  const { t } = useI18n();
  const box = useRef<HTMLDivElement>(null);
  useDismiss(true, box, (byKey) => {
    if (byKey || !keepOnOutsideClick) onClose();
  });
  useEffect(() => {
    const opener = document.activeElement as HTMLElement | null;
    if (!box.current?.contains(opener)) box.current?.focus();
    return () => opener?.focus?.();
  }, []);

  return createPortal(
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4">
      <div
        ref={box}
        role="dialog"
        aria-modal="true"
        aria-label={title}
        tabIndex={-1}
        className={`rf-elevated flex max-h-[90vh] w-full flex-col overflow-hidden rounded-2xl shadow-2xl outline-none ${className}`}
      >
        <div className="flex items-start justify-between gap-3 border-b border-[var(--rf-border)] px-5 py-3">
          <div className="min-w-0 space-y-1 py-1">
            <h2 className="rf-heading">{title}</h2>
            {description && <div className="rf-hint">{description}</div>}
          </div>
          <IconButton icon={X} label={t("Close")} onClick={onClose} />
        </div>
        {children}
        {footer && (
          <div className="flex flex-wrap items-center justify-end gap-2 border-t border-[var(--rf-border)] px-5 py-3">
            {footer}
          </div>
        )}
      </div>
    </div>,
    document.body,
  );
}
