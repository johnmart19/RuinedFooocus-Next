import { useEffect, useRef, type ReactNode } from "react";
import { X } from "lucide-react";
import { useCloseOnEscape } from "@/components/models/useCloseOnEscape";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";

/** The panel beside a list of models to download. Escape closes it; on a narrow
 * window it stands above the list and scrolls into view. */
export function DetailsPanel({
  id,
  title,
  subtitle,
  onClose,
  footer,
  children,
}: {
  /** What is shown: a new one scrolls into view. */
  id: string;
  title: string;
  subtitle?: ReactNode;
  onClose: () => void;
  footer?: ReactNode;
  children: ReactNode;
}) {
  const { t } = useI18n();
  const ref = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!window.matchMedia("(min-width: 64rem)").matches) {
      ref.current?.scrollIntoView({ block: "start" });
    }
  }, [id]);
  useCloseOnEscape(onClose);

  return (
    <aside
      ref={ref}
      aria-label={title}
      className="rf-elevated flex w-full min-w-0 flex-col rounded-xl text-xs lg:sticky lg:top-0 lg:max-h-[calc(100dvh-13rem)] lg:w-80 lg:shrink-0 xl:w-[21rem]"
    >
      <div className="flex items-start gap-2 border-b border-[var(--rf-border)] py-3 pr-2 pl-4">
        <div className="min-w-0 flex-1">
          <h3 className="rf-heading [overflow-wrap:anywhere]">{title}</h3>
          {subtitle && <p className="rf-hint">{subtitle}</p>}
        </div>
        <IconButton icon={X} label={t("Close")} onClick={onClose} />
      </div>
      <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-4">{children}</div>
      {footer && (
        <div className="flex items-start gap-2 border-t border-[var(--rf-border)] p-3">
          {footer}
        </div>
      )}
    </aside>
  );
}

/** A named part of a details panel. */
export function DetailsPart({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="space-y-1.5">
      <h4 className="rf-label">{title}</h4>
      {children}
    </section>
  );
}
