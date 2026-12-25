import React, { useEffect, useState } from "react";
import { ChevronRight, RotateCcw } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import { isRevealFor, REVEAL_FIELD } from "@/lib/revealField";

export const CollapsibleSection: React.FC<{
  title: string;
  subtitle?: string;
  badgeCount?: number;
  defaultOpen?: boolean;
  open?: boolean;
  onToggle?: (open: boolean) => void;
  onReset?: () => void;
  /** Draft fields inside: the section opens when one of them is revealed. */
  fields?: readonly string[];
  children: React.ReactNode;
}> = ({
  title,
  subtitle,
  badgeCount = 0,
  defaultOpen = false,
  open: controlledOpen,
  onToggle,
  onReset,
  fields,
  children,
}) => {
  const { t } = useI18n();
  const [uncontrolledOpen, setUncontrolledOpen] = useState(defaultOpen);
  const isOpen = controlledOpen !== undefined ? controlledOpen : uncontrolledOpen;
  const toggle = () => {
    const next = !isOpen;
    if (onToggle) onToggle(next);
    else setUncontrolledOpen(next);
  };

  const fieldKey = fields?.join(" ") ?? "";
  useEffect(() => {
    if (!fieldKey) return;
    const names = fieldKey.split(" ");
    const open = (event: Event) => {
      if (!isRevealFor(event, names)) return;
      if (onToggle) onToggle(true);
      else setUncontrolledOpen(true);
    };
    window.addEventListener(REVEAL_FIELD, open);
    return () => window.removeEventListener(REVEAL_FIELD, open);
  }, [fieldKey, onToggle]);

  return (
    <div className="rf-panel rounded-xl overflow-hidden" data-rf-field={fieldKey || undefined}>
      <div className="flex items-center justify-between px-3 py-1.5 gap-2">
        <button
          type="button"
          onClick={toggle}
          aria-expanded={isOpen}
          className="flex-1 min-w-0 min-h-7 flex items-center gap-2 text-left text-[0.8125rem] font-semibold text-[var(--rf-text)] cursor-pointer"
        >
          <ChevronRight
            className={`w-3.5 h-3.5 shrink-0 text-[var(--rf-text-dim)] transition-transform ${
              isOpen ? "rotate-90" : ""
            }`}
          />
          <span
            title={title}
            className={subtitle ? "max-w-[70%] shrink-0 truncate" : "min-w-0 truncate"}
          >
            {title}
          </span>
          {badgeCount > 0 && (
            <span className="rf-badge shrink-0" data-tone="accent">
              {badgeCount}
            </span>
          )}
          {subtitle && (
            <span
              title={subtitle}
              className="text-xs font-normal text-[var(--rf-text-dim)] truncate ml-auto"
            >
              {subtitle}
            </span>
          )}
        </button>
        {onReset && badgeCount > 0 && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onReset();
            }}
            title={t("Reset section")}
            aria-label={t("Reset section")}
            className="rf-btn-ghost grid h-7 w-7 place-items-center shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
        )}
      </div>
      {isOpen && <div className="px-3 pb-3 pt-1 space-y-3">{children}</div>}
    </div>
  );
};
