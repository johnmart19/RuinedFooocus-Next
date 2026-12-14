import React, { useState } from "react";
import { ChevronDown, ChevronRight, RotateCcw } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";

export const CollapsibleSection: React.FC<{
  title: string;
  subtitle?: string;
  badgeCount?: number;
  defaultOpen?: boolean;
  open?: boolean;
  onToggle?: (open: boolean) => void;
  onReset?: () => void;
  children: React.ReactNode;
}> = ({
  title,
  subtitle,
  badgeCount = 0,
  defaultOpen = false,
  open: controlledOpen,
  onToggle,
  onReset,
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

  return (
    <div className="rf-panel rounded-xl overflow-hidden">
      <div className="flex items-center justify-between px-3 py-2.5 gap-2">
        <button
          type="button"
          onClick={toggle}
          aria-expanded={isOpen}
          className="flex-1 min-w-0 flex items-center gap-1.5 text-left text-xs font-semibold text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] transition-colors cursor-pointer"
        >
          {isOpen ? (
            <ChevronDown className="w-3.5 h-3.5 shrink-0" />
          ) : (
            <ChevronRight className="w-3.5 h-3.5 shrink-0" />
          )}
          <span className="truncate">{title}</span>
          {badgeCount > 0 && (
            <span className="px-1.5 py-0.5 rounded-full text-[0.625rem] font-semibold bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] shrink-0">
              {badgeCount}
            </span>
          )}
          {subtitle && (
            <span className="text-[0.6875rem] font-normal text-[var(--rf-text-dim)] truncate ml-auto">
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
            className="text-[0.6875rem] text-[var(--rf-text-muted)] hover:text-[var(--rf-accent)] flex items-center gap-1 shrink-0 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
        )}
      </div>
      {isOpen && (
        <div className="px-3 pb-3 pt-1 border-t border-[var(--rf-border)]/60 space-y-2.5">
          {children}
        </div>
      )}
    </div>
  );
};
