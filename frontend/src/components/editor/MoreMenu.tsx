import { useEffect, useRef, useState, type ComponentType, type KeyboardEvent } from "react";
import { ChevronDown } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";

export interface MenuAction {
  icon: ComponentType<{ className?: string }>;
  label: string;
  hint?: string;
  disabled?: boolean;
  onSelect: () => void;
}

/** The less used actions behind one button. */
export function MoreMenu({ actions }: { actions: MenuAction[] }) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const items = () =>
    Array.from(root.current?.querySelectorAll<HTMLElement>('[role="menuitem"]:enabled') ?? []);

  useEffect(() => {
    if (!open) return;
    items()[0]?.focus();
    const outside = (event: MouseEvent) => {
      if (!root.current?.contains(event.target as Node)) setOpen(false);
    };
    document.addEventListener("mousedown", outside);
    return () => document.removeEventListener("mousedown", outside);
  }, [open]);

  const onKeyDown = (event: KeyboardEvent) => {
    if (!open) return;
    if (event.key === "Escape") {
      event.stopPropagation();
      setOpen(false);
      trigger.current?.focus();
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const list = items();
      const at = list.indexOf(document.activeElement as HTMLElement);
      const step = event.key === "ArrowDown" ? 1 : -1;
      list[(at + step + list.length) % list.length]?.focus();
    } else if (event.key === "Tab") {
      setOpen(false);
    }
  };

  return (
    <div ref={root} className="relative" onKeyDown={onKeyDown}>
      <button
        ref={trigger}
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        data-active={open}
        onClick={() => setOpen(!open)}
        className="rf-btn-ghost flex h-8 cursor-pointer items-center gap-1 px-2 text-xs"
      >
        {t("More")}
        <ChevronDown className="h-3.5 w-3.5" />
      </button>
      {open && (
        <div
          role="menu"
          aria-label={t("More")}
          className="absolute right-0 top-full z-40 mt-1 w-64 rounded-xl border border-[var(--rf-border-strong)] bg-[var(--rf-bg-panel)] p-1 shadow-2xl"
        >
          {actions.map(({ icon: Icon, label, hint, disabled, onSelect }) => (
            <button
              key={label}
              type="button"
              role="menuitem"
              disabled={disabled}
              onClick={() => {
                setOpen(false);
                onSelect();
              }}
              className="rf-btn-ghost flex w-full cursor-pointer items-start gap-2.5 px-2.5 py-2 text-left"
            >
              <Icon className="mt-0.5 h-4 w-4 shrink-0" />
              <span>
                <span className="block text-xs font-medium text-[var(--rf-text)]">{label}</span>
                {hint && <span className="rf-hint block">{hint}</span>}
              </span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
