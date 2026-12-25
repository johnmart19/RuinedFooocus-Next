import {
  useEffect,
  useRef,
  useState,
  type ComponentType,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { useDismiss } from "@/hooks/useDismiss";

/** A button that opens a small panel or a menu below (or above) itself. */
export function ChatPopover({
  icon: Icon,
  label,
  text,
  textClassName = "",
  role = "dialog",
  up = false,
  align = "left",
  width = "w-80",
  variant = "secondary",
  disabled,
  onOpen,
  children,
}: {
  icon: ComponentType<{ className?: string }>;
  /** What it opens: the tooltip and the name for screen readers. */
  label: string;
  /** Text on the button; without it the button shows only the icon. */
  text?: string;
  textClassName?: string;
  role?: "dialog" | "menu";
  up?: boolean;
  align?: "left" | "right";
  width?: string;
  variant?: "secondary" | "ghost";
  disabled?: boolean;
  onOpen?: () => void;
  children: (close: () => void) => ReactNode;
}) {
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  useDismiss(open, box, (byKey) => {
    setOpen(false);
    if (byKey) button.current?.focus();
  });
  useEffect(() => {
    if (open && role === "menu") panel.current?.querySelector("button")?.focus();
  }, [open, role]);

  const moveInMenu = (event: KeyboardEvent) => {
    if (role !== "menu" || (event.key !== "ArrowDown" && event.key !== "ArrowUp")) return;
    event.preventDefault();
    const items = [...(panel.current?.querySelectorAll<HTMLElement>("button:enabled") ?? [])];
    const step = event.key === "ArrowDown" ? 1 : -1;
    const at = items.indexOf(document.activeElement as HTMLElement);
    items[(at + step + items.length) % items.length]?.focus();
  };

  return (
    <div className="relative min-w-0" ref={box}>
      <button
        ref={button}
        type="button"
        disabled={disabled}
        aria-label={text && text !== label ? `${label}: ${text}` : label}
        aria-haspopup={role}
        aria-expanded={open}
        data-active={open}
        title={label}
        onClick={() => {
          if (!open) onOpen?.();
          setOpen(!open);
        }}
        className={`rf-btn-${variant} flex h-8 min-w-8 max-w-full cursor-pointer items-center justify-center gap-1.5 text-[0.8125rem] ${
          text ? "px-2.5" : ""
        }`}
      >
        <Icon className="h-4 w-4 shrink-0" />
        {text && <span className={`truncate ${textClassName}`}>{text}</span>}
      </button>
      {open && (
        <div
          ref={panel}
          role={role}
          aria-label={label}
          onKeyDown={moveInMenu}
          onClickCapture={(event) => {
            // The menu closes with its item: what the item opens can give the focus back here.
            if ((event.target as Element).closest('[role="menuitem"]')) button.current?.focus();
          }}
          className={`absolute z-40 max-h-[min(32rem,70vh)] max-w-[calc(100vw-2rem)] overflow-y-auto rounded-xl border border-[var(--rf-border-strong)] bg-[var(--rf-bg-panel)] p-1.5 shadow-xl ${width} ${
            up ? "bottom-full mb-2" : "top-full mt-1.5"
          } ${align === "right" ? "right-0" : "left-0"}`}
        >
          {children(() => setOpen(false))}
        </div>
      )}
    </div>
  );
}

/** One line of a menu: an icon and its name, ticked when it is a switch that is on. */
export function MenuItem({
  icon: Icon,
  label,
  hint,
  checked,
  disabled,
  onClick,
}: {
  icon: ComponentType<{ className?: string }>;
  label: string;
  hint?: string;
  checked?: boolean;
  disabled?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      role={checked === undefined ? "menuitem" : "menuitemcheckbox"}
      aria-checked={checked}
      disabled={disabled}
      title={hint}
      onClick={onClick}
      className="rf-btn-ghost flex min-h-9 w-full cursor-pointer items-center gap-2.5 px-2.5 py-1.5 text-left text-[0.8125rem]"
    >
      <Icon className="h-4 w-4 shrink-0" />
      <span className="min-w-0 flex-1 text-[var(--rf-text)]">{label}</span>
      {checked !== undefined && <SwitchTrack on={checked} />}
    </button>
  );
}

/** The drawn part of an on/off switch. */
export function SwitchTrack({ on }: { on: boolean }) {
  return (
    <span
      aria-hidden="true"
      className={`relative h-[1.125rem] w-8 shrink-0 rounded-full border transition-colors ${
        on
          ? "border-[var(--rf-accent-fill)] bg-[var(--rf-accent-fill)]"
          : "border-[var(--rf-edge)] bg-[var(--rf-bg-input)]"
      }`}
    >
      <span
        className={`absolute top-1/2 h-3 w-3 -translate-y-1/2 rounded-full transition-[left] ${
          on ? "left-[1.0625rem] bg-[var(--rf-on-accent)]" : "left-0.5 bg-[var(--rf-text-muted)]"
        }`}
      />
    </span>
  );
}

/** An on/off setting: its name, what it does, and the switch. */
export function SwitchRow({
  label,
  hint,
  checked,
  disabled,
  onChange,
}: {
  label: string;
  hint?: string;
  checked: boolean;
  disabled?: boolean;
  onChange: () => void;
}) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      aria-label={label}
      disabled={disabled}
      onClick={onChange}
      className="flex w-full cursor-pointer items-start justify-between gap-3 rounded-lg px-2.5 py-2 text-left hover:bg-[var(--rf-bg-hover)] disabled:cursor-not-allowed disabled:hover:bg-transparent"
    >
      <span className="min-w-0">
        <span className={`block text-[0.8125rem] font-medium ${disabled ? "opacity-60" : ""}`}>
          {label}
        </span>
        {hint && <span className="rf-hint block">{hint}</span>}
      </span>
      <span className={`mt-0.5 flex ${disabled ? "opacity-50" : ""}`}>
        <SwitchTrack on={checked} />
      </span>
    </button>
  );
}
