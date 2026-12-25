import { hasWords } from "@/lib/hasWords";
import React, {
  useEffect,
  useEffectEvent,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";
import { Check, ChevronDown, Search } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";

interface SelectOption {
  value: string;
  label: string;
  /** More about it, below the label in the open list and in the button's tooltip. */
  detail?: string;
  disabled?: boolean;
  group?: string;
}

interface RfSelectProps {
  value: string;
  onChange: (value: string) => void;
  options: Array<string | SelectOption>;
  disabled?: boolean;
  className?: string;
  placeholder?: string;
  searchable?: boolean;
  ariaLabel?: string;
  /** For a <label htmlFor>. */
  id?: string;
  /** The list is at least this wide, for a short button with long choices. */
  menuWidth?: number;
  size?: "sm" | "md";
}

interface MenuPosition {
  top: number;
  left: number;
  width: number;
  maxHeight: number;
  openUp: boolean;
}

export const RfSelect: React.FC<RfSelectProps> = ({
  value,
  onChange,
  options,
  disabled = false,
  className = "",
  placeholder,
  searchable,
  ariaLabel,
  id,
  menuWidth = 160,
  size = "md",
}) => {
  const { t } = useI18n();
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const listboxId = useId();

  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [highlightIdx, setHighlightIdx] = useState(-1);
  const [pos, setPos] = useState<MenuPosition | null>(null);
  // Moved with the keys (or just opened): the list scrolls to it. Not after the mouse, which
  // points at what is in view.
  const follow = useRef(false);

  // Labels show in the user's language where they are registered UI text; names
  // (models, samplers, files) are not registered and stay as they are. A label built
  // from parts ("Model (F16 · ~5 GiB VRAM · Download)") translates part by part.
  const normalized = useMemo<SelectOption[]>(() => {
    const translated = (text: string) => {
      const whole = t(text);
      if (whole !== text || !text.includes(" · ")) return whole;
      return text
        .split(" · ")
        .map((part) =>
          part.replace(/^(\(?)(.*?)(\)?)$/, (_, open, words, close) => open + t(words) + close),
        )
        .join(" · ");
    };
    return options.map((item) => {
      const raw = typeof item === "string" ? { value: item, label: item } : item;
      // Server data can carry numbers ("auto", 8, 10): text, never a crashed page.
      const option = { ...raw, value: String(raw.value), label: String(raw.label ?? raw.value) };
      return {
        ...option,
        label: translated(option.label),
        detail: option.detail ? translated(option.detail) : undefined,
        group: option.group ? t(option.group) : option.group,
      };
    });
  }, [options, t]);

  const showSearch = searchable ?? normalized.length >= 12;

  const filtered = useMemo(() => {
    return normalized.filter((opt) => hasWords(query, opt.label, opt.value, opt.detail));
  }, [normalized, query]);

  const selectedOption = useMemo(
    () => normalized.find((opt) => opt.value === value) || null,
    [normalized, value],
  );

  const updatePosition = useEffectEvent(() => {
    const el = triggerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const spaceBelow = window.innerHeight - rect.bottom - 12;
    const spaceAbove = rect.top - 12;
    const openUp = spaceBelow < 220 && spaceAbove > spaceBelow;
    const maxHeight = Math.max(140, Math.min(288, openUp ? spaceAbove : spaceBelow));
    const width = Math.min(Math.max(rect.width, menuWidth), window.innerWidth - 16);
    const maxLeft = Math.max(8, window.innerWidth - width - 8);
    const left = Math.min(rect.left, maxLeft);
    const top = openUp ? rect.top - 4 : rect.bottom + 4;
    setPos({ top, left, width, maxHeight, openUp });
  });

  useLayoutEffect(() => {
    if (!open) return;
    updatePosition();
  }, [open, filtered.length]);

  const placed = pos !== null;
  useEffect(() => {
    if (!open || !placed || !follow.current) return;
    document.getElementById(`${listboxId}-${highlightIdx}`)?.scrollIntoView({ block: "nearest" });
  }, [open, placed, highlightIdx, listboxId]);

  useEffect(() => {
    if (!open) return;

    if (showSearch) {
      window.setTimeout(() => searchInputRef.current?.focus(), 0);
    }

    const onDocMouseDown = (e: MouseEvent) => {
      const target = e.target as Node;
      if (triggerRef.current?.contains(target) || menuRef.current?.contains(target)) {
        return;
      }
      setQuery("");
      setOpen(false);
    };
    const onScrollOrResize = (e: Event) => {
      if (menuRef.current && e.target instanceof Node && menuRef.current.contains(e.target)) {
        return;
      }
      updatePosition();
    };

    document.addEventListener("mousedown", onDocMouseDown);
    window.addEventListener("scroll", onScrollOrResize, true);
    window.addEventListener("resize", onScrollOrResize);
    return () => {
      document.removeEventListener("mousedown", onDocMouseDown);
      window.removeEventListener("scroll", onScrollOrResize, true);
      window.removeEventListener("resize", onScrollOrResize);
    };
  }, [open, showSearch]);

  // Opening highlights the current value; closing clears the filter text.
  const changeOpen = (next: boolean) => {
    if (next) {
      follow.current = true;
      const idx = filtered.findIndex((opt) => opt.value === value && !opt.disabled);
      setHighlightIdx(idx >= 0 ? idx : 0);
    } else {
      setQuery("");
    }
    setOpen(next);
  };

  const commitOption = (opt: SelectOption | undefined) => {
    if (!opt || opt.disabled) return;
    onChange(opt.value);
    changeOpen(false);
    triggerRef.current?.focus();
  };

  const moveHighlight = (delta: number) => {
    if (filtered.length === 0) return;
    let next = highlightIdx;
    for (let i = 0; i < filtered.length; i += 1) {
      next = (next + delta + filtered.length) % filtered.length;
      if (!filtered[next].disabled) {
        setHighlightIdx(next);
        return;
      }
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (disabled) return;
    follow.current = true;
    if (!open) {
      if (e.key === "ArrowDown" || e.key === "ArrowUp" || e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        changeOpen(true);
      }
      return;
    }
    if (e.key === "Escape") {
      e.preventDefault();
      changeOpen(false);
      triggerRef.current?.focus();
    } else if (e.key === "Tab") {
      // From the button on to the next control, as with the browser's own list.
      changeOpen(false);
      triggerRef.current?.focus();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      moveHighlight(1);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      moveHighlight(-1);
    } else if (e.key === "Home") {
      e.preventDefault();
      const first = filtered.findIndex((o) => !o.disabled);
      if (first >= 0) setHighlightIdx(first);
    } else if (e.key === "End") {
      e.preventDefault();
      for (let i = filtered.length - 1; i >= 0; i -= 1) {
        if (!filtered[i].disabled) {
          setHighlightIdx(i);
          break;
        }
      }
    } else if (e.key === "Enter") {
      e.preventDefault();
      if (highlightIdx >= 0 && highlightIdx < filtered.length) {
        commitOption(filtered[highlightIdx]);
      }
    }
  };

  const sizeClass =
    size === "sm"
      ? "px-2.5 py-1.5 text-[0.8125rem] min-h-[32px]"
      : "px-3 py-2 text-sm min-h-[38px]";

  const menu =
    open && pos
      ? createPortal(
          <div
            ref={menuRef}
            id={listboxId}
            role="listbox"
            onKeyDown={handleKeyDown}
            style={{
              position: "fixed",
              top: pos.openUp ? undefined : pos.top,
              bottom: pos.openUp ? window.innerHeight - pos.top : undefined,
              left: pos.left,
              width: pos.width,
              zIndex: 9999,
            }}
            className="bg-[var(--rf-bg-panel)] border border-[var(--rf-border-strong)] rounded-lg shadow-2xl overflow-hidden text-[var(--rf-text)]"
          >
            {showSearch && (
              <div className="p-1.5 border-b border-[var(--rf-border)] bg-[var(--rf-bg-sidebar)]">
                <div className="relative">
                  <Search className="w-3.5 h-3.5 text-[var(--rf-text-dim)] absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    ref={searchInputRef}
                    value={query}
                    onChange={(e) => {
                      setQuery(e.target.value);
                      setHighlightIdx(0);
                    }}
                    placeholder={t("Filter...")}
                    aria-label={t("Filter...")}
                    aria-controls={listboxId}
                    aria-activedescendant={
                      highlightIdx >= 0 ? `${listboxId}-${highlightIdx}` : undefined
                    }
                    className="rf-input w-full pl-7 pr-2 py-1 text-xs"
                  />
                </div>
              </div>
            )}
            <div style={{ maxHeight: pos.maxHeight }} className="overflow-y-auto p-1 space-y-0.5">
              {filtered.length === 0 ? (
                <div className="px-2.5 py-2 text-xs text-[var(--rf-text-dim)]">
                  {t("No matches")}
                </div>
              ) : (
                filtered.map((opt, idx) => {
                  const isSelected = opt.value === value;
                  const isHighlighted = idx === highlightIdx;
                  const prevGroup = idx > 0 ? filtered[idx - 1].group : undefined;
                  const showGroup = Boolean(opt.group && opt.group !== prevGroup);
                  return (
                    <React.Fragment key={`${opt.value}-${idx}`}>
                      {showGroup && (
                        <div className="px-2.5 pt-2 pb-0.5 text-xs font-medium text-[var(--rf-text-dim)]">
                          {opt.group}
                        </div>
                      )}
                      <button
                        type="button"
                        role="option"
                        id={`${listboxId}-${idx}`}
                        aria-selected={isSelected}
                        disabled={opt.disabled}
                        // Not "enter": the list scrolls under a mouse that lies still.
                        onMouseMove={() => {
                          follow.current = false;
                          if (!opt.disabled) setHighlightIdx(idx);
                        }}
                        onClick={() => commitOption(opt)}
                        className={`w-full text-left flex items-center justify-between gap-2 min-h-8 px-2.5 py-1.5 rounded-md text-[0.8125rem] transition-colors ${
                          opt.disabled
                            ? "opacity-45 cursor-not-allowed text-[var(--rf-text-dim)]"
                            : isSelected
                              ? `${isHighlighted ? "bg-[var(--rf-bg-selected)]" : "bg-[var(--rf-accent-soft)]"} text-[var(--rf-text)] font-medium cursor-pointer`
                              : isHighlighted
                                ? "bg-[var(--rf-bg-hover)] text-[var(--rf-text)] cursor-pointer"
                                : "text-[var(--rf-text)] hover:bg-[var(--rf-bg-hover)] cursor-pointer"
                        }`}
                      >
                        {/* Long names (model files) wrap rather than lose their end. */}
                        <span className="min-w-0 leading-snug [overflow-wrap:anywhere]">
                          {opt.label}
                          {opt.detail && (
                            <span className="block text-xs font-normal text-[var(--rf-text-muted)]">
                              {opt.detail}
                            </span>
                          )}
                        </span>
                        {isSelected && (
                          <Check className="w-3.5 h-3.5 text-[var(--rf-accent-text)] shrink-0" />
                        )}
                      </button>
                    </React.Fragment>
                  );
                })
              )}
            </div>
          </div>,
          document.body,
        )
      : null;

  return (
    <>
      <button
        ref={triggerRef}
        id={id}
        type="button"
        role="combobox"
        aria-expanded={open}
        aria-controls={listboxId}
        aria-haspopup="listbox"
        aria-activedescendant={
          open && highlightIdx >= 0 ? `${listboxId}-${highlightIdx}` : undefined
        }
        aria-label={ariaLabel}
        data-open={open ? "true" : "false"}
        disabled={disabled}
        onClick={() => !disabled && changeOpen(!open)}
        onKeyDown={handleKeyDown}
        className={`rf-input flex items-center justify-between gap-2 text-left cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${sizeClass} ${className}`}
      >
        <span
          title={
            selectedOption?.detail
              ? `${selectedOption.label}\n${selectedOption.detail}`
              : selectedOption?.label
          }
          className={`truncate ${selectedOption ? "" : "text-[var(--rf-text-dim)]"}`}
        >
          {selectedOption ? selectedOption.label : (placeholder ?? t("Select..."))}
        </span>
        <ChevronDown
          className={`w-3.5 h-3.5 text-[var(--rf-text-muted)] shrink-0 transition-transform duration-150 ${
            open ? "rotate-180" : ""
          }`}
        />
      </button>
      {menu}
    </>
  );
};
