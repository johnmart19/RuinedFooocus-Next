/** The event that asks whatever holds a field (an inspector tab, a collapsed
 * section) to show it. */
export const REVEAL_FIELD = "rf:reveal-field";

/**
 * Show and focus the control a validation issue is about: tabs and sections
 * that contain it open first (they listen for REVEAL_FIELD), then the control
 * scrolls into view, takes focus and is briefly highlighted. Controls carry
 * `data-rf-field="<field>"` (a space-separated list).
 */
export function revealField(field: string): void {
  window.dispatchEvent(new CustomEvent(REVEAL_FIELD, { detail: field }));
  // Two frames: one for the tab or section to open, one for it to render.
  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      const holder = document.querySelector<HTMLElement>(`[data-rf-field~="${CSS.escape(field)}"]`);
      if (!holder) return;
      holder.scrollIntoView({ block: "center", behavior: "smooth" });
      const target = holder.matches("input, textarea, select, button")
        ? holder
        : holder.querySelector<HTMLElement>(
            "input:not([type=hidden]), textarea, select, button, [tabindex]:not([tabindex='-1'])",
          );
      (target ?? holder).focus({ preventScroll: true });
      holder.classList.remove("rf-attention");
      void holder.offsetWidth; // Restart the highlight if it is already showing.
      holder.classList.add("rf-attention");
      window.setTimeout(() => holder.classList.remove("rf-attention"), 1600);
    }),
  );
}

/** Whether a reveal request is for one of these fields. */
export function isRevealFor(event: Event, fields: readonly string[]): boolean {
  return fields.includes(String((event as CustomEvent).detail));
}
