import { useEffect, useState, type RefObject } from "react";
import { nextStop } from "@/lib/focusOrder";

const STOPS = 'a[href], button, input, select, textarea, summary, [tabindex]:not([tabindex="-1"])';

/** Open dialogs, the topmost last: only that one keeps Tab. */
const open: Array<RefObject<HTMLElement | null>> = [];

/** A modal dialog's focus: it starts on [data-autofocus] or the box itself, Tab stays
 * inside, and it returns to what opened the dialog. */
export function useDialogFocus(box: RefObject<HTMLElement | null>) {
  // Before the dialog is drawn: a field with autoFocus takes the focus at once.
  const [opener] = useState(() => document.activeElement as HTMLElement | null);
  useEffect(() => {
    if (!box.current?.contains(document.activeElement))
      (box.current?.querySelector<HTMLElement>("[data-autofocus]") ?? box.current)?.focus({
        preventScroll: true,
      });
    open.push(box);
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Tab" || event.defaultPrevented) return;
      if (open.at(-1) !== box || !box.current) return;
      const stops = [...box.current.querySelectorAll<HTMLElement>(STOPS)].filter(
        (el) => el.tabIndex >= 0 && !el.matches(":disabled") && el.checkVisibility(),
      );
      const active = document.activeElement as HTMLElement | null;
      // Something inside that is no stop itself (the box, a scrolled area): the browser's step.
      if (
        active &&
        !stops.includes(active) &&
        active !== box.current &&
        box.current.contains(active)
      )
        return;
      const next = nextStop(stops, active, event.shiftKey);
      if (!next) return;
      event.preventDefault();
      next.focus();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      open.splice(open.indexOf(box), 1);
      opener?.focus?.({ preventScroll: true });
    };
  }, [box, opener]);
}
