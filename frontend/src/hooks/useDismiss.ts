import { useEffect, useEffectEvent, type RefObject } from "react";

/** Closes a popover or dialog on Escape or a click outside `box`. An open dropdown
 * inside it answers first, and the key never also stops a running job. */
export function useDismiss(
  open: boolean,
  box: RefObject<HTMLElement | null>,
  onClose: (byKey: boolean) => void,
  /** The buttons that open it: they close it themselves. */
  buttons = "",
) {
  const close = useEffectEvent(onClose);
  useEffect(() => {
    if (!open) return;
    const onPointer = (event: PointerEvent) => {
      const target = event.target as Element;
      // A dropdown's list lies in the page body, outside the box it belongs to.
      if (box.current?.contains(target) || target.closest?.('[role="listbox"]')) return;
      if (buttons && target.closest?.(buttons)) return;
      close(false);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      const target = event.target as Element | null;
      if (target?.closest?.('[role="listbox"], [role="combobox"][aria-expanded="true"]')) return;
      event.preventDefault();
      event.stopPropagation();
      close(true);
      if (buttons)
        [...document.querySelectorAll<HTMLElement>(buttons)]
          .find((button) => button.checkVisibility())
          ?.focus();
    };
    document.addEventListener("pointerdown", onPointer);
    document.addEventListener("keydown", onKey, true);
    return () => {
      document.removeEventListener("pointerdown", onPointer);
      document.removeEventListener("keydown", onKey, true);
    };
  }, [open, box, buttons]);
}
