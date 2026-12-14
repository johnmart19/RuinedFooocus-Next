/** Where Escape belongs to the control: typing, a dialog, an open list or menu. */
const OWNS_ESCAPE =
  'input, textarea, select, [contenteditable="true"], [role="dialog"], [role="listbox"], [role="menu"]';

/** Whether a key press is the Stop shortcut: an Escape that nothing else handled
 * (a dropdown or dialog closing) and that was not pressed inside a control that
 * uses Escape itself. */
export function isStopShortcut(event: {
  key: string;
  defaultPrevented: boolean;
  target: EventTarget | null;
}): boolean {
  if (event.key !== "Escape" || event.defaultPrevented) return false;
  const target = event.target as { closest?: (selector: string) => unknown } | null;
  return !target?.closest?.(OWNS_ESCAPE);
}
