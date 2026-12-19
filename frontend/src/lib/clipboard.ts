/**
 * Put text on the clipboard; throws when the browser refuses.
 *
 * The Clipboard API needs a secure page (localhost or HTTPS) and the browser's
 * permission. RF opened from another computer over plain HTTP has no
 * `navigator.clipboard`, and some embedded browsers deny the write, so this falls
 * back to the copy command on a hidden text field, then restores focus and selection.
 */
export async function writeClipboard(text: string): Promise<void> {
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
      return;
    }
  } catch {
    // Denied: try the copy command below.
  }
  const focused = document.activeElement as HTMLElement | null;
  const selection = document.getSelection();
  const range = selection && selection.rangeCount ? selection.getRangeAt(0) : null;
  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  area.style.pointerEvents = "none";
  document.body.appendChild(area);
  area.select();
  let copied = false;
  try {
    copied = document.execCommand("copy");
  } finally {
    area.remove();
    focused?.focus?.();
    if (selection && range) {
      selection.removeAllRanges();
      selection.addRange(range);
    }
  }
  if (!copied) throw new Error("The clipboard is not available.");
}
