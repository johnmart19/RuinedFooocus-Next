interface Box {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

const GAP = 8;

/** Where a panel opens so that it stands at its button and inside the window: beside a
 * button in the lower half (the sidebar's foot), else below it. */
export function placePopover(
  button: Box,
  width: number,
  view: { width: number; height: number },
): { left: number; top?: number; bottom?: number; maxHeight: number } {
  const fit = (left: number) => Math.max(GAP, Math.min(left, view.width - width - GAP));
  if ((button.top + button.bottom) / 2 > view.height / 2) {
    const bottom = Math.max(GAP, view.height - button.bottom);
    return { left: fit(button.right + GAP), bottom, maxHeight: view.height - bottom - GAP };
  }
  const top = button.bottom + GAP;
  // In the right half the right edges line up.
  const rightHalf = (button.left + button.right) / 2 > view.width / 2;
  return {
    left: fit(rightHalf ? button.right - width : button.left),
    top,
    maxHeight: view.height - top - GAP,
  };
}
