/** Follows a drag until the pointer is let go, or taken away (a touch that became a scroll). */
export function followDrag(onMove: (event: PointerEvent) => void, onEnd: () => void) {
  const end = () => {
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", end);
    window.removeEventListener("pointercancel", end);
    onEnd();
  };
  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", end);
  window.addEventListener("pointercancel", end);
}
