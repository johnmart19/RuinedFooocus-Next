import { useLayoutEffect, useState, type CSSProperties, type RefObject } from "react";
import { placePopover } from "@/lib/placePopover";

/** Where a panel stands while it is open: at the button that was clicked, one of those that
 * match `buttons` (the sidebar's, the phone bar's, a page's own). */
export function usePopoverPlace(
  open: boolean,
  panel: RefObject<HTMLElement | null>,
  buttons: string,
): CSSProperties {
  const [place, setPlace] = useState<CSSProperties>({ visibility: "hidden" });
  useLayoutEffect(() => {
    if (!open) return;
    const triggers = [...document.querySelectorAll(buttons)].filter((el) => el.checkVisibility());
    const button = triggers.find((el) => el === document.activeElement) ?? triggers[0];
    const put = () => {
      const width = panel.current?.offsetWidth ?? 0;
      const box = button?.isConnected
        ? button.getBoundingClientRect()
        : { left: 0, top: 0, right: 0, bottom: 40 };
      setPlace(placePopover(box, width, { width: window.innerWidth, height: window.innerHeight }));
    };
    put();
    window.addEventListener("resize", put);
    return () => window.removeEventListener("resize", put);
  }, [open, panel, buttons]);
  return place;
}
