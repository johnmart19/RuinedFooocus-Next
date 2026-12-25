import { useEffect } from "react";
import { isTauri } from "@/api/client";

/** In the desktop app a page element that goes full screen (the Gallery's viewer, a video's
 * own button) fills only the window: the window goes full screen with it. */
export function useWindowFullscreen() {
  useEffect(() => {
    if (!isTauri()) return;
    const follow = async () => {
      try {
        const { getCurrentWindow } = await import("@tauri-apps/api/window");
        await getCurrentWindow().setFullscreen(Boolean(document.fullscreenElement));
      } catch {
        // Without the permission it still fills the window.
      }
    };
    // Closed while full screen, the window would open so again, without a way out.
    void follow();
    document.addEventListener("fullscreenchange", follow);
    return () => document.removeEventListener("fullscreenchange", follow);
  }, []);
}
