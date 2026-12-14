import { useEffect } from "react";
import { isTauri, uploadMedia } from "@/api/client";
import { useAppStore } from "@/stores/useAppStore";

const IMAGE_FILE = /\.(png|jpe?g|webp|bmp|gif|tiff?|exr|avif)$/i;

/** Dropping an image file anywhere on the window opens it in the Editor. The desktop
 * app receives file paths from Tauri; a browser uploads the dropped file. */
export function useImageDrop(onError: (message: string) => void): void {
  const openInEditor = useAppStore((s) => s.openInEditor);

  useEffect(() => {
    if (isTauri()) {
      let cancelled = false;
      let unlisten: (() => void) | undefined;
      void import("@tauri-apps/api/webview").then(async ({ getCurrentWebview }) => {
        const stop = await getCurrentWebview().onDragDropEvent((event) => {
          if (event.payload.type !== "drop") return;
          const path = event.payload.paths.find((p) => IMAGE_FILE.test(p));
          if (path) openInEditor(path);
        });
        if (cancelled) stop();
        else unlisten = stop;
      });
      return () => {
        cancelled = true;
        unlisten?.();
      };
    }

    const over = (event: DragEvent) => {
      if (event.dataTransfer?.types.includes("Files")) event.preventDefault();
    };
    const drop = (event: DragEvent) => {
      const file = Array.from(event.dataTransfer?.files ?? []).find((f) =>
        f.type.startsWith("image/"),
      );
      if (!file) return;
      event.preventDefault();
      uploadMedia(file)
        .then((res) => openInEditor(res.path))
        .catch((err: unknown) => onError(err instanceof Error ? err.message : String(err)));
    };
    window.addEventListener("dragover", over);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", over);
      window.removeEventListener("drop", drop);
    };
  }, [openInEditor, onError]);
}
