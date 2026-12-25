import { useEffect } from "react";
import { uploadMedia } from "@/api/client";
import { carriesFiles, leavesThePage } from "@/lib/fileDrop";
import { useAppStore } from "@/stores/useAppStore";

/**
 * Dropping an image anywhere outside a field opens it in the Editor. A drop on a
 * field (a reference, mask, preset, audio, video or 3D input) is handled by that
 * field and never reaches here.
 *
 * One path for the browser and the desktop app: the window sets
 * `dragDropEnabled: false`, because on Windows Tauri's native drop handler
 * replaces WebView2's HTML5 drag and drop, which the fields need. Dropped files
 * are uploaded, so this also works with a remote backend.
 */
export function useImageDrop(onError: (message: string) => void): void {
  const openInEditor = useAppStore((s) => s.openInEditor);
  const t = (text: string) => useAppStore.getState().messages[text] ?? text;

  useEffect(() => {
    const over = (event: DragEvent) => {
      if (carriesFiles(event.dataTransfer?.types)) event.preventDefault();
      else if (event.dataTransfer && leavesThePage(event.dataTransfer.types, event.target)) {
        event.preventDefault();
        event.dataTransfer.dropEffect = "none";
      }
    };
    const drop = (event: DragEvent) => {
      if (leavesThePage(event.dataTransfer?.types, event.target)) event.preventDefault();
      // Anything else (text in a field) and drops a field took are left alone.
      if (event.defaultPrevented || !carriesFiles(event.dataTransfer?.types)) return;
      // Never let the webview navigate to a dropped file.
      event.preventDefault();
      if (useAppStore.getState().bootstrap?.health?.guest) return; // No Editor for guests.
      const file = Array.from(event.dataTransfer?.files ?? []).find((f) =>
        f.type.startsWith("image/"),
      );
      if (!file) {
        onError(t("Drop an image here to edit it, or drop a file onto the field that uses it."));
        return;
      }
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
