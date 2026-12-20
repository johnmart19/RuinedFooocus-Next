import { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
import type { ToolDownload } from "@/api/types";
import { useAppStore } from "@/stores/useAppStore";

/** Catalogue models each tool could use that are not on disk yet (size, estimated
 * VRAM), by tool: controlnet, depth-map, lotus-depth, krea-style, upscale...
 * Read again whenever a download finishes. */
export function useToolDownloads(): Record<string, ToolDownload[]> {
  const finished = useAppStore(
    (s) => Object.values(s.downloads).filter((d) => d.status === "completed").length,
  );
  const [data, setData] = useState<Record<string, ToolDownload[]>>({});
  useEffect(() => {
    let live = true;
    apiFetch<Record<string, ToolDownload[]>>("/api/v1/models/tool-downloads")
      .then((next) => {
        if (live) setData(next || {});
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, [finished]);
  return data;
}
