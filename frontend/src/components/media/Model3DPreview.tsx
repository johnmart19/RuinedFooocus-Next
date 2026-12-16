import { useEffect, useRef, useState } from "react";
import { Box, Download, Paintbrush, RotateCcw, Sun } from "lucide-react";

import { apiFetch, mediaUrl } from "@/api/client";
import { useResultActions } from "@/hooks/useResultActions";
import { useI18n } from "@/i18n/useI18n";
import type { MeshFormat, Shading, Viewer } from "./model3dScene";

const SHADING_KEY = "rf.model3d.shading";
const savedShading = (): Shading => {
  try {
    return window.localStorage.getItem(SHADING_KEY) === "lit" ? "lit" : "painted";
  } catch {
    return "painted";
  }
};

// Kept here, not imported, so the page does not load three.js until a model shows.
const EXPORT_FORMATS: MeshFormat[] = ["glb", "obj", "stl", "ply"];

type Count = Viewer["count"];

// Meshes (three.js loaders) and Gaussian splats (Spark); model3dScene.ts loads only
// when one is shown.
const VIEWABLE = new Set([
  "glb",
  "gltf",
  "obj",
  "ply",
  "stl",
  "3mf",
  "spz",
  "splat",
  "ksplat",
  "sog",
]);

/** Orbitable three.js preview of a 3D result; other formats get a download card. */
export function Model3DPreview({
  url,
  filename,
  className = "",
  fill = false,
}: {
  url: string;
  filename?: string;
  className?: string;
  /** Fill the parent's height (the Gallery's large viewer) instead of a fixed 22rem. */
  fill?: boolean;
}) {
  const { t } = useI18n();
  const actions = useResultActions();
  const [exporting, setExporting] = useState(false);
  const resolved = mediaUrl(url);
  const ext = ((filename || url).toLowerCase().split("?")[0].split(".").pop() || "").trim();
  const viewable = VIEWABLE.has(ext);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const viewerRef = useRef<Viewer | null>(null);
  const [loaded, setLoaded] = useState<{
    url: string;
    count: Count | null;
    memoryFull?: boolean;
  } | null>(null);
  const [freeing, setFreeing] = useState(false);
  // Bumped by Try again to mount the viewer once more.
  const [attempt, setAttempt] = useState(0);
  const [shading, setShading] = useState<Shading>(savedShading);
  const toggleShading = () => {
    const next: Shading = shading === "painted" ? "lit" : "painted";
    setShading(next);
    viewerRef.current?.setShading(next);
    try {
      window.localStorage.setItem(SHADING_KEY, next);
    } catch {
      // Private mode: the choice lasts this view only.
    }
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!viewable || !canvas) return;
    let cancelled = false;
    import("./model3dScene")
      .then(({ mountViewer }) =>
        mountViewer(canvas, resolved, ext, () => cancelled, savedShading()),
      )
      .then((viewer) => {
        if (cancelled) {
          viewer?.dispose();
          return;
        }
        viewerRef.current = viewer;
        setLoaded({
          url: resolved,
          count: viewer ? viewer.count : null,
          memoryFull: viewer?.memoryFull,
        });
      })
      .catch(() => {
        if (!cancelled) setLoaded({ url: resolved, count: null });
      });
    return () => {
      cancelled = true;
      viewerRef.current?.dispose();
      viewerRef.current = null;
    };
  }, [resolved, ext, viewable, attempt]);

  const current = loaded?.url === resolved ? loaded : null;
  const failed = current !== null && current.count === null;
  const countLabel = (count: Count) =>
    count.unit === "triangles"
      ? t("{count} triangles", { count: count.value.toLocaleString() })
      : count.unit === "splats"
        ? t("{count} splats", { count: count.value.toLocaleString() })
        : t("{count} points", { count: count.value.toLocaleString() });

  if (!viewable || failed) {
    return (
      <div
        className={`rf-panel rounded-xl p-6 flex flex-col items-center justify-center gap-3 text-center ${className}`}
        data-media-preview="3d"
      >
        <Box className="w-10 h-10 text-[var(--rf-accent)]" />
        <div className="space-y-0.5">
          <div className="text-xs font-semibold truncate max-w-xs">{filename || t("3D model")}</div>
          <div className="text-[0.6875rem] text-[var(--rf-text-muted)]">
            {ext.toUpperCase() || "3D"}
          </div>
        </div>
        <div className="flex gap-2">
          {viewable && (
            <button
              type="button"
              onClick={() => {
                setLoaded(null);
                setAttempt((n) => n + 1);
              }}
              className="rf-btn-secondary px-3 py-1.5 text-xs inline-flex items-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>{t("Try again")}</span>
            </button>
          )}
          <a
            href={resolved}
            download={filename}
            className="rf-btn-secondary px-3 py-1.5 text-xs inline-flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            <span>{t("Download")}</span>
          </a>
        </div>
      </div>
    );
  }

  return (
    <div
      className={`rf-panel rounded-xl p-2 space-y-2 w-full ${fill ? "h-full flex flex-col" : ""} ${className}`}
      data-media-preview="3d"
    >
      <div
        className={`relative bg-[var(--rf-bg-input)] rounded-lg overflow-hidden ${fill ? "flex-1 min-h-0" : ""}`}
      >
        <canvas
          ref={canvasRef}
          className={`block w-full ${fill ? "h-full" : "h-[22rem]"} cursor-grab active:cursor-grabbing touch-none`}
        />
        {!current && (
          <div className="absolute inset-0 flex items-center justify-center text-xs text-[var(--rf-text-muted)]">
            {t("Loading 3D preview...")}
          </div>
        )}
        {current?.memoryFull && (
          <div className="absolute inset-x-2 top-2 rounded-lg bg-black/80 px-3 py-2 text-xs text-white flex flex-wrap items-center gap-2">
            <span className="flex-1">
              {t(
                "Not enough GPU memory to show this model's textures, so it shows grey. ComfyUI may still hold memory from a generation.",
              )}
            </span>
            <button
              type="button"
              disabled={freeing}
              onClick={async () => {
                setFreeing(true);
                try {
                  await apiFetch("/api/v1/maintenance/unload-models", { method: "POST" });
                } catch {
                  // Retry anyway: memory may have been freed meanwhile.
                } finally {
                  setFreeing(false);
                  setLoaded(null);
                  setAttempt((n) => n + 1);
                }
              }}
              className="rf-btn-primary px-2.5 py-1 text-[0.6875rem] cursor-pointer disabled:opacity-50"
            >
              {t("Free GPU memory and retry")}
            </button>
          </div>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-[0.6875rem] text-[var(--rf-text-muted)]">
        <span className="truncate min-w-0 flex-[1_1_7rem]" title={filename}>
          {current?.count?.value
            ? `${filename || t("3D model")} · ${countLabel(current.count)}`
            : filename || t("3D model")}
        </span>
        <div className="flex flex-wrap items-center gap-1.5">
          {current?.count && current.count.unit !== "splats" && (
            <select
              value=""
              disabled={exporting}
              aria-label={t("Export as another format")}
              title={t("Export as another format")}
              onChange={async (e) => {
                const format = e.target.value as MeshFormat;
                const viewer = viewerRef.current;
                if (!format || !viewer?.exportAs) return;
                setExporting(true);
                try {
                  const bytes = await viewer.exportAs(format);
                  const base = (filename || "model").replace(/\.[^.]+$/, "");
                  await actions.saveBytes(bytes, `${base}.${format}`);
                } finally {
                  setExporting(false);
                }
              }}
              className="rf-input h-6 px-1 text-[0.6875rem] cursor-pointer"
            >
              <option value="">{exporting ? t("Exporting...") : t("Export as...")}</option>
              {EXPORT_FORMATS.filter((format) => format !== ext).map((format) => (
                <option key={format} value={format}>
                  {format.toUpperCase()}
                </option>
              ))}
            </select>
          )}
          {current?.count?.unit === "triangles" && (
            <button
              type="button"
              onClick={toggleShading}
              aria-pressed={shading === "lit"}
              title={
                shading === "painted"
                  ? t("Showing the textures as painted. Click to light the model.")
                  : t("Lit by the viewer. Click to show the textures as painted.")
              }
              className="rf-btn-secondary px-2 py-0.5 text-[0.6875rem] inline-flex items-center gap-1 cursor-pointer"
            >
              {shading === "painted" ? (
                <Paintbrush className="w-3 h-3" />
              ) : (
                <Sun className="w-3 h-3" />
              )}
              <span>{shading === "painted" ? t("As painted") : t("Lit")}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => viewerRef.current?.reset()}
            className="rf-btn-secondary px-2 py-0.5 text-[0.6875rem] inline-flex items-center gap-1 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            <span>{t("Reset view")}</span>
          </button>
          <a
            href={resolved}
            download={filename}
            className="rf-btn-secondary px-2 py-0.5 text-[0.6875rem] inline-flex items-center gap-1"
          >
            <Download className="w-3 h-3" />
            <span>{t("Download")}</span>
          </a>
        </div>
      </div>
    </div>
  );
}
