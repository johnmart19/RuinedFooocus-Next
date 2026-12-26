import { useEffect, useRef, useState } from "react";
import { Box, Download, Grid3x3, Layers, Paintbrush, RotateCcw, Sun } from "lucide-react";

import { apiFetch, mediaUrl } from "@/api/client";
import { DownloadLink } from "@/components/media/DownloadLink";
import { RfSelect } from "@/components/RfSelect";
import { useResultActions } from "@/hooks/useResultActions";
import { useI18n } from "@/i18n/useI18n";
import { pathFromMediaUrl } from "@/lib/handoff";
import { model3dPoster } from "@/lib/model3dPoster";
import { modelFile, type ModelStep } from "@/lib/modelFile";
import { useAppStore } from "@/stores/useAppStore";
import type { LightPreset, MeshFormat, Shading, StudioRenderOptions, Viewer } from "./model3dScene";

const SHADING_KEY = "rf.model3d.shading";
const savedShading = (): Shading => {
  try {
    const v = window.localStorage.getItem(SHADING_KEY);
    return v === "lit" || v === "clay" || v === "wireframe" ? v : "painted";
  } catch {
    return "painted";
  }
};

const LIGHT_PRESETS: LightPreset[] = ["neutral", "warm", "cool", "rim"];

const RENDER_PRESETS: Array<{
  id: string;
  options: StudioRenderOptions;
}> = [
  {
    id: "studio-2k-dark",
    options: { width: 2048, height: 2048, background: "dark", shading: "lit" },
  },
  {
    id: "studio-4k-dark",
    options: { width: 4096, height: 4096, background: "dark", shading: "lit" },
  },
  {
    id: "studio-2k-light",
    options: { width: 2048, height: 2048, background: "light", shading: "lit" },
  },
  {
    id: "studio-2k-alpha",
    options: { width: 2048, height: 2048, background: "transparent", shading: "lit" },
  },
  {
    id: "studio-4k-alpha",
    options: { width: 4096, height: 4096, background: "transparent", shading: "lit" },
  },
  { id: "current-2k-dark", options: { width: 2048, height: 2048, background: "dark" } },
];

// Kept here, not imported, so the page does not load three.js until a model shows.
const EXPORT_FORMATS: MeshFormat[] = ["glb", "obj", "stl", "ply"];

type Count = Viewer["count"];

/** A format the backend exports a GLB/glTF to, textures and materials kept. */
interface ServerExport {
  format: string;
  label: string;
  extension: string;
  textures: boolean;
  /** Programs the format opens in (Blender, Unity, Godot...). */
  apps: string[];
}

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

/** The model's Gallery picture, until the model itself can be turned. */
function WaitingPicture({ path, url, ext }: { path: string; url: string; ext: string }) {
  const [src, setSrc] = useState<string | null>(() => mediaUrl(path, { thumb: true }));
  const [asked, setAsked] = useState(false);
  if (!src) return null;
  return (
    <img
      src={src}
      alt=""
      onError={() => {
        setSrc(null);
        // Not made yet. Other formats would be opened twice for it.
        if (asked || (ext !== "glb" && ext !== "stl")) return;
        setAsked(true);
        void model3dPoster(path, url, path).then(setSrc);
      }}
      className="absolute inset-0 h-full w-full object-contain opacity-60"
    />
  );
}

/** Orbitable three.js preview of a 3D result; other formats get a download card. */
export function Model3DPreview({
  url,
  path,
  filename,
  className = "",
  fill = false,
}: {
  url: string;
  /** The file on disk, for the backend's exports (read from the URL when left out). */
  path?: string;
  filename?: string;
  className?: string;
  /** Fill the parent's height (the Gallery's large viewer) instead of a fixed 22rem. */
  fill?: boolean;
}) {
  const { t } = useI18n();
  const actions = useResultActions();
  const pushToast = useAppStore((s) => s.pushToast);
  const locale = useAppStore((s) => s.locale);
  const [exporting, setExporting] = useState(false);
  const [rendering, setRendering] = useState(false);
  const filePath = path || pathFromMediaUrl(url);
  // The backend's exports (with textures, for Blender, Unity...); the viewer's own
  // exports cover the rest.
  const [serverExports, setServerExports] = useState<{
    path: string;
    list: ServerExport[];
  } | null>(null);
  useEffect(() => {
    if (!filePath) return;
    let alive = true;
    apiFetch<{ formats: ServerExport[] }>(
      `/api/v1/media/mesh-export-formats?path=${encodeURIComponent(filePath)}`,
    )
      .then((res) => alive && setServerExports({ path: filePath, list: res.formats || [] }))
      .catch(() => alive && setServerExports({ path: filePath, list: [] }));
    return () => {
      alive = false;
    };
  }, [filePath]);
  const serverList = serverExports?.path === filePath ? serverExports.list : [];
  const exportOnServer = async (format: string) => {
    const out = await apiFetch<{
      path: string;
      url: string;
      filename: string;
      warnings?: string[];
    }>("/api/v1/media/mesh-export", {
      method: "POST",
      body: JSON.stringify({ path: filePath, format }),
    });
    for (const warning of out.warnings || []) pushToast("warning", warning);
    await actions.save(out);
  };
  const resolved = mediaUrl(url);
  const ext = ((filename || url).toLowerCase().split("?")[0].split(".").pop() || "").trim();
  const viewable = VIEWABLE.has(ext);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  /** The canvas the last viewer was made on. */
  const usedCanvas = useRef<HTMLCanvasElement | null>(null);
  const viewerRef = useRef<Viewer | null>(null);
  const [loaded, setLoaded] = useState<{
    url: string;
    count: Count | null;
    memoryFull?: boolean;
    /** The light copy is shown, not the file itself. */
    light?: boolean;
    animations?: string[];
  } | null>(null);
  const [step, setStep] = useState<{ name: ModelStep; share: number } | null>(null);
  // The file whose own triangles and pictures were asked for.
  const [fullFor, setFullFor] = useState("");
  const full = fullFor === resolved;
  const [freeing, setFreeing] = useState(false);
  // Bumped by Try again to mount the viewer once more.
  const [attempt, setAttempt] = useState(0);
  const [shading, setShading] = useState<Shading>(savedShading);
  const [lightPreset, setLightPreset] = useState<LightPreset>("neutral");
  const [animation, setAnimation] = useState<{ url: string; name: string } | null>(null);
  const playing = animation?.url === resolved ? animation.name : "";
  const toggleShading = () => {
    const order: Shading[] = ["painted", "lit", "clay", "wireframe"];
    const next: Shading = order[(order.indexOf(shading) + 1) % order.length];
    setShading(next);
    viewerRef.current?.setShading(next);
    try {
      window.localStorage.setItem(SHADING_KEY, next);
    } catch {
      // Private mode: the choice lasts this view only.
    }
  };
  const lightPresetLabel = (preset: LightPreset) => {
    switch (preset) {
      case "warm":
        return t("Warm studio");
      case "cool":
        return t("Cool studio");
      case "rim":
        return t("Dramatic rim");
      default:
        return t("Neutral studio");
    }
  };
  const renderPresetLabel = (id: string) => {
    switch (id) {
      case "studio-2k-dark":
        return t("Studio 2K (2048×2048)");
      case "studio-4k-dark":
        return t("Studio 4K (4096×4096)");
      case "studio-2k-light":
        return t("Studio 2K · Light");
      case "studio-2k-alpha":
        return t("Studio 2K · Transparent");
      case "studio-4k-alpha":
        return t("Studio 4K · Transparent");
      default:
        return t("Current shading · 2K");
    }
  };

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!viewable || !canvas) return;
    if (usedCanvas.current === canvas) {
      // The page is shown again: its viewer gave this canvas's WebGL context back for good.
      setLoaded(null);
      setAttempt((n) => n + 1);
      return;
    }
    usedCanvas.current = canvas;
    let cancelled = false;
    setStep(null);
    const watch = (name: ModelStep, share: number) => {
      if (!cancelled) setStep({ name, share });
    };
    Promise.all([modelFile(resolved, filePath || "", ext, watch, full), import("./model3dScene")])
      .then(async ([file, { mountViewer }]) => {
        if (cancelled) return;
        const viewer = await mountViewer(
          canvas,
          file.bytes,
          resolved,
          ext,
          () => cancelled,
          savedShading(),
        );
        if (cancelled) {
          viewer?.dispose();
          return;
        }
        viewerRef.current = viewer;
        const own = file.light && file.triangles;
        setLoaded({
          url: resolved,
          count: viewer && own ? { value: own, unit: "triangles" } : (viewer?.count ?? null),
          memoryFull: viewer?.memoryFull,
          animations: viewer?.animations,
          light: file.light,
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
  }, [resolved, filePath, ext, viewable, attempt, full]);

  const current = loaded?.url === resolved ? loaded : null;
  const failed = current !== null && current.count === null;
  const countLabel = (count: Count) =>
    count.unit === "triangles"
      ? t("{count} triangles", { count: count.value.toLocaleString(locale) })
      : count.unit === "splats"
        ? t("{count} splats", { count: count.value.toLocaleString(locale) })
        : t("{count} points", { count: count.value.toLocaleString(locale) });

  if (!viewable || failed) {
    return (
      <div
        className={`rf-panel rounded-xl p-6 flex flex-col items-center justify-center gap-3 text-center ${className}`}
        data-media-preview="3d"
      >
        <Box aria-hidden className="w-8 h-8 text-[var(--rf-text-dim)]" />
        <div className="space-y-0.5">
          <div className="text-sm font-medium [overflow-wrap:anywhere]">
            {viewable
              ? t("This 3D file cannot be shown")
              : t("There is no preview for {format} files", { format: ext.toUpperCase() || "3D" })}
          </div>
          <div className="rf-hint [overflow-wrap:anywhere]">{filename || t("3D model")}</div>
        </div>
        <div className="flex flex-wrap justify-center gap-2">
          {viewable && (
            <button
              type="button"
              onClick={() => {
                setLoaded(null);
                setAttempt((n) => n + 1);
              }}
              className="rf-btn-secondary min-h-8 px-3 text-xs inline-flex items-center gap-1.5 cursor-pointer"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>{t("Try again")}</span>
            </button>
          )}
          <DownloadLink
            url={url}
            filename={filename || "model.glb"}
            path={path}
            className="rf-btn-secondary min-h-8 px-3 text-xs inline-flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            <span>{t("Download")}</span>
          </DownloadLink>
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
        className={`relative rounded-lg overflow-hidden ${fill ? "flex-1 min-h-0" : ""}`}
        style={{
          background: "radial-gradient(circle at 50% 42%, #596071 0%, #363b47 62%, #23262e 100%)",
        }}
      >
        <canvas
          // A closed viewer gives its WebGL context back for good: each one needs a new canvas.
          key={`${attempt}:${full}:${resolved}`}
          ref={canvasRef}
          className={`block w-full ${fill ? "h-full" : "h-[22rem]"} cursor-grab active:cursor-grabbing touch-none`}
        />
        {!current && (
          <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-xs text-white">
            {filePath && <WaitingPicture key={filePath} path={filePath} url={url} ext={ext} />}
            <div
              className="absolute inset-x-0 bottom-0 space-y-1.5 bg-black/60 px-3 py-2"
              role="status"
            >
              <div>
                {step?.name === "make"
                  ? t("Preparing a light copy for viewing (only once)...")
                  : t("Loading 3D preview...")}
              </div>
              {step && (
                <div className="h-1 overflow-hidden rounded-full bg-white/20">
                  <div
                    className="h-full bg-[var(--rf-accent)]"
                    style={{ width: `${Math.round(step.share * 100)}%` }}
                  />
                </div>
              )}
            </div>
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
              className="rf-btn-primary min-h-8 px-2.5 text-xs cursor-pointer disabled:opacity-50"
            >
              {t("Free GPU memory and retry")}
            </button>
          </div>
        )}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 px-1 text-xs text-[var(--rf-text-muted)]">
        <span className="truncate min-w-0 flex-[1_1_7rem]" title={filename}>
          {current?.count?.value
            ? `${filename || t("3D model")} · ${countLabel(current.count)}`
            : filename || t("3D model")}
        </span>
        <div className="flex flex-wrap items-center gap-1.5">
          {(serverList.length > 0 || (current?.count && current.count.unit !== "splats")) && (
            <RfSelect
              size="sm"
              value=""
              disabled={exporting}
              ariaLabel={t("Export as another format")}
              placeholder={exporting ? t("Exporting...") : t("Export as...")}
              menuWidth={280}
              onChange={async (choice) => {
                const [where, format] = choice.split(":");
                if (!format) return;
                setExporting(true);
                try {
                  if (where === "server") {
                    await exportOnServer(format);
                    return;
                  }
                  const viewer = viewerRef.current;
                  if (!viewer?.exportAs) return;
                  const bytes = await viewer.exportAs(format as MeshFormat);
                  const base = (filename || "model").replace(/\.[^.]+$/, "");
                  await actions.saveBytes(bytes, `${base}.${format}`);
                } catch (err) {
                  pushToast(
                    "error",
                    t("Could not export as {format}: {reason}", {
                      format: format.toUpperCase(),
                      reason: err instanceof Error ? err.message : String(err),
                    }),
                  );
                } finally {
                  setExporting(false);
                }
              }}
              options={[
                ...serverList.map((item) => ({
                  value: `server:${item.format}`,
                  label: `${item.label} · ${item.apps.slice(0, 3).join(", ")}`,
                  group: "For Blender, Unity and other 3D apps",
                })),
                ...(current?.count && current.count.unit !== "splats" && !current.light
                  ? EXPORT_FORMATS.filter(
                      (format) =>
                        format !== ext && !serverList.some((item) => item.format === format),
                    ).map((format) => ({
                      value: `client:${format}`,
                      label: format.toUpperCase(),
                      group: serverList.length ? "Other formats" : undefined,
                    }))
                  : []),
              ]}
            />
          )}
          {current?.count?.unit === "triangles" && (
            <RfSelect
              size="sm"
              value=""
              disabled={rendering}
              ariaLabel={t("Render the current camera view as a high-resolution studio PNG")}
              placeholder={rendering ? t("Rendering...") : t("Render PNG...")}
              menuWidth={220}
              onChange={async (choice) => {
                const preset = RENDER_PRESETS.find((p) => p.id === choice);
                if (!preset || !viewerRef.current) return;
                setRendering(true);
                try {
                  const bytes = await viewerRef.current.renderPng(preset.options);
                  const base = (filename || "model").replace(/\.[^.]+$/, "");
                  await actions.saveBytes(bytes, `${base}_${preset.id}.png`);
                } catch (err) {
                  pushToast(
                    "error",
                    t("Could not render PNG: {reason}", {
                      reason: err instanceof Error ? err.message : String(err),
                    }),
                  );
                } finally {
                  setRendering(false);
                }
              }}
              options={RENDER_PRESETS.map((preset) => ({
                value: preset.id,
                label: renderPresetLabel(preset.id),
              }))}
            />
          )}
          {Boolean(current?.animations?.length) && (
            <RfSelect
              size="sm"
              value={playing}
              ariaLabel={t("Animation")}
              onChange={(name) => {
                setAnimation({ url: resolved, name });
                viewerRef.current?.play(name || null);
              }}
              options={[
                { value: "", label: t("Standing still") },
                ...(current?.animations ?? []).map((name) => ({ value: name, label: name })),
              ]}
            />
          )}
          {current?.count?.unit === "triangles" && (shading === "lit" || shading === "clay") && (
            <RfSelect
              size="sm"
              value={lightPreset}
              ariaLabel={t("Studio lighting preset")}
              onChange={(choice) => {
                const next = choice as LightPreset;
                setLightPreset(next);
                viewerRef.current?.setLightPreset(next);
              }}
              options={LIGHT_PRESETS.map((preset) => ({
                value: preset,
                label: lightPresetLabel(preset),
              }))}
            />
          )}
          {current?.count?.unit === "triangles" && (
            <button
              type="button"
              onClick={toggleShading}
              aria-pressed={shading !== "painted"}
              title={
                shading === "painted"
                  ? t("Showing the textures as painted. Click for studio lighting.")
                  : shading === "lit"
                    ? t("Studio lighting with reflections and shadows. Click for clay view.")
                    : shading === "clay"
                      ? t("Clay surface view. Click for wireframe view.")
                      : t("Wireframe topology view. Click to show textures as painted.")
              }
              className="rf-btn-secondary min-h-8 px-2.5 text-xs inline-flex items-center gap-1.5 cursor-pointer"
            >
              {shading === "painted" ? (
                <Paintbrush className="w-3 h-3" />
              ) : shading === "lit" ? (
                <Sun className="w-3 h-3" />
              ) : shading === "clay" ? (
                <Box className="w-3 h-3" />
              ) : (
                <Grid3x3 className="w-3 h-3" />
              )}
              <span>
                {shading === "painted"
                  ? t("As painted")
                  : shading === "lit"
                    ? t("Studio")
                    : shading === "clay"
                      ? t("Clay")
                      : t("Wireframe")}
              </span>
            </button>
          )}
          {(current?.light || (full && current)) && (
            <button
              type="button"
              aria-pressed={full}
              onClick={() => {
                setLoaded(null);
                setFullFor(full ? "" : resolved);
              }}
              title={t(
                "You are looking at a light copy, which loads fast. Exports and Download always use the full model.",
              )}
              className={`rf-btn-secondary min-h-8 px-2.5 text-xs inline-flex items-center gap-1.5 cursor-pointer ${full ? "text-[var(--rf-accent)]" : ""}`}
            >
              <Layers className="w-3 h-3" />
              <span>{t("Full detail")}</span>
            </button>
          )}
          <button
            type="button"
            onClick={() => viewerRef.current?.reset()}
            className="rf-btn-secondary min-h-8 px-2.5 text-xs inline-flex items-center gap-1.5 cursor-pointer"
          >
            <RotateCcw className="w-3 h-3" />
            <span>{t("Reset view")}</span>
          </button>
          <DownloadLink
            url={url}
            filename={filename || "model.glb"}
            path={path}
            className="rf-btn-secondary min-h-8 px-2.5 text-xs inline-flex items-center gap-1.5"
          >
            <Download className="w-3 h-3" />
            <span>{t("Download")}</span>
          </DownloadLink>
        </div>
      </div>
    </div>
  );
}
