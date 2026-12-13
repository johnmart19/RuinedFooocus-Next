import React, { useEffect, useState } from "react";
import {
  Undo2,
  Redo2,
  Upload,
  Sparkles,
  Play,
  BarChart3,
  SkipForward,
  XCircle,
  Loader2,
} from "lucide-react";
import { apiFetch, mediaUrl, uploadMedia } from "@/api/client";
import type { EditorSnapshot } from "@/api/types";
import { EditorCanvas, type CanvasMode } from "@/components/editor/EditorCanvas";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

type EditorAction =
  | "edit"
  | "inpaint"
  | "upscale"
  | "rembg"
  | "depth-map"
  | "restore-seedvr2"
  | "adjust-image"
  | "paint";

export const EditorPage: React.FC = () => {
  const { t } = useI18n();
  const bootstrap = useAppStore((s) => s.bootstrap);
  const pushToast = useAppStore((s) => s.pushToast);
  const pendingEditorPath = useAppStore((s) => s.pendingEditorPath);
  const clearPendingEditorPath = useAppStore((s) => s.clearPendingEditorPath);

  const [snapshot, setSnapshot] = useState<EditorSnapshot | null>(null);
  const [action, setAction] = useState<EditorAction>("edit");
  const [prompt, setPrompt] = useState("");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [checkpoint, setCheckpoint] = useState("");
  const [strength, setStrength] = useState(0.55);
  const [upscaler, setUpscaler] = useState("2× General (RealESRGAN)");
  const [maskData, setMaskData] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [histogram, setHistogram] = useState<Record<string, unknown> | null>(null);

  useEffect(() => {
    if (!checkpoint && bootstrap?.selected_checkpoint) {
      setCheckpoint(bootstrap.selected_checkpoint);
    }
  }, [bootstrap]);

  const openSession = async (source: "latest" | "gallery" | "upload", path?: string) => {
    try {
      const snap = await apiFetch<EditorSnapshot>("/api/v1/editor/sessions", {
        method: "POST",
        body: JSON.stringify({ source, path }),
      });
      setSnapshot(snap);
      setHistogram(null);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not open Editor image.");
    }
  };

  useEffect(() => {
    if (pendingEditorPath) {
      const target = pendingEditorPath;
      clearPendingEditorPath();
      openSession("gallery", target);
    } else if (!snapshot && bootstrap) {
      openSession("latest").catch(() => {});
    }
  }, [pendingEditorPath, bootstrap]);

  const canvasMode: CanvasMode =
    action === "inpaint" ? "mask" : action === "paint" ? "paint" : "view";

  const handleRun = async () => {
    if (!snapshot || busy) return;
    if (action === "paint") {
      pushToast("info", t("Use 'Apply painting' in the canvas toolbar to commit brushstrokes."));
      return;
    }
    setBusy(true);
    try {
      const res = await apiFetch<{ snapshot: EditorSnapshot }>(
        `/api/v1/editor/sessions/${snapshot.session_id}/run`,
        {
          method: "POST",
          body: JSON.stringify({
            action,
            prompt,
            negative_prompt: negativePrompt,
            checkpoint,
            mask_data: action === "inpaint" ? maskData : null,
            strength,
            tool_resource: action === "upscale" ? upscaler : undefined,
          }),
        }
      );
      setSnapshot(res.snapshot);
      setMaskData(null);
      pushToast("success", t("Edit step completed."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Edit failed.");
    } finally {
      setBusy(false);
    }
  };

  const handleUndo = async () => {
    if (!snapshot?.can_undo) return;
    try {
      const snap = await apiFetch<EditorSnapshot>(
        `/api/v1/editor/sessions/${snapshot.session_id}/undo`,
        { method: "POST" }
      );
      setSnapshot(snap);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Undo failed");
    }
  };

  const handleRedo = async () => {
    if (!snapshot?.can_redo) return;
    try {
      const snap = await apiFetch<EditorSnapshot>(
        `/api/v1/editor/sessions/${snapshot.session_id}/redo`,
        { method: "POST" }
      );
      setSnapshot(snap);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Redo failed");
    }
  };

  const wf = snapshot?.guided_workflow;

  return (
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
      {/* Left/Center Canvas Area */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col p-3 md:p-4 gap-3">
        {/* Source & History Bar */}
        <div className="rf-panel rounded-xl px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <button
              onClick={() => openSession("latest")}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" />
              <span>{t("Latest generated")}</span>
            </button>
            <label className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer">
              <Upload className="w-3.5 h-3.5" />
              <span>{t("Upload")}</span>
              <input
                type="file"
                accept="image/*"
                className="hidden"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  if (!file) return;
                  const uploaded = await uploadMedia(file);
                  await openSession("upload", uploaded.path);
                }}
              />
            </label>
          </div>

          <div className="flex items-center gap-1.5">
            <button
              onClick={handleUndo}
              disabled={!snapshot?.can_undo || busy}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
            >
              <Undo2 className="w-3.5 h-3.5" />
              <span>{t("Undo")}</span>
            </button>
            <button
              onClick={handleRedo}
              disabled={!snapshot?.can_redo || busy}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
            >
              <Redo2 className="w-3.5 h-3.5" />
              <span>{t("Redo")}</span>
            </button>
            <button
              disabled={!snapshot || busy}
              onClick={async () => {
                if (!snapshot) return;
                try {
                  const data = await apiFetch<Record<string, unknown>>(
                    `/api/v1/editor/sessions/${snapshot.session_id}/histogram`,
                    { method: "POST" }
                  );
                  setHistogram(data);
                } catch (err) {
                  pushToast("error", err instanceof Error ? err.message : "Histogram failed");
                }
              }}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
            >
              <BarChart3 className="w-3.5 h-3.5" />
              <span>{t("Histogram")}</span>
            </button>
          </div>
        </div>

        {snapshot ? (
          <EditorCanvas
            imageUrl={mediaUrl(snapshot.current_url)}
            originalUrl={mediaUrl(snapshot.original_url)}
            mode={canvasMode}
            onExportMask={setMaskData}
            onApplyPaint={async (dataUrl) => {
              const updated = await apiFetch<EditorSnapshot>(
                `/api/v1/editor/sessions/${snapshot.session_id}/paint`,
                {
                  method: "POST",
                  body: JSON.stringify({ image_data: dataUrl, save_to_gallery: true }),
                }
              );
              setSnapshot(updated);
              pushToast("success", t("Painting applied and saved to Gallery."));
            }}
          />
        ) : (
          <div className="rf-panel rounded-xl flex-1 flex flex-col items-center justify-center text-sm text-[var(--rf-text-dim)] gap-2">
            <div>{t("Open an image from Gallery, Latest generated, or Upload to start editing.")}</div>
          </div>
        )}

        {/* History Filmstrip */}
        {snapshot && snapshot.steps && snapshot.steps.length > 1 && (
          <div className="flex items-center gap-2 overflow-x-auto pb-1 shrink-0">
            {snapshot.steps.map((step, i) => {
              const id = step.result_id || step.artifact_id || String(i);
              const imgPath = step.thumbnail_url || step.url || step.path || step.result_path || "";
              return (
                <div
                  key={id}
                  className={`w-14 h-14 rounded-lg overflow-hidden border-2 shrink-0 ${
                    id === snapshot.current.artifact_id
                      ? "border-[var(--rf-accent)]"
                      : "border-[var(--rf-border)]"
                  }`}
                >
                  {imgPath && (
                    <img
                      src={mediaUrl(imgPath)}
                      alt={`Step ${i + 1}`}
                      className="w-full h-full object-cover"
                    />
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Right Edit Panel */}
      <aside className="rf-elevated w-full lg:w-[390px] border-t lg:border-t-0 lg:border-l p-4 space-y-4 overflow-y-auto shrink-0">
        <div>
          <h2 className="text-sm font-semibold mb-1">{t("Edit images")}</h2>
          <p className="text-xs text-[var(--rf-text-muted)]">
            {t("Change, extend, upscale or clean up an existing image.")}
          </p>
        </div>

        <div className="space-y-1.5">
          <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
            {t("Image action")}
          </label>
          <select
            value={action}
            onChange={(e) => setAction(e.target.value as EditorAction)}
            className="rf-input w-full px-3 py-2 text-sm"
          >
            <option value="edit">{t("Prompt edit / Img2Img")}</option>
            <option value="inpaint">{t("Inpaint selected area (Mask brush)")}</option>
            <option value="paint">{t("Paint and crop")}</option>
            <option value="upscale">{t("Upscale selected image")}</option>
            <option value="rembg">{t("Remove background")}</option>
            <option value="depth-map">{t("Depth map")}</option>
            <option value="restore-seedvr2">{t("Restore (SeedVR2)")}</option>
            <option value="adjust-image">{t("Adjust image")}</option>
          </select>
        </div>

        {(action === "edit" || action === "inpaint") && (
          <>
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
                {t("Image model")}
              </label>
              <select
                value={checkpoint}
                onChange={(e) => setCheckpoint(e.target.value)}
                className="rf-input w-full px-3 py-2 text-xs"
              >
                {(bootstrap?.checkpoints || []).map((c) => (
                  <option key={c.value} value={c.value}>
                    {c.label}
                  </option>
                ))}
              </select>
            </div>
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
                {t("Prompt")}
              </label>
              <textarea
                rows={3}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder={t("Describe what to change or paint...")}
                className="rf-input w-full px-3 py-2 text-xs"
              />
              <textarea
                rows={2}
                value={negativePrompt}
                onChange={(e) => setNegativePrompt(e.target.value)}
                placeholder={t("Negative prompt (optional)")}
                className="rf-input w-full px-3 py-1.5 text-xs"
              />
            </div>
            <div className="flex items-center gap-2 text-xs">
              <span className="text-[var(--rf-text-muted)]">{t("Denoise")}</span>
              <input
                type="range"
                min={0.05}
                max={1}
                step={0.05}
                value={strength}
                onChange={(e) => setStrength(Number(e.target.value))}
                className="flex-1"
              />
              <span className="w-10 text-right font-mono">{strength.toFixed(2)}</span>
            </div>
          </>
        )}

        {action === "upscale" && (
          <div className="space-y-1.5">
            <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
              {t("Upscaler")}
            </label>
            <select
              value={upscaler}
              onChange={(e) => setUpscaler(e.target.value)}
              className="rf-input w-full px-3 py-2 text-xs"
            >
              {(bootstrap?.upscalers || []).filter((u) => u !== "Off").map((u) => (
                <option key={u} value={u}>
                  {u}
                </option>
              ))}
            </select>
          </div>
        )}

        <button
          onClick={handleRun}
          disabled={!snapshot || busy}
          className="rf-btn-primary w-full py-2.5 text-sm flex items-center justify-center gap-2 cursor-pointer"
        >
          {busy ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 fill-current" />}
          <span>{busy ? t("Running...") : t("Run")}</span>
        </button>

        {/* Guided Workflow */}
        <div className="rf-panel rounded-xl p-3 space-y-2.5">
          <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
            {t("Guided workflow")}
          </div>
          {!wf || !wf.active ? (
            <div className="flex flex-col gap-1.5">
              <button
                disabled={!snapshot}
                onClick={async () => {
                  if (!snapshot) return;
                  const res = await apiFetch<{ guided_workflow: EditorSnapshot["guided_workflow"] }>(
                    `/api/v1/editor/sessions/${snapshot.session_id}/workflow/start`,
                    { method: "POST", body: JSON.stringify({ workflow: "background_refine_upscale" }) }
                  );
                  setSnapshot({ ...snapshot, guided_workflow: res.guided_workflow });
                }}
                className="rf-btn-secondary py-1.5 px-2.5 text-xs text-left cursor-pointer"
              >
                {t("New background, then refine and upscale")}
              </button>
              <button
                disabled={!snapshot}
                onClick={async () => {
                  if (!snapshot) return;
                  const res = await apiFetch<{ guided_workflow: EditorSnapshot["guided_workflow"] }>(
                    `/api/v1/editor/sessions/${snapshot.session_id}/workflow/start`,
                    { method: "POST", body: JSON.stringify({ workflow: "refine_upscale" }) }
                  );
                  setSnapshot({ ...snapshot, guided_workflow: res.guided_workflow });
                }}
                className="rf-btn-secondary py-1.5 px-2.5 text-xs text-left cursor-pointer"
              >
                {t("Refine and upscale")}
              </button>
            </div>
          ) : (
            <div className="space-y-2 text-xs">
              <ol className="space-y-1">
                {wf.steps.map((step, i) => (
                  <li
                    key={step.id}
                    className={`px-2 py-1 rounded ${
                      i === wf.current_step
                        ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-semibold"
                        : i < wf.current_step
                          ? "text-[var(--rf-success)] line-through"
                          : "text-[var(--rf-text-muted)]"
                    }`}
                  >
                    {i + 1}. {step.label}
                  </li>
                ))}
              </ol>
              <div className="flex gap-2">
                <button
                  onClick={async () => {
                    if (!snapshot) return;
                    const res = await apiFetch<{ guided_workflow: EditorSnapshot["guided_workflow"] }>(
                      `/api/v1/editor/sessions/${snapshot.session_id}/workflow/skip`,
                      { method: "POST" }
                    );
                    setSnapshot({ ...snapshot, guided_workflow: res.guided_workflow });
                  }}
                  className="rf-btn-secondary flex-1 py-1 text-xs flex items-center justify-center gap-1 cursor-pointer"
                >
                  <SkipForward className="w-3.5 h-3.5" />
                  <span>{t("Skip")}</span>
                </button>
                <button
                  onClick={async () => {
                    if (!snapshot) return;
                    await apiFetch(`/api/v1/editor/sessions/${snapshot.session_id}/workflow/end`, {
                      method: "POST",
                    });
                    setSnapshot({ ...snapshot, guided_workflow: null });
                  }}
                  className="rf-btn-secondary flex-1 py-1 text-xs flex items-center justify-center gap-1 cursor-pointer"
                >
                  <XCircle className="w-3.5 h-3.5" />
                  <span>{t("End workflow")}</span>
                </button>
              </div>
            </div>
          )}
        </div>

        {histogram && (
          <div className="rf-panel rounded-xl p-3 text-xs space-y-1">
            <div className="font-semibold text-[var(--rf-text-muted)]">{t("Source Histogram")}</div>
            <div className="text-[11px] text-[var(--rf-text-dim)]">
              {(histogram.source as { width?: number; height?: number })?.width} ×{" "}
              {(histogram.source as { width?: number; height?: number })?.height} ·{" "}
              {(histogram.source as { working_mode?: string })?.working_mode}
            </div>
          </div>
        )}
      </aside>
    </div>
  );
};
