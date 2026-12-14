import React, { useState } from "react";
import { StreamingStatus } from "@/components/media/StreamPlayback";
import {
  Box,
  Copy,
  Download,
  Film,
  FolderOpen,
  Maximize2,
  Mic,
  Music,
  PenTool,
  Sparkles,
  X,
} from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import type { GeneratedImageItem, GenerationJob } from "@/api/types";
import { AudioPreview } from "@/components/media/AudioPreview";
import { Model3DPreview } from "@/components/media/Model3DPreview";
import { MediaDropZone, type DropMediaValue } from "@/components/ui/MediaDropZone";
import { useI18n } from "@/i18n/useI18n";
import type { DerivedCapabilities, WorkspaceDraft } from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";

export const WorkspaceStage: React.FC<{
  caps: DerivedCapabilities;
  draft: WorkspaceDraft;
  activeJob: GenerationJob | null;
  isRunning: boolean;
  defaultImageUrl: string | null;
  results: GeneratedImageItem[];
  jobText?: string | null;
  selectedResultIdx: number;
  onSelectResult: (idx: number) => void;
  onUpdateDraft: (patch: Partial<WorkspaceDraft>) => void;
  onOpenProcess: (path: string) => void;
}> = ({
  caps,
  draft,
  activeJob,
  isRunning,
  defaultImageUrl,
  results,
  jobText,
  selectedResultIdx,
  onSelectResult,
  onUpdateDraft,
  onOpenProcess,
}) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [stageFallbackFor, setStageFallbackFor] = useState<{
    url: string | null;
    mode: "primary" | "default" | "empty";
  }>({ url: null, mode: "primary" });

  const activeItem = results[selectedResultIdx] || results[0] || null;
  const stageImageUrl = isRunning
    ? activeJob?.preview_url || null
    : activeItem && (!activeItem.kind || activeItem.kind === "image")
      ? mediaUrl(activeItem.url || activeItem.path)
      : caps.isImage
        ? defaultImageUrl
          ? mediaUrl(defaultImageUrl)
          : null
        : null;

  const fallbackMode = stageFallbackFor.url === stageImageUrl ? stageFallbackFor.mode : "primary";
  const resolvedStageUrl =
    fallbackMode === "empty"
      ? null
      : fallbackMode === "default"
        ? "/init_image.png"
        : stageImageUrl;

  const revealInFolder = async (path: string) => {
    try {
      await apiFetch("/api/v1/system/reveal", {
        method: "POST",
        body: JSON.stringify({ path }),
      });
    } catch {
      pushToast("info", path);
    }
  };

  const renderEmptyState = () => {
    if (!caps.supportsPrompt && caps.requiresMediaImage) {
      return (
        <div className="w-full max-w-sm space-y-3">
          <div className="text-center text-sm text-[var(--rf-text-muted)]">
            {caps.workspace === "3d"
              ? t("Add an input image and click Generate to make a 3D model.")
              : t("Add an input image to run this workflow.")}
          </div>
          <MediaDropZone
            kind="image"
            label={t("Input image")}
            accept="image/*"
            required
            value={draft.startImage as DropMediaValue | null}
            onChange={(next) => onUpdateDraft({ startImage: next })}
          />
        </div>
      );
    }
    if (!caps.supportsPrompt && caps.requiresMediaVideo) {
      return (
        <div className="w-full max-w-sm space-y-3">
          <div className="text-center text-sm text-[var(--rf-text-muted)]">
            {t("Add a source video to process with this model.")}
          </div>
          <MediaDropZone
            kind="video"
            label={t("Input video")}
            accept="video/*"
            required
            value={draft.inputVideo as DropMediaValue | null}
            onChange={(next) => onUpdateDraft({ inputVideo: next })}
          />
        </div>
      );
    }
    if (caps.workspace === "audio") {
      return (
        <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-2 max-w-md px-4">
          {caps.isAudioCpp ? (
            <Mic className="w-10 h-10 mx-auto opacity-30" />
          ) : (
            <Music className="w-10 h-10 mx-auto opacity-30" />
          )}
          <div>
            {caps.isAudioCpp
              ? t("Enter text and click Generate to synthesize audio with Audio.cpp.")
              : t("Describe the sound or music and click Generate.")}
          </div>
        </div>
      );
    }
    if (caps.workspace === "3d") {
      return (
        <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-2 max-w-md px-4">
          <Box className="w-10 h-10 mx-auto opacity-30" />
          <div>{t("Add an input image or prompt, then click Generate to build a 3D model.")}</div>
        </div>
      );
    }
    if (caps.workspace === "video") {
      return (
        <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-2 max-w-md px-4">
          <Film className="w-10 h-10 mx-auto opacity-30" />
          <div>
            {caps.requiresMediaImage || caps.requiresMediaVideo || caps.requiresMediaAudio
              ? t("Add the required inputs, describe the clip, then click Generate.")
              : t("Describe the clip or add a start image, then click Generate.")}
          </div>
        </div>
      );
    }
    return (
      <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-2 max-w-md px-4">
        <Sparkles className="w-10 h-10 mx-auto opacity-30" />
        <div>{t("Enter a prompt and click Generate to create an image.")}</div>
      </div>
    );
  };

  return (
    <div className="flex-1 min-h-0 flex flex-col gap-2">
      <div className="flex-1 min-h-[14rem] rf-panel rounded-xl flex items-center justify-center relative overflow-hidden p-3">
        {!isRunning && activeItem?.kind === "video" ? (
          <video
            key={activeItem.path}
            src={mediaUrl(activeItem.url || activeItem.path)}
            controls
            loop
            playsInline
            className="max-h-full max-w-full rounded-lg bg-black"
          />
        ) : !isRunning && activeItem?.kind === "audio" ? (
          <div className="w-full max-w-xl">
            <AudioPreview
              key={activeItem.path}
              url={activeItem.url || activeItem.path}
              filename={activeItem.filename}
            />
          </div>
        ) : !isRunning && activeItem?.kind === "3d" ? (
          <div className="w-full max-w-xl h-full flex items-center">
            <Model3DPreview
              key={activeItem.path}
              url={activeItem.url || activeItem.path}
              filename={activeItem.filename}
            />
          </div>
        ) : resolvedStageUrl ? (
          <img
            src={resolvedStageUrl}
            alt="Preview"
            onClick={() => !isRunning && setLightboxUrl(resolvedStageUrl)}
            onError={() => {
              setStageFallbackFor((prev) => {
                const current = prev.url === stageImageUrl ? prev.mode : "primary";
                return {
                  url: stageImageUrl,
                  mode:
                    current === "primary" && resolvedStageUrl !== "/init_image.png"
                      ? "default"
                      : "empty",
                };
              });
            }}
            className={`max-h-full max-w-full object-contain rounded-lg select-none ${
              isRunning ? "opacity-90" : "cursor-zoom-in"
            }`}
          />
        ) : (
          renderEmptyState()
        )}

        {isRunning && activeJob && (
          <div className="absolute bottom-3 left-3 right-3 rf-elevated/95 backdrop-blur rounded-xl px-4 py-2.5 shadow-lg border border-[var(--rf-border-strong)]">
            <div className="flex items-center justify-between text-xs mb-1.5">
              <span className="font-medium truncate">
                {activeJob.status_text || t("Generating...")}
              </span>
              <span className="text-[var(--rf-accent)] font-mono">
                {activeJob.progress != null ? `${Math.round(activeJob.progress * 100)}%` : "..."}
              </span>
            </div>
            <div className="w-full h-2 rounded-full bg-[var(--rf-bg-input)] overflow-hidden">
              <div
                className="h-full bg-[var(--rf-accent)] transition-all duration-200"
                style={{ width: `${Math.round((activeJob.progress || 0.05) * 100)}%` }}
              />
            </div>
            <div className="mt-1.5">
              <StreamingStatus jobId={activeJob.job_id} />
            </div>
          </div>
        )}

        {/* Streamed speech can still be playing once the job has finished. */}
        {!isRunning && activeJob && (
          <div className="absolute bottom-3 left-3 right-3 empty:hidden">
            <StreamingStatus jobId={activeJob.job_id} />
          </div>
        )}

        {!isRunning && activeItem && (
          <div className="absolute top-3 right-3 flex items-center gap-1.5 rf-elevated/90 backdrop-blur px-2 py-1.5 rounded-lg shadow border border-[var(--rf-border)]">
            <button
              type="button"
              onClick={() => onOpenProcess(activeItem.path)}
              className="rf-btn-secondary px-2.5 py-1 text-xs flex items-center gap-1 cursor-pointer"
              title={t("Open in workflow editor")}
            >
              <PenTool className="w-3.5 h-3.5" />
              <span>{caps.isImage ? t("Edit") : t("Process")}</span>
            </button>
            <a
              href={mediaUrl(activeItem.url || activeItem.path)}
              download={activeItem.filename}
              className="rf-btn-secondary p-1.5"
              title={t("Download")}
            >
              <Download className="w-3.5 h-3.5" />
            </a>
            <button
              type="button"
              onClick={() => void revealInFolder(activeItem.path)}
              className="rf-btn-secondary p-1.5 cursor-pointer"
              title={t("Reveal in folder")}
            >
              <FolderOpen className="w-3.5 h-3.5" />
            </button>
            {caps.supportsPrompt && draft.prompt.trim() && (
              <button
                type="button"
                onClick={() => {
                  navigator.clipboard.writeText(draft.prompt);
                  pushToast("info", t("Copied prompt"));
                }}
                className="rf-btn-secondary p-1.5 cursor-pointer"
                title={t("Copy prompt")}
              >
                <Copy className="w-3.5 h-3.5" />
              </button>
            )}
            {(!activeItem.kind || activeItem.kind === "image") && resolvedStageUrl && (
              <button
                type="button"
                onClick={() => setLightboxUrl(resolvedStageUrl)}
                className="rf-btn-secondary p-1.5 cursor-pointer"
                title={t("Expand")}
              >
                <Maximize2 className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        )}
      </div>

      {results.length > 1 && (
        <div className="flex items-center gap-2 overflow-x-auto pb-1 shrink-0">
          {results.map((item, i) => (
            <button
              key={item.path}
              type="button"
              onClick={() => onSelectResult(i)}
              className={`rounded-lg overflow-hidden border-2 shrink-0 cursor-pointer transition-colors ${
                i === selectedResultIdx
                  ? "border-[var(--rf-accent)]"
                  : "border-[var(--rf-border)] opacity-75 hover:opacity-100"
              } ${
                item.kind === "audio" || item.kind === "3d" || item.kind === "video"
                  ? "px-2.5 py-1.5 text-xs bg-[var(--rf-surface)] flex items-center gap-1.5"
                  : "w-16 h-16"
              }`}
            >
              {item.kind === "audio" ? (
                <>
                  <Music className="w-3.5 h-3.5 text-[var(--rf-accent)] shrink-0" />
                  <span className="max-w-36 truncate">{item.filename}</span>
                </>
              ) : item.kind === "3d" ? (
                <>
                  <Box className="w-3.5 h-3.5 text-[var(--rf-accent)] shrink-0" />
                  <span className="max-w-36 truncate">{item.filename}</span>
                </>
              ) : item.kind === "video" ? (
                <>
                  <Film className="w-3.5 h-3.5 text-[var(--rf-accent)] shrink-0" />
                  <span className="max-w-36 truncate">{item.filename}</span>
                </>
              ) : (
                <img
                  src={mediaUrl(item.thumbnail_url || item.url)}
                  alt=""
                  className="w-full h-full object-cover"
                />
              )}
            </button>
          ))}
        </div>
      )}

      {!isRunning && jobText && jobText.trim() && (
        <div className="rf-panel rounded-xl p-2.5 space-y-1.5 shrink-0">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-[var(--rf-text-muted)]">
              {t("Recognized text")}
            </span>
            <button
              type="button"
              onClick={() => {
                navigator.clipboard.writeText(jobText.trim());
                pushToast("info", t("Copied"));
              }}
              className="rf-btn-secondary px-2 py-0.5 flex items-center gap-1 cursor-pointer"
            >
              <Copy className="w-3 h-3" />
              {t("Copy")}
            </button>
          </div>
          <pre className="rf-input p-2 text-xs whitespace-pre-wrap break-words max-h-28 overflow-y-auto font-sans">
            {jobText.trim()}
          </pre>
        </div>
      )}

      {lightboxUrl && (
        <div
          className="fixed inset-0 z-50 bg-black/85 flex items-center justify-center p-6"
          onClick={() => setLightboxUrl(null)}
        >
          <button
            type="button"
            onClick={() => setLightboxUrl(null)}
            className="absolute top-4 right-4 p-2 rounded-lg bg-[var(--rf-surface)] text-[var(--rf-text)] cursor-pointer"
          >
            <X className="w-5 h-5" />
          </button>
          <img
            src={lightboxUrl}
            alt="Expanded preview"
            className="max-w-full max-h-full object-contain rounded-lg"
            onClick={(e) => e.stopPropagation()}
          />
        </div>
      )}
    </div>
  );
};
