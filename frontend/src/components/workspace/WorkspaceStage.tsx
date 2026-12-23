import React, { useCallback, useState } from "react";
import { StreamingStatus } from "@/components/media/StreamPlayback";
import {
  Box,
  Copy,
  CornerDownLeft,
  Download,
  Film,
  FolderOpen,
  Maximize2,
  Mic,
  Music,
  PenTool,
  Sparkles,
} from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { GeneratedImageItem, GenerationJob } from "@/api/types";
import { AudioPreview } from "@/components/media/AudioPreview";
import { ConvertSave } from "@/components/media/ConvertSave";
import { HandoffActions } from "@/components/media/HandoffActions";
import { MidiPlayer } from "@/components/media/MidiPlayer";
import { Model3DPreview } from "@/components/media/Model3DPreview";
import { Lightbox } from "@/components/ui/Lightbox";
import { MediaDropZone, type DropMediaValue } from "@/components/ui/MediaDropZone";
import { useResultActions } from "@/hooks/useResultActions";
import { useI18n } from "@/i18n/useI18n";
import { jobDuration, splitPace } from "@/lib/jobs";
import type { DerivedCapabilities, WorkspaceDraft } from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";
import { JobProgressBar } from "@/components/ui/JobProgressBar";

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
  /** Nothing installed for this page (or Audio engine) yet. */
  noModels?: boolean;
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
  noModels = false,
}) => {
  const { t } = useI18n();
  const openModels = useAppStore((s) => s.openModels);
  const isGuest = useAppStore((s) => Boolean(s.bootstrap?.health?.guest));
  const actions = useResultActions();
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const closeLightbox = useCallback(() => setLightboxUrl(null), []);
  const [stageFallbackFor, setStageFallbackFor] = useState<{
    url: string | null;
    mode: "primary" | "default" | "empty";
  }>({ url: null, mode: "primary" });

  const activeItem = results[selectedResultIdx] || results[0] || null;
  const stageImageUrl = isRunning
    ? // The step preview is a backend path like a result: through mediaUrl it gets
      // the backend's address and token (a bare path fell back to the logo).
      activeJob?.preview_url
      ? mediaUrl(activeJob.preview_url)
      : null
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

  const setWorkspaceTask = useWorkspaceStore((s) => s.setWorkspaceTask);
  const renderEmptyState = () => {
    // A job without a picture yet: no "click Generate" while it downloads or loads.
    if (isRunning) {
      return (
        <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-2 max-w-md px-4">
          <Sparkles className="w-10 h-10 mx-auto opacity-30 motion-safe:animate-pulse" />
          <div>{t("The result appears here. The bar below shows what is happening now.")}</div>
        </div>
      );
    }
    // Nothing to run yet: the way to get a model, not "click Generate".
    if (noModels && !caps.isImage) {
      const Icon =
        caps.workspace === "audio"
          ? caps.isAudioCpp
            ? Mic
            : Music
          : caps.workspace === "3d"
            ? Box
            : Film;
      return (
        <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-3 max-w-md px-4">
          <Icon className="w-10 h-10 mx-auto opacity-30" />
          <div>
            {caps.workspace === "audio"
              ? caps.isAudioCpp
                ? t(
                    "No Audio.cpp model is installed yet. Download one to make speech, music or sound.",
                  )
                : t("No ComfyUI audio model is installed yet. Download one to make music or sound.")
              : caps.workspace === "3d"
                ? t("No 3D model is installed yet. Download one to turn pictures into 3D.")
                : t("No video model is installed yet. Download one to make clips.")}
          </div>
          <button
            type="button"
            onClick={() =>
              openModels(caps.workspace, true, caps.isAudioCpp ? "AudioCpp" : undefined)
            }
            className="rf-btn-primary min-h-8 px-3 text-xs inline-flex items-center gap-1.5"
          >
            <Download className="w-3.5 h-3.5" />
            {t("Browse models")}
          </button>
        </div>
      );
    }
    if (!caps.supportsPrompt && caps.requiresMediaImage) {
      return (
        <div className="w-full max-w-sm space-y-3">
          <div className="text-center text-sm text-[var(--rf-text-muted)]">
            {draft.startImage
              ? caps.workspace === "3d"
                ? t("Input image ready. Click Generate to make a 3D model.")
                : t("Input image ready. Click Generate to run this workflow.")
              : caps.workspace === "3d"
                ? t("Add an input image and click Generate to make a 3D model.")
                : t("Add an input image to run this workflow.")}
          </div>
          <MediaDropZone
            kind="image"
            label={t("Input image")}
            accept="image/*"
            field="startImage"
            pickFromGallery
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
            {draft.inputVideo
              ? t("Source video ready. Click Generate to process it.")
              : t("Add a source video to process with this model.")}
          </div>
          <MediaDropZone
            kind="video"
            label={t("Input video")}
            accept="video/*"
            field="inputVideo"
            pickFromGallery
            required
            value={draft.inputVideo as DropMediaValue | null}
            onChange={(next) => onUpdateDraft({ inputVideo: next })}
          />
        </div>
      );
    }
    if (caps.workspace === "audio") {
      // What this run makes, and the way to work from an existing recording
      // (clone a voice, edit or separate audio), instead of a blank page.
      return (
        <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-3 max-w-md px-4">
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
          {!caps.isAudioCpp && draft.audioDuration > 0 && (
            <div className="text-xs text-[var(--rf-text-muted)]">
              {t("{seconds} s of audio; change the length under Audio.", {
                seconds: draft.audioDuration,
              })}
            </div>
          )}
          <button
            type="button"
            onClick={() => setWorkspaceTask(caps.workspace, "process")}
            className="rf-btn-secondary min-h-8 px-3 text-xs inline-flex items-center gap-1.5"
          >
            {caps.isAudioCpp
              ? t("Clone a voice or edit a recording")
              : t("Edit or remix a recording")}
          </button>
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
        <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-3 w-full max-w-sm px-4">
          <Film className="w-10 h-10 mx-auto opacity-30" />
          <div>
            {caps.requiresMediaImage || caps.requiresMediaVideo || caps.requiresMediaAudio
              ? t("Add the required inputs, describe the clip, then click Generate.")
              : t("Describe the clip or add a start image, then click Generate.")}
          </div>
          {/* The start image is the main input of an image-to-video model: here,
              not only in the settings panel. */}
          {caps.supportsMediaImage && (
            <MediaDropZone
              kind="image"
              label={t("Start image")}
              accept="image/*"
              field="startImage"
              pickFromGallery
              required={caps.requiresMediaImage}
              value={draft.startImage as DropMediaValue | null}
              onChange={(next) => onUpdateDraft({ startImage: next })}
            />
          )}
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
      <section
        aria-label={t("Preview")}
        className="flex-1 min-h-[14rem] rf-panel rounded-xl flex flex-col overflow-hidden"
      >
        {!isRunning && activeItem && (
          <ResultBar
            item={activeItem}
            usedPrompt={activeJob?.prompt?.trim() || ""}
            took={activeJob?.status === "completed" ? jobDuration(activeJob) : null}
            draftPrompt={draft.prompt.trim()}
            editLabel={caps.isImage ? t("Edit") : t("Process")}
            onEdit={isGuest ? undefined : () => onOpenProcess(activeItem.path)}
            onExpand={
              (!activeItem.kind || activeItem.kind === "image") && resolvedStageUrl
                ? () => setLightboxUrl(resolvedStageUrl)
                : undefined
            }
            onUsePrompt={(prompt) => onUpdateDraft({ prompt })}
            actions={actions}
          />
        )}
        <div className="flex-1 min-h-0 flex items-center justify-center relative p-3">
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
                bare
              />
            </div>
          ) : !isRunning && activeItem?.kind === "midi" ? (
            <div className="w-full max-w-xl">
              <MidiPlayer
                key={activeItem.path}
                url={activeItem.url || activeItem.path}
                filename={activeItem.filename}
              />
            </div>
          ) : !isRunning && activeItem?.kind === "3d" ? (
            <div className="w-full h-full min-h-0 flex items-center">
              <Model3DPreview
                fill
                key={activeItem.path}
                path={activeItem.path}
                url={activeItem.url || activeItem.path}
                filename={activeItem.filename}
              />
            </div>
          ) : resolvedStageUrl ? (
            <img
              src={resolvedStageUrl}
              alt={t("Preview")}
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
                <span className="font-medium truncate" role="status">
                  {activeJob.status === "paused"
                    ? t("Paused")
                    : splitPace(activeJob.status_text || "").label || t("Generating...")}
                </span>
                <span className="shrink-0 flex items-center gap-3 font-mono">
                  {splitPace(activeJob.status_text || "").pace && (
                    <span className="text-[var(--rf-text-muted)]">
                      {splitPace(activeJob.status_text || "").pace}
                    </span>
                  )}
                  <span className="text-[var(--rf-accent)]">
                    {activeJob.progress != null && `${Math.round(activeJob.progress * 100)}%`}
                  </span>
                </span>
              </div>
              <JobProgressBar progress={activeJob.progress} label={t("Generation progress")} />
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
        </div>
      </section>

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
              onClick={() => void actions.copy(jobText.trim())}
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
        <Lightbox url={lightboxUrl} alt={t("Expanded preview")} onClose={closeLightbox} />
      )}
    </div>
  );
};

/** The selected result's name, the prompt that made it, and what can be done
 * with it: above the media, never over the artwork or a player's controls. */
function ResultBar({
  item,
  usedPrompt,
  draftPrompt,
  editLabel,
  onEdit,
  onExpand,
  onUsePrompt,
  actions,
  took,
}: {
  item: GeneratedImageItem;
  usedPrompt: string;
  took?: string | null;
  draftPrompt: string;
  editLabel: string;
  /** None for a guest, who has no Editor. */
  onEdit?: () => void;
  onExpand?: () => void;
  onUsePrompt: (prompt: string) => void;
  actions: ReturnType<typeof useResultActions>;
}) {
  const { t } = useI18n();
  const file = { path: item.path, url: item.url || item.path, filename: item.filename };
  const name = item.filename || item.path.split(/[\\/]/).pop() || "";
  const Icon =
    item.kind === "audio"
      ? Music
      : item.kind === "video"
        ? Film
        : item.kind === "3d"
          ? Box
          : Sparkles;
  const iconButton =
    "p-1.5 rounded-md text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] hover:bg-[var(--rf-surface)] cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)]";
  return (
    <div className="flex items-center gap-2 px-3 py-1.5 border-b border-[var(--rf-border)] min-w-0">
      <Icon className="w-3.5 h-3.5 text-[var(--rf-accent)] shrink-0" aria-hidden />
      <div className="min-w-0 flex-1 leading-tight">
        <div className="text-xs font-medium truncate" title={name}>
          {name}
          {took && (
            <span className="font-normal text-[var(--rf-text-muted)]">
              {" · "}
              {t("Took {time}", { time: took })}
            </span>
          )}
        </div>
        {usedPrompt && (
          <div className="text-[0.6875rem] text-[var(--rf-text-muted)] truncate" title={usedPrompt}>
            {usedPrompt}
          </div>
        )}
      </div>
      {usedPrompt && usedPrompt !== draftPrompt && (
        <button
          type="button"
          onClick={() => onUsePrompt(usedPrompt)}
          title={t("Put this result's prompt back in the prompt box")}
          className="hidden sm:flex items-center gap-1 px-2 py-1 rounded-md text-[0.6875rem] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] hover:bg-[var(--rf-surface)] cursor-pointer shrink-0"
        >
          <CornerDownLeft className="w-3 h-3" />
          {t("Use this prompt")}
        </button>
      )}
      <div className="flex items-center gap-0.5 shrink-0">
        {onEdit && (
        <button
          type="button"
          onClick={onEdit}
          className="rf-btn-secondary px-2.5 py-1 text-xs flex items-center gap-1 cursor-pointer mr-1"
          title={t("Open in workflow editor")}
        >
          <PenTool className="w-3.5 h-3.5" />
          <span>{editLabel}</span>
        </button>
        )}
        <HandoffActions
          file={file}
          kind={item.kind || "image"}
          buttonClassName="rf-btn-secondary px-2.5 py-1 text-xs flex items-center gap-1 cursor-pointer mr-1 disabled:opacity-50"
        />
        <button
          type="button"
          onClick={() => void actions.save(file)}
          className={iconButton}
          title={t("Save a copy")}
          aria-label={t("Save a copy")}
        >
          <Download className="w-4 h-4" />
        </button>
        {(item.kind === "video" || item.kind === "audio") && (
          <ConvertSave file={file} actions={actions} />
        )}
        {actions.canReveal && (
          <button
            type="button"
            onClick={() => void actions.reveal(file)}
            className={iconButton}
            title={t("Show in folder")}
            aria-label={t("Show in folder")}
          >
            <FolderOpen className="w-4 h-4" />
          </button>
        )}
        {usedPrompt && (
          <button
            type="button"
            onClick={() => void actions.copy(usedPrompt, "Copied the prompt used")}
            className={iconButton}
            title={t("Copy the prompt used")}
            aria-label={t("Copy the prompt used")}
          >
            <Copy className="w-4 h-4" />
          </button>
        )}
        {onExpand && (
          <button
            type="button"
            onClick={onExpand}
            className={iconButton}
            title={t("Expand")}
            aria-label={t("Expand")}
          >
            <Maximize2 className="w-4 h-4" />
          </button>
        )}
      </div>
    </div>
  );
}
