import { errorWords } from "@/lib/errorWords";
import React, { useCallback, useState } from "react";
import { StreamingStatus } from "@/components/media/StreamPlayback";
import {
  AlertCircle,
  Box,
  Copy,
  CornerDownLeft,
  Download,
  Film,
  FolderOpen,
  Image as ImageIcon,
  ImageOff,
  Maximize2,
  Music,
  PenTool,
  Sparkles,
  X,
} from "lucide-react";
import { mediaUrl } from "@/api/client";
import type { GeneratedImageItem, GenerationJob, ModelConfigPayload } from "@/api/types";
import { AudioPreview } from "@/components/media/AudioPreview";
import { ConvertSave } from "@/components/media/ConvertSave";
import { HandoffActions } from "@/components/media/HandoffActions";
import { MidiPlayer } from "@/components/media/MidiPlayer";
import { Model3DPreview } from "@/components/media/Model3DPreview";
import { Lightbox } from "@/components/ui/Lightbox";
import { IconButton } from "@/components/ui/IconButton";
import { StageStart } from "@/components/workspace/StageStart";
import { useResultActions } from "@/hooks/useResultActions";
import { useI18n } from "@/i18n/useI18n";
import { jobDuration, splitPace } from "@/lib/jobs";
import type {
  DerivedCapabilities,
  ValidationIssue,
  WorkspaceDraft,
} from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";
import { JobProgressBar } from "@/components/ui/JobProgressBar";

export const WorkspaceStage: React.FC<{
  caps: DerivedCapabilities;
  draft: WorkspaceDraft;
  config: ModelConfigPayload | null;
  issue: ValidationIssue | null;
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
  config,
  issue,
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
  const isGuest = useAppStore((s) => Boolean(s.bootstrap?.health?.guest));
  const actions = useResultActions();
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const closeLightbox = useCallback(() => setLightboxUrl(null), []);
  // A picture that could not be loaded, and a failure notice the user closed.
  const [brokenUrl, setBrokenUrl] = useState<string | null>(null);
  const [closedFailure, setClosedFailure] = useState<number | null>(null);

  const activeItem = results[selectedResultIdx] || results[0] || null;
  const isPicture = Boolean(activeItem && (!activeItem.kind || activeItem.kind === "image"));
  const stageImageUrl = isRunning
    ? // The step preview is a backend path like a result: through mediaUrl it gets
      // the backend's address and token.
      activeJob?.preview_url
      ? mediaUrl(activeJob.preview_url)
      : null
    : isPicture
      ? mediaUrl(activeItem!.url || activeItem!.path)
      : null;
  const resolvedStageUrl = stageImageUrl === brokenUrl ? null : stageImageUrl;
  const failure =
    !isRunning && activeJob?.status === "failed" && activeJob.job_id !== closedFailure
      ? activeJob
      : null;

  const renderEmptyState = () => {
    // A job without a picture yet: no "click Generate" while it downloads or loads.
    if (isRunning) {
      return (
        <div className="max-w-md space-y-3 px-4 pb-16 text-center">
          <Sparkles className="mx-auto h-8 w-8 text-[var(--rf-text-dim)] motion-safe:animate-pulse" />
          <p className="text-sm text-[var(--rf-text-muted)]">
            {t("The result appears here. The bar below shows what is happening now.")}
          </p>
        </div>
      );
    }
    if (activeItem) {
      return (
        <div className="space-y-3 px-4 text-center text-sm text-[var(--rf-text-muted)]">
          <ImageOff className="mx-auto h-8 w-8 text-[var(--rf-text-dim)]" />
          <p>{t("This picture could not be shown.")}</p>
        </div>
      );
    }
    return (
      <StageStart
        caps={caps}
        draft={draft}
        media={config?.media}
        issue={issue}
        audioTask={config?.audiocpp?.task}
        dialogueExample={config?.audiocpp?.dialogue_example}
        promptHint={config?.audiocpp?.prompt_hint}
        noModels={noModels}
        picture={defaultImageUrl ? mediaUrl(defaultImageUrl) : null}
        onUpdateDraft={onUpdateDraft}
      />
    );
  };

  return (
    <div
      className={`flex-1 min-h-56 flex flex-col gap-2 ${!isRunning && !activeItem ? "max-lg:flex-auto max-lg:min-h-max" : ""}`}
    >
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
            editLabel={t("Edit")}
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
        {!isRunning && activeJob?.notice && (
          <p
            role="status"
            className="select-text whitespace-pre-line border-b border-[var(--rf-border)] px-3 py-2.5 text-[0.8125rem] [overflow-wrap:anywhere]"
          >
            {errorWords(t, activeJob.notice)}
          </p>
        )}
        {failure && (
          <div
            role="alert"
            className="flex items-start gap-2 border-b border-[var(--rf-border)] px-3 py-2.5"
          >
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rf-danger)]" />
            <div className="min-w-0 flex-1 space-y-0.5">
              <p className="rf-heading">{t("Generation failed")}</p>
              {failure.error && (
                <p className="max-h-24 overflow-y-auto break-words text-[0.8125rem] text-[var(--rf-text-muted)]">
                  {errorWords(t, failure.error)}
                </p>
              )}
              <p className="rf-hint">
                {t("Your prompt and settings are unchanged. Adjust them and generate again.")}
              </p>
            </div>
            <IconButton
              icon={X}
              label={t("Dismiss")}
              onClick={() => setClosedFailure(failure.job_id)}
            />
          </div>
        )}
        <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-y-auto p-3 lg:[container:preview/size]">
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
              onError={() => setBrokenUrl(resolvedStageUrl)}
              className={`max-h-full max-w-full object-contain rounded-lg select-none ${
                isRunning ? "opacity-90" : "cursor-zoom-in"
              }`}
            />
          ) : (
            renderEmptyState()
          )}

          {isRunning && activeJob && (
            <div className="absolute bottom-3 left-3 right-3 rf-elevated rounded-xl px-4 py-3 shadow-lg">
              <div className="mb-2 flex items-center justify-between gap-3 text-[0.8125rem]">
                <span className="font-medium truncate" role="status">
                  {activeJob.status === "paused"
                    ? t("Paused")
                    : t(splitPace(activeJob.status_text || "").label || "Generating...")}
                </span>
                <span className="flex shrink-0 items-center gap-3 tabular-nums">
                  {splitPace(activeJob.status_text || "").pace && (
                    <span className="text-[var(--rf-text-muted)]">
                      {splitPace(activeJob.status_text || "").pace}
                    </span>
                  )}
                  <span className="text-[var(--rf-accent-text)]">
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
              aria-pressed={i === selectedResultIdx}
              aria-label={t("Result {n} of {total}", { n: i + 1, total: results.length })}
              className={`rounded-lg overflow-hidden border-2 shrink-0 cursor-pointer transition-colors ${
                i === selectedResultIdx
                  ? "border-[var(--rf-accent)]"
                  : "border-[var(--rf-border)] hover:border-[var(--rf-edge)]"
              } ${
                item.kind && item.kind !== "image"
                  ? "px-2.5 py-1.5 text-xs bg-[var(--rf-surface)] flex items-center gap-1.5"
                  : "w-16 h-16"
              }`}
            >
              {item.kind === "audio" || item.kind === "midi" ? (
                <>
                  <Music className="w-3.5 h-3.5 text-[var(--rf-accent-text)] shrink-0" />
                  <span className="max-w-36 truncate">{item.filename}</span>
                </>
              ) : item.kind === "3d" ? (
                <>
                  <Box className="w-3.5 h-3.5 text-[var(--rf-accent-text)] shrink-0" />
                  <span className="max-w-36 truncate">{item.filename}</span>
                </>
              ) : item.kind === "video" ? (
                <>
                  <Film className="w-3.5 h-3.5 text-[var(--rf-accent-text)] shrink-0" />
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
            <h3 className="rf-heading">{t("Recognized text")}</h3>
            <button
              type="button"
              onClick={() => void actions.copy(jobText.trim())}
              className="rf-btn-secondary flex min-h-7 cursor-pointer items-center gap-1 px-2.5"
            >
              <Copy className="w-3 h-3" />
              {t("Copy")}
            </button>
          </div>
          <pre className="rf-input p-2.5 text-[0.8125rem] whitespace-pre-wrap break-words max-h-28 overflow-y-auto font-sans">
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
    item.kind === "audio" || item.kind === "midi"
      ? Music
      : item.kind === "video"
        ? Film
        : item.kind === "3d"
          ? Box
          : ImageIcon;
  return (
    // The name keeps room to be read: the buttons go below it when both do not fit.
    <div className="flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 border-b border-[var(--rf-border)] px-3 py-1.5">
      <Icon className="h-4 w-4 shrink-0 text-[var(--rf-text-dim)]" aria-hidden />
      <div className="min-w-44 flex-1 leading-tight">
        <div className="truncate text-[0.8125rem] font-medium" title={name}>
          {name}
          {took && (
            <span className="font-normal text-[var(--rf-text-muted)]">
              {" · "}
              {t("Took {time}", { time: took })}
            </span>
          )}
        </div>
        {usedPrompt && (
          <div className="text-xs text-[var(--rf-text-muted)] truncate" title={usedPrompt}>
            {usedPrompt}
          </div>
        )}
      </div>
      {usedPrompt && usedPrompt !== draftPrompt && (
        <button
          type="button"
          onClick={() => onUsePrompt(usedPrompt)}
          title={t("Put this result's prompt back in the prompt box")}
          className="rf-btn-ghost hidden min-h-8 shrink-0 cursor-pointer items-center gap-1 px-2 text-xs xl:flex"
        >
          <CornerDownLeft className="w-3 h-3" />
          {t("Use this prompt")}
        </button>
      )}
      <div className="flex flex-wrap items-center gap-0.5">
        {onEdit && (
          <button
            type="button"
            onClick={onEdit}
            className="rf-btn-secondary mr-1 flex min-h-8 cursor-pointer items-center gap-1 px-2.5 text-xs"
            title={t("Open in workflow editor")}
          >
            <PenTool className="w-3.5 h-3.5" />
            <span>{editLabel}</span>
          </button>
        )}
        <HandoffActions
          file={file}
          kind={item.kind || "image"}
          buttonClassName="rf-btn-secondary mr-1 flex min-h-8 cursor-pointer items-center gap-1 px-2.5 text-xs disabled:opacity-50"
        />
        <IconButton
          icon={Download}
          label={t("Save a copy")}
          onClick={() => void actions.save(file)}
        />
        {(item.kind === "video" || item.kind === "audio") && (
          <ConvertSave file={file} actions={actions} />
        )}
        {actions.canReveal && (
          <IconButton
            icon={FolderOpen}
            label={t("Show in folder")}
            onClick={() => void actions.reveal(file)}
          />
        )}
        {usedPrompt && (
          <IconButton
            icon={Copy}
            label={t("Copy the prompt used")}
            onClick={() => void actions.copy(usedPrompt, "Copied the prompt used")}
          />
        )}
        {onExpand && <IconButton icon={Maximize2} label={t("Expand")} onClick={onExpand} />}
      </div>
    </div>
  );
}
