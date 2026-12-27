import { ModelChoices } from "@/components/workspace/ModelChoices";
import {
  ArrowRight,
  Box,
  CornerDownLeft,
  Download,
  Film,
  Image as ImageIcon,
  Mic,
  Music,
} from "lucide-react";
import type { MediaSettings } from "@/api/types";
import { EmptyState } from "@/components/ui/EmptyState";
import { MediaInputs } from "@/components/workspace/MediaInputs";
import { stageInputs } from "@/components/workspace/stageInputs";
import { PICTURES_FOR_3D, startFor, VIEWS_FOR_3D } from "@/components/workspace/startPrompts";
import { useI18n } from "@/i18n/useI18n";
import { revealField } from "@/lib/revealField";
import {
  takesEndImage,
  type DerivedCapabilities,
  type ValidationIssue,
  type WorkspaceDraft,
} from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";

/** Prompts to click: each one goes where its tooltip says. */
function Examples({
  title,
  prompts,
  icon: Icon,
  onPick,
}: {
  title: string;
  prompts: string[];
  icon: typeof CornerDownLeft;
  onPick: (prompt: string) => void;
}) {
  return (
    <div className="@container space-y-2">
      <h3 className="rf-label text-center">{title}</h3>
      <div className="grid gap-2 @lg:auto-cols-fr @lg:grid-flow-col">
        {prompts.map((prompt) => (
          <button
            key={prompt}
            type="button"
            onClick={() => onPick(prompt)}
            className="group flex cursor-pointer items-start gap-2 rounded-lg border border-[var(--rf-border-strong)] bg-[var(--rf-bg-input)] px-3 py-2.5 text-left text-[0.8125rem] leading-snug text-[var(--rf-text-muted)] transition-colors hover:border-[var(--rf-edge)] hover:text-[var(--rf-text)]"
          >
            <span lang="en" className="min-w-0 flex-1">
              {prompt}
            </span>
            <Icon aria-hidden className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[var(--rf-text-dim)]" />
          </button>
        ))}
      </div>
    </div>
  );
}

/** The page before the first result: what to write or add, with examples to start from. */
export function StageStart({
  caps,
  draft,
  media,
  issue,
  audioTask,
  dialogueExample,
  promptHint,
  noModels,
  picture,
  onUpdateDraft,
}: {
  caps: DerivedCapabilities;
  draft: WorkspaceDraft;
  media: MediaSettings | null | undefined;
  /** What keeps Generate from running, if anything. */
  issue: ValidationIssue | null;
  audioTask?: string;
  dialogueExample?: string | null;
  promptHint?: string | null;
  /** Nothing installed for this page (or Audio engine) yet. */
  noModels: boolean;
  /** RuinedFooocus's own picture, shown small on the Images page. */
  picture?: string | null;
  onUpdateDraft: (patch: Partial<WorkspaceDraft>) => void;
}) {
  const { t } = useI18n();
  const openModels = useAppStore((s) => s.openModels);
  const replayInCreate = useAppStore((s) => s.replayInCreate);
  const isGuest = useAppStore((s) => Boolean(s.bootstrap?.health?.guest));
  const setWorkspaceTask = useWorkspaceStore((s) => s.setWorkspaceTask);
  const { workspace } = caps;
  const speaks = caps.isAudioCpp && audioTask !== "music" && audioTask !== "sfx";
  const icon =
    workspace === "video"
      ? Film
      : workspace === "3d"
        ? Box
        : workspace === "audio"
          ? speaks
            ? Mic
            : Music
          : ImageIcon;

  if (noModels) {
    // Nothing to run yet: the way to get a model.
    const title =
      workspace === "video"
        ? t("No video models installed")
        : workspace === "3d"
          ? t("No 3D models installed")
          : workspace === "images"
            ? t("No image models installed")
            : caps.audioEngine === "audiocpp"
              ? t("No speech models installed")
              : t("No music models installed");
    // The page offers a few itself: downloading the first is then the main step.
    const offers = !isGuest && !(workspace === "audio" && caps.audioEngine === "audiocpp");
    return (
      <div className="m-auto w-full space-y-2 py-4">
        <EmptyState icon={icon} title={title}>
          {!isGuest && (
            <button
              type="button"
              onClick={() =>
                openModels(
                  workspace,
                  true,
                  workspace === "audio" && caps.audioEngine === "audiocpp" ? "AudioCpp" : undefined,
                )
              }
              className={`${offers ? "rf-btn-secondary" : "rf-btn-primary"} inline-flex min-h-10 cursor-pointer items-center gap-2 px-4 text-sm`}
            >
              <Download className="h-4 w-4" />
              {t("All models")}
            </button>
          )}
        </EmptyState>
        {offers && <ModelChoices media={workspace} />}
      </div>
    );
  }

  const start = startFor(caps, audioTask);
  const fromPicture = workspace === "3d" && !caps.supportsPrompt && caps.requiresMediaImage;
  const views = Boolean(media?.needs_views);
  // An image model that only changes pictures has nothing to do with a prompt alone.
  const needsSource = workspace === "images" && issue?.field === "workflowInputs";
  const title = fromPicture
    ? t("Turn a picture into a 3D model")
    : needsSource
      ? t("This model works from a picture")
      : !caps.supportsPrompt && caps.requiresMediaVideo
        ? t("Add a source video")
        : t(start.title);
  const hint = fromPicture
    ? views
      ? t("Use one picture that shows the front, side and back next to each other.")
      : t(
          "A plain background works best. Show a character from the front, with the whole body and the arms a little away from it.",
        )
    : needsSource
      ? null
      : caps.supportsPrompt
        ? promptHint
          ? t(promptHint)
          : t(start.hint)
        : null;
  const inputs = stageInputs(caps, media);
  const fields = inputs.length + (inputs.includes("image") && takesEndImage(caps, draft) ? 1 : 0);
  const examples = dialogueExample ? [dialogueExample] : promptHint ? [] : start.examples;

  return (
    <div className="m-auto w-full max-w-3xl space-y-5 py-4" data-rf-field="media">
      <div className="-my-6">
        {workspace === "images" && picture && (
          <img
            src={picture}
            alt=""
            className="rf-stage-logo mx-auto mt-4 -mb-6 h-14 w-14 rounded-xl lg:h-24 lg:w-24 lg:rounded-2xl"
          />
        )}
        <EmptyState
          icon={workspace === "images" && picture ? undefined : icon}
          title={title}
          description={hint}
        >
          {needsSource && (
            <button
              type="button"
              onClick={() => revealField("workflowInputs")}
              className="rf-btn-secondary inline-flex min-h-8 cursor-pointer items-center gap-1.5 px-3 text-[0.8125rem]"
            >
              {t("Add a source image")}
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </EmptyState>
      </div>

      {inputs.length > 0 && media && (
        <div
          className={`mx-auto grid gap-4 ${fields > 1 ? "max-w-2xl sm:grid-cols-2" : "max-w-sm"}`}
        >
          <MediaInputs
            kinds={inputs}
            media={media}
            caps={caps}
            draft={draft}
            onUpdateDraft={onUpdateDraft}
          />
        </div>
      )}

      {(workspace === "3d" || (workspace === "audio" && !caps.isAudioCpp)) && !isGuest && (
        <ModelChoices media={workspace} better />
      )}

      {caps.supportsPrompt && !needsSource && examples.length > 0 && (
        <Examples
          title={t("Try an example")}
          prompts={examples}
          icon={CornerDownLeft}
          onPick={(prompt) => onUpdateDraft({ prompt })}
        />
      )}
      {fromPicture && !draft.startImage && (
        <Examples
          title={t("No picture yet? Make one in Images first:")}
          prompts={views ? VIEWS_FOR_3D : PICTURES_FOR_3D}
          icon={ArrowRight}
          onPick={(prompt) => replayInCreate({ prompt, prompt_only: true })}
        />
      )}

      {workspace === "audio" && !isGuest && (
        <div className="text-center">
          <button
            type="button"
            onClick={() => setWorkspaceTask(workspace, "process")}
            className="rf-btn-ghost inline-flex min-h-8 cursor-pointer items-center gap-1.5 px-3 text-[0.8125rem]"
          >
            {caps.isAudioCpp ? t("Transcribe or edit a recording") : t("Edit or remix a recording")}
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
    </div>
  );
}
