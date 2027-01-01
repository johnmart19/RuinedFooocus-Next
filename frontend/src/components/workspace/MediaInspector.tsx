import { memo } from "react";
import { OptionGroups } from "@/components/templates/OptionGroups";
import { PlayWhileGenerating } from "@/components/media/StreamPlayback";
import { Boxes, Loader2, RotateCcw } from "lucide-react";
import type { BootstrapPayload, ModelConfigPayload } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { VideoPanel } from "@/components/create/VideoPanel";
import { TemplateOptionField } from "@/components/templates/TemplateOptionField";
import { OptionList } from "@/components/templates/OptionList";
import { splitExpert } from "@/components/workspace/expertOptions";
import { MediaInputs } from "@/components/workspace/MediaInputs";
import { PoseSection } from "@/components/workspace/PoseSection";
import { RedrawModelOffer } from "@/components/workspace/RedrawModelOffer";
import { RouteStatus } from "@/components/workspace/RouteStatus";
import { SamplingPanel } from "@/components/workspace/SamplingPanel";
import { SeedField } from "@/components/workspace/SeedField";
import { LyricsNotes } from "@/components/workspace/LyricsNotes";
import { MusicStyles } from "@/components/workspace/MusicStyles";
import { SongHelper } from "@/components/workspace/SongHelper";
import { SettingsList } from "@/components/workspace/SettingsList";
import { SizeFields } from "@/components/workspace/SizeFields";
import { SpeedPanel } from "@/components/workspace/SpeedPanel";
import type { InputKind } from "@/components/workspace/stageInputs";
import { WorkflowPicker } from "@/components/workspace/WorkflowPicker";
import { bucketForWorkspace, useWorkspaceStore } from "@/stores/useWorkspaceStore";
import { Badge } from "@/components/ui/Badge";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { modelName } from "@/lib/mediaGoals";
import { familyLabel } from "@/lib/familyLabel";
import { languageSummary } from "@/lib/languages";
import {
  countSectionOverrides,
  generateModels,
  getTemplateOptionValue,
  inputLabels,
  describeWays,
  inputFieldHint,
  activeReader,
  shownOptions,
  distinctNeeds,
  optionId,
  setTemplateOptionValue,
  draftValueOf,
  type DerivedCapabilities,
  type WorkspaceDraft,
} from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";

const ONE_OF = "Needs one of these inputs";

const NONE: never[] = [];

/** Settings of a video, sound or 3D model. Memoized: a running job's progress draws the page
 * many times a second. */
export const MediaInspector = memo(function MediaInspector({
  bootstrap,
  config,
  caps,
  draft,
  lastSeed,
  onUpdateDraft,
  onSelectCheckpoint,
  onConfigUpdated,
  onRetryRoute,
  onResetSection,
  loading = false,
  shownOnStage = NONE,
}: {
  bootstrap: BootstrapPayload | null;
  config: ModelConfigPayload | null;
  caps: DerivedCapabilities;
  draft: WorkspaceDraft;
  lastSeed: number | null;
  onUpdateDraft: (patch: Partial<WorkspaceDraft>) => void;
  onSelectCheckpoint: (ckpt: string) => void;
  onConfigUpdated: (cfg: ModelConfigPayload) => void;
  /** Asks again which workflow Automatic runs, after it failed. */
  onRetryRoute?: () => void;
  onResetSection: (section: string) => void;
  /** The chosen model's settings are on their way. */
  loading?: boolean;
  /** Start files the empty stage asks for, so they are not asked for here as well. */
  shownOnStage?: InputKind[];
}) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const openModels = useAppStore((s) => s.openModels);

  const models = generateModels(bootstrap?.checkpoints, caps.workspace, caps.audioEngine);
  const activeConfig =
    !caps.isConfigStale && config?.checkpoint === draft.checkpoint ? config : null;
  const counts = countSectionOverrides(draft, activeConfig);
  const resolutions = activeConfig?.resolutions || [];
  // Controls that apply now (an adapter's strength shows once an adapter is chosen).
  const read = activeReader(
    [...caps.primaryTemplateOptions, ...caps.advancedTemplateOptions],
    draft.templateValues,
  );
  const { common: primaryShown, expert } = splitExpert(
    shownOptions(caps.primaryTemplateOptions, read),
  );
  const advancedShown = [...expert, ...shownOptions(caps.advancedTemplateOptions, read)];
  // Its only choice is "Automatic" while no model that edits by words is installed.
  const lacksRedraw =
    !bootstrap?.health?.guest &&
    advancedShown.some(
      (opt) => opt.name === "rf.mesh_edit_model" && (opt.choices ?? []).length < 2,
    );
  const media = activeConfig?.media;
  // A music model that sings: RF names its field for the words the same for all of them.
  const song =
    media?.kind === "audio" ? primaryShown.find((opt) => opt.label === "Lyrics") : undefined;
  const inputs = (
    [
      ["image", caps.supportsMediaImage],
      ["video", caps.supportsMediaVideo],
      ["audio", caps.supportsMediaAudio],
    ] as Array<[InputKind, boolean]>
  )
    .filter(([kind, takes]) => takes && !shownOnStage.includes(kind))
    .map(([kind]) => kind);
  // A file the model only can use (Wan's control video) waits in the list below.
  const extra = inputs.filter(
    (kind) => kind !== "image" && inputFieldHint(media, kind)?.startsWith("Optional"),
  );
  const mainInputs = inputs.filter((kind) => !extra.includes(kind));
  // What it can work from. What it needs is in its name above and beside each file.
  const optionalInputs = inputLabels(media, caps.supportsPrompt).filter(
    (label) => !label.startsWith("Needs"),
  );
  const task = activeConfig?.audiocpp?.task;
  const speaks = caps.isAudioCpp && task !== "music" && task !== "sfx";

  // Several values may change at once (Done in the editor): each reads the newest draft.
  const setOption = (opt: Parameters<typeof setTemplateOptionValue>[1], value: unknown) => {
    const state = useWorkspaceStore.getState();
    const current = state.drafts[bucketForWorkspace(caps.workspace, state.audioEngine)];
    onUpdateDraft({ templateValues: setTemplateOptionValue(current.templateValues, opt, value) });
  };

  const speech = caps.workspace === "audio" && caps.audioEngine === "audiocpp";
  const modelLabel = speech
    ? t("Speech model")
    : caps.workspace === "audio"
      ? t("Music model")
      : caps.workspace === "3d"
        ? t("3D model")
        : t("Video model");

  const emptyModelsLabel = speech
    ? t("No speech models installed")
    : caps.workspace === "audio"
      ? t("No music models installed")
      : caps.workspace === "3d"
        ? t("No 3D models installed")
        : t("No video models installed");

  return (
    <div className="flex-1 min-h-0 overflow-y-auto space-y-5 p-4">
      {/* Model Selector */}
      <div className="space-y-1.5" data-rf-field="checkpoint config">
        <div className="flex items-center justify-between gap-2">
          <h3 className="rf-heading flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1">
            <span className="truncate">{modelLabel}</span>
            {/* A 3D model says below what it gives; its family's name is another model's. */}
            {activeConfig?.family &&
              activeConfig.family !== "Unknown" &&
              !activeConfig.media?.about?.length && (
                <Badge>{familyLabel(activeConfig.family)}</Badge>
              )}
          </h3>
          {bootstrap && (
            <button
              type="button"
              // Audio.cpp models have their own list on the Models page.
              onClick={() => openModels(caps.workspace, true, speech ? "AudioCpp" : undefined)}
              title={
                speech
                  ? t("Every speech model, with its size and VRAM, to download")
                  : t("Every model ComfyUI offers for this, with its size, to download")
              }
              className="flex min-h-6 shrink-0 cursor-pointer items-center gap-1 text-xs text-[var(--rf-accent-text)] hover:underline"
            >
              <Boxes className="w-3 h-3" />
              {models.length === 0 ? t("Find a model") : t("More models")}
            </button>
          )}
        </div>

        <RfSelect
          ariaLabel={modelLabel}
          value={draft.checkpoint}
          onChange={onSelectCheckpoint}
          searchable
          placeholder={bootstrap ? emptyModelsLabel : t("Loading...")}
          options={
            models.length === 0
              ? [{ value: "", label: bootstrap ? emptyModelsLabel : t("Loading...") }]
              : models.map((m) => {
                  const needs = distinctNeeds(m, models).map((label) =>
                    label === ONE_OF ? `${t(label)}: ${describeWays(m.ways ?? [], t)}` : t(label),
                  );
                  return {
                    value: m.value,
                    label: [
                      modelName(m.label),
                      languageSummary(m.languages, locale, t).short,
                      ...needs,
                    ]
                      .filter(Boolean)
                      .join(" · "),
                  };
                })
          }
          className="w-full"
        />

        {loading && !activeConfig && (
          <p role="status" className="rf-hint flex items-center gap-1.5 pt-1">
            <Loader2 className="h-3.5 w-3.5 animate-spin" />
            {t("Loading this model's settings…")}
          </p>
        )}

        {optionalInputs.length > 1 && (
          <div className="flex flex-wrap gap-1" data-section="model-inputs">
            {optionalInputs.map((label) => (
              <Badge key={label}>{t(label)}</Badge>
            ))}
          </div>
        )}

        {(() => {
          const spoken = languageSummary(
            models.find((m) => m.value === draft.checkpoint)?.languages,
            locale,
            t,
          ).full;
          return spoken ? (
            <p className="rf-hint line-clamp-2" title={spoken}>
              <span className="font-medium">{t("Languages")}:</span> {spoken}
            </p>
          ) : null;
        })()}

        {/* What an audio.cpp model is; a ComfyUI model's list of workflows is under Workflow. */}
        {!caps.supportsWorkflowTemplates && activeConfig?.templates?.summary && (
          <p className="rf-hint">{activeConfig.templates.summary}</p>
        )}
        {activeConfig?.media?.about?.length ? (
          <p className="rf-hint">{activeConfig.media.about.map((text) => t(text)).join(" ")}</p>
        ) : null}
        {activeConfig?.templates.route_state === "failed" && (
          <RouteStatus
            state="failed"
            error={activeConfig.templates.route_error}
            onRetry={onRetryRoute}
          />
        )}
      </div>

      {media && mainInputs.length > 0 && (
        <div className="space-y-3" data-rf-field="media">
          <MediaInputs
            kinds={mainInputs}
            media={media}
            caps={caps}
            draft={draft}
            onUpdateDraft={onUpdateDraft}
          />
        </div>
      )}

      {activeConfig?.speed && (
        <SpeedPanel
          speed={activeConfig.speed}
          enabled={draft.turbo}
          onChange={(turbo) => onUpdateDraft({ turbo })}
        />
      )}

      {media?.kind === "audio" && song && (
        <MusicStyles
          checkpoint={draft.checkpoint}
          text={draft.prompt}
          onAdd={(style) =>
            onUpdateDraft({
              prompt: draft.prompt.trim() ? `${draft.prompt.trimEnd()}, ${style}` : style,
            })
          }
          onModel={onSelectCheckpoint}
        />
      )}

      {/* The options people change: a voice, lyrics, a 3D model's quality. */}
      {primaryShown.length > 0 && (
        <div className="space-y-3" data-rf-field="templateOptions">
          <div className="flex items-center justify-between gap-2">
            <h3 className="rf-heading">{speaks ? t("Voice and speech") : t("Model options")}</h3>
            {counts.template > 0 && (
              <IconButton
                icon={RotateCcw}
                label={t("Reset section")}
                onClick={() => onResetSection("template")}
              />
            )}
          </div>
          {song && (
            <LyricsNotes
              checkpoint={draft.checkpoint}
              lyrics={String(draftValueOf(draft.templateValues, song) ?? "")}
              onMove={(text, notes) => {
                setOption(song, text);
                onUpdateDraft({
                  prompt: [draft.prompt.trim(), ...notes].filter(Boolean).join(", "),
                });
              }}
            />
          )}
          <OptionList
            options={primaryShown}
            idOf={(opt) => optionId(opt)}
            value={(opt) => draftValueOf(draft.templateValues, opt)}
            onChange={setOption}
            source={draft.startImage?.url || null}
          />
          {lacksRedraw && <RedrawModelOffer />}
        </div>
      )}

      {media && (
        <VideoPanel
          media={media}
          length={draft.videoLength}
          onLength={(videoLength) => onUpdateDraft({ videoLength })}
          frameRate={draft.videoFrameRate}
          onFrameRate={(videoFrameRate) => onUpdateDraft({ videoFrameRate })}
          audioDuration={draft.audioDuration}
          onAudioDuration={(audioDuration) => onUpdateDraft({ audioDuration })}
        />
      )}

      {/* Size (only for workflows taking width and height) */}
      {caps.supportsSize && resolutions.length > 0 && (
        <SizeFields
          aspectRatio={draft.aspectRatio}
          width={draft.width}
          height={draft.height}
          resolutions={resolutions}
          recommended={activeConfig?.recommendedResolution}
          onChange={onUpdateDraft}
        />
      )}

      {caps.isAudioCpp && activeConfig?.audiocpp?.streams && (
        <PlayWhileGenerating
          checked={draft.streamAudio !== false}
          onChange={(next) => onUpdateDraft({ streamAudio: next })}
        />
      )}

      {caps.supportsSeed && activeConfig && (
        <SeedField
          seed={draft.seed}
          random={draft.randomSeed}
          lastSeed={lastSeed}
          onChange={onUpdateDraft}
        />
      )}

      <SettingsList>
        {caps.workspace !== "audio" && caps.supportsPrompt && (
          <PoseSection
            workspace={caps.workspace}
            prompt={draft.prompt}
            onChange={(prompt) => onUpdateDraft({ prompt })}
          />
        )}
        {song && !bootstrap?.health?.guest && (
          <SongHelper
            checkpoint={draft.checkpoint}
            style={draft.prompt}
            lyrics={String(draftValueOf(draft.templateValues, song) ?? "")}
            onStyle={(prompt) => onUpdateDraft({ prompt })}
            onLyrics={(text) => setOption(song, text)}
          />
        )}
        {media &&
          extra.map((kind) => {
            const field = kind === "video" ? "inputVideo" : "inputAudio";
            return (
              <CollapsibleSection
                key={kind}
                title={kind === "video" ? t("Optional video") : t("Optional audio")}
                subtitle={draft[field]?.path.split(/[\\/]/).pop()}
                badgeCount={draft[field] ? 1 : 0}
                defaultOpen={Boolean(draft[field])}
              >
                <MediaInputs
                  kinds={[kind]}
                  media={media}
                  caps={caps}
                  draft={draft}
                  onUpdateDraft={onUpdateDraft}
                />
              </CollapsibleSection>
            );
          })}
        {advancedShown.length > 0 && (
          <CollapsibleSection
            title={t("Advanced model options")}
            fields={primaryShown.length ? [] : ["templateOptions"]}
            badgeCount={primaryShown.length ? 0 : counts.template}
            onReset={() => onResetSection("template")}
          >
            <OptionGroups
              options={advancedShown}
              isSet={(opt) => draftValueOf(draft.templateValues, opt) !== undefined}
              render={(opt) => (
                <TemplateOptionField
                  key={optionId(opt)}
                  option={opt}
                  value={getTemplateOptionValue(draft.templateValues, opt)}
                  onChange={(val) => setOption(opt, val)}
                />
              )}
            />
          </CollapsibleSection>
        )}
        {caps.supportsSampling && (
          <SamplingPanel
            checkpoint={draft.checkpoint}
            config={activeConfig}
            performancePreset={draft.performancePreset}
            workflow={draft.selectedWorkflow}
            turbo={Boolean(activeConfig?.speed?.lora) && draft.turbo}
            onPerformanceChange={(performancePreset) => onUpdateDraft({ performancePreset })}
            onConfigUpdated={onConfigUpdated}
          />
        )}
        {caps.supportsWorkflowTemplates && activeConfig && (
          <WorkflowPicker
            templates={activeConfig.templates}
            value={draft.selectedWorkflow}
            onChange={(selectedWorkflow) => onUpdateDraft({ selectedWorkflow })}
            onRetry={onRetryRoute}
            sourceField={
              caps.requiresMediaVideo
                ? "inputVideo"
                : caps.requiresMediaAudio
                  ? "inputAudio"
                  : "startImage"
            }
          />
        )}
      </SettingsList>
    </div>
  );
});
