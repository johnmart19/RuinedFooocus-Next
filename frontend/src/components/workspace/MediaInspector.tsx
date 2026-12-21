import React from "react";
import { OptionGroups } from "@/components/templates/OptionGroups";
import { PlayWhileGenerating } from "@/components/media/StreamPlayback";
import { Boxes, Dices, RotateCcw } from "lucide-react";
import type { BootstrapPayload, ModelConfigPayload } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { VideoPanel } from "@/components/create/VideoPanel";
import { TemplateOptionField } from "@/components/templates/TemplateOptionField";
import { OptionList } from "@/components/templates/OptionList";
import { RouteStatus } from "@/components/workspace/RouteStatus";
import { bucketForWorkspace, useWorkspaceStore } from "@/stores/useWorkspaceStore";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { apiFetch } from "@/api/client";
import { SpeedPanel } from "@/components/workspace/SpeedPanel";
import { SamplingPanel } from "@/components/workspace/SamplingPanel";
import { useI18n } from "@/i18n/useI18n";
import { languageSummary } from "@/lib/languages";
import {
  countSectionOverrides,
  filterCheckpointsForWorkspace,
  getTemplateOptionValue,
  inputLabels,
  describeWays,
  activeReader,
  shownOptions,
  needsLabels,
  optionId,
  setTemplateOptionValue,
  draftValueOf,
  type DerivedCapabilities,
  type WorkspaceDraft,
} from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";

const ONE_OF = "Needs one of these inputs";

export const MediaInspector: React.FC<{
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
}> = ({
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
}) => {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const openModels = useAppStore((s) => s.openModels);

  const models = filterCheckpointsForWorkspace(
    bootstrap?.checkpoints,
    caps.workspace,
    caps.audioEngine,
  );
  const activeConfig =
    !caps.isConfigStale && config?.checkpoint === draft.checkpoint ? config : null;
  const counts = countSectionOverrides(draft, activeConfig);
  const resolutions = activeConfig?.resolutions || [];
  // Controls that apply now (an adapter's strength shows once an adapter is chosen).
  const read = activeReader(
    [...caps.primaryTemplateOptions, ...caps.advancedTemplateOptions],
    draft.templateValues,
  );
  const primaryShown = shownOptions(caps.primaryTemplateOptions, read);
  const advancedShown = shownOptions(caps.advancedTemplateOptions, read);

  const modelLabel = caps.isAudioCpp
    ? t("Audio.cpp model")
    : caps.workspace === "audio"
      ? t("ComfyUI audio model")
      : caps.workspace === "3d"
        ? t("3D model")
        : t("Video model");

  const emptyModelsLabel = caps.isAudioCpp
    ? t("No Audio.cpp models installed")
    : caps.workspace === "audio"
      ? t("No ComfyUI audio models installed")
      : caps.workspace === "3d"
        ? t("No 3D models installed")
        : t("No video models installed");

  const handleResolutionPick = (val: string) => {
    const patch: Partial<WorkspaceDraft> = { aspectRatio: val, followSize: false };
    if (val !== "Custom...") {
      const m = val.match(/^(\d+)\s*[×x]\s*(\d+)/i);
      if (m) {
        patch.width = Number(m[1]);
        patch.height = Number(m[2]);
      }
    }
    onUpdateDraft(patch);
  };

  return (
    <div className="flex-1 min-h-0 overflow-y-auto p-3.5 space-y-3">
      {/* Model Selector */}
      <div className="space-y-1.5" data-rf-field="checkpoint config">
        <div className="flex items-center justify-between gap-2">
          <label className="text-xs font-semibold text-[var(--rf-text-muted)]">{modelLabel}</label>
          {bootstrap && (
            <button
              type="button"
              // Audio.cpp models have their own list on the Models page.
              onClick={() =>
                openModels(caps.workspace, true, caps.isAudioCpp ? "AudioCpp" : undefined)
              }
              title={
                caps.isAudioCpp
                  ? t("Every Audio.cpp model, with its size and VRAM, to download")
                  : t("Every model ComfyUI offers for this, with its size, to download")
              }
              className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline flex items-center gap-1 cursor-pointer"
            >
              <Boxes className="w-3 h-3" />
              {models.length === 0 ? t("Browse models") : t("More models")}
            </button>
          )}
        </div>

        <RfSelect
          value={draft.checkpoint}
          onChange={onSelectCheckpoint}
          searchable
          placeholder={bootstrap ? emptyModelsLabel : t("Loading...")}
          options={
            models.length === 0
              ? [{ value: "", label: bootstrap ? emptyModelsLabel : t("Loading...") }]
              : models.map((m) => {
                  const needs = needsLabels(m).map((label) =>
                    label === ONE_OF ? `${t(label)}: ${describeWays(m.ways ?? [], t)}` : t(label),
                  );
                  return {
                    value: m.value,
                    label: [m.label, languageSummary(m.languages, locale, t).short, ...needs]
                      .filter(Boolean)
                      .join(" · "),
                  };
                })
          }
          className="w-full"
        />

        {activeConfig?.media && (
          <div className="flex flex-wrap gap-1" data-section="model-inputs">
            {inputLabels(activeConfig.media, caps.supportsPrompt).map((label) => {
              // A requirement the workspace already has an input for reads as met.
              const met =
                (label === "Needs an image" && !!draft.startImage) ||
                (label === "Needs a video" && !!draft.inputVideo) ||
                (label === "Needs audio" && !!draft.inputAudio);
              return (
                <span
                  key={label}
                  className={`rounded px-1.5 py-0.5 text-[0.625rem] ${
                    label.startsWith("Needs") && !met
                      ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]"
                      : "bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)]"
                  }`}
                >
                  {met && "✓ "}
                  {label === ONE_OF
                    ? `${t(label)}: ${describeWays(activeConfig.media?.ways ?? [], t)}`
                    : t(label)}
                </span>
              );
            })}
          </div>
        )}

        {(() => {
          const spoken = languageSummary(
            models.find((m) => m.value === draft.checkpoint)?.languages,
            locale,
            t,
          ).full;
          return spoken ? (
            <p className="text-[0.6875rem] text-[var(--rf-text-muted)] leading-snug">
              <span className="font-semibold">{t("Languages")}:</span> {spoken}
            </p>
          ) : null;
        })()}

        {activeConfig?.templates?.summary && (
          <p className="text-[0.6875rem] text-[var(--rf-text-dim)] leading-snug">
            {activeConfig.templates.summary}
          </p>
        )}
      </div>

      {/* ComfyUI Workflow Template Picker (only when engine offers templates) */}
      {caps.supportsWorkflowTemplates && activeConfig && (
        <div data-rf-field="workflow" className="rf-panel rounded-xl p-3 space-y-1.5">
          <label className="text-xs font-semibold text-[var(--rf-text-muted)] block">
            {t("Workflow")}
          </label>
          <RfSelect
            size="sm"
            value={draft.selectedWorkflow}
            onChange={(val) => onUpdateDraft({ selectedWorkflow: val })}
            options={activeConfig.templates.workflows.map((w) => ({
              value: w.value,
              label:
                !w.value && activeConfig.templates.active_mode
                  ? `${w.label} · ${activeConfig.templates.active_mode}`
                  : w.label,
            }))}
            className="w-full"
          />
          <RouteStatus
            state={activeConfig.templates.route_state}
            error={activeConfig.templates.route_error}
            onRetry={onRetryRoute}
            sourceField={
              caps.requiresMediaVideo
                ? "inputVideo"
                : caps.requiresMediaAudio
                  ? "inputAudio"
                  : "startImage"
            }
          />
        </div>
      )}

      {activeConfig?.speed && (
        <SpeedPanel
          speed={activeConfig.speed}
          enabled={draft.turbo}
          onChange={(turbo) => onUpdateDraft({ turbo })}
          onInstalled={() => {
            const query = new URLSearchParams({
              checkpoint: draft.checkpoint,
              workflow: draft.selectedWorkflow || "",
              performance: draft.performancePreset || "",
            });
            void apiFetch<ModelConfigPayload>(`/api/v1/generation/model-config?${query}`)
              .then(onConfigUpdated)
              .catch(() => {});
          }}
        />
      )}

      {/* Media Inputs & Ranges (frames/fps/duration, startImage, inputVideo, inputAudio) */}
      {activeConfig?.media &&
        (activeConfig.media.length ||
          activeConfig.media.frame_rate ||
          activeConfig.media.duration ||
          activeConfig.media.from_image ||
          activeConfig.media.from_video ||
          activeConfig.media.from_audio) && (
          <VideoPanel
            media={activeConfig.media}
            length={draft.videoLength}
            onLength={(videoLength) => onUpdateDraft({ videoLength })}
            frameRate={draft.videoFrameRate}
            onFrameRate={(videoFrameRate) => onUpdateDraft({ videoFrameRate })}
            audioDuration={draft.audioDuration}
            onAudioDuration={(audioDuration) => onUpdateDraft({ audioDuration })}
            startImage={draft.startImage}
            onStartImage={(startImage) => onUpdateDraft({ startImage })}
            inputVideo={draft.inputVideo}
            onInputVideo={(inputVideo) => onUpdateDraft({ inputVideo })}
            inputAudio={draft.inputAudio}
            onInputAudio={(inputAudio) => onUpdateDraft({ inputAudio })}
            requiresImage={caps.requiresMediaImage}
            requiresVideo={caps.requiresMediaVideo}
            requiresAudio={caps.requiresMediaAudio}
          />
        )}

      {caps.isAudioCpp && activeConfig?.audiocpp?.streams && (
        <div className="rf-panel rounded-xl p-3">
          <PlayWhileGenerating
            checked={draft.streamAudio !== false}
            onChange={(next) => onUpdateDraft({ streamAudio: next })}
          />
        </div>
      )}

      {/* Primary Template / Engine Options */}
      {primaryShown.length > 0 && (
        <div className="rf-panel rounded-xl p-3 space-y-3" data-rf-field="templateOptions">
          <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
            {caps.isAudioCpp ? t("Voice & Synthesis Options") : t("Workflow options")}
          </div>
          <OptionList
            options={primaryShown}
            idOf={(opt) => optionId(opt)}
            value={(opt) => draftValueOf(draft.templateValues, opt)}
            onChange={(opt, val) => {
              // Several values may change at once (Done in the editor): each
              // reads the newest draft.
              const state = useWorkspaceStore.getState();
              const current = state.drafts[bucketForWorkspace(caps.workspace, state.audioEngine)];
              onUpdateDraft({
                templateValues: setTemplateOptionValue(current.templateValues, opt, val),
              });
            }}
            source={draft.startImage?.url || null}
          />
        </div>
      )}

      {/* Spatial Size (only for workflows taking width/height) */}
      {caps.supportsSize && resolutions.length > 0 && (
        <div className="rf-panel rounded-xl p-3 space-y-2.5">
          <div className="text-xs font-semibold text-[var(--rf-text-muted)]">{t("Size")}</div>
          <RfSelect
            size="sm"
            value={draft.aspectRatio}
            onChange={handleResolutionPick}
            options={resolutions}
            className="w-full"
          />
          <div className="grid grid-cols-2 gap-2">
            <input
              type="number"
              min={64}
              max={8192}
              step={8}
              value={draft.width}
              onChange={(e) => onUpdateDraft({ followSize: false, width: Number(e.target.value) })}
              className="rf-input w-full px-2.5 py-1.5 text-xs"
              aria-label={t("Width")}
            />
            <input
              type="number"
              min={64}
              max={8192}
              step={8}
              value={draft.height}
              onChange={(e) => onUpdateDraft({ followSize: false, height: Number(e.target.value) })}
              className="rf-input w-full px-2.5 py-1.5 text-xs"
              aria-label={t("Height")}
            />
          </div>
        </div>
      )}

      {/* Sampling (only when engine/model uses steps/sampler/scheduler/CFG) */}
      {caps.supportsSampling && (
        <SamplingPanel
          checkpoint={draft.checkpoint}
          config={activeConfig}
          performancePreset={draft.performancePreset}
          workflow={draft.selectedWorkflow}
          onPerformanceChange={(performancePreset) => onUpdateDraft({ performancePreset })}
          onConfigUpdated={onConfigUpdated}
        />
      )}

      {/* Seed Control */}
      {caps.supportsSeed && (
        <div className="rf-panel rounded-xl p-3 space-y-1.5">
          <label className="text-xs font-semibold text-[var(--rf-text-muted)] block">
            {t("Seed")}
          </label>
          <div className="flex items-stretch gap-1.5">
            <input
              type="number"
              aria-label={t("Seed")}
              value={draft.randomSeed ? "" : draft.seed}
              placeholder={draft.randomSeed ? t("Random") : undefined}
              disabled={draft.randomSeed}
              onChange={(e) => onUpdateDraft({ seed: Number(e.target.value) })}
              className="rf-input flex-1 min-w-0 px-2.5 py-1.5 text-xs disabled:opacity-60"
            />
            <button
              type="button"
              aria-pressed={draft.randomSeed}
              onClick={() => onUpdateDraft({ randomSeed: !draft.randomSeed })}
              title={t("Random seed")}
              className={`px-2 rounded border cursor-pointer shrink-0 ${
                draft.randomSeed
                  ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)]"
                  : "rf-btn-secondary"
              }`}
            >
              <Dices className="w-3.5 h-3.5" />
            </button>
            {lastSeed !== null && (
              <button
                type="button"
                onClick={() => onUpdateDraft({ seed: lastSeed, randomSeed: false })}
                title={t("Reuse last seed")}
                className="px-2 rounded border rf-btn-secondary cursor-pointer shrink-0"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>
      )}

      {/* Advanced Options (Collapsible with override badge & reset) */}
      {advancedShown.length > 0 && (
        <CollapsibleSection
          title={t("Advanced model options")}
          fields={primaryShown.length ? [] : ["templateOptions"]}
          badgeCount={counts.template}
          onReset={() => onResetSection("template")}
        >
          <OptionGroups
            options={advancedShown}
            render={(opt) => (
              <TemplateOptionField
                key={optionId(opt)}
                option={opt}
                value={getTemplateOptionValue(draft.templateValues, opt)}
                onChange={(val) =>
                  onUpdateDraft({
                    templateValues: setTemplateOptionValue(draft.templateValues, opt, val),
                  })
                }
              />
            )}
          />
        </CollapsibleSection>
      )}
    </div>
  );
};
