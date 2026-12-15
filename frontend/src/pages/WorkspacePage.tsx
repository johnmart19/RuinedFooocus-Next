import React, { useCallback, useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { apiFetch } from "@/api/client";
import type { GeneratedImageItem, GenerationJob, ModelConfigPayload } from "@/api/types";
import { MediaEditor } from "@/components/editor/MediaEditor";
import { scheduledLoraFromReplay } from "@/components/create/scheduledLoraState";
import { ImageInspector } from "@/components/workspace/ImageInspector";
import { MediaInspector } from "@/components/workspace/MediaInspector";
import { PromptDock } from "@/components/workspace/PromptDock";
import { WorkspaceHeader } from "@/components/workspace/WorkspaceHeader";
import { WorkspaceStage } from "@/components/workspace/WorkspaceStage";
import { useI18n } from "@/i18n/useI18n";
import { buildGenerationPayload } from "@/lib/requestBuilder";
import {
  classifyCheckpoint,
  configFitsDraft,
  deriveCapabilities,
  filterCheckpointsForWorkspace,
  replayTemplatePatch,
  validateGeneration,
  type WorkspaceDraft,
  type WorkspaceId,
} from "@/lib/workspaceCapabilities";
import { EditorPage } from "@/pages/EditorPage";
import { useAppStore } from "@/stores/useAppStore";
import { bucketForWorkspace, useWorkspaceStore } from "@/stores/useWorkspaceStore";
import { cancelJob } from "@/lib/stopJob";
import { queueWrite } from "@/lib/pendingWrites";
import { configReady, settledDraft } from "@/lib/settledDraft";
import { isActive, latestJob } from "@/lib/jobs";
import { jobPlace, placeKey } from "@/lib/jobPlace";

export const WorkspacePage: React.FC<{ workspace: WorkspaceId }> = ({ workspace }) => {
  const { t } = useI18n();
  const bootstrap = useAppStore((s) => s.bootstrap);
  const jobs = useAppStore((s) => s.jobs);
  const trackJob = useAppStore((s) => s.trackJob);
  const pushToast = useAppStore((s) => s.pushToast);
  const pendingReplay = useAppStore((s) => s.pendingCreateReplay);
  const clearPendingReplay = useAppStore((s) => s.clearPendingCreateReplay);
  const openInEditor = useAppStore((s) => s.openInEditor);

  const audioEngine = useWorkspaceStore((s) => s.audioEngine);
  const setAudioEngine = useWorkspaceStore((s) => s.setAudioEngine);
  const task = useWorkspaceStore((s) => s.activeWorkspaceTask[workspace]);
  const setWorkspaceTask = useWorkspaceStore((s) => s.setWorkspaceTask);
  const bucket = bucketForWorkspace(workspace, audioEngine);
  const draft = useWorkspaceStore((s) => s.drafts[bucket]);
  const updateDraft = useWorkspaceStore((s) => s.updateDraft);
  const applyModelConfig = useWorkspaceStore((s) => s.applyModelConfig);
  const resetSection = useWorkspaceStore((s) => s.resetSection);
  const notices = useWorkspaceStore((s) => s.resetNotices[workspace]);
  const dismissNotices = useWorkspaceStore((s) => s.dismissNotices);
  const mediaSources = useWorkspaceStore((s) => s.mediaSources);
  const setMediaSource = useWorkspaceStore((s) => s.setMediaSource);
  const initDefaults = useWorkspaceStore((s) => s.initDefaults);
  const modelConfigs = useWorkspaceStore((s) => s.modelConfigs);

  const [submitting, setSubmitting] = useState(false);
  const [selectedResultIdx, setSelectedResultIdx] = useState(0);
  const [lastMeta, setLastMeta] = useState<Record<string, unknown> | null>(null);

  const configSeqRef = useRef(0);
  // Bumped to fetch the model config again (a sampling edit's response that
  // arrived after the model or workflow changed is dropped, then refreshed).
  const [configRefresh, setConfigRefresh] = useState(0);
  // The model config load in flight (a run waits for it) and the last one that
  // failed, shown with Retry: a run never falls back to an older config.
  const configLoadRef = useRef<Promise<void> | null>(null);
  const [configFailure, setConfigFailure] = useState<{ key: string; message: string } | null>(
    null,
  );
  const configKey = [
    draft.checkpoint,
    draft.selectedWorkflow,
    draft.performancePreset,
    configRefresh,
  ].join("|");
  // Only the current pick's failure is shown; a new pick or Retry starts over.
  const configError = configFailure?.key === configKey ? configFailure.message : null;
  const replaySamplingRef = useRef<{
    checkpoint: string;
    values: Record<string, unknown>;
  } | null>(null);

  // Initialize profile defaults once bootstrap arrives
  const onBootstrapInit = useEffectEvent((defs: Record<string, unknown>) => {
    initDefaults(defs);
  });
  useEffect(() => {
    if (bootstrap?.defaults) onBootstrapInit(bootstrap.defaults);
  }, [bootstrap?.defaults]);

  // Ensure each workspace (and Audio engine) defaults to a valid installed checkpoint
  const availableModels = useMemo(
    () => filterCheckpointsForWorkspace(bootstrap?.checkpoints, workspace, audioEngine),
    [bootstrap?.checkpoints, workspace, audioEngine],
  );
  const ensureCheckpoint = useEffectEvent((models: typeof availableModels, currentCkpt: string) => {
    if (!bootstrap || models.length === 0) return;
    if (currentCkpt && models.some((m) => m.value === currentCkpt)) return;
    const preferred =
      workspace === "images" &&
      bootstrap.selected_checkpoint &&
      models.some((m) => m.value === bootstrap.selected_checkpoint)
        ? bootstrap.selected_checkpoint
        : (models.find((m) => m.from_prompt !== false) ?? models[0]).value;
    updateDraft(workspace, { checkpoint: preferred });
  });
  useEffect(() => {
    ensureCheckpoint(availableModels, draft.checkpoint);
  }, [availableModels, draft.checkpoint, workspace, audioEngine]);

  // Consume pending Replay / Model selection handed via store
  const handleReplay = useEffectEvent((replay: Record<string, unknown>) => {
    const ckpt =
      typeof replay.base_model_name === "string" && replay.base_model_name
        ? replay.base_model_name
        : typeof replay.checkpoint === "string"
          ? replay.checkpoint
          : "";
    const target = ckpt ? classifyCheckpoint(ckpt, bootstrap) : { workspace };
    if (target.workspace !== workspace) return;

    const patch: Partial<WorkspaceDraft> = {};
    if (ckpt) {
      patch.checkpoint = ckpt;
      const values: Record<string, unknown> = {};
      for (const key of ["custom_steps", "cfg", "sampler_name", "scheduler"]) {
        const val = replay[key];
        if (typeof val === "number" || typeof val === "string") values[key] = val;
      }
      replaySamplingRef.current = { checkpoint: ckpt, values };
    }
    if (typeof replay.prompt === "string") patch.prompt = replay.prompt;
    if (typeof replay.negative === "string") patch.negativePrompt = replay.negative;
    // The workflow and model-specific values (a workflow's options, audio.cpp's
    // request, model and adapter settings), grouped by where each goes. A saved
    // result replaces the draft's; the model's options, once loaded, drop any
    // that no longer apply.
    Object.assign(patch, replayTemplatePatch(replay));
    if (typeof replay.width === "number") {
      patch.width = replay.width;
      patch.aspectRatio = "Custom...";
      patch.followSize = false;
    }
    if (typeof replay.height === "number") {
      patch.height = replay.height;
      patch.aspectRatio = "Custom...";
      patch.followSize = false;
    }
    if (typeof replay.seed === "number") {
      patch.seed = replay.seed;
      patch.randomSeed = false;
    }
    if (typeof replay.automatic_upscale === "string") {
      patch.upscaler = replay.automatic_upscale || "Off";
    }
    if (typeof replay.automatic_upscale_target === "string") {
      patch.upscaleTarget = replay.automatic_upscale_target || "Generated image";
    }
    if (Array.isArray(replay.style_selection)) {
      patch.selectedStyles = replay.style_selection.map(String);
    }
    if (typeof replay.video_length === "number") patch.videoLength = replay.video_length;
    if (typeof replay.video_frame_rate === "number") patch.videoFrameRate = replay.video_frame_rate;
    if (typeof replay.audio_duration === "number") patch.audioDuration = replay.audio_duration;
    if (typeof replay.media_image === "string" && typeof replay.media_image_url === "string") {
      patch.startImage = { path: replay.media_image, url: replay.media_image_url };
    } else if (typeof replay.base_model_name === "string") {
      patch.startImage = null;
    }
    if (typeof replay.media_video === "string" && typeof replay.media_video_url === "string") {
      patch.inputVideo = { path: replay.media_video, url: replay.media_video_url };
    } else if (typeof replay.base_model_name === "string") {
      patch.inputVideo = null;
    }
    if (typeof replay.media_audio === "string" && typeof replay.media_audio_url === "string") {
      patch.inputAudio = { path: replay.media_audio, url: replay.media_audio_url };
    } else if (typeof replay.base_model_name === "string") {
      patch.inputAudio = null;
    }
    const replayedSchedLora = scheduledLoraFromReplay(replay);
    if (replayedSchedLora) {
      patch.schedLora = replayedSchedLora;
    }
    if (typeof replay.hires_enabled === "boolean") patch.hiresEnabled = replay.hires_enabled;
    if (typeof replay.hires_scale === "number") patch.hiresScale = replay.hires_scale;
    if (typeof replay.hires_upscaler === "string") patch.hiresUpscaler = replay.hires_upscaler;
    if (typeof replay.hires_steps === "number") patch.hiresSteps = replay.hires_steps;
    if (typeof replay.hires_denoise === "number") patch.hiresDenoise = replay.hires_denoise;
    if (typeof replay.img2img_path === "string" && replay.img2img_path) {
      patch.img2imgPath = replay.img2img_path;
      patch.img2imgUrl = typeof replay.img2img_url === "string" ? replay.img2img_url : null;
      patch.cnSelection = "Img2Img";
    }
    if (Array.isArray(replay.loras)) {
      const parsed: Array<{ name: string; strength: number }> = [];
      for (const item of replay.loras) {
        if (Array.isArray(item) && item.length >= 2 && typeof item[1] === "string") {
          const [wStr, ...rest] = item[1].split(" - ");
          const name = rest.join(" - ");
          const strength = Number(wStr);
          if (name && name !== "None" && Number.isFinite(strength)) {
            parsed.push({ name, strength });
          }
        }
      }
      if (parsed.length > 0) patch.selectedLoras = parsed;
    }

    updateDraft(workspace, patch);
    clearPendingReplay();
    pushToast(
      "success",
      replay.from_browser
        ? t("Model selected.")
        : workspace === "images"
          ? t("Loaded generation settings from image.")
          : t("Loaded the settings this result was made with."),
    );
  });

  useEffect(() => {
    if (!pendingReplay) return;
    handleReplay(pendingReplay);
  }, [pendingReplay, workspace]);

  // Fetch model-config safely with sequence guard so slow responses never overwrite newer picks
  useEffect(() => {
    if (!draft.checkpoint || task !== "generate") return;
    const seq = ++configSeqRef.current;
    let cancelled = false;
    const stale = () => cancelled || seq !== configSeqRef.current;
    const load = apiFetch<ModelConfigPayload>(
      `/api/v1/generation/model-config?checkpoint=${encodeURIComponent(draft.checkpoint)}&workflow=${encodeURIComponent(draft.selectedWorkflow)}&performance=${encodeURIComponent(draft.performancePreset)}`,
    )
      .then(async (cfg) => {
        if (stale()) return;
        let resolved = cfg;
        const pendingSampling = replaySamplingRef.current;
        if (pendingSampling && pendingSampling.checkpoint === cfg.checkpoint) {
          replaySamplingRef.current = null;
          // A reuse's sampling values, written in order with any edits; a newer
          // pick (another model, workflow or preset) stops the rest.
          for (const row of cfg.sampling?.rows || []) {
            const nextVal = pendingSampling.values[row.key];
            if (nextVal === undefined || String(nextVal) === String(row.value)) continue;
            if (stale()) return;
            try {
              resolved = await queueWrite(() =>
                apiFetch<ModelConfigPayload>("/api/v1/generation/model-overrides", {
                  method: "PUT",
                  body: JSON.stringify({
                    checkpoint: cfg.checkpoint,
                    action: "edit",
                    field: row.key,
                    value: nextVal,
                    performance: cfg.selected_performance || draft.performancePreset,
                    workflow: draft.selectedWorkflow,
                  }),
                }),
              );
            } catch {
              break;
            }
          }
        }
        if (stale()) return;
        applyModelConfig(workspace, resolved);
      })
      .catch((err) => {
        if (stale()) return;
        setConfigFailure({
          key: configKey,
          message: err instanceof Error ? err.message : String(err),
        });
      });
    configLoadRef.current = load;
    return () => {
      cancelled = true;
    };
  }, [
    draft.checkpoint,
    draft.selectedWorkflow,
    draft.performancePreset,
    task,
    workspace,
    applyModelConfig,
    configRefresh,
    configKey,
  ]);

  // A sampling edit's response: applied only while it still belongs to the
  // draft; otherwise the config is fetched again for the current pick.
  const handleConfigUpdated = useCallback(
    (cfg: ModelConfigPayload) => {
      const state = useWorkspaceStore.getState();
      const current = state.drafts[bucketForWorkspace(workspace, state.audioEngine)];
      if (!configFitsDraft(cfg, current)) {
        setConfigRefresh((n) => n + 1);
        return;
      }
      applyModelConfig(workspace, cfg);
    },
    [workspace, applyModelConfig],
  );

  const activeConfig = draft.checkpoint ? modelConfigs[draft.checkpoint] || null : null;
  const caps = useMemo(
    () => deriveCapabilities(activeConfig, workspace, audioEngine, draft.checkpoint),
    [activeConfig, workspace, audioEngine, draft.checkpoint],
  );
  const validationIssues = useMemo(
    () => validateGeneration(draft, caps, activeConfig),
    [draft, caps, activeConfig],
  );

  // The latest job Create started here, for this workspace and audio engine. The
  // Editor's, another engine's and API clients' jobs neither show here nor block
  // Generate, and Stop never reaches them.
  const activeJob = useMemo(
    () => latestJob(jobs, (job) => jobPlace(job, bootstrap) === placeKey(workspace, audioEngine)),
    [jobs, bootstrap, workspace, audioEngine],
  );
  const isRunning = isActive(activeJob);

  const results: GeneratedImageItem[] = useMemo(() => activeJob?.images || [], [activeJob]);

  useEffect(() => {
    if (!activeJob || activeJob.status !== "completed" || results.length === 0) return;
    const first = results[0];
    if (!first || (first.kind && first.kind !== "image")) return;
    apiFetch<{ metadata: Record<string, unknown> }>(
      `/api/v1/gallery/metadata?path=${encodeURIComponent(first.path)}`,
    )
      .then((res) => setLastMeta(res.metadata))
      .catch(() => {});
  }, [activeJob, results]);

  const handleGenerate = useCallback(async () => {
    if (submitting || isRunning || validationIssues.length > 0) return;
    // A field still being edited (a CFG typed, then Ctrl+Enter) commits first.
    const focused = document.activeElement;
    if (focused instanceof HTMLElement && focused.closest("[data-section]")) focused.blur();
    setSubmitting(true);
    setSelectedResultIdx(0);
    try {
      // Run with exactly what the page shows once every settings write and the
      // model config for the current pick have landed; never an older config.
      const current = await settledDraft(workspace, configLoadRef, () => {
        const state = useWorkspaceStore.getState();
        const runDraft = state.drafts[bucketForWorkspace(workspace, state.audioEngine)];
        return {
          draft: runDraft,
          config: runDraft.checkpoint ? state.modelConfigs[runDraft.checkpoint] || null : null,
          audioEngine: state.audioEngine,
        };
      });
      if (!current) {
        pushToast("error", t("This model's settings did not load. Retry, then Generate."));
        return;
      }
      const { draft: runDraft, config: runConfig, caps: runCaps } = current;
      if (validateGeneration(runDraft, runCaps, runConfig).length > 0) return;
      const payload = buildGenerationPayload(runDraft, runCaps, runConfig);
      const job = await apiFetch<GenerationJob>("/api/v1/generation/jobs", {
        method: "POST",
        body: JSON.stringify({ ...payload, origin: "create" }),
      });
      trackJob(job);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed to start generation."));
    } finally {
      setSubmitting(false);
    }
  }, [submitting, isRunning, validationIssues.length, workspace, trackJob, pushToast, t]);

  const activeJobId = activeJob?.job_id;
  const handleStop = useCallback(async () => {
    if (activeJobId == null) return;
    try {
      await cancelJob(activeJobId);
    } catch (err) {
      // It may have finished between the click and the request.
      if (!isActive(useAppStore.getState().jobs[activeJobId])) return;
      pushToast("error", err instanceof Error ? err.message : t("Could not stop job."));
    }
  }, [activeJobId, pushToast, t]);

  const handleSelectCheckpoint = (checkpoint: string) => {
    updateDraft(workspace, {
      checkpoint,
      selectedWorkflow: "",
      templateValues: {},
      startImage: null,
      inputVideo: null,
      inputAudio: null,
    });
  };

  const lastSeed =
    lastMeta && (lastMeta.Seed !== undefined || lastMeta.seed !== undefined)
      ? Number(lastMeta.Seed ?? lastMeta.seed)
      : null;

  return (
    <div className="flex-1 min-h-0 flex flex-col p-3 gap-3 overflow-hidden">
      <WorkspaceHeader
        workspace={workspace}
        task={task}
        onTaskChange={(nextTask) => setWorkspaceTask(workspace, nextTask)}
        audioEngine={audioEngine}
        onAudioEngineChange={(engine) => setAudioEngine(engine)}
        family={activeConfig?.family || null}
        caps={caps}
        notices={notices}
        onDismissNotices={() => dismissNotices(workspace)}
      />

      {task === "process" ? (
        workspace === "images" ? (
          <div className="flex-1 min-h-0 flex flex-col overflow-hidden rounded-xl border border-[var(--rf-border)]">
            <EditorPage />
          </div>
        ) : (
          <MediaEditor
            kind={workspace}
            source={mediaSources[workspace]}
            onSource={(next) => setMediaSource(workspace, next)}
            engineFilter={workspace === "audio" ? audioEngine : undefined}
          />
        )
      ) : (
        <div className="flex-1 min-h-0 flex flex-col lg:flex-row gap-3 overflow-y-auto lg:overflow-hidden">
          {/* Left / Center Stage + Prompt Dock */}
          <div className="flex-1 min-w-0 min-h-[24rem] lg:min-h-0 flex flex-col gap-3">
            <WorkspaceStage
              caps={caps}
              draft={draft}
              activeJob={activeJob}
              isRunning={isRunning}
              defaultImageUrl={bootstrap?.default_image_url || null}
              results={results}
              jobText={activeJob?.status === "completed" ? activeJob.text || null : null}
              selectedResultIdx={selectedResultIdx}
              onSelectResult={setSelectedResultIdx}
              onUpdateDraft={(patch) => updateDraft(workspace, patch)}
              onOpenProcess={(path) => openInEditor(path)}
            />

            <PromptDock
              caps={caps}
              audioTask={activeConfig?.audiocpp?.task}
              prompt={draft.prompt}
              negativePrompt={draft.negativePrompt}
              onPromptChange={(prompt) => updateDraft(workspace, { prompt })}
              onNegativePromptChange={(negativePrompt) =>
                updateDraft(workspace, { negativePrompt })
              }
              validationIssues={validationIssues}
              isRunning={isRunning}
              submitting={submitting}
              configProblem={
                configError
                  ? { message: configError, onRetry: () => setConfigRefresh((n) => n + 1) }
                  : null
              }
              configLoading={Boolean(
                draft.checkpoint &&
                task === "generate" &&
                (!activeConfig || !configReady(activeConfig, draft)),
              )}
              onGenerate={() => void handleGenerate()}
              onStop={() => void handleStop()}
            />
          </div>

          {/* Right Inspector */}
          <aside className="rf-elevated rounded-xl w-full lg:w-[22rem] xl:w-[25rem] 2xl:w-[27.5rem] lg:h-auto min-h-0 flex flex-col lg:shrink-0 border border-[var(--rf-border)]">
            {workspace === "images" ? (
              <ImageInspector
                bootstrap={bootstrap}
                config={activeConfig}
                caps={caps}
                draft={draft}
                lastMeta={lastMeta}
                onUpdateDraft={(patch) => updateDraft("images", patch)}
                onSelectCheckpoint={handleSelectCheckpoint}
                onConfigUpdated={handleConfigUpdated}
                onResetSection={(section) => resetSection("images", section)}
              />
            ) : (
              <MediaInspector
                bootstrap={bootstrap}
                config={activeConfig}
                caps={caps}
                draft={draft}
                lastSeed={lastSeed !== null && Number.isFinite(lastSeed) ? lastSeed : null}
                onUpdateDraft={(patch) => updateDraft(workspace, patch)}
                onSelectCheckpoint={handleSelectCheckpoint}
                onConfigUpdated={handleConfigUpdated}
                onResetSection={(section) => resetSection(workspace, section)}
              />
            )}
          </aside>
        </div>
      )}
    </div>
  );
};
