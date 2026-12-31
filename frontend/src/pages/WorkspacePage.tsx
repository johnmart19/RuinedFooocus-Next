import { closestSize } from "@/lib/resourceHelpers";
import React, { useCallback, useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { apiFetch, mediaUrl } from "@/api/client";
import type { GenerationJob, ModelConfigPayload } from "@/api/types";
import { MediaEditor } from "@/components/editor/MediaEditor";
import { ImageInspector } from "@/components/workspace/ImageInspector";
import { MediaInspector } from "@/components/workspace/MediaInspector";
import { PromptDock } from "@/components/workspace/PromptDock";
import { WorkspaceHeader } from "@/components/workspace/WorkspaceHeader";
import { WorkspaceStage } from "@/components/workspace/WorkspaceStage";
import { stageInputs } from "@/components/workspace/stageInputs";
import { useI18n } from "@/i18n/useI18n";
import { buildGenerationPayload } from "@/lib/requestBuilder";
import {
  classifyCheckpoint,
  applicableConfig,
  configFitsDraft,
  deriveCapabilities,
  ROUTE_FAILED_MESSAGE,
  ROUTE_UNRESOLVED_MESSAGE,
  routeDecision,
  routeIssue,
  unresolvedConfig,
  type RoutePreview,
  generateModels,
  validateGeneration,
  type WorkspaceId,
} from "@/lib/workspaceCapabilities";
import { EditorPage } from "@/pages/EditorPage";
import { useAppStore } from "@/stores/useAppStore";
import { usePromptUndo, type PromptPair } from "@/hooks/usePromptUndo";
import { bucketForWorkspace, useWorkspaceStore } from "@/stores/useWorkspaceStore";
import { cancelJob, setJobPaused } from "@/lib/stopJob";
import { queueWrite } from "@/lib/pendingWrites";
import { configReady, settledDraft } from "@/lib/settledDraft";
import { replayPatch } from "@/lib/replayPatch";
import { fetchRoute, routeRequestKey } from "@/lib/routePreview";
import { isActive, pageJob } from "@/lib/jobs";
import { jobPlace, placeKey } from "@/lib/jobPlace";

export const WorkspacePage: React.FC<{ workspace: WorkspaceId }> = ({ workspace }) => {
  const { t } = useI18n();
  const bootstrap = useAppStore((s) => s.bootstrap);
  const offline = Boolean(bootstrap?.health?.offline);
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
  const promptUndo = usePromptUndo(draft, bucket);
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

  const configSeqRef = useRef(0);
  // Bumped to fetch the model config again (a sampling edit's response that
  // arrived after the model or workflow changed is dropped, then refreshed).
  const [configRefresh, setConfigRefresh] = useState(0);
  // The model config load in flight (a run waits for it) and the last one that
  // failed, shown with Retry: a run never falls back to an older config.
  const configLoadRef = useRef<Promise<void> | null>(null);
  const [configFailure, setConfigFailure] = useState<{ key: string; message: string } | null>(null);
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
    () => generateModels(bootstrap?.checkpoints, workspace, audioEngine),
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
        : (
            models.find((m) => m.from_prompt !== false) ??
            models.find((m) => m.suggested) ??
            models.find((m) => m.detailed && !m.needs_views) ??
            models.find((m) => !m.needs_views) ??
            models[0]
          ).value;
    updateDraft(workspace, { checkpoint: preferred });
  });
  useEffect(() => {
    ensureCheckpoint(availableModels, draft.checkpoint);
  }, [availableModels, draft.checkpoint, workspace, audioEngine]);

  // Audio opens on the engine that has models, when only the other one does. Once per
  // visit: a click on the empty engine stays there.
  const engineChecked = useRef(false);
  useEffect(() => {
    if (workspace !== "audio" || !bootstrap || engineChecked.current) return;
    engineChecked.current = true;
    const other = audioEngine === "audiocpp" ? "comfyui" : "audiocpp";
    const has = (engine: typeof audioEngine) =>
      generateModels(bootstrap.checkpoints, workspace, engine).length > 0;
    if (!has(audioEngine) && has(other)) setAudioEngine(other);
  }, [workspace, bootstrap, audioEngine, setAudioEngine]);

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

    if (ckpt) {
      const values: Record<string, unknown> = {};
      for (const key of ["custom_steps", "cfg", "sampler_name", "scheduler"]) {
        const val = replay[key];
        if (typeof val === "number" || typeof val === "string") values[key] = val;
      }
      replaySamplingRef.current = { checkpoint: ckpt, values };
    }
    const state = useWorkspaceStore.getState();
    const patch = replayPatch(
      replay,
      ckpt,
      state.drafts[bucketForWorkspace(workspace, state.audioEngine)],
    );

    updateDraft(workspace, patch);
    // The same model, workflow and preset as before load nothing by themselves, and the
    // sampling values are applied by that load.
    if (ckpt) setConfigRefresh((n) => n + 1);
    clearPendingReplay();
    pushToast(
      "success",
      replay.from_browser
        ? t("Model selected.")
        : replay.prompt_only
          ? t("The prompt is in Images.")
          : workspace === "images"
            ? replay.pasted
              ? t("Generation settings applied.")
              : t("Loaded generation settings from image.")
            : t("Loaded the settings this result was made with."),
    );
  });

  useEffect(() => {
    if (!pendingReplay) return;
    // oxlint-disable-next-line react/set-state-in-effect -- takes over settings sent by another page
    handleReplay(pendingReplay);
  }, [pendingReplay, workspace]);

  const completedDownloads = useAppStore(
    (s) => Object.values(s.downloads).filter((d) => d.status === "completed").length,
  );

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
    completedDownloads,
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

  const storedConfig = draft.checkpoint ? modelConfigs[draft.checkpoint] || null : null;
  // Which workflow Automatic will run for the current inputs, asked of the
  // server (the same rules a job uses) when the model has several.
  const [route, setRoute] = useState<{
    key: string;
    checkpoint: string;
    preview?: RoutePreview;
    error?: string;
  } | null>(null);
  // The last workflow Automatic confirmed for this model (shown, not editable,
  // while the next one is worked out), and Retry's counter.
  const [confirmed, setConfirmed] = useState<{ checkpoint: string; preview: RoutePreview } | null>(
    null,
  );
  const [routeRetry, setRouteRetry] = useState(0);
  const routeKey = useMemo(
    () => routeRequestKey(draft, storedConfig, workspace, audioEngine),
    [draft, storedConfig, workspace, audioEngine],
  );
  useEffect(() => {
    if (!routeKey || !storedConfig) return;
    let stale = false;
    const checkpoint = draft.checkpoint;
    const timer = window.setTimeout(() => {
      fetchRoute(draft, storedConfig, workspace, audioEngine)
        .then((preview) => {
          // A reply for inputs that changed meanwhile is ignored.
          if (stale) return;
          setRoute({ key: routeKey, checkpoint, preview });
          // Only a reply that names a workflow is a confirmed one.
          if (preview.template) setConfirmed({ checkpoint, preview });
        })
        .catch((err) => {
          if (stale) return;
          setRoute({
            key: routeKey,
            checkpoint,
            error: err instanceof Error ? err.message : String(err),
          });
        });
    }, 250);
    return () => {
      stale = true;
      window.clearTimeout(timer);
    };
    // The key holds everything the route depends on.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [routeKey, routeRetry]);
  const decision = routeDecision(routeKey, route);
  const routeState = decision.state;
  const activeConfig = useMemo(() => {
    if (routeState === "none") return storedConfig;
    if (routeState === "ok") return applicableConfig(storedConfig, route!.preview!);
    // Still asking keeps the last confirmed workflow's settings in view (not
    // editable); a failed or unanswerable lookup shows none, so nothing of
    // another mode can be set or sent.
    const last =
      routeState === "pending" && confirmed?.checkpoint === draft.checkpoint
        ? confirmed.preview
        : null;
    return unresolvedConfig(storedConfig, last, routeState, decision.reason);
  }, [storedConfig, route, routeState, confirmed, draft.checkpoint, decision.reason]);
  // A video takes the shape of its start picture until a size is chosen by hand.
  const fitToPicture = useEffectEvent((size: ReturnType<typeof closestSize>) => {
    if (size && draft.followSize && size.aspectRatio !== draft.aspectRatio)
      updateDraft(workspace, size);
  });
  // A picture kept from another model, which this one does not take, sets no shape.
  const startPicture =
    workspace === "video" && activeConfig?.media?.from_image ? (draft.startImage?.path ?? "") : "";
  const videoSizes = activeConfig?.resolutions;
  const ownSize = activeConfig?.recommendedResolution;
  const { followSize } = draft;
  useEffect(() => {
    if (workspace !== "video" || !followSize || !videoSizes?.length) return;
    if (!startPicture) {
      const own = videoSizes.find((label) => label === ownSize);
      const size = own?.match(/^(\d+)\s*[×x]\s*(\d+)/i);
      if (own && size)
        fitToPicture({ aspectRatio: own, width: Number(size[1]), height: Number(size[2]) });
      return;
    }
    const picture = new Image();
    picture.onload = () =>
      fitToPicture(closestSize(picture.naturalWidth, picture.naturalHeight, videoSizes));
    picture.src = mediaUrl(startPicture);
    return () => {
      picture.onload = null;
    };
  }, [workspace, startPicture, followSize, videoSizes, ownSize]);

  // Nothing to write or set before there is a model: the page shows how to get one.
  const noModels = Boolean(bootstrap) && availableModels.length === 0;
  const caps = useMemo(
    () => deriveCapabilities(activeConfig, workspace, audioEngine, draft.checkpoint),
    [activeConfig, workspace, audioEngine, draft.checkpoint],
  );
  const validationIssues = useMemo(
    () => {
      const issues = validateGeneration(draft, caps, activeConfig, offline);
      const outOfRange = issues.filter((issue) => ["size", "imageNumber"].includes(issue.field));
      return [
        // An impossible size is also why the workflow check fails: it comes first.
        ...outOfRange,
        // Automatic's workflow could not be worked out: nothing runs until Retry
        // succeeds or a workflow is picked.
        ...(routeIssue(decision) ? [routeIssue(decision)!] : []),
        ...issues.filter((issue) => !outOfRange.includes(issue)),
      ];
    },
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [draft, caps, activeConfig, offline, routeState, decision.reason],
  );

  // The latest job Create started here, for this workspace and audio engine. The
  // Editor's, another engine's and API clients' jobs neither show here nor block
  // Generate, and Stop never reaches them.
  const activeJob = useAppStore((s) =>
    pageJob(s.jobs, (job) => jobPlace(job, s.bootstrap) === placeKey(workspace, audioEngine)),
  );
  const isRunning = isActive(activeJob);

  const results = activeJob?.images || [];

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
      const { draft: runDraft } = current;
      // Automatic runs one workflow: only its settings are checked and sent.
      let runConfig = current.config;
      if (routeRequestKey(runDraft, runConfig, workspace, current.caps.audioEngine)) {
        let preview: RoutePreview;
        try {
          preview = await fetchRoute(runDraft, runConfig!, workspace, current.caps.audioEngine);
        } catch {
          // Never run with another workflow's settings.
          pushToast("error", t(ROUTE_FAILED_MESSAGE));
          return;
        }
        if (!preview.template) {
          // Answered without a workflow: say why instead of running anything.
          pushToast(
            "error",
            t(ROUTE_UNRESOLVED_MESSAGE, { reason: preview.reason || t("no workflow fits") }),
          );
          return;
        }
        runConfig = applicableConfig(runConfig, preview);
      }
      const runCaps = deriveCapabilities(
        runConfig,
        workspace,
        current.caps.audioEngine,
        runDraft.checkpoint,
      );
      if (validateGeneration(runDraft, runCaps, runConfig, offline).length > 0) return;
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
  }, [submitting, isRunning, validationIssues.length, workspace, trackJob, pushToast, t, offline]);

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

  const handlePauseToggle = useCallback(async () => {
    const job = activeJobId == null ? null : useAppStore.getState().jobs[activeJobId];
    if (!job || (job.status !== "running" && job.status !== "paused")) return;
    try {
      await setJobPaused(job.job_id, job.status === "running");
    } catch (err) {
      if (!isActive(useAppStore.getState().jobs[job.job_id])) return;
      pushToast("error", err instanceof Error ? err.message : t("Could not pause the job."));
    }
  }, [activeJobId, pushToast, t]);

  // Stable, so a job's progress does not draw the settings again.
  const patchDraft = useCallback(
    (patch: Parameters<typeof updateDraft>[1]) => updateDraft(workspace, patch),
    [workspace, updateDraft],
  );
  const handleSelectCheckpoint = useCallback(
    (checkpoint: string) => patchDraft({ checkpoint, selectedWorkflow: "" }),
    [patchDraft],
  );
  const handleResetSection = useCallback(
    (section: string) => resetSection(workspace, section),
    [workspace, resetSection],
  );
  const retryRoute = useCallback(() => setRouteRetry((n) => n + 1), []);

  const configLoading = Boolean(
    draft.checkpoint && task === "generate" && (!storedConfig || !configReady(storedConfig, draft)),
  );
  // The empty stage asks for the start files; once it shows something, the settings do.
  const stageIsEmpty = !isRunning && results.length === 0;
  const media = activeConfig?.media;
  const shownOnStage = useMemo(
    () => (stageIsEmpty ? stageInputs(caps, media) : []),
    [stageIsEmpty, caps, media],
  );

  // The seed the backend read from the last completed job's first picture.
  const lastSeed =
    activeJob?.status === "completed" && typeof activeJob.seed === "number" ? activeJob.seed : null;

  return (
    <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
      <WorkspaceHeader
        workspace={workspace}
        task={task}
        onTaskChange={(nextTask) => setWorkspaceTask(workspace, nextTask)}
        audioEngine={audioEngine}
        onAudioEngineChange={(engine) => setAudioEngine(engine)}
        notices={notices}
        onDismissNotices={() => dismissNotices(workspace)}
      />

      {task === "process" ? (
        workspace === "images" ? (
          <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
            <EditorPage />
          </div>
        ) : (
          <div className="flex-1 min-h-0 flex flex-col p-3">
            <MediaEditor
              kind={workspace}
              source={mediaSources[workspace]}
              onSource={(next) => setMediaSource(workspace, next)}
            />
          </div>
        )
      ) : (
        <div className="flex-1 min-h-0 flex flex-col lg:flex-row gap-3 p-3 overflow-y-auto lg:overflow-hidden">
          {/* Left / Center Stage + Prompt Dock */}
          <div className="grow shrink-0 min-w-0 min-h-[32rem] lg:flex-1 lg:min-h-0 lg:overflow-y-auto flex flex-col gap-3">
            <WorkspaceStage
              caps={caps}
              draft={draft}
              config={activeConfig}
              issue={validationIssues[0] || null}
              activeJob={activeJob}
              isRunning={isRunning}
              defaultImageUrl={bootstrap?.default_image_url || null}
              results={results}
              jobText={activeJob?.status === "completed" ? activeJob.text || null : null}
              selectedResultIdx={selectedResultIdx}
              onSelectResult={setSelectedResultIdx}
              onUpdateDraft={patchDraft}
              onOpenProcess={openInEditor}
              noModels={noModels}
            />

            {!noModels && (
              <PromptDock
                caps={caps}
                onStopRandomPrompt={
                  caps.isImage && draft.randomPrompt
                    ? () => updateDraft(workspace, { randomPrompt: null })
                    : undefined
                }
                audioTask={activeConfig?.audiocpp?.task}
                dialogueExample={activeConfig?.audiocpp?.dialogue_example}
                promptHint={activeConfig?.audiocpp?.prompt_hint}
                prompt={draft.prompt}
                negativePrompt={draft.negativePrompt}
                onUndoPrompt={
                  promptUndo.before === null
                    ? undefined
                    : () => updateDraft(workspace, promptUndo.before as PromptPair)
                }
                onPromptChange={(prompt) => {
                  promptUndo.typed({ prompt });
                  updateDraft(workspace, { prompt });
                }}
                onPose={
                  workspace === "audio" ? undefined : (prompt) => updateDraft(workspace, { prompt })
                }
                onNegativePromptChange={(negativePrompt) => {
                  promptUndo.typed({ negativePrompt });
                  updateDraft(workspace, { negativePrompt });
                }}
                autoNegative={draft.autoNegative}
                onAutoNegative={
                  caps.isImage
                    ? (autoNegative) => updateDraft(workspace, { autoNegative })
                    : undefined
                }
                validationIssues={validationIssues}
                isRunning={isRunning}
                submitting={submitting}
                configProblem={
                  configError
                    ? { message: configError, onRetry: () => setConfigRefresh((n) => n + 1) }
                    : null
                }
                configLoading={configLoading}
                onGenerate={() => void handleGenerate()}
                onStop={() => void handleStop()}
                isPaused={activeJob?.status === "paused"}
                onPauseToggle={
                  activeJob?.status === "running" || activeJob?.status === "paused"
                    ? () => void handlePauseToggle()
                    : undefined
                }
              />
            )}
          </div>

          {/* Right Inspector */}
          {!noModels && (
            <aside className="rf-elevated rounded-xl w-full lg:w-[22rem] xl:w-[25rem] 2xl:w-[27.5rem] shrink-0 lg:min-h-0 flex flex-col border border-[var(--rf-border)]">
              {workspace === "images" ? (
                <ImageInspector
                  bootstrap={bootstrap}
                  config={activeConfig}
                  caps={caps}
                  draft={draft}
                  lastSeed={lastSeed}
                  onUpdateDraft={patchDraft}
                  onSelectCheckpoint={handleSelectCheckpoint}
                  onConfigUpdated={handleConfigUpdated}
                  onResetSection={handleResetSection}
                  onRetryRoute={retryRoute}
                  shownImage={(results[selectedResultIdx] || results[0])?.path}
                />
              ) : (
                <MediaInspector
                  bootstrap={bootstrap}
                  config={activeConfig}
                  caps={caps}
                  draft={draft}
                  lastSeed={lastSeed}
                  onUpdateDraft={patchDraft}
                  onSelectCheckpoint={handleSelectCheckpoint}
                  onConfigUpdated={handleConfigUpdated}
                  onResetSection={handleResetSection}
                  onRetryRoute={retryRoute}
                  loading={configLoading && !configError}
                  shownOnStage={shownOnStage}
                />
              )}
            </aside>
          )}
        </div>
      )}
    </div>
  );
};
