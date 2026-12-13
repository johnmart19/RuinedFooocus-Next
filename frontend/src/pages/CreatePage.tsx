import React, { useEffect, useMemo, useState } from "react";
import {
  Play,
  Square,
  PenTool,
  FolderOpen,
  Copy,
  Dices,
  Save,
  ChevronDown,
  ChevronRight,
  Wand2,
  Sparkles,
  Search,
  RotateCcw,
  Upload,
  Maximize2,
  X,
  ArrowLeftRight,
} from "lucide-react";
import { apiFetch, mediaUrl, revealInFolder, uploadMedia } from "@/api/client";
import type {
  GeneratedImageItem,
  GenerationJob,
  ModelConfigPayload,
  SamplingRow,
  TemplateOptionItem,
} from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

type InspectorTab = "main" | "models" | "powerups" | "prompt" | "details";

export const CreatePage: React.FC = () => {
  const { t } = useI18n();
  const bootstrap = useAppStore((s) => s.bootstrap);
  const activeJob = useAppStore((s) => s.activeJob);
  const setActiveJob = useAppStore((s) => s.setActiveJob);
  const openInEditor = useAppStore((s) => s.openInEditor);
  const pushToast = useAppStore((s) => s.pushToast);
  const pendingReplay = useAppStore((s) => s.pendingCreateReplay);
  const clearPendingReplay = useAppStore((s) => s.clearPendingCreateReplay);

  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("main");
  const [prompt, setPrompt] = useState("");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [checkpoint, setCheckpoint] = useState("");
  const [modelConfig, setModelConfig] = useState<ModelConfigPayload | null>(null);
  const [selectedWorkflow, setSelectedWorkflow] = useState("");
  const [templateValues, setTemplateValues] = useState<Record<string, Record<string, unknown>>>({});

  const [aspectRatio, setAspectRatio] = useState("1024×1024");
  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [imageNumber, setImageNumber] = useState(1);
  const [seed, setSeed] = useState(-1);
  const [randomSeed, setRandomSeed] = useState(true);
  const [upscaler, setUpscaler] = useState("Off");
  const [autoNegative, setAutoNegative] = useState(false);

  const [selectedStyles, setSelectedStyles] = useState<string[]>([]);
  const [styleSearch, setStyleSearch] = useState("");
  const [selectedLoras, setSelectedLoras] = useState<Array<{ name: string; strength: number }>>([]);
  const [loraSearch, setLoraSearch] = useState("");
  const [moreOpen, setMoreOpen] = useState(false);
  const [advancedOptsOpen, setAdvancedOptsOpen] = useState(false);
  const [outputFormat, setOutputFormat] = useState("png");

  // Power-ups
  const [img2imgPath, setImg2imgPath] = useState<string | null>(null);
  const [img2imgUrl, setImg2imgUrl] = useState<string | null>(null);
  const [img2imgStrength, setImg2imgStrength] = useState(0.55);

  // Prompt tools
  const [obpSubject, setObpSubject] = useState("");
  const [obpInsanity, setObpInsanity] = useState(5);
  const [variations, setVariations] = useState<string[]>([]);
  const [rewritePreset, setRewritePreset] = useState("");
  const [rewritePreview, setRewritePreview] = useState("");
  const [promptToolBusy, setPromptToolBusy] = useState(false);

  // Stage viewing
  const [selectedResultIdx, setSelectedResultIdx] = useState(0);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [lastMeta, setLastMeta] = useState<Record<string, unknown> | null>(null);
  const [submitting, setSubmitting] = useState(false);

  // Initialize from bootstrap
  useEffect(() => {
    if (!bootstrap) return;
    const defs = bootstrap.defaults || {};
    if (!checkpoint && bootstrap.selected_checkpoint) {
      setCheckpoint(bootstrap.selected_checkpoint);
    }
    if (typeof defs.custom_width === "number") setWidth(defs.custom_width);
    if (typeof defs.custom_height === "number") setHeight(defs.custom_height);
    if (typeof defs.image_number === "number" && defs.image_number > 0) {
      setImageNumber(defs.image_number);
    }
    if (typeof defs.seed_random === "boolean") setRandomSeed(defs.seed_random);
    if (typeof defs.seed === "number") setSeed(defs.seed);
    if (typeof defs.auto_negative_prompt === "boolean") setAutoNegative(defs.auto_negative_prompt);
    if (typeof defs.output_format === "string") setOutputFormat(defs.output_format);
  }, [bootstrap]);

  // Apply replay from Gallery
  useEffect(() => {
    if (!pendingReplay) return;
    if (typeof pendingReplay.prompt === "string") setPrompt(pendingReplay.prompt);
    if (typeof pendingReplay.negative === "string") setNegativePrompt(pendingReplay.negative);
    if (typeof pendingReplay.base_model_name === "string" && pendingReplay.base_model_name) {
      setCheckpoint(pendingReplay.base_model_name);
    }
    if (typeof pendingReplay.width === "number") setWidth(pendingReplay.width);
    if (typeof pendingReplay.height === "number") setHeight(pendingReplay.height);
    if (typeof pendingReplay.seed === "number") {
      setSeed(pendingReplay.seed);
      setRandomSeed(false);
    }
    if (Array.isArray(pendingReplay.style_selection)) {
      setSelectedStyles(pendingReplay.style_selection.map(String));
    }
    clearPendingReplay();
    pushToast("success", t("Loaded generation settings from image."));
  }, [pendingReplay]);

  // Fetch model config whenever checkpoint or selectedWorkflow changes
  useEffect(() => {
    if (!checkpoint) return;
    let cancelled = false;
    apiFetch<ModelConfigPayload>(
      `/api/v1/generation/model-config?checkpoint=${encodeURIComponent(checkpoint)}&workflow=${encodeURIComponent(selectedWorkflow)}`
    )
      .then((cfg) => {
        if (!cancelled) {
          setModelConfig(cfg);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [checkpoint, selectedWorkflow]);

  // Reset selected thumbnail index on new completed job
  useEffect(() => {
    if (activeJob?.status === "completed") {
      setSelectedResultIdx(0);
      const first = activeJob.images?.[0];
      if (first?.path) {
        apiFetch<{ metadata: Record<string, unknown> }>(
          `/api/v1/gallery/item?path=${encodeURIComponent(first.path)}`
        )
          .then((res) => setLastMeta(res.metadata))
          .catch(() => {});
      }
    }
  }, [activeJob?.job_id, activeJob?.status]);

  const isRunning = activeJob?.status === "running" || activeJob?.status === "queued";

  const handleGenerate = async () => {
    if (submitting || isRunning) return;
    setSubmitting(true);
    try {
      const samplingVals: Record<string, unknown> = {};
      for (const row of modelConfig?.sampling?.rows || []) {
        samplingVals[row.key] = row.value;
      }
      const job = await apiFetch<GenerationJob>("/api/v1/generation/jobs", {
        method: "POST",
        body: JSON.stringify({
          prompt,
          negative_prompt: negativePrompt,
          checkpoint,
          width,
          height,
          aspect_ratio: aspectRatio,
          steps: typeof samplingVals.custom_steps === "number" ? samplingVals.custom_steps : undefined,
          cfg: typeof samplingVals.cfg === "number" ? samplingVals.cfg : undefined,
          sampler_name: typeof samplingVals.sampler_name === "string" ? samplingVals.sampler_name : undefined,
          scheduler: typeof samplingVals.scheduler === "string" ? samplingVals.scheduler : undefined,
          clip_skip: typeof samplingVals.clip_skip === "number" ? samplingVals.clip_skip : undefined,
          seed: randomSeed ? -1 : seed,
          random_seed: randomSeed,
          image_number: imageNumber,
          styles: selectedStyles,
          loras: selectedLoras,
          automatic_upscale: upscaler,
          auto_negative: autoNegative,
          comfy_template: selectedWorkflow,
          comfy_template_options: templateValues,
          output_format: outputFormat,
          img2img_image: img2imgPath,
          img2img_strength: img2imgPath ? img2imgStrength : undefined,
        }),
      });
      setActiveJob(job);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Failed to start generation.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleStop = async () => {
    try {
      await apiFetch("/api/v1/generation/stop", { method: "POST" });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not stop job.");
    }
  };

  // Keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        handleGenerate();
      } else if (e.key === "Escape" && isRunning) {
        handleStop();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  });

  const handleSamplingChange = async (action: string, field?: string, value?: unknown) => {
    if (!checkpoint) return;
    try {
      const updated = await apiFetch<ModelConfigPayload>("/api/v1/generation/model-overrides", {
        method: "PUT",
        body: JSON.stringify({ checkpoint, action, field, value }),
      });
      setModelConfig(updated);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not update sampling.");
    }
  };

  const handleResolutionPick = (choice: string) => {
    setAspectRatio(choice);
    const match = choice.match(/(\d+)\s*[×xX*]\s*(\d+)/);
    if (match) {
      setWidth(Number(match[1]));
      setHeight(Number(match[2]));
    }
  };

  const handleSaveDefaults = async () => {
    try {
      await apiFetch("/api/v1/generation/defaults", {
        method: "PUT",
        body: JSON.stringify({
          values: {
            base_model: checkpoint,
            custom_width: width,
            custom_height: height,
            image_number: imageNumber,
            seed_random: randomSeed,
            seed,
            auto_negative_prompt: autoNegative,
            output_format: outputFormat,
          },
        }),
      });
      pushToast("success", t("Saved current defaults."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Save failed.");
    }
  };

  const setTemplateOptionValue = (opt: TemplateOptionItem, newVal: unknown) => {
    setTemplateValues((prev) => {
      const next = { ...prev };
      for (const target of opt.targets) {
        next[target.template] = { ...(next[target.template] || {}), [target.key]: newVal };
      }
      return next;
    });
  };

  const getTemplateOptionValue = (opt: TemplateOptionItem) => {
    for (const target of opt.targets) {
      const val = templateValues[target.template]?.[target.key];
      if (val !== undefined) return val;
    }
    return opt.default;
  };

  const groupedStyles = useMemo(() => {
    const query = styleSearch.trim().toLowerCase();
    const groups: Record<string, string[]> = {};
    for (const style of bootstrap?.styles || []) {
      if (query && !style.toLowerCase().includes(query)) continue;
      const [cat] = style.includes(": ") ? style.split(": ", 1) : ["General"];
      (groups[cat] ||= []).push(style);
    }
    return groups;
  }, [bootstrap?.styles, styleSearch]);

  const filteredLoras = useMemo(() => {
    const q = loraSearch.trim().toLowerCase();
    return (bootstrap?.loras || []).filter((l) => !q || l.toLowerCase().includes(q)).slice(0, 80);
  }, [bootstrap?.loras, loraSearch]);

  const currentImages: GeneratedImageItem[] = activeJob?.images || [];
  const activeImage: GeneratedImageItem | null = currentImages[selectedResultIdx] || null;
  const stageImageUrl = isRunning
    ? activeJob?.preview_url
      ? mediaUrl(activeJob.preview_url)
      : null
    : activeImage
      ? mediaUrl(activeImage.url || activeImage.path)
      : bootstrap?.default_image_url
        ? mediaUrl(bootstrap.default_image_url)
        : null;

  const usesCfg = modelConfig?.uses_cfg ?? true;
  const resolutions = modelConfig?.resolutions || bootstrap?.resolutions || [];
  const templateOpts = modelConfig?.templates?.options || [];
  const primaryTemplateOpts = templateOpts.filter((o) => !o.advanced);
  const advancedTemplateOpts = templateOpts.filter((o) => o.advanced);

  return (
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
      {/* Left / Center Stage & Prompt */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col p-3 md:p-4 gap-3 overflow-y-auto lg:overflow-hidden">
        {/* Image Stage */}
        <div className="rf-panel rounded-xl flex-1 min-h-[280px] relative flex flex-col items-center justify-center overflow-hidden p-3">
          {stageImageUrl ? (
            <img
              src={stageImageUrl}
              alt="Preview"
              onClick={() => !isRunning && setLightboxUrl(stageImageUrl)}
              className={`max-h-full max-w-full object-contain rounded-lg select-none ${
                isRunning ? "opacity-90" : "cursor-zoom-in"
              }`}
            />
          ) : (
            <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-2">
              <Sparkles className="w-10 h-10 mx-auto opacity-30" />
              <div>{t("Enter a prompt and click Generate to create an image.")}</div>
            </div>
          )}

          {/* Live Progress Overlay */}
          {isRunning && activeJob && (
            <div className="absolute bottom-3 left-3 right-3 rf-elevated/95 backdrop-blur rounded-xl px-4 py-2.5 shadow-lg border border-[var(--rf-border-strong)]">
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="font-medium truncate">{activeJob.status_text || t("Generating...")}</span>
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
            </div>
          )}

          {/* Quick Action Toolbar */}
          {!isRunning && activeImage && (
            <div className="absolute top-3 right-3 flex items-center gap-1.5 rf-elevated/90 backdrop-blur px-2 py-1.5 rounded-lg shadow">
              <button
                onClick={() => openInEditor(activeImage.path)}
                className="rf-btn-secondary px-2.5 py-1 text-xs flex items-center gap-1 cursor-pointer"
                title={t("Open in Editor")}
              >
                <PenTool className="w-3.5 h-3.5" />
                <span>{t("Edit")}</span>
              </button>
              <button
                onClick={() => revealInFolder(activeImage.path)}
                className="rf-btn-secondary p-1.5 cursor-pointer"
                title={t("Reveal in folder")}
              >
                <FolderOpen className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => {
                  navigator.clipboard.writeText(prompt);
                  pushToast("info", t("Copied prompt"));
                }}
                className="rf-btn-secondary p-1.5 cursor-pointer"
                title={t("Copy prompt")}
              >
                <Copy className="w-3.5 h-3.5" />
              </button>
              <button
                onClick={() => setLightboxUrl(stageImageUrl)}
                className="rf-btn-secondary p-1.5 cursor-pointer"
                title={t("Expand")}
              >
                <Maximize2 className="w-3.5 h-3.5" />
              </button>
            </div>
          )}
        </div>

        {/* Batch Filmstrip */}
        {currentImages.length > 1 && (
          <div className="flex items-center gap-2 overflow-x-auto pb-1 shrink-0">
            {currentImages.map((img, i) => (
              <button
                key={img.path}
                onClick={() => setSelectedResultIdx(i)}
                className={`w-16 h-16 rounded-lg overflow-hidden border-2 shrink-0 cursor-pointer ${
                  i === selectedResultIdx ? "border-[var(--rf-accent)]" : "border-[var(--rf-border)]"
                }`}
              >
                <img
                  src={mediaUrl(img.thumbnail_url || img.url || img.path)}
                  alt={img.filename}
                  className="w-full h-full object-cover"
                />
              </button>
            ))}
          </div>
        )}

        {/* Prompt Composer */}
        <div className="rf-panel rounded-xl p-3 space-y-2.5 shrink-0">
          <div className="flex flex-col sm:flex-row gap-2.5">
            <div className="flex-1 space-y-2">
              <textarea
                rows={3}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder={t("Type prompt here... (Use --- on its own line for batch prompts, or Ctrl+Enter to generate)")}
                className="rf-input w-full px-3 py-2 text-sm resize-y min-h-[68px]"
              />
              {usesCfg && (
                <textarea
                  rows={1}
                  value={negativePrompt}
                  onChange={(e) => setNegativePrompt(e.target.value)}
                  placeholder={t("Negative prompt (optional)")}
                  className="rf-input w-full px-3 py-1.5 text-xs resize-y"
                />
              )}
            </div>
            <div className="flex sm:flex-col gap-2 sm:w-36 shrink-0">
              {isRunning ? (
                <button
                  onClick={handleStop}
                  className="flex-1 bg-[var(--rf-danger)] text-white font-semibold rounded-lg px-4 py-3 text-sm flex items-center justify-center gap-2 cursor-pointer hover:opacity-90"
                >
                  <Square className="w-4 h-4 fill-current" />
                  <span>{t("Stop")}</span>
                </button>
              ) : (
                <button
                  onClick={handleGenerate}
                  disabled={submitting || !checkpoint}
                  className="flex-1 rf-btn-primary px-4 py-3 text-sm flex items-center justify-center gap-2 cursor-pointer"
                >
                  <Play className="w-4 h-4 fill-current" />
                  <span>{t("Generate")}</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Right Inspector */}
      <aside className="rf-elevated w-full lg:w-[400px] xl:w-[430px] border-t lg:border-t-0 lg:border-l flex flex-col shrink-0 min-h-0">
        {/* Inspector Tabs */}
        <div className="flex border-b border-[var(--rf-border)] px-2 pt-2 gap-1 overflow-x-auto shrink-0">
          {(
            [
              ["main", "Main"],
              ["models", "Models"],
              ["powerups", "Power-ups"],
              ["prompt", "Prompt tools"],
              ["details", "Details"],
            ] as Array<[InspectorTab, string]>
          ).map(([id, label]) => (
            <button
              key={id}
              onClick={() => setInspectorTab(id)}
              className={`px-3 py-2 text-xs font-medium rounded-t-lg border-b-2 transition-colors whitespace-nowrap cursor-pointer ${
                inspectorTab === id
                  ? "border-[var(--rf-accent)] text-[var(--rf-accent)] bg-[var(--rf-bg-panel)]"
                  : "border-transparent text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
              }`}
            >
              {t(label)}
            </button>
          ))}
        </div>

        {/* Inspector Body */}
        <div className="flex-1 overflow-y-auto p-3.5 space-y-4">
          {inspectorTab === "main" && (
            <>
              {/* Checkpoint Picker */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
                    {t("Image model")}
                  </label>
                  {modelConfig?.family && (
                    <span className="text-[11px] px-2 py-0.5 rounded-full bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-medium">
                      {modelConfig.family}
                    </span>
                  )}
                </div>
                <select
                  value={checkpoint}
                  onChange={(e) => {
                    setCheckpoint(e.target.value);
                    setSelectedWorkflow("");
                    setTemplateValues({});
                  }}
                  className="rf-input w-full px-3 py-2 text-sm"
                >
                  {(bootstrap?.checkpoints || []).length === 0 && (
                    <option value="">{t("No image models installed")}</option>
                  )}
                  {(bootstrap?.checkpoints || []).map((c) => (
                    <option key={c.value} value={c.value}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>

              {/* Size & Aspect Ratio */}
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <div className="text-xs font-semibold text-[var(--rf-text-muted)]">{t("Size")}</div>
                <select
                  value={aspectRatio}
                  onChange={(e) => handleResolutionPick(e.target.value)}
                  className="rf-input w-full px-2.5 py-1.5 text-xs"
                >
                  {resolutions.map((r) => (
                    <option key={r} value={r}>
                      {r}
                    </option>
                  ))}
                </select>
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    min={64}
                    max={8192}
                    step={8}
                    value={width}
                    onChange={(e) => setWidth(Number(e.target.value))}
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                    aria-label="Width"
                  />
                  <button
                    onClick={() => {
                      setWidth(height);
                      setHeight(width);
                    }}
                    className="rf-btn-secondary p-1.5 shrink-0 cursor-pointer"
                    title={t("Swap width and height")}
                  >
                    <ArrowLeftRight className="w-3.5 h-3.5" />
                  </button>
                  <input
                    type="number"
                    min={64}
                    max={8192}
                    step={8}
                    value={height}
                    onChange={(e) => setHeight(Number(e.target.value))}
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                    aria-label="Height"
                  />
                </div>
              </div>

              {/* Upscale */}
              <div className="rf-panel rounded-xl p-3 space-y-2">
                <label className="text-xs font-semibold text-[var(--rf-text-muted)] block">
                  {t("Upscale")}
                </label>
                <select
                  value={upscaler}
                  onChange={(e) => setUpscaler(e.target.value)}
                  className="rf-input w-full px-2.5 py-1.5 text-xs"
                >
                  {(bootstrap?.upscalers || ["Off"]).map((u) => (
                    <option key={u} value={u}>
                      {u}
                    </option>
                  ))}
                </select>
              </div>

              {/* Unified Sampling Table */}
              {modelConfig?.sampling?.rows && modelConfig.sampling.rows.length > 0 && (
                <div className="rf-panel rounded-xl p-3 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-[var(--rf-text-muted)]">
                      {t("Sampling")}
                    </span>
                    {modelConfig.sampling.hasOverrides && (
                      <button
                        onClick={() => handleSamplingChange("reset_all")}
                        className="text-[11px] text-[var(--rf-accent)] hover:underline flex items-center gap-1 cursor-pointer"
                      >
                        <RotateCcw className="w-3 h-3" />
                        {t("Reset overrides")}
                      </button>
                    )}
                  </div>
                  <div className="space-y-2">
                    {modelConfig.sampling.rows.map((row: SamplingRow) => (
                      <div key={row.key} className="grid grid-cols-12 items-center gap-2 text-xs">
                        <div className="col-span-5 truncate" title={row.sourceTitle}>
                          <div>{row.label}</div>
                          <div className="text-[10px] text-[var(--rf-text-dim)]">{row.sourceLabel}</div>
                        </div>
                        <div className="col-span-7 flex items-center gap-1">
                          {row.kind === "combo" ? (
                            <select
                              value={String(row.value)}
                              onChange={(e) => handleSamplingChange("edit", row.key, e.target.value)}
                              className="rf-input w-full px-2 py-1 text-xs"
                            >
                              {(row.choices || []).map((c) => (
                                <option key={c} value={c}>
                                  {c}
                                </option>
                              ))}
                            </select>
                          ) : (
                            <input
                              type="number"
                              value={Number(row.value)}
                              min={row.min}
                              max={row.max}
                              step={row.step || (row.kind === "float" ? 0.5 : 1)}
                              onChange={(e) =>
                                handleSamplingChange("edit", row.key, Number(e.target.value))
                              }
                              className="rf-input w-full px-2 py-1 text-xs"
                            />
                          )}
                          {row.sourceKind === "override" && (
                            <button
                              onClick={() => handleSamplingChange("reset_field", row.key)}
                              title={t("Reset")}
                              className="p-1 text-[var(--rf-text-dim)] hover:text-[var(--rf-text)] cursor-pointer"
                            >
                              <RotateCcw className="w-3 h-3" />
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* ComfyUI Model Options & Workflow */}
              {modelConfig && (modelConfig.templates.workflows.length > 1 || templateOpts.length > 0) && (
                <div className="rf-panel rounded-xl p-3 space-y-3">
                  <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
                    {t("Model options")}
                  </div>
                  {modelConfig.templates.summary && (
                    <p className="text-[11px] text-[var(--rf-text-dim)]">{modelConfig.templates.summary}</p>
                  )}
                  <div>
                    <label className="text-[11px] text-[var(--rf-text-muted)] block mb-1">
                      {t("Workflow")}
                    </label>
                    <select
                      value={selectedWorkflow}
                      onChange={(e) => setSelectedWorkflow(e.target.value)}
                      className="rf-input w-full px-2.5 py-1.5 text-xs"
                    >
                      {modelConfig.templates.workflows.map((wf) => (
                        <option key={wf.value} value={wf.value}>
                          {wf.label}
                        </option>
                      ))}
                    </select>
                  </div>

                  {primaryTemplateOpts.map((opt) => (
                    <TemplateOptionControl
                      key={`${opt.name}-${opt.label}`}
                      opt={opt}
                      value={getTemplateOptionValue(opt)}
                      onChange={(v) => setTemplateOptionValue(opt, v)}
                    />
                  ))}

                  {advancedTemplateOpts.length > 0 && (
                    <div>
                      <button
                        onClick={() => setAdvancedOptsOpen(!advancedOptsOpen)}
                        className="flex items-center gap-1 text-xs text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] cursor-pointer"
                      >
                        {advancedOptsOpen ? (
                          <ChevronDown className="w-3.5 h-3.5" />
                        ) : (
                          <ChevronRight className="w-3.5 h-3.5" />
                        )}
                        {t("Advanced")}
                      </button>
                      {advancedOptsOpen && (
                        <div className="mt-2 space-y-2.5 pl-2 border-l border-[var(--rf-border)]">
                          {advancedTemplateOpts.map((opt) => (
                            <TemplateOptionControl
                              key={`${opt.name}-${opt.label}`}
                              opt={opt}
                              value={getTemplateOptionValue(opt)}
                              onChange={(v) => setTemplateOptionValue(opt, v)}
                            />
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}

              {/* Styles */}
              <div className="rf-panel rounded-xl p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[var(--rf-text-muted)]">
                    {t("Styles")} ({selectedStyles.length})
                  </span>
                  {selectedStyles.length > 0 && (
                    <button
                      onClick={async () => {
                        const baked = await apiFetch<{ prompt: string; negative_prompt: string }>(
                          "/api/v1/prompting/styles/bake",
                          {
                            method: "POST",
                            body: JSON.stringify({
                              prompt,
                              negative_prompt: negativePrompt,
                              styles: selectedStyles,
                            }),
                          }
                        );
                        setPrompt(baked.prompt);
                        setNegativePrompt(baked.negative_prompt);
                        setSelectedStyles([]);
                      }}
                      className="text-[11px] text-[var(--rf-accent)] hover:underline cursor-pointer"
                    >
                      {t("Bake into prompt")}
                    </button>
                  )}
                </div>
                <div className="relative">
                  <Search className="w-3.5 h-3.5 absolute left-2.5 top-2 text-[var(--rf-text-dim)]" />
                  <input
                    type="text"
                    value={styleSearch}
                    onChange={(e) => setStyleSearch(e.target.value)}
                    placeholder={t("Search styles...")}
                    className="rf-input w-full pl-8 pr-2.5 py-1 text-xs"
                  />
                </div>
                <div className="max-h-44 overflow-y-auto space-y-2 pr-1">
                  {Object.entries(groupedStyles).map(([cat, list]) => (
                    <div key={cat}>
                      <div className="text-[10px] uppercase tracking-wider text-[var(--rf-text-dim)] mb-1">
                        {cat}
                      </div>
                      <div className="flex flex-wrap gap-1">
                        {list.slice(0, 30).map((s) => {
                          const active = selectedStyles.includes(s);
                          const short = s.includes(": ") ? s.split(": ").slice(1).join(": ") : s;
                          return (
                            <button
                              key={s}
                              onClick={() =>
                                setSelectedStyles((prev) =>
                                  active ? prev.filter((x) => x !== s) : [...prev, s]
                                )
                              }
                              className={`px-2 py-0.5 rounded text-[11px] border cursor-pointer ${
                                active
                                  ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)]"
                                  : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
                              }`}
                            >
                              {short}
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Image Count & Seed */}
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="text-[11px] text-[var(--rf-text-muted)] block mb-1">
                      {t("Image number")}
                    </label>
                    <input
                      type="number"
                      min={1}
                      max={64}
                      value={imageNumber}
                      onChange={(e) => setImageNumber(Math.max(1, Number(e.target.value)))}
                      className="rf-input w-full px-2.5 py-1.5 text-xs"
                    />
                  </div>
                  <div>
                    <label className="text-[11px] text-[var(--rf-text-muted)] block mb-1">
                      {t("Seed")}
                    </label>
                    <div className="flex items-center gap-1">
                      <input
                        type="number"
                        value={seed}
                        disabled={randomSeed}
                        onChange={(e) => setSeed(Number(e.target.value))}
                        className="rf-input w-full px-2 py-1.5 text-xs disabled:opacity-50"
                      />
                      <button
                        onClick={() => setRandomSeed(!randomSeed)}
                        title={t("Random seed")}
                        className={`p-1.5 rounded border cursor-pointer ${
                          randomSeed
                            ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)]"
                            : "rf-btn-secondary"
                        }`}
                      >
                        <Dices className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>
                </div>
              </div>

              {/* More Options & Save Defaults */}
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <button
                  onClick={() => setMoreOpen(!moreOpen)}
                  className="flex items-center justify-between w-full text-xs font-semibold text-[var(--rf-text-muted)] cursor-pointer"
                >
                  <span>{t("More options")}</span>
                  {moreOpen ? <ChevronDown className="w-4 h-4" /> : <ChevronRight className="w-4 h-4" />}
                </button>
                {moreOpen && (
                  <div className="space-y-2.5 pt-2 border-t border-[var(--rf-border)] text-xs">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={autoNegative}
                        onChange={(e) => setAutoNegative(e.target.checked)}
                      />
                      <span>{t("Automatic negative prompt")}</span>
                    </label>
                    <div>
                      <label className="block text-[11px] text-[var(--rf-text-muted)] mb-1">
                        {t("Output format")}
                      </label>
                      <select
                        value={outputFormat}
                        onChange={(e) => setOutputFormat(e.target.value)}
                        className="rf-input w-full px-2.5 py-1.5 text-xs"
                      >
                        <option value="png">PNG (with metadata)</option>
                        <option value="webp">WebP</option>
                        <option value="jpeg">JPEG</option>
                      </select>
                    </div>
                  </div>
                )}
                <button
                  onClick={handleSaveDefaults}
                  className="rf-btn-secondary w-full py-2 text-xs flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Save className="w-3.5 h-3.5" />
                  {t("Save current defaults")}
                </button>
              </div>
            </>
          )}

          {inspectorTab === "models" && (
            <div className="space-y-3">
              <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
                {t("Active LoRAs")} ({selectedLoras.length})
              </div>
              {selectedLoras.map((lora, idx) => (
                <div key={lora.name} className="rf-panel rounded-lg p-2.5 space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="truncate font-medium">{lora.name}</span>
                    <button
                      onClick={() =>
                        setSelectedLoras((prev) => prev.filter((_, i) => i !== idx))
                      }
                      className="text-[var(--rf-text-dim)] hover:text-[var(--rf-danger)] cursor-pointer"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  </div>
                  <div className="flex items-center gap-2 text-[11px]">
                    <input
                      type="range"
                      min={-2}
                      max={2}
                      step={0.05}
                      value={lora.strength}
                      onChange={(e) => {
                        const val = Number(e.target.value);
                        setSelectedLoras((prev) =>
                          prev.map((item, i) => (i === idx ? { ...item, strength: val } : item))
                        );
                      }}
                      className="flex-1"
                    />
                    <span className="w-10 text-right font-mono">{lora.strength.toFixed(2)}</span>
                  </div>
                </div>
              ))}

              <div className="relative">
                <Search className="w-3.5 h-3.5 absolute left-2.5 top-2 text-[var(--rf-text-dim)]" />
                <input
                  type="text"
                  value={loraSearch}
                  onChange={(e) => setLoraSearch(e.target.value)}
                  placeholder={t("Search LoRAs...")}
                  className="rf-input w-full pl-8 pr-2.5 py-1.5 text-xs"
                />
              </div>

              <div className="space-y-1 max-h-96 overflow-y-auto">
                {filteredLoras.map((name) => {
                  const active = selectedLoras.some((l) => l.name === name);
                  return (
                    <button
                      key={name}
                      onClick={() => {
                        if (active) {
                          setSelectedLoras((prev) => prev.filter((l) => l.name !== name));
                        } else {
                          setSelectedLoras((prev) => [...prev, { name, strength: 0.8 }]);
                        }
                      }}
                      className={`w-full text-left px-2.5 py-1.5 rounded-lg text-xs border truncate cursor-pointer ${
                        active
                          ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)]"
                          : "rf-panel hover:bg-[var(--rf-bg-hover)]"
                      }`}
                    >
                      {name}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {inspectorTab === "powerups" && (
            <div className="space-y-3">
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-[var(--rf-text-muted)]">
                    {t("Image to image")}
                  </span>
                  {img2imgPath && (
                    <button
                      onClick={() => {
                        setImg2imgPath(null);
                        setImg2imgUrl(null);
                      }}
                      className="text-[11px] text-[var(--rf-danger)] hover:underline cursor-pointer"
                    >
                      {t("Clear")}
                    </button>
                  )}
                </div>
                <label className="rf-btn-secondary w-full py-2 text-xs flex items-center justify-center gap-1.5 cursor-pointer">
                  <Upload className="w-3.5 h-3.5" />
                  <span>{t("Upload input image")}</span>
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      try {
                        const uploaded = await uploadMedia(file);
                        setImg2imgPath(uploaded.path);
                        setImg2imgUrl(mediaUrl(uploaded.url));
                      } catch (err) {
                        pushToast("error", err instanceof Error ? err.message : "Upload failed");
                      }
                    }}
                  />
                </label>
                {img2imgUrl && (
                  <img
                    src={img2imgUrl}
                    alt="Img2Img"
                    className="w-full h-36 object-contain rounded-lg bg-[var(--rf-bg-input)]"
                  />
                )}
                <div className="flex items-center gap-2 text-xs">
                  <span className="text-[var(--rf-text-muted)]">{t("Denoise")}</span>
                  <input
                    type="range"
                    min={0.05}
                    max={1}
                    step={0.05}
                    value={img2imgStrength}
                    onChange={(e) => setImg2imgStrength(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="w-10 text-right font-mono">{img2imgStrength.toFixed(2)}</span>
                </div>
              </div>
            </div>
          )}

          {inspectorTab === "prompt" && (
            <div className="space-y-3">
              {/* One Button Prompt */}
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
                  {t("One Button Prompt")}
                </div>
                <input
                  type="text"
                  value={obpSubject}
                  onChange={(e) => setObpSubject(e.target.value)}
                  placeholder={t("Optional subject (e.g. cyberpunk fox)")}
                  className="rf-input w-full px-2.5 py-1.5 text-xs"
                />
                <div className="flex items-center gap-2 text-xs">
                  <span className="text-[var(--rf-text-muted)]">{t("Insanity")}</span>
                  <input
                    type="range"
                    min={1}
                    max={10}
                    value={obpInsanity}
                    onChange={(e) => setObpInsanity(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="w-6 text-right font-mono">{obpInsanity}</span>
                </div>
                <button
                  disabled={promptToolBusy}
                  onClick={async () => {
                    setPromptToolBusy(true);
                    try {
                      const res = await apiFetch<{ prompt: string }>("/api/v1/prompting/one-button", {
                        method: "POST",
                        body: JSON.stringify({
                          subject: obpSubject,
                          insanity_level: obpInsanity,
                          checkpoint,
                        }),
                      });
                      setPrompt(res.prompt);
                    } catch (err) {
                      pushToast("error", err instanceof Error ? err.message : "Failed");
                    } finally {
                      setPromptToolBusy(false);
                    }
                  }}
                  className="rf-btn-secondary w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Dices className="w-3.5 h-3.5" />
                  {t("Generate random prompt")}
                </button>
              </div>

              {/* Prompt Variations */}
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
                  {t("Prompt variations")}
                </div>
                <button
                  disabled={promptToolBusy || !prompt.trim()}
                  onClick={async () => {
                    setPromptToolBusy(true);
                    try {
                      const res = await apiFetch<{ candidates: string[] }>(
                        "/api/v1/prompting/variations",
                        {
                          method: "POST",
                          body: JSON.stringify({ prompt, mode: "words", count: 3, checkpoint }),
                        }
                      );
                      setVariations(res.candidates);
                    } catch (err) {
                      pushToast("error", err instanceof Error ? err.message : "Failed");
                    } finally {
                      setPromptToolBusy(false);
                    }
                  }}
                  className="rf-btn-secondary w-full py-1.5 text-xs cursor-pointer"
                >
                  {t("Preview 3 variations")}
                </button>
                {variations.map((v, i) => (
                  <div key={i} className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-2 text-[11px] space-y-1.5">
                    <div>{v}</div>
                    <button
                      onClick={() => setPrompt(v)}
                      className="text-[var(--rf-accent)] hover:underline cursor-pointer"
                    >
                      {t("Apply")}
                    </button>
                  </div>
                ))}
              </div>

              {/* LLM Prompt Rewrite */}
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
                  {t("Rewrite with chat model")}
                </div>
                <button
                  disabled={promptToolBusy || !prompt.trim()}
                  onClick={async () => {
                    setPromptToolBusy(true);
                    try {
                      const res = await apiFetch<{ prompt: string }>("/api/v1/prompting/rewrite", {
                        method: "POST",
                        body: JSON.stringify({
                          prompt,
                          preset: rewritePreset,
                          model_type: modelConfig?.family || "",
                        }),
                      });
                      setRewritePreview(res.prompt);
                    } catch (err) {
                      pushToast("error", err instanceof Error ? err.message : "Rewrite failed");
                    } finally {
                      setPromptToolBusy(false);
                    }
                  }}
                  className="rf-btn-secondary w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <Wand2 className="w-3.5 h-3.5" />
                  {t("Preview rewrite")}
                </button>
                {rewritePreview && (
                  <div className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-2 text-[11px] space-y-1.5">
                    <div>{rewritePreview}</div>
                    <button
                      onClick={() => {
                        setPrompt(rewritePreview);
                        setRewritePreview("");
                      }}
                      className="text-[var(--rf-accent)] hover:underline cursor-pointer"
                    >
                      {t("Apply rewrite")}
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}

          {inspectorTab === "details" && (
            <div className="space-y-3 text-xs">
              <div className="rf-panel rounded-xl p-3 space-y-1.5">
                <div className="font-semibold text-[var(--rf-text-muted)]">{t("Runtime")}</div>
                <div>Version: {bootstrap?.health?.version}</div>
                <div>ComfyUI: {bootstrap?.health?.comfy_revision?.slice(0, 10)}</div>
                <div>Platform: {bootstrap?.health?.torch_platform}</div>
              </div>
              {lastMeta && (
                <div className="rf-panel rounded-xl p-3 space-y-1.5">
                  <div className="font-semibold text-[var(--rf-text-muted)]">{t("Last Image Metadata")}</div>
                  <pre className="text-[11px] whitespace-pre-wrap break-all text-[var(--rf-text-muted)]">
                    {JSON.stringify(lastMeta, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          )}
        </div>
      </aside>

      {/* Lightbox */}
      {lightboxUrl && (
        <div
          onClick={() => setLightboxUrl(null)}
          className="fixed inset-0 z-50 bg-black/90 flex items-center justify-center p-6 cursor-zoom-out"
        >
          <img src={lightboxUrl} alt="Full preview" className="max-h-full max-w-full object-contain" />
        </div>
      )}
    </div>
  );
};

const TemplateOptionControl: React.FC<{
  opt: TemplateOptionItem;
  value: unknown;
  onChange: (val: unknown) => void;
}> = ({ opt, value, onChange }) => {
  if (opt.kind === "BOOLEAN") {
    return (
      <label className="flex items-start gap-2 text-xs cursor-pointer">
        <input
          type="checkbox"
          checked={Boolean(value)}
          onChange={(e) => onChange(e.target.checked)}
          className="mt-0.5"
        />
        <div>
          <div>{opt.label}</div>
          {opt.info && <div className="text-[10px] text-[var(--rf-text-dim)]">{opt.info}</div>}
        </div>
      </label>
    );
  }
  if (opt.kind === "COMBO") {
    return (
      <div className="space-y-1 text-xs">
        <label className="block text-[var(--rf-text-muted)]">{opt.label}</label>
        <select
          value={String(value ?? "")}
          onChange={(e) => onChange(e.target.value)}
          className="rf-input w-full px-2.5 py-1.5 text-xs"
        >
          {opt.choices.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        {opt.info && <div className="text-[10px] text-[var(--rf-text-dim)]">{opt.info}</div>}
      </div>
    );
  }
  if (opt.kind === "INT" || opt.kind === "FLOAT") {
    return (
      <div className="space-y-1 text-xs">
        <label className="block text-[var(--rf-text-muted)]">{opt.label}</label>
        <input
          type="number"
          value={Number(value ?? 0)}
          min={opt.min ?? undefined}
          max={opt.max ?? undefined}
          step={opt.step ?? (opt.kind === "INT" ? 1 : 0.1)}
          onChange={(e) => onChange(Number(e.target.value))}
          className="rf-input w-full px-2.5 py-1.5 text-xs"
        />
        {opt.info && <div className="text-[10px] text-[var(--rf-text-dim)]">{opt.info}</div>}
      </div>
    );
  }
  return (
    <div className="space-y-1 text-xs">
      <label className="block text-[var(--rf-text-muted)]">{opt.label}</label>
      <input
        type="text"
        value={String(value ?? "")}
        onChange={(e) => onChange(e.target.value)}
        className="rf-input w-full px-2.5 py-1.5 text-xs"
      />
      {opt.info && <div className="text-[10px] text-[var(--rf-text-dim)]">{opt.info}</div>}
    </div>
  );
};
