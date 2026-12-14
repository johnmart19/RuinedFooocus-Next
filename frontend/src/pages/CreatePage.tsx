import React, { useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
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
  Layers,
  ImagePlus,
  Music,
  Box,
  Film,
} from "lucide-react";
import { apiFetch, mediaUrl, pickFile, revealInFolder, uploadMedia } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { AudioPreview } from "@/components/media/AudioPreview";
import { Model3DPreview } from "@/components/media/Model3DPreview";
import { ControlOptions } from "@/components/create/ControlOptions";
import {
  controlPayload,
  DEFAULT_CONTROL_OPTIONS,
  type ControlOptionsState,
} from "@/components/create/controlOptionsState";
import { EvolvePanel } from "@/components/create/EvolvePanel";
import { GuidanceFields } from "@/components/create/GuidanceFields";
import { guidancePayload, type GuidanceValues } from "@/components/create/guidanceValues";
import { LayeredPanel, type LayerSource } from "@/components/create/LayeredPanel";
import { QwenRewritePanel } from "@/components/create/QwenRewritePanel";
import { SavedSettingsPanel } from "@/components/create/SavedSettingsPanel";
import { ScheduledLoraPanel } from "@/components/create/ScheduledLoraPanel";
import {
  buildScheduledLoraPayload,
  DEFAULT_SCHEDULED_LORA,
  scheduledLoraFromReplay,
  type ScheduledLoraState,
} from "@/components/create/scheduledLoraState";
import { VideoPanel, type StartImage } from "@/components/create/VideoPanel";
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
type EmbeddingTargetChoice = "auto" | "positive" | "negative";

const NEGATIVE_EMBEDDING_RE =
  /^(?:(?:lazyneg|lazyhand|lazydn|easynegative|bad[-_]?prompt|bad[-_]?hands?|badhandv4|negative[-_]?hands?|neg[-_]?hands?|verybadimagenegative|negative|neg|unaesthetic)(?:[-_]?v?\d+(?:\.\d+)?)?|ng_deepnegative_v1_75t)$/i;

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
  const [modelsSubTab, setModelsSubTab] = useState<"loras" | "embeddings" | "components">("loras");
  const [prompt, setPrompt] = useState("");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [checkpoint, setCheckpoint] = useState("");
  const [performancePreset, setPerformancePreset] = useState("Model Defaults");
  const [modelConfig, setModelConfig] = useState<ModelConfigPayload | null>(null);
  const [selectedWorkflow, setSelectedWorkflow] = useState("");
  const [templateValues, setTemplateValues] = useState<Record<string, Record<string, unknown>>>({});

  const [aspectRatio, setAspectRatio] = useState("Custom...");
  // The size a model switch applies; a replayed image keeps its own size.
  const sizedFor = useRef<string | null>(null);
  const [followSize, setFollowSize] = useState(true);
  // Sampling a reused image ran with; applied as Own settings once its model loads.
  const replaySampling = useRef<{ checkpoint: string; values: Record<string, unknown> } | null>(
    null,
  );
  const [width, setWidth] = useState(1024);
  const [height, setHeight] = useState(1024);
  const [imageNumber, setImageNumber] = useState(1);
  const [seed, setSeed] = useState(-1);
  const [randomSeed, setRandomSeed] = useState(true);
  const [upscaler, setUpscaler] = useState("Off");
  const [upscaleTarget, setUpscaleTarget] = useState("Generated image");
  const [autoNegative, setAutoNegative] = useState(false);

  // Hires Fix
  const [hiresOpen, setHiresOpen] = useState(false);
  const [hiresEnabled, setHiresEnabled] = useState(false);
  const [hiresScale, setHiresScale] = useState(1.5);
  const [hiresUpscaler, setHiresUpscaler] = useState("Latent");
  const [hiresSteps, setHiresSteps] = useState(20);
  const [hiresDenoise, setHiresDenoise] = useState(0.55);

  // Guidance & Native Options
  const [guidanceOpen, setGuidanceOpen] = useState(false);
  const [cfgGuidanceMode, setCfgGuidanceMode] = useState("Off");
  const [samplingShift, setSamplingShift] = useState<string>("");
  const [pagScale, setPagScale] = useState<string>("");
  const [freeuV2, setFreeuV2] = useState(false);
  const [diffDiffusion, setDiffDiffusion] = useState(false);
  const [vaeTiled, setVaeTiled] = useState(false);
  const [imageResizeMode, setImageResizeMode] = useState("preserve");
  // Per-model guidance the backend lists in model-config's guidance_fields.
  const [guidanceValues, setGuidanceValues] = useState<GuidanceValues>({});
  const setGuidanceValue = (key: string, value: unknown) =>
    setGuidanceValues((prev) => ({ ...prev, [key]: value }));
  const [qwenLayerCount, setQwenLayerCount] = useState(4);
  const [layerSource, setLayerSource] = useState<LayerSource | null>(null);
  // Media models: video frames/fps, audio duration, and optional start/input image.
  const [videoLength, setVideoLength] = useState(0);
  const [videoFrameRate, setVideoFrameRate] = useState(0);
  const [audioDuration, setAudioDuration] = useState(0);
  const [startImage, setStartImage] = useState<StartImage | null>(null);
  const [inputVideo, setInputVideo] = useState<StartImage | null>(null);
  const [inputAudio, setInputAudio] = useState<StartImage | null>(null);
  // Create's kind switch follows the chosen model; only kinds with installed models are offered.
  const allCheckpoints = bootstrap?.checkpoints || [];
  const checkpointKind = (c: { kind?: string } | undefined): "image" | "video" | "audio" | "3d" =>
    c?.kind === "video" || c?.kind === "audio" || c?.kind === "3d" ? c.kind : "image";
  const mediaFilter = checkpointKind(allCheckpoints.find((c) => c.value === checkpoint));
  const availableKinds = (["image", "video", "audio", "3d"] as const).filter((k) =>
    allCheckpoints.some((c) => checkpointKind(c) === k),
  );
  const hasMultipleMediaKinds = availableKinds.length > 1;
  const shownCheckpoints = allCheckpoints.filter((c) => checkpointKind(c) === mediaFilter);
  const lastOfKind = useRef<Record<string, string>>({});
  const pickMediaKind = (kind: "image" | "video" | "audio" | "3d") => {
    if (kind === mediaFilter) return;
    lastOfKind.current[mediaFilter] = checkpoint;
    const remembered = lastOfKind.current[kind];
    const next =
      allCheckpoints.find((c) => c.value === remembered) ??
      allCheckpoints.find((c) => checkpointKind(c) === kind);
    if (!next) return;
    setCheckpoint(next.value);
    setSelectedWorkflow("");
    setTemplateValues({});
    setStartImage(null);
    setInputVideo(null);
    setInputAudio(null);
  };
  const [refinerModel, setRefinerModel] = useState("");
  const [refinerSwitch, setRefinerSwitch] = useState(0.8);

  const [selectedStyles, setSelectedStyles] = useState<string[]>([]);
  const [styleSearch, setStyleSearch] = useState("");
  const [selectedLoras, setSelectedLoras] = useState<Array<{ name: string; strength: number }>>([]);
  const [loraSearch, setLoraSearch] = useState("");
  const [embeddingSearch, setEmbeddingSearch] = useState("");
  const [embeddingTargets, setEmbeddingTargets] = useState<Record<string, EmbeddingTargetChoice>>(
    {},
  );
  const [sessionEmbeddings, setSessionEmbeddings] = useState<
    Record<string, { target: "positive" | "negative"; token: string }>
  >({});
  const [modelRecipePath, setModelRecipePath] = useState("");
  const [clipLayerSource, setClipLayerSource] = useState<"request" | "recipe">("request");
  const [moreOpen, setMoreOpen] = useState(false);
  const [advancedOptsOpen, setAdvancedOptsOpen] = useState(false);
  const [outputFormat, setOutputFormat] = useState("png");
  // Blank bit depth and colour space use the format's first (default) choice.
  const [outputBitDepth, setOutputBitDepth] = useState("");
  const [outputColorSpace, setOutputColorSpace] = useState("");
  const [outputCrf, setOutputCrf] = useState(18);
  const [upscaleFactor, setUpscaleFactor] = useState("any");

  // Power-ups: Multi-image references, Img2Img, ControlNet, Reference Adapter, Scheduled LoRA, GLIGEN/Hypernetwork
  const [referenceImages, setReferenceImages] = useState<Array<{ path: string; url: string }>>([]);
  const [img2imgPath, setImg2imgPath] = useState<string | null>(null);
  const [img2imgUrl, setImg2imgUrl] = useState<string | null>(null);
  const [img2imgStrength, setImg2imgStrength] = useState(0.55);
  const [cnSelection, setCnSelection] = useState("None");
  const [cnModel, setCnModel] = useState("");
  const [cnStrength, setCnStrength] = useState(1.0);
  const [cnStart, setCnStart] = useState(0.0);
  const [cnStop, setCnStop] = useState(1.0);
  const [controlRecipe, setControlRecipe] = useState("ordinary");
  const [controlOpts, setControlOpts] = useState<ControlOptionsState>(DEFAULT_CONTROL_OPTIONS);

  const [refAdapterMode, setRefAdapterMode] = useState("none");
  const [refAdapterModel, setRefAdapterModel] = useState("");
  const [refAdapterVision, setRefAdapterVision] = useState("");
  const [refAdapterStrength, setRefAdapterStrength] = useState(1.0);
  const [refAdapterImg, setRefAdapterImg] = useState<{ path: string; url: string } | null>(null);

  const [schedLora, setSchedLora] = useState<ScheduledLoraState>(DEFAULT_SCHEDULED_LORA);

  const [hypernetworkModel, setHypernetworkModel] = useState("");
  const [hypernetworkStrength, setHypernetworkStrength] = useState(1.0);
  const [gligenModel, setGligenModel] = useState("");
  const [gligenBoxes, setGligenBoxes] = useState<
    Array<{ text: string; x: number; y: number; width: number; height: number }>
  >([]);

  // Prompt tools
  const [obpPresets, setObpPresets] = useState<string[]>(["Standard"]);
  const [obpPreset, setObpPreset] = useState("Standard");
  const [obpSubject, setObpSubject] = useState("");
  const [obpInsanity, setObpInsanity] = useState(5);
  // One Button options: lists and preset values from the server; only changed values are sent.
  const [obpOptions, setObpOptions] = useState<{
    subjects: string[];
    subtypes_object: string[];
    subtypes_humanoid: string[];
    subtypes_concept: string[];
    artists: string[];
    image_types: string[];
    genders: string[];
    prompt_enhancements: string[];
    formats: Array<{ label: string; value: string }>;
    presets: string[];
    preset_values: Record<string, Record<string, unknown>>;
  } | null>(null);
  const [obpOverrides, setObpOverrides] = useState<Record<string, unknown>>({});
  const [obpMoreOpen, setObpMoreOpen] = useState(false);
  const [savedSettings, setSavedSettings] = useState<{
    path: string;
    name: string;
    url: string;
  } | null>(null);
  const [wildcards, setWildcards] = useState<string[]>([]);
  const [rewritePresets, setRewritePresets] = useState<Array<{ name: string; path: string }>>([]);
  const [rewritePreset, setRewritePreset] = useState("");
  const [rewritePreview, setRewritePreview] = useState("");
  const [captionStyle, setCaptionStyle] = useState("Descriptive");
  const [captionResult, setCaptionResult] = useState("");
  const [promptToolBusy, setPromptToolBusy] = useState(false);

  // Stage viewing
  const [selectedResultIdx, setSelectedResultIdx] = useState(0);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [lastMeta, setLastMeta] = useState<Record<string, unknown> | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [livePreview, setLivePreview] = useState<{ jobId: number | undefined; url: string } | null>(
    null,
  );
  // Fallback chosen after the stage image failed to load, for the URL it failed on.
  const [stageFallbackFor, setStageFallbackFor] = useState<{
    url: string;
    mode: "primary" | "default" | "empty";
  }>({ url: "", mode: "primary" });
  const [styleViewMode, setStyleViewMode] = useState<"cards" | "compact">("cards");
  const [styleCatalog, setStyleCatalog] = useState<
    Record<string, { name: string; label: string; category: string; preview_url: string }>
  >({});
  const [changelogText, setChangelogText] = useState("");

  // Apply the profile defaults whenever a new bootstrap payload arrives. This
  // adjusts state during render (React's pattern for reacting to a changed
  // value) instead of in an Effect, so the first paint already has them.
  const [defaultsFrom, setDefaultsFrom] = useState<typeof bootstrap>(null);
  if (bootstrap && bootstrap !== defaultsFrom) {
    setDefaultsFrom(bootstrap);
    const defs = bootstrap.defaults || {};
    if (!checkpoint && bootstrap.selected_checkpoint) {
      setCheckpoint(bootstrap.selected_checkpoint);
    }
    if (typeof defs.performance === "string") setPerformancePreset(defs.performance);
    if (typeof defs.custom_width === "number") setWidth(defs.custom_width);
    if (typeof defs.custom_height === "number") setHeight(defs.custom_height);
    if (typeof defs.image_number === "number" && defs.image_number > 0) {
      setImageNumber(defs.image_number);
    }
    if (typeof defs.seed_random === "boolean") setRandomSeed(defs.seed_random);
    if (typeof defs.seed === "number") setSeed(defs.seed);
    if (typeof defs.auto_negative_prompt === "boolean") setAutoNegative(defs.auto_negative_prompt);
    // Saved formats the image writer no longer offers fall back to PNG.
    if (
      typeof defs.output_format === "string" &&
      ["png", "exr", "avif"].includes(defs.output_format)
    )
      setOutputFormat(defs.output_format);
    if (typeof defs.output_bit_depth === "string") setOutputBitDepth(defs.output_bit_depth);
    if (typeof defs.output_color_space === "string") setOutputColorSpace(defs.output_color_space);
  }

  // Prompt tool lists are reloaded with each bootstrap payload.
  useEffect(() => {
    if (!bootstrap) return;
    apiFetch<{
      one_button_presets: string[];
      rewrite_presets: Array<{ name: string; path: string }>;
    }>("/api/v1/prompting/presets")
      .then((res) => {
        if (res.one_button_presets?.length) setObpPresets(res.one_button_presets);
        if (res.rewrite_presets?.length) {
          setRewritePresets(res.rewrite_presets);
          setRewritePreset(res.rewrite_presets[0].name);
        }
      })
      .catch(() => {});

    apiFetch<{ wildcards: string[] }>("/api/v1/prompting/wildcards")
      .then((res) => setWildcards(res.wildcards || []))
      .catch(() => {});

    apiFetch<{
      styles: Array<{ name: string; label: string; category: string; preview_url: string }>;
    }>("/api/v1/prompting/styles")
      .then((res) => {
        const next: Record<
          string,
          { name: string; label: string; category: string; preview_url: string }
        > = {};
        for (const item of res.styles || []) {
          next[item.name] = item;
        }
        setStyleCatalog(next);
      })
      .catch(() => {});
  }, [bootstrap]);

  useEffect(() => {
    if (inspectorTab !== "details" || changelogText) return;
    apiFetch<{ markdown: string }>("/api/v1/changelog")
      .then((res) => {
        if (res.markdown) setChangelogText(res.markdown);
      })
      .catch(() => {});
  }, [inspectorTab, changelogText]);

  // Reuse setup: apply a replay handed over through the app store, then clear it.
  const applyReplay = useEffectEvent((replay: NonNullable<typeof pendingReplay>) => {
    if (typeof replay.prompt === "string") setPrompt(replay.prompt);
    if (typeof replay.negative === "string") setNegativePrompt(replay.negative);
    if (typeof replay.base_model_name === "string" && replay.base_model_name) {
      setCheckpoint(replay.base_model_name);
    }
    if (typeof replay.performance_selection === "string" && replay.performance_selection) {
      setPerformancePreset(replay.performance_selection);
    }
    if (typeof replay.comfy_template === "string") {
      setSelectedWorkflow(replay.comfy_template);
    }
    if (typeof replay.width === "number" || typeof replay.height === "number") {
      setAspectRatio("Custom...");
      setFollowSize(false);
      if (typeof replay.base_model_name === "string") sizedFor.current = replay.base_model_name;
    }
    if (typeof replay.base_model_name === "string" && replay.base_model_name) {
      const values: Record<string, unknown> = {};
      for (const key of ["custom_steps", "cfg", "sampler_name", "scheduler"]) {
        const value = (replay as Record<string, unknown>)[key];
        if (typeof value === "number" || typeof value === "string") values[key] = value;
      }
      replaySampling.current = { checkpoint: replay.base_model_name, values };
    }
    if (typeof replay.automatic_upscale === "string") {
      setUpscaler(replay.automatic_upscale || "Off");
    }
    if (typeof replay.automatic_upscale_target === "string") {
      setUpscaleTarget(replay.automatic_upscale_target || "Generated image");
    }
    if (typeof replay.width === "number") setWidth(replay.width);
    if (typeof replay.height === "number") setHeight(replay.height);
    if (typeof replay.seed === "number") {
      setSeed(replay.seed);
      setRandomSeed(false);
    }
    if (Array.isArray(replay.style_selection)) {
      setSelectedStyles(replay.style_selection.map(String));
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
      if (parsed.length > 0) setSelectedLoras(parsed);
    }
    // Media: video length/fps, audio duration, and start image.
    if (typeof replay.video_length === "number") setVideoLength(replay.video_length);
    if (typeof replay.video_frame_rate === "number") setVideoFrameRate(replay.video_frame_rate);
    if (typeof replay.audio_duration === "number") setAudioDuration(replay.audio_duration);
    if (typeof replay.media_image === "string" && typeof replay.media_image_url === "string") {
      setStartImage({ path: replay.media_image, url: replay.media_image_url });
    } else if (typeof replay.base_model_name === "string") {
      setStartImage(null);
    }
    if (typeof replay.media_video === "string" && typeof replay.media_video_url === "string") {
      setInputVideo({ path: replay.media_video, url: replay.media_video_url });
    } else if (typeof replay.base_model_name === "string") {
      setInputVideo(null);
    }
    if (typeof replay.media_audio === "string" && typeof replay.media_audio_url === "string") {
      setInputAudio({ path: replay.media_audio, url: replay.media_audio_url });
    } else if (typeof replay.base_model_name === "string") {
      setInputAudio(null);
    }
    if (typeof replay.hires_enabled === "boolean") setHiresEnabled(replay.hires_enabled);
    if (typeof replay.hires_scale === "number") setHiresScale(replay.hires_scale);
    if (typeof replay.hires_upscaler === "string") setHiresUpscaler(replay.hires_upscaler);
    if (typeof replay.hires_steps === "number") setHiresSteps(replay.hires_steps);
    if (typeof replay.hires_denoise === "number") setHiresDenoise(replay.hires_denoise);
    if (typeof replay.img2img_path === "string" && replay.img2img_path) {
      setImg2imgPath(replay.img2img_path);
      setImg2imgUrl(typeof replay.img2img_url === "string" ? replay.img2img_url : null);
      setCnSelection("Img2Img");
      setInspectorTab("powerups");
    }
    const replayedSchedLora = scheduledLoraFromReplay(replay as Record<string, unknown>);
    if (replayedSchedLora) {
      setSchedLora(replayedSchedLora);
    }
    clearPendingReplay();
    pushToast(
      "success",
      replay.from_browser ? t("Model selected.") : t("Loaded generation settings from image."),
    );
  });
  useEffect(() => {
    if (!pendingReplay) return;
    // oxlint-disable-next-line react/set-state-in-effect -- consumes a one-shot store message; it writes refs, clears the store and toasts, so it cannot run during render
    applyReplay(pendingReplay);
  }, [pendingReplay]);

  const applyRecommendedSize = (cfg: ModelConfigPayload | null) => {
    if (!cfg?.recommendedResolution) return;
    setAspectRatio(cfg.recommendedResolution);
    if (cfg.recommendedSize) {
      setWidth(cfg.recommendedSize[0]);
      setHeight(cfg.recommendedSize[1]);
    }
  };
  const followRecommendedSize = useEffectEvent((cfg: ModelConfigPayload) => {
    if (followSize) applyRecommendedSize(cfg);
  });

  useEffect(() => {
    if (!checkpoint) return;
    let cancelled = false;
    apiFetch<ModelConfigPayload>(
      `/api/v1/generation/model-config?checkpoint=${encodeURIComponent(checkpoint)}&workflow=${encodeURIComponent(selectedWorkflow)}&performance=${encodeURIComponent(performancePreset)}`,
    )
      .then(async (cfg) => {
        if (cancelled) return;
        setModelConfig(cfg);
        const replay = replaySampling.current;
        if (replay && replay.checkpoint === cfg.checkpoint) {
          replaySampling.current = null;
          // Values that differ from the workflow's own become Own settings.
          let updated = cfg;
          for (const row of cfg.sampling?.rows || []) {
            const value = replay.values[row.key];
            if (value === undefined || String(value) === String(row.value)) continue;
            updated = await apiFetch<ModelConfigPayload>("/api/v1/generation/model-overrides", {
              method: "PUT",
              body: JSON.stringify({
                checkpoint: cfg.checkpoint,
                action: "edit",
                field: row.key,
                value,
                performance: updated.selected_performance || performancePreset,
              }),
            });
          }
          if (!cancelled && updated !== cfg) {
            setModelConfig(updated);
            if (updated.selected_performance) setPerformancePreset(updated.selected_performance);
          }
        }
        // A newly chosen model starts at the size it recommends.
        if (sizedFor.current !== cfg.checkpoint) {
          sizedFor.current = cfg.checkpoint;
          followRecommendedSize(cfg);
          // ...and a media model at its workflow's own length, frame rate, or duration.
          if (cfg.media) {
            setVideoLength(cfg.media.length?.default ?? 0);
            setVideoFrameRate(cfg.media.frame_rate?.default ?? 0);
            setAudioDuration(cfg.media.duration?.default ?? 0);
          }
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [checkpoint, selectedWorkflow, performancePreset]);

  // A newly completed job shows its first result (adjusted during render).
  const completedJobId = activeJob?.status === "completed" ? activeJob.job_id : null;
  const [resultsShownFor, setResultsShownFor] = useState<number | null>(null);
  if (completedJobId !== null && completedJobId !== resultsShownFor) {
    setResultsShownFor(completedJobId);
    setSelectedResultIdx(0);
  }

  // Load the metadata of a completed job's first image.
  const completedFirstPath = completedJobId !== null ? activeJob?.images?.[0]?.path : undefined;
  useEffect(() => {
    if (!completedFirstPath) return;
    apiFetch<{ metadata: Record<string, unknown> }>(
      `/api/v1/gallery/item?path=${encodeURIComponent(completedFirstPath)}`,
    )
      .then((res) => setLastMeta(res.metadata))
      .catch(() => {});
  }, [completedFirstPath]);

  const isRunning = activeJob?.status === "running" || activeJob?.status === "queued";
  const activeJobId = activeJob?.job_id;
  const activePreviewRaw = activeJob?.preview_url;
  // The live preview belongs to the running job; anything else shows none.
  const livePreviewUrl =
    isRunning && livePreview && livePreview.jobId === activeJobId ? livePreview.url : null;

  useEffect(() => {
    if (!isRunning || !activePreviewRaw) return;
    const candidate = mediaUrl(activePreviewRaw);
    let cancelled = false;
    const preloader = new Image();
    preloader.onload = () => {
      if (!cancelled) {
        setLivePreview({ jobId: activeJobId, url: candidate });
      }
    };
    preloader.src = candidate;
    return () => {
      cancelled = true;
    };
  }, [isRunning, activePreviewRaw, activeJobId]);

  const cnType =
    cnSelection !== "None" ? modelConfig?.controlnet_preset_types?.[cnSelection] : undefined;
  // The latent upscale method only applies to the Latent hires upscaler.
  const guidanceFieldList = (modelConfig?.guidance_fields || []).filter(
    (f) => f.key !== "hires_upscale_method" || hiresUpscaler === "Latent",
  );
  const lcmSampler =
    modelConfig?.sampling?.rows?.find((r) => r.key === "sampler_name")?.value === "lcm";

  const handleGenerate = async () => {
    if (submitting || isRunning) return;
    setSubmitting(true);
    try {
      const samplingVals: Record<string, unknown> = {};
      for (const row of modelConfig?.sampling?.rows || []) {
        samplingVals[row.key] = row.value;
      }

      const guidance: Record<string, unknown> = {
        cfg_guidance_mode: cfgGuidanceMode,
        freeu_v2: freeuV2,
        differential_diffusion: diffDiffusion,
        vae_tiled: vaeTiled,
        image_resize_mode: imageResizeMode,
      };
      if (samplingShift.trim()) guidance.sampling_shift = Number(samplingShift);
      if (pagScale.trim()) guidance.pag_scale = Number(pagScale);
      Object.assign(
        guidance,
        guidancePayload(guidanceFieldList, guidanceValues, [
          "model",
          ...(lcmSampler ? (["lcm"] as const) : []),
          ...(vaeTiled ? (["vae"] as const) : []),
          ...(hiresEnabled ? (["hires"] as const) : []),
        ]),
      );

      const scheduledLora = buildScheduledLoraPayload(
        schedLora,
        modelConfig?.lora_hooks?.clip !== false,
      );

      const refAdapterPayload =
        refAdapterMode !== "none"
          ? {
              reference_adapter: refAdapterMode,
              reference_adapter_model: refAdapterModel,
              ...(refAdapterMode !== "photomaker"
                ? { reference_adapter_vision: refAdapterVision }
                : {}),
              reference_adapter_strength: refAdapterMode === "photomaker" ? 1 : refAdapterStrength,
              reference_adapter_image: refAdapterImg?.path || "",
            }
          : undefined;

      const media = modelConfig?.media ?? null;
      const job = await apiFetch<GenerationJob>("/api/v1/generation/jobs", {
        method: "POST",
        body: JSON.stringify({
          prompt,
          negative_prompt: negativePrompt,
          checkpoint,
          performance: performancePreset,
          width,
          height,
          aspect_ratio: aspectRatio,
          steps:
            typeof samplingVals.custom_steps === "number" ? samplingVals.custom_steps : undefined,
          cfg: typeof samplingVals.cfg === "number" ? samplingVals.cfg : undefined,
          sampler_name:
            typeof samplingVals.sampler_name === "string" ? samplingVals.sampler_name : undefined,
          scheduler:
            typeof samplingVals.scheduler === "string" ? samplingVals.scheduler : undefined,
          clip_skip:
            typeof samplingVals.clip_skip === "number" ? samplingVals.clip_skip : undefined,
          seed: randomSeed ? -1 : seed,
          preset_selection: savedSettings?.path,
          random_seed: randomSeed,
          image_number: imageNumber,
          styles: selectedStyles,
          loras: selectedLoras,
          scheduled_lora: scheduledLora,
          automatic_upscale: media ? "Off" : upscaler,
          automatic_upscale_target:
            !media && upscaler !== "Off" && img2imgPath ? upscaleTarget : "Generated image",
          automatic_upscale_factor:
            !media && upscaleFactor !== "any" && upscaler !== "Off"
              ? Number(upscaleFactor)
              : undefined,
          auto_negative: autoNegative,
          comfy_template: selectedWorkflow,
          comfy_template_options: templateValues,
          output_format: outputFormat,
          output_bit_depth: outputBitDepth || undefined,
          output_color_space: outputColorSpace || undefined,
          output_crf: outputFormat === "avif" ? outputCrf : undefined,
          reference_images: referenceImages.map((r) => r.path),
          img2img_image: media ? undefined : img2imgPath,
          img2img_strength: !media && img2imgPath ? img2imgStrength : undefined,
          hires_enabled: !media && hiresEnabled,
          video_length: media?.length && videoLength > 0 ? videoLength : undefined,
          video_frame_rate: media?.frame_rate && videoFrameRate > 0 ? videoFrameRate : undefined,
          audio_duration: media?.duration && audioDuration > 0 ? audioDuration : undefined,
          media_image: media?.from_image ? startImage?.path : undefined,
          media_video: media?.from_video ? inputVideo?.path : undefined,
          media_audio: media?.from_audio ? inputAudio?.path : undefined,
          hires_scale: hiresScale,
          hires_upscaler: hiresUpscaler,
          hires_steps: hiresSteps,
          hires_denoise: hiresDenoise,
          cn_selection: cnSelection !== "None" ? cnSelection : undefined,
          cn_model: cnModel || undefined,
          cn_strength: cnSelection !== "None" ? cnStrength : undefined,
          cn_start: cnSelection !== "None" ? cnStart : undefined,
          cn_stop: cnSelection !== "None" ? cnStop : undefined,
          control_recipe: controlRecipe !== "ordinary" ? controlRecipe : undefined,
          controlnet: controlPayload(controlOpts, cnType, controlRecipe),
          guidance,
          reference_adapter: refAdapterPayload,
          image_component_overrides: undefined,
          model_recipe_path:
            modelConfig?.supports_yaml_recipe && modelRecipePath.trim()
              ? modelRecipePath.trim()
              : undefined,
          extra:
            modelConfig?.supports_yaml_recipe && modelRecipePath.trim()
              ? { clip_layer_source: clipLayerSource }
              : undefined,
          qwen_layer_count: modelConfig?.is_layered ? qwenLayerCount : undefined,
          qwen_layer_source: modelConfig?.is_layered ? layerSource?.path : undefined,
          sdxl_refiner:
            modelConfig?.is_sdxl && refinerModel
              ? { sdxl_refiner_model: refinerModel, sdxl_refiner_switch_step: refinerSwitch }
              : undefined,
          hypernetwork: hypernetworkModel
            ? { hypernetwork_model: hypernetworkModel, hypernetwork_strength: hypernetworkStrength }
            : undefined,
          gligen: gligenModel
            ? {
                gligen_model: gligenModel,
                gligen_layout: JSON.stringify(gligenBoxes.filter((b) => b.text.trim())),
              }
            : undefined,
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
        body: JSON.stringify({ checkpoint, action, field, value, performance: performancePreset }),
      });
      setModelConfig(updated);
      if (updated.selected_performance) {
        setPerformancePreset(updated.selected_performance);
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not update sampling.");
    }
  };

  const handleResolutionPick = (choice: string) => {
    setFollowSize(false);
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
            performance: performancePreset,
            custom_width: width,
            custom_height: height,
            image_number: imageNumber,
            seed_random: randomSeed,
            seed,
            auto_negative_prompt: autoNegative,
            output_format: outputFormat,
            output_bit_depth: outputBitDepth || undefined,
            output_color_space: outputColorSpace || undefined,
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

  const filteredEmbeddings = useMemo(() => {
    const q = embeddingSearch.trim().toLowerCase();
    return (bootstrap?.embeddings || [])
      .filter((e) => !q || e.toLowerCase().includes(q))
      .slice(0, 80);
  }, [bootstrap?.embeddings, embeddingSearch]);

  const embeddingStem = (name: string) =>
    name
      .split(/[\\/]/)
      .pop()
      ?.replace(/\.[^/.]+$/, "") || name;

  const resolveEmbeddingTarget = (
    name: string,
    choice: EmbeddingTargetChoice = "auto",
  ): "positive" | "negative" => {
    if (choice === "positive" || choice === "negative") return choice;
    return NEGATIVE_EMBEDDING_RE.test(embeddingStem(name)) ? "negative" : "positive";
  };

  const escapeRegExp = (text: string) => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

  const removeSessionToken = (text: string, token: string): string => {
    const esc = escapeRegExp(token);
    return text
      .replace(new RegExp(`^\\s*${esc}(?:\\s*,\\s*|\\s+|$)`), "")
      .replace(new RegExp(`,\\s*${esc}(?=\\s*,|\\s*$)`), "")
      .trim();
  };

  const insertEmbeddingToken = (text: string, token: string): string => {
    const esc = escapeRegExp(token);
    if (new RegExp(`(?:^|[,\\s])${esc}(?:$|[,\\s])`).test(text)) return text;
    return text.trim() ? `${token}, ${text}` : token;
  };

  const activateEmbedding = (name: string) => {
    const token = embeddingStem(name);
    const choice = embeddingTargets[name] ?? "auto";
    const target = resolveEmbeddingTarget(name, choice);
    const prev = sessionEmbeddings[name];
    let nextPos = prompt;
    let nextNeg = negativePrompt;
    if (prev && prev.target !== target) {
      if (prev.target === "positive") nextPos = removeSessionToken(nextPos, prev.token);
      else nextNeg = removeSessionToken(nextNeg, prev.token);
    }
    if (target === "positive") nextPos = insertEmbeddingToken(nextPos, token);
    else nextNeg = insertEmbeddingToken(nextNeg, token);
    if (nextPos !== prompt) setPrompt(nextPos);
    if (nextNeg !== negativePrompt) setNegativePrompt(nextNeg);
    setSessionEmbeddings((cur) => ({ ...cur, [name]: { target, token } }));
  };

  const removeEmbedding = (name: string) => {
    const prev = sessionEmbeddings[name];
    if (!prev) return;
    if (prev.target === "positive") setPrompt((p) => removeSessionToken(p, prev.token));
    else setNegativePrompt((p) => removeSessionToken(p, prev.token));
    setSessionEmbeddings((cur) => {
      const next = { ...cur };
      delete next[name];
      return next;
    });
  };

  const currentImages: GeneratedImageItem[] = activeJob?.images || [];
  const activeImage: GeneratedImageItem | null = currentImages[selectedResultIdx] || null;
  const idleDefaultUrl = bootstrap?.default_image_url
    ? mediaUrl(bootstrap.default_image_url)
    : "/init_image.png";
  const stageImageUrl = isRunning
    ? livePreviewUrl || idleDefaultUrl
    : activeImage
      ? mediaUrl(activeImage.url || activeImage.path)
      : idleDefaultUrl;

  // A new stage URL starts again from the primary image.
  const stageFallback = stageFallbackFor.url === stageImageUrl ? stageFallbackFor.mode : "primary";

  const resolvedStageUrl =
    stageFallback === "empty"
      ? null
      : stageFallback === "default"
        ? "/init_image.png"
        : stageImageUrl;

  const usesCfg = modelConfig?.uses_cfg ?? true;
  // A video, audio or 3D model shows only the controls its ComfyUI template takes.
  const isStill = !modelConfig?.media;
  const takes = (input: string) =>
    isStill || !modelConfig?.media?.inputs || modelConfig.media.inputs.includes(input);
  const usesStyles = takes("positive") && (isStill || modelConfig?.media?.kind === "video");
  // Power-ups are hidden for media models; their tab falls back to Main.
  const shownTab: InspectorTab =
    (!isStill && inspectorTab === "powerups") || (!takes("positive") && inspectorTab === "prompt")
      ? "main"
      : inspectorTab;
  const resolutions = modelConfig?.resolutions || bootstrap?.resolutions || [];
  const templateOpts = modelConfig?.templates?.options || [];
  const primaryTemplateOpts = templateOpts.filter((o) => !o.advanced);
  const advancedTemplateOpts = templateOpts.filter((o) => o.advanced);
  const hiresChoices = modelConfig?.hires_upscalers || bootstrap?.hires_upscalers || ["Latent"];
  const cfgModes = modelConfig?.family_flags?.cfg_guidance_modes || ["Off"];
  const outputFormats = modelConfig?.output_formats || {
    png: { bit_depths: ["8-bit"], color_spaces: ["sRGB"] },
  };
  const outputFormatOptions = outputFormats[outputFormat];

  return (
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-hidden">
      {/* Left / Center Stage & Prompt */}
      <div className="flex-1 min-w-0 min-h-0 flex flex-col p-3 md:p-4 gap-3 overflow-y-auto lg:overflow-hidden">
        <div className="rf-panel rounded-xl flex-1 min-h-[280px] relative flex flex-col items-center justify-center overflow-hidden p-3">
          {!isRunning && activeImage?.kind === "video" ? (
            <video
              key={activeImage.path}
              src={mediaUrl(activeImage.url || activeImage.path)}
              poster={activeImage.thumbnail_url ? mediaUrl(activeImage.thumbnail_url) : undefined}
              controls
              autoPlay
              loop
              muted
              playsInline
              className="max-h-full max-w-full object-contain rounded-lg"
            />
          ) : !isRunning && activeImage?.kind === "audio" ? (
            <div className="w-full max-w-2xl">
              <AudioPreview
                key={activeImage.path}
                url={activeImage.url || activeImage.path}
                filename={activeImage.filename}
              />
            </div>
          ) : !isRunning && activeImage?.kind === "3d" ? (
            <div className="w-full max-w-xl">
              <Model3DPreview
                key={activeImage.path}
                url={activeImage.url || activeImage.path}
                filename={activeImage.filename}
              />
            </div>
          ) : !isStill && !isRunning && !activeImage ? (
            // A video, audio or 3D model before its first result.
            <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-2">
              {mediaFilter === "audio" ? (
                <Music className="w-10 h-10 mx-auto opacity-30" />
              ) : mediaFilter === "3d" ? (
                <Box className="w-10 h-10 mx-auto opacity-30" />
              ) : (
                <Film className="w-10 h-10 mx-auto opacity-30" />
              )}
              <div>
                {mediaFilter === "audio"
                  ? t("Describe the sound or music and click Generate.")
                  : mediaFilter === "3d"
                    ? t("Add an input image and click Generate to make a 3D model.")
                    : t("Describe the clip or add a start image, then click Generate.")}
              </div>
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
            <div className="text-center text-sm text-[var(--rf-text-dim)] space-y-2">
              <Sparkles className="w-10 h-10 mx-auto opacity-30" />
              <div>{t("Enter a prompt and click Generate to create an image.")}</div>
            </div>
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
            </div>
          )}

          {!isRunning && activeImage && (
            <div className="absolute top-3 right-3 flex items-center gap-1.5 rf-elevated/90 backdrop-blur px-2 py-1.5 rounded-lg shadow">
              {activeImage.kind !== "video" && (
                <button
                  onClick={() => openInEditor(activeImage.path)}
                  className="rf-btn-secondary px-2.5 py-1 text-xs flex items-center gap-1 cursor-pointer"
                  title={t("Open in Editor")}
                >
                  <PenTool className="w-3.5 h-3.5" />
                  <span>{t("Edit")}</span>
                </button>
              )}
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
              {(!activeImage.kind || activeImage.kind === "image") && (
                <button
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

        {currentImages.length > 1 && (
          <div className="flex items-center gap-2 overflow-x-auto pb-1 shrink-0">
            {currentImages.map((img, i) => (
              <button
                key={img.path}
                onClick={() => setSelectedResultIdx(i)}
                className={`w-16 h-16 rounded-lg overflow-hidden border-2 shrink-0 cursor-pointer ${
                  i === selectedResultIdx
                    ? "border-[var(--rf-accent)]"
                    : "border-[var(--rf-border)]"
                }`}
              >
                {img.kind === "audio" ? (
                  <div className="w-full h-full flex items-center justify-center bg-[var(--rf-bg-input)]">
                    <Music className="w-6 h-6 text-[var(--rf-accent)]" />
                  </div>
                ) : img.kind === "3d" ? (
                  <div className="w-full h-full flex items-center justify-center bg-[var(--rf-bg-input)]">
                    <Box className="w-6 h-6 text-[var(--rf-accent)]" />
                  </div>
                ) : (
                  <img
                    src={mediaUrl(img.thumbnail_url || img.url || img.path)}
                    alt={img.filename}
                    className="w-full h-full object-cover"
                  />
                )}
              </button>
            ))}
          </div>
        )}

        <div className="rf-panel rounded-xl p-3 space-y-2.5 shrink-0">
          <div className="flex flex-col sm:flex-row gap-2.5">
            <div className="flex-1 space-y-2">
              <textarea
                rows={3}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                disabled={!takes("positive")}
                placeholder={
                  takes("positive")
                    ? t(
                        "Type prompt here... (Use --- on its own line for batch prompts, or Ctrl+Enter to generate)",
                      )
                    : t("This model works from its input image and takes no prompt.")
                }
                className="rf-input w-full px-3 py-2 text-sm resize-y min-h-[68px]"
              />
              {usesCfg && takes("negative") && (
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
                  className="flex-1 min-h-[44px] bg-[var(--rf-danger)] text-[#141414] font-semibold rounded-lg px-4 py-3 text-sm flex items-center justify-center gap-2 cursor-pointer hover:opacity-90"
                >
                  <Square className="w-4 h-4 fill-current" />
                  <span>{t("Stop")}</span>
                </button>
              ) : (
                <button
                  onClick={handleGenerate}
                  disabled={submitting || !checkpoint}
                  className="flex-1 min-h-[44px] rf-btn-primary px-4 py-3 text-sm flex items-center justify-center gap-2 cursor-pointer"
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
      {/* Stacked below lg: the inspector takes half the height and scrolls, so the preview,
          prompt and Generate stay visible. */}
      <aside className="rf-elevated w-full h-1/2 lg:h-auto lg:w-[25.625rem] xl:w-[27.5rem] border-t lg:border-t-0 lg:border-l flex flex-col lg:shrink-0 min-h-0">
        <div className="px-3 pt-2.5 pb-1 shrink-0 overflow-x-auto">
          <div className="rf-segmented w-full justify-between">
            {(
              [
                ["main", "Main"],
                ["models", "Models"],
                ["powerups", "Power-ups"],
                ["prompt", "Prompt tools"],
                ["details", "Details"],
              ] as Array<[InspectorTab, string]>
            )
              // Power-ups (ControlNet, image prompts, inpainting) are for still images.
              .filter(([id]) => isStill || id !== "powerups")
              // Prompt tools are for models that take a prompt.
              .filter(([id]) => takes("positive") || id !== "prompt")
              .map(([id, label]) => (
                <button
                  key={id}
                  onClick={() => setInspectorTab(id)}
                  data-active={shownTab === id ? "true" : "false"}
                  className="rf-segmented-btn flex-1 whitespace-nowrap"
                >
                  {t(label)}
                </button>
              ))}
          </div>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto p-3.5 space-y-4">
          {shownTab === "main" && (
            <>
              <div className="space-y-1.5">
                <div className="flex items-center justify-between">
                  <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
                    {mediaFilter === "video"
                      ? t("Video model")
                      : mediaFilter === "audio"
                        ? t("Audio model")
                        : mediaFilter === "3d"
                          ? t("3D model")
                          : t("Image model")}
                  </label>
                  {modelConfig?.family && (
                    <span className="text-[0.6875rem] px-2 py-0.5 rounded-full bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-medium">
                      {modelConfig.family}
                    </span>
                  )}
                </div>
                {hasMultipleMediaKinds && (
                  <div
                    className="flex gap-1 p-0.5 rounded-lg bg-[var(--rf-bg-input)]"
                    role="tablist"
                    aria-label={t("What to make")}
                  >
                    {availableKinds.map((kind) => (
                      <button
                        key={kind}
                        role="tab"
                        aria-selected={mediaFilter === kind}
                        onClick={() => pickMediaKind(kind)}
                        className={`flex-1 py-1 text-xs rounded-md cursor-pointer ${
                          mediaFilter === kind
                            ? "bg-[var(--rf-accent)] text-white"
                            : "text-[var(--rf-text-muted)]"
                        }`}
                      >
                        {kind === "image"
                          ? t("Image")
                          : kind === "video"
                            ? t("Video")
                            : kind === "audio"
                              ? t("Audio")
                              : t("3D")}
                      </button>
                    ))}
                  </div>
                )}
                <RfSelect
                  value={checkpoint}
                  onChange={(val) => {
                    setCheckpoint(val);
                    setSelectedWorkflow("");
                    setTemplateValues({});
                    setStartImage(null);
                    setInputVideo(null);
                    setInputAudio(null);
                  }}
                  searchable
                  placeholder={t("No image models installed")}
                  options={
                    shownCheckpoints.length === 0
                      ? [{ value: "", label: t("No image models installed") }]
                      : shownCheckpoints.map((c) => ({
                          value: c.value,
                          label: c.label,
                        }))
                  }
                  className="w-full"
                />
              </div>

              {modelConfig?.media && (
                <VideoPanel
                  media={modelConfig.media}
                  length={videoLength}
                  onLength={setVideoLength}
                  frameRate={videoFrameRate}
                  onFrameRate={setVideoFrameRate}
                  audioDuration={audioDuration}
                  onAudioDuration={setAudioDuration}
                  startImage={startImage}
                  onStartImage={setStartImage}
                  inputVideo={inputVideo}
                  onInputVideo={setInputVideo}
                  inputAudio={inputAudio}
                  onInputAudio={setInputAudio}
                />
              )}

              {/* Size & Aspect Ratio */}
              <div
                className={`rf-panel rounded-xl p-3 space-y-2.5 ${takes("width") ? "" : "hidden"}`}
              >
                <div className="text-xs font-semibold text-[var(--rf-text-muted)]">{t("Size")}</div>
                <RfSelect
                  size="sm"
                  value={aspectRatio}
                  onChange={(val) => handleResolutionPick(val)}
                  options={resolutions}
                  className="w-full"
                />
                <div className="flex items-center gap-2">
                  <input
                    type="number"
                    min={64}
                    max={8192}
                    step={8}
                    value={width}
                    onChange={(e) => {
                      setFollowSize(false);
                      setWidth(Number(e.target.value));
                    }}
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                    aria-label="Width"
                  />
                  <button
                    onClick={() => {
                      setFollowSize(false);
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
                    onChange={(e) => {
                      setFollowSize(false);
                      setHeight(Number(e.target.value));
                    }}
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                    aria-label="Height"
                  />
                </div>
                <label className="flex items-center gap-2 text-[0.6875rem] text-[var(--rf-text-muted)] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={followSize}
                    onChange={(e) => {
                      setFollowSize(e.target.checked);
                      if (e.target.checked) applyRecommendedSize(modelConfig);
                    }}
                    className="accent-[var(--rf-accent)]"
                  />
                  {t("Follow model recommended size")}
                </label>
              </div>

              {/* Upscale (still images only) */}
              <div
                className={`rf-panel rounded-xl p-3 space-y-2 ${modelConfig?.media ? "hidden" : ""}`}
              >
                <label className="text-xs font-semibold text-[var(--rf-text-muted)] block">
                  {t("Upscale")}
                </label>
                <div className="flex gap-2">
                  <RfSelect
                    size="sm"
                    value={upscaleFactor}
                    onChange={(val) => {
                      setUpscaleFactor(val);
                      const allowed = bootstrap?.upscaler_factors?.[val];
                      if (allowed && upscaler !== "Off" && !allowed.includes(upscaler)) {
                        setUpscaler("Off");
                      }
                    }}
                    options={[
                      { value: "any", label: t("Any factor") },
                      { value: "2", label: "2×" },
                      { value: "4", label: "4×" },
                    ]}
                    className="w-24 shrink-0"
                  />
                  <RfSelect
                    size="sm"
                    value={upscaler}
                    onChange={(val) => setUpscaler(val)}
                    options={(bootstrap?.upscalers || ["Off"]).filter(
                      (name) =>
                        name === "Off" ||
                        upscaleFactor === "any" ||
                        (bootstrap?.upscaler_factors?.[upscaleFactor] || []).includes(name),
                    )}
                    className="w-full"
                  />
                </div>
                {upscaler !== "Off" && Boolean(img2imgPath) && (
                  <div className="space-y-1">
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block">
                      {t("Upscale target")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={upscaleTarget}
                      onChange={(val) => setUpscaleTarget(val)}
                      options={[
                        { value: "Generated image", label: t("Generated image") },
                        { value: "Input image only", label: t("Input image only") },
                      ]}
                      className="w-full"
                    />
                  </div>
                )}
              </div>

              {/* Performance Preset + Unified Sampling Table */}
              {modelConfig?.sampling?.rows && modelConfig.sampling.rows.length > 0 && (
                <div className="rf-panel rounded-xl p-3 space-y-2.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[var(--rf-text-muted)]">
                      {t("Sampling")}
                    </span>
                    <div className="flex items-center gap-2">
                      <RfSelect
                        size="sm"
                        value={performancePreset}
                        onChange={(val) => setPerformancePreset(val)}
                        options={modelConfig.performance_choices || ["Model Defaults"]}
                        className="min-w-[8.125rem]"
                      />
                      {modelConfig.sampling.hasOverrides && (
                        <button
                          onClick={() => handleSamplingChange("reset_all")}
                          className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline flex items-center gap-1 cursor-pointer"
                        >
                          <RotateCcw className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  </div>
                  {typeof modelConfig.sampling.notice === "string" &&
                    modelConfig.sampling.notice && (
                      <p className="text-[0.6875rem] text-[var(--rf-warning)]">
                        {modelConfig.sampling.notice}
                      </p>
                    )}
                  <div className="space-y-2">
                    {modelConfig.sampling.rows.map((row: SamplingRow) => {
                      const isSelect = row.kind === "select" || row.kind === "combo";
                      const isText = row.kind === "text";
                      const choices = Array.from(
                        new Set([
                          ...(row.choices || []),
                          ...(isSelect && row.value !== undefined && row.value !== ""
                            ? [String(row.value)]
                            : []),
                        ]),
                      );
                      const canReset = Boolean(
                        row.canReset ||
                        row.sourceKind === "override" ||
                        row.sourceKind === "custom",
                      );
                      return (
                        <div key={row.key} className="grid grid-cols-12 items-center gap-2 text-xs">
                          <div className="col-span-5 truncate" title={row.info || row.sourceTitle}>
                            <div>{row.label}</div>
                            <div className="text-[0.625rem] text-[var(--rf-text-dim)]">
                              {row.sourceLabel}
                            </div>
                          </div>
                          <div className="col-span-7 flex items-center gap-1">
                            {isSelect ? (
                              <RfSelect
                                size="sm"
                                value={String(row.value ?? "")}
                                onChange={(val) => handleSamplingChange("edit", row.key, val)}
                                options={choices}
                                className="w-full"
                              />
                            ) : isText ? (
                              <span className="rf-input w-full px-2 py-1 text-xs text-[var(--rf-text-muted)]">
                                {String(row.value ?? "")}
                              </span>
                            ) : (
                              <input
                                type="number"
                                value={row.value ?? ""}
                                min={row.min}
                                max={row.max}
                                step={row.step || (row.kind === "float" ? 0.5 : 1)}
                                onChange={(e) => {
                                  const raw = e.target.value;
                                  if (raw === "") return;
                                  const num = Number(raw);
                                  if (Number.isFinite(num)) {
                                    handleSamplingChange("edit", row.key, num);
                                  }
                                }}
                                className="rf-input w-full px-2 py-1 text-xs"
                              />
                            )}
                            {canReset && (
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
                      );
                    })}
                  </div>
                </div>
              )}

              {/* ComfyUI Model Options & Workflow */}
              {modelConfig &&
                (modelConfig.templates.workflows.length > 1 || templateOpts.length > 0) && (
                  <div className="rf-panel rounded-xl p-3 space-y-3">
                    <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
                      {t("Model options")}
                    </div>
                    {modelConfig.templates.summary && (
                      <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {modelConfig.templates.summary}
                      </p>
                    )}
                    <div>
                      <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                        {t("Workflow")}
                      </label>
                      <RfSelect
                        size="sm"
                        value={selectedWorkflow}
                        onChange={(val) => setSelectedWorkflow(val)}
                        options={modelConfig.templates.workflows.map((wf) => ({
                          value: wf.value,
                          label: wf.label,
                        }))}
                        className="w-full"
                      />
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
              <div className={`rf-panel rounded-xl p-3 space-y-2 ${usesStyles ? "" : "hidden"}`}>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[var(--rf-text-muted)]">
                    {t("Styles")} ({selectedStyles.length})
                  </span>
                  <div className="flex items-center gap-2">
                    <div className="rf-segmented !p-0.5 text-[0.625rem]">
                      {(["cards", "compact"] as const).map((mode) => (
                        <button
                          key={mode}
                          type="button"
                          onClick={() => setStyleViewMode(mode)}
                          data-active={styleViewMode === mode ? "true" : "false"}
                          className="rf-segmented-btn !min-h-[22px] !px-2 !text-[0.625rem] capitalize"
                        >
                          {t(mode === "cards" ? "Cards" : "Compact")}
                        </button>
                      ))}
                    </div>
                    {selectedStyles.length > 0 && (
                      <>
                        <button
                          type="button"
                          onClick={async () => {
                            const baked = await apiFetch<{
                              prompt: string;
                              negative_prompt: string;
                            }>("/api/v1/prompting/styles/bake", {
                              method: "POST",
                              body: JSON.stringify({
                                prompt,
                                negative_prompt: negativePrompt,
                                styles: selectedStyles,
                              }),
                            });
                            setPrompt(baked.prompt);
                            setNegativePrompt(baked.negative_prompt);
                            setSelectedStyles([]);
                          }}
                          className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline cursor-pointer"
                        >
                          {t("Bake into prompt")}
                        </button>
                        <button
                          type="button"
                          onClick={() => setSelectedStyles([])}
                          className="text-[0.6875rem] text-[var(--rf-text-dim)] hover:text-[var(--rf-text)] cursor-pointer"
                        >
                          {t("Clear")}
                        </button>
                      </>
                    )}
                  </div>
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
                <div className="max-h-56 overflow-y-auto space-y-2 pr-1">
                  {Object.entries(groupedStyles).map(([cat, list]) => (
                    <div key={cat}>
                      <div className="text-[0.625rem] uppercase tracking-wider text-[var(--rf-text-dim)] mb-1">
                        {cat}
                      </div>
                      {styleViewMode === "cards" ? (
                        <div className="grid grid-cols-3 gap-1.5">
                          {list.slice(0, 30).map((s) => {
                            const active = selectedStyles.includes(s);
                            const info = styleCatalog[s];
                            const short =
                              info?.label ||
                              (s.includes(": ") ? s.split(": ").slice(1).join(": ") : s);
                            const preview = info?.preview_url ? mediaUrl(info.preview_url) : "";
                            return (
                              <button
                                key={s}
                                type="button"
                                onClick={() =>
                                  setSelectedStyles((prev) =>
                                    active ? prev.filter((x) => x !== s) : [...prev, s],
                                  )
                                }
                                title={s}
                                className={`group rounded-lg overflow-hidden border text-left transition-colors cursor-pointer ${
                                  active
                                    ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-text)]"
                                    : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] text-[var(--rf-text-muted)] hover:border-[var(--rf-border-strong)] hover:text-[var(--rf-text)]"
                                }`}
                              >
                                {preview && (
                                  <div className="aspect-[4/3] w-full bg-[var(--rf-bg-sidebar)] overflow-hidden">
                                    <img
                                      src={preview}
                                      alt={short}
                                      loading="lazy"
                                      onError={(e) => {
                                        e.currentTarget.style.display = "none";
                                      }}
                                      className="w-full h-full object-cover"
                                    />
                                  </div>
                                )}
                                <div className="px-1.5 py-1 text-[0.625rem] leading-tight truncate font-medium">
                                  {short}
                                </div>
                              </button>
                            );
                          })}
                        </div>
                      ) : (
                        <div className="flex flex-wrap gap-1">
                          {list.slice(0, 30).map((s) => {
                            const active = selectedStyles.includes(s);
                            const short = s.includes(": ") ? s.split(": ").slice(1).join(": ") : s;
                            return (
                              <button
                                key={s}
                                type="button"
                                onClick={() =>
                                  setSelectedStyles((prev) =>
                                    active ? prev.filter((x) => x !== s) : [...prev, s],
                                  )
                                }
                                className={`px-2 py-0.5 rounded text-[0.6875rem] border cursor-pointer ${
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
                      )}
                    </div>
                  ))}
                </div>
              </div>

              {/* Image Count & Seed */}
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <div className="grid grid-cols-2 gap-2.5">
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                      {isStill ? t("Image number") : t("Number of results")}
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
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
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
                      {lastMeta && (lastMeta.Seed !== undefined || lastMeta.seed !== undefined) && (
                        <button
                          onClick={() => {
                            const lastVal = Number(lastMeta.Seed ?? lastMeta.seed);
                            if (Number.isFinite(lastVal)) {
                              setSeed(lastVal);
                              setRandomSeed(false);
                            }
                          }}
                          title={t("Reuse last seed")}
                          className="p-1.5 rounded border rf-btn-secondary cursor-pointer"
                        >
                          <RotateCcw className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                </div>
              </div>

              {isStill && <SavedSettingsPanel value={savedSettings} onChange={setSavedSettings} />}

              {/* Hires Fix */}
              <div className={`rf-panel rounded-xl p-3 space-y-2 ${isStill ? "" : "hidden"}`}>
                <button
                  onClick={() => setHiresOpen(!hiresOpen)}
                  className="flex items-center justify-between w-full text-xs font-semibold text-[var(--rf-text-muted)] cursor-pointer"
                >
                  <span>
                    {t("Hires fix")} {hiresEnabled ? `(${hiresScale}×)` : ""}
                  </span>
                  {hiresOpen ? (
                    <ChevronDown className="w-4 h-4" />
                  ) : (
                    <ChevronRight className="w-4 h-4" />
                  )}
                </button>
                {hiresOpen && (
                  <div className="space-y-2 pt-2 border-t border-[var(--rf-border)] text-xs">
                    <label className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={hiresEnabled}
                        onChange={(e) => setHiresEnabled(e.target.checked)}
                      />
                      <span>{t("Enable two-pass Hires Fix")}</span>
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                          Scale
                        </label>
                        <input
                          type="number"
                          min={1.05}
                          max={4}
                          step={0.05}
                          value={hiresScale}
                          onChange={(e) => setHiresScale(Number(e.target.value))}
                          className="rf-input w-full px-2 py-1"
                        />
                      </div>
                      <div>
                        <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                          Denoise
                        </label>
                        <input
                          type="number"
                          min={0.05}
                          max={1}
                          step={0.05}
                          value={hiresDenoise}
                          onChange={(e) => setHiresDenoise(Number(e.target.value))}
                          className="rf-input w-full px-2 py-1"
                        />
                      </div>
                      <div>
                        <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                          Steps
                        </label>
                        <input
                          type="number"
                          min={1}
                          max={200}
                          value={hiresSteps}
                          onChange={(e) => setHiresSteps(Number(e.target.value))}
                          className="rf-input w-full px-2 py-1"
                        />
                      </div>
                      <div>
                        <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                          Upscaler
                        </label>
                        <RfSelect
                          size="sm"
                          value={hiresUpscaler}
                          onChange={(val) => setHiresUpscaler(val)}
                          options={hiresChoices}
                          className="w-full"
                        />
                      </div>
                    </div>
                    <GuidanceFields
                      fields={guidanceFieldList}
                      group="hires"
                      values={guidanceValues}
                      onChange={setGuidanceValue}
                    />
                  </div>
                )}
              </div>

              {/* Guidance & Native Options */}
              <div className={`rf-panel rounded-xl p-3 space-y-2 ${isStill ? "" : "hidden"}`}>
                <button
                  onClick={() => setGuidanceOpen(!guidanceOpen)}
                  className="flex items-center justify-between w-full text-xs font-semibold text-[var(--rf-text-muted)] cursor-pointer"
                >
                  <span>{t("Native sampling & guidance")}</span>
                  {guidanceOpen ? (
                    <ChevronDown className="w-4 h-4" />
                  ) : (
                    <ChevronRight className="w-4 h-4" />
                  )}
                </button>
                {guidanceOpen && (
                  <div className="space-y-2.5 pt-2 border-t border-[var(--rf-border)] text-xs">
                    {usesCfg && (
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                            CFG guidance mode
                          </label>
                          <RfSelect
                            size="sm"
                            value={cfgGuidanceMode}
                            onChange={(val) => setCfgGuidanceMode(val)}
                            options={cfgModes}
                            className="w-full"
                          />
                        </div>
                        <div>
                          <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                            PAG scale
                          </label>
                          <input
                            type="number"
                            placeholder="Off"
                            step={0.5}
                            value={pagScale}
                            onChange={(e) => setPagScale(e.target.value)}
                            className="rf-input w-full px-2 py-1"
                          />
                        </div>
                      </div>
                    )}
                    <div className="grid grid-cols-2 gap-2">
                      <div>
                        <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                          Sampling shift
                        </label>
                        <input
                          type="number"
                          placeholder="Auto"
                          step={0.1}
                          value={samplingShift}
                          onChange={(e) => setSamplingShift(e.target.value)}
                          className="rf-input w-full px-2 py-1"
                        />
                      </div>
                      <div>
                        <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                          Resize mode
                        </label>
                        <RfSelect
                          size="sm"
                          value={imageResizeMode}
                          onChange={(val) => setImageResizeMode(val)}
                          options={[
                            { value: "preserve", label: "Preserve" },
                            { value: "pad", label: "Pad" },
                            { value: "crop", label: "Crop" },
                          ]}
                          className="w-full"
                        />
                      </div>
                    </div>
                    <div className="flex flex-wrap gap-3">
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={freeuV2}
                          onChange={(e) => setFreeuV2(e.target.checked)}
                        />
                        <span>FreeU v2</span>
                      </label>
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={diffDiffusion}
                          onChange={(e) => setDiffDiffusion(e.target.checked)}
                        />
                        <span>Differential diffusion</span>
                      </label>
                      <label className="flex items-center gap-1.5 cursor-pointer">
                        <input
                          type="checkbox"
                          checked={vaeTiled}
                          onChange={(e) => setVaeTiled(e.target.checked)}
                        />
                        <span>Tiled VAE</span>
                      </label>
                    </div>
                    {vaeTiled && (
                      <GuidanceFields
                        fields={guidanceFieldList}
                        group="vae"
                        values={guidanceValues}
                        onChange={setGuidanceValue}
                      />
                    )}
                    <GuidanceFields
                      fields={guidanceFieldList}
                      group="model"
                      values={guidanceValues}
                      onChange={setGuidanceValue}
                    />
                    {lcmSampler && (
                      <GuidanceFields
                        fields={guidanceFieldList}
                        group="lcm"
                        values={guidanceValues}
                        onChange={setGuidanceValue}
                      />
                    )}
                    {modelConfig?.is_layered && (
                      <LayeredPanel
                        layers={qwenLayerCount}
                        onLayers={setQwenLayerCount}
                        source={layerSource}
                        onSource={setLayerSource}
                      />
                    )}
                    {modelConfig?.is_sdxl && (
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                            SDXL Refiner
                          </label>
                          <RfSelect
                            size="sm"
                            value={refinerModel}
                            onChange={(val) => setRefinerModel(val)}
                            options={[
                              { value: "", label: "Off" },
                              ...(modelConfig.refiner_models || []).map((r) => ({
                                value: r,
                                label: r,
                              })),
                            ]}
                            className="w-full"
                          />
                        </div>
                        <div>
                          <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                            Switch at
                          </label>
                          <input
                            type="number"
                            min={0.1}
                            max={0.99}
                            step={0.05}
                            value={refinerSwitch}
                            onChange={(e) => setRefinerSwitch(Number(e.target.value))}
                            className="rf-input w-full px-2 py-1"
                          />
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>

              {/* More Options & Save Defaults */}
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <button
                  onClick={() => setMoreOpen(!moreOpen)}
                  className="flex items-center justify-between w-full text-xs font-semibold text-[var(--rf-text-muted)] cursor-pointer"
                >
                  <span>{t("More options")}</span>
                  {moreOpen ? (
                    <ChevronDown className="w-4 h-4" />
                  ) : (
                    <ChevronRight className="w-4 h-4" />
                  )}
                </button>
                {moreOpen && (
                  <div className="space-y-2.5 pt-2 border-t border-[var(--rf-border)] text-xs">
                    <label
                      className={`flex items-center gap-2 cursor-pointer ${takes("negative") ? "" : "hidden"}`}
                    >
                      <input
                        type="checkbox"
                        checked={autoNegative}
                        onChange={(e) => setAutoNegative(e.target.checked)}
                      />
                      <span>{t("Automatic negative prompt")}</span>
                    </label>
                    <div className={isStill ? "" : "hidden"}>
                      <label className="block text-[0.6875rem] text-[var(--rf-text-muted)] mb-1">
                        {t("Output format")}
                      </label>
                      <RfSelect
                        size="sm"
                        value={outputFormat}
                        onChange={(val) => {
                          setOutputFormat(val);
                          setOutputBitDepth("");
                          setOutputColorSpace("");
                        }}
                        options={Object.keys(outputFormats).map((kind) => ({
                          value: kind,
                          label: kind === "png" ? t("PNG (with metadata)") : kind.toUpperCase(),
                        }))}
                        className="w-full"
                      />
                    </div>
                    {outputFormatOptions && (
                      <div className="grid grid-cols-2 gap-2">
                        <div>
                          <label className="block text-[0.6875rem] text-[var(--rf-text-muted)] mb-1">
                            {t("Bit depth")}
                          </label>
                          <RfSelect
                            size="sm"
                            value={outputBitDepth || outputFormatOptions.bit_depths[0]}
                            onChange={(val) => setOutputBitDepth(val)}
                            options={outputFormatOptions.bit_depths}
                            className="w-full"
                          />
                        </div>
                        {outputFormatOptions.color_spaces.length > 1 && (
                          <div>
                            <label className="block text-[0.6875rem] text-[var(--rf-text-muted)] mb-1">
                              {t("Colour space")}
                            </label>
                            <RfSelect
                              size="sm"
                              value={outputColorSpace || outputFormatOptions.color_spaces[0]}
                              onChange={(val) => setOutputColorSpace(val)}
                              options={outputFormatOptions.color_spaces}
                              className="w-full"
                            />
                          </div>
                        )}
                        {outputFormat === "avif" && (
                          <div>
                            <label className="block text-[0.6875rem] text-[var(--rf-text-muted)] mb-1">
                              {t("AVIF quality (CRF)")}
                            </label>
                            <input
                              type="number"
                              min={1}
                              max={63}
                              value={outputCrf}
                              onChange={(e) => setOutputCrf(Number(e.target.value))}
                              className="rf-input w-full px-2 py-1"
                            />
                          </div>
                        )}
                      </div>
                    )}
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

          {shownTab === "models" && (
            <div className="space-y-3">
              <div className="flex gap-1 bg-[var(--rf-bg-input)] p-1 rounded-lg border border-[var(--rf-border)] text-xs">
                {(
                  [
                    ["loras", "LoRAs"],
                    ["embeddings", "Embeddings"],
                    ["components", "Components"],
                  ] as const
                ).map(([id, label]) => (
                  <button
                    key={id}
                    onClick={() => setModelsSubTab(id)}
                    className={`flex-1 py-1 rounded font-medium cursor-pointer ${
                      modelsSubTab === id
                        ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]"
                        : "text-[var(--rf-text-muted)]"
                    }`}
                  >
                    {t(label)}
                  </button>
                ))}
              </div>

              {modelsSubTab === "loras" && (
                <>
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
                      <div className="flex items-center gap-2 text-[0.6875rem]">
                        <input
                          type="range"
                          min={-2}
                          max={2}
                          step={0.05}
                          value={lora.strength}
                          onChange={(e) => {
                            const val = Number(e.target.value);
                            setSelectedLoras((prev) =>
                              prev.map((item, i) =>
                                i === idx ? { ...item, strength: val } : item,
                              ),
                            );
                          }}
                          className="flex-1"
                        />
                        <span className="w-10 text-right font-mono">
                          {lora.strength.toFixed(2)}
                        </span>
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
                </>
              )}

              {modelsSubTab === "embeddings" && (
                <div className="space-y-2">
                  <div className="relative">
                    <Search className="w-3.5 h-3.5 absolute left-2.5 top-2 text-[var(--rf-text-dim)]" />
                    <input
                      type="text"
                      value={embeddingSearch}
                      onChange={(e) => setEmbeddingSearch(e.target.value)}
                      placeholder={t("Search embeddings...")}
                      className="rf-input w-full pl-8 pr-2.5 py-1.5 text-xs"
                    />
                  </div>
                  <div className="space-y-1.5 max-h-96 overflow-y-auto">
                    {filteredEmbeddings.length === 0 && (
                      <div className="text-xs text-[var(--rf-text-dim)]">
                        {t("No embeddings installed")}
                      </div>
                    )}
                    {filteredEmbeddings.map((name) => {
                      const choice = embeddingTargets[name] ?? "auto";
                      const effectiveTarget = resolveEmbeddingTarget(name, choice);
                      const sessionEntry = sessionEmbeddings[name];
                      return (
                        <div
                          key={name}
                          className="rf-panel rounded-lg px-2.5 py-2 space-y-1.5 text-xs"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="truncate font-medium" title={name}>
                              {name}
                            </span>
                            {sessionEntry && (
                              <span className="px-1.5 py-0.5 rounded bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] text-[0.625rem] shrink-0">
                                {sessionEntry.target === "negative" ? t("Negative") : t("Positive")}
                              </span>
                            )}
                          </div>
                          <div className="flex items-center gap-1.5">
                            <RfSelect
                              size="sm"
                              value={choice}
                              onChange={(val) =>
                                setEmbeddingTargets((cur) => ({
                                  ...cur,
                                  [name]: val as EmbeddingTargetChoice,
                                }))
                              }
                              options={[
                                { value: "auto", label: t("Automatic") },
                                { value: "positive", label: t("Positive") },
                                { value: "negative", label: t("Negative") },
                              ]}
                              className="flex-1"
                            />
                            <button
                              type="button"
                              onClick={() => activateEmbedding(name)}
                              title={
                                effectiveTarget === "negative"
                                  ? t("Add to negative prompt")
                                  : t("Add to positive prompt")
                              }
                              className="rf-btn-secondary px-2 py-1 text-[0.6875rem] cursor-pointer shrink-0"
                            >
                              {t("Activate")}
                            </button>
                            {sessionEntry && (
                              <button
                                type="button"
                                onClick={() => removeEmbedding(name)}
                                className="rf-btn-secondary px-2 py-1 text-[0.6875rem] cursor-pointer shrink-0"
                              >
                                {t("Remove")}
                              </button>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              {modelsSubTab === "components" && (
                <div className="rf-panel rounded-xl p-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold flex items-center gap-1.5">
                      <Layers className="w-3.5 h-3.5" />
                      {t("Checkpoint components")}
                    </span>
                    {checkpoint && (
                      <button
                        onClick={async () => {
                          await apiFetch(
                            `/api/v1/models/checkpoints/${encodeURIComponent(checkpoint)}/components/download`,
                            { method: "POST" },
                          );
                          pushToast("info", t("Queued missing component downloads."));
                        }}
                        className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline cursor-pointer"
                      >
                        {t("Download missing")}
                      </button>
                    )}
                  </div>
                  {(modelConfig?.components?.rows || []).length === 0 ? (
                    <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {t("All components embedded or unavailable offline.")}
                    </div>
                  ) : (
                    (modelConfig?.components?.rows || []).map((row, idx) => (
                      <div key={idx} className="flex justify-between gap-2 text-[0.6875rem]">
                        <span className="truncate">{String(row.label || row.key)}</span>
                        <span className="text-[var(--rf-text-muted)] shrink-0">
                          {String(row.status)}
                        </span>
                      </div>
                    ))
                  )}
                </div>
              )}

              {modelsSubTab === "components" && modelConfig?.supports_yaml_recipe && (
                <div className="rf-panel rounded-xl p-3 space-y-2 text-xs">
                  <div className="font-semibold text-[var(--rf-text-muted)]">
                    {t("Local YAML checkpoint recipe")}
                  </div>
                  <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t(
                      "Optional local .yaml file overriding prediction type or CLIP layer for SDXL checkpoints.",
                    )}
                  </p>
                  <div className="flex items-center gap-1.5">
                    <input
                      type="text"
                      value={modelRecipePath}
                      onChange={(e) => setModelRecipePath(e.target.value)}
                      placeholder="/path/to/checkpoint.yaml"
                      className="rf-input flex-1 min-w-0 px-2.5 py-1.5 text-xs"
                    />
                    <button
                      type="button"
                      onClick={async () => {
                        const chosen = await pickFile(
                          [{ name: "YAML", extensions: ["yaml", "yml"] }],
                          modelRecipePath || undefined,
                        );
                        if (chosen) setModelRecipePath(chosen);
                      }}
                      className="rf-btn-secondary px-2.5 py-1.5 text-xs cursor-pointer shrink-0"
                    >
                      {t("Browse")}
                    </button>
                    {modelRecipePath.trim() && (
                      <button
                        type="button"
                        onClick={() => {
                          setModelRecipePath("");
                          setClipLayerSource("request");
                        }}
                        className="rf-btn-secondary px-2 py-1.5 text-xs cursor-pointer shrink-0"
                        title={t("Clear")}
                      >
                        <X className="w-3.5 h-3.5" />
                      </button>
                    )}
                  </div>
                  {modelRecipePath.trim() && (
                    <div className="space-y-1">
                      <label className="block text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {t("CLIP layer source")}
                      </label>
                      <RfSelect
                        size="sm"
                        value={clipLayerSource}
                        onChange={(val) => setClipLayerSource(val as "request" | "recipe")}
                        options={[
                          { value: "request", label: t("Use request Clip Skip") },
                          { value: "recipe", label: t("Use recipe layer_idx") },
                        ]}
                        className="w-full"
                      />
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {shownTab === "powerups" && (
            <div className="space-y-3 text-xs">
              {/* Multi-image References */}
              <div className="rf-panel rounded-xl p-3 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[var(--rf-text-muted)]">
                    {t("Reference images")} ({referenceImages.length})
                  </span>
                  {referenceImages.length > 0 && (
                    <button
                      onClick={() => setReferenceImages([])}
                      className="text-[0.6875rem] text-[var(--rf-danger)] hover:underline cursor-pointer"
                    >
                      {t("Clear")}
                    </button>
                  )}
                </div>
                <label className="rf-btn-secondary w-full py-1.5 flex items-center justify-center gap-1.5 cursor-pointer">
                  <ImagePlus className="w-3.5 h-3.5" />
                  <span>{t("Add reference image")}</span>
                  <input
                    type="file"
                    accept="image/*"
                    multiple
                    className="hidden"
                    onChange={async (e) => {
                      const files = Array.from(e.target.files || []);
                      for (const file of files) {
                        const up = await uploadMedia(file);
                        setReferenceImages((prev) => [
                          ...prev,
                          { path: up.path, url: mediaUrl(up.url) },
                        ]);
                      }
                    }}
                  />
                </label>
                {referenceImages.length > 0 && (
                  <div className="flex flex-wrap gap-2">
                    {referenceImages.map((ref, idx) => (
                      <div key={ref.path} className="relative w-16 h-16">
                        <img
                          src={ref.url}
                          alt={`Ref ${idx + 1}`}
                          className="w-full h-full object-cover rounded border border-[var(--rf-border)]"
                        />
                        <button
                          onClick={() =>
                            setReferenceImages((prev) => prev.filter((_, i) => i !== idx))
                          }
                          className="absolute -top-1 -right-1 w-4 h-4 rounded-full bg-[var(--rf-danger)] text-white flex items-center justify-center text-[0.625rem] cursor-pointer"
                        >
                          ×
                        </button>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Img2Img & ControlNet */}
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-[var(--rf-text-muted)]">
                    {t("Image to image & ControlNet")}
                  </span>
                  {img2imgPath && (
                    <button
                      onClick={() => {
                        setImg2imgPath(null);
                        setImg2imgUrl(null);
                      }}
                      className="text-[0.6875rem] text-[var(--rf-danger)] hover:underline cursor-pointer"
                    >
                      {t("Clear")}
                    </button>
                  )}
                </div>
                <label className="rf-btn-secondary w-full py-1.5 flex items-center justify-center gap-1.5 cursor-pointer">
                  <Upload className="w-3.5 h-3.5" />
                  <span>{t("Upload input image")}</span>
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      const uploaded = await uploadMedia(file);
                      setImg2imgPath(uploaded.path);
                      setImg2imgUrl(mediaUrl(uploaded.url));
                    }}
                  />
                </label>
                {img2imgUrl && (
                  <img
                    src={img2imgUrl}
                    alt="Img2Img"
                    className="w-full h-32 object-contain rounded-lg bg-[var(--rf-bg-input)]"
                  />
                )}
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                      Tool preset
                    </label>
                    <RfSelect
                      size="sm"
                      value={cnSelection}
                      onChange={(val) => setCnSelection(val)}
                      options={[
                        { value: "None", label: "None" },
                        ...(modelConfig?.controlnet_presets || bootstrap?.controlnet_presets || [])
                          .filter((p) => p !== "None")
                          .map((p) => ({ value: p, label: p })),
                      ]}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                      Control recipe
                    </label>
                    <RfSelect
                      size="sm"
                      value={controlRecipe}
                      onChange={(val) => setControlRecipe(val)}
                      options={[
                        { value: "ordinary", label: "Ordinary" },
                        ...(modelConfig?.control_recipes || [])
                          .filter((r) => r !== "ordinary")
                          .map((r) => ({ value: r, label: r })),
                      ]}
                      className="w-full"
                    />
                  </div>
                </div>
                {(modelConfig?.controlnet_models || []).length > 0 && (
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                      ControlNet model
                    </label>
                    <RfSelect
                      size="sm"
                      value={cnModel}
                      onChange={(val) => setCnModel(val)}
                      options={[
                        { value: "", label: "Auto" },
                        ...(modelConfig?.controlnet_models || []).map((m) => ({
                          value: m,
                          label: m,
                        })),
                      ]}
                      className="w-full"
                    />
                  </div>
                )}
                <ControlOptions
                  config={modelConfig}
                  type={cnType}
                  recipe={controlRecipe}
                  value={controlOpts}
                  onChange={setControlOpts}
                />
                <div className="flex items-center gap-2">
                  <span className="text-[var(--rf-text-muted)]">{t("Strength")}</span>
                  <input
                    type="range"
                    min={0.05}
                    max={2}
                    step={0.05}
                    value={cnSelection === "None" ? img2imgStrength : cnStrength}
                    onChange={(e) => {
                      const v = Number(e.target.value);
                      setImg2imgStrength(v);
                      setCnStrength(v);
                    }}
                    className="flex-1"
                  />
                  <span className="w-10 text-right font-mono">
                    {(cnSelection === "None" ? img2imgStrength : cnStrength).toFixed(2)}
                  </span>
                </div>
                {cnSelection !== "None" && (
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                        Start ({cnStart})
                      </label>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={cnStart}
                        onChange={(e) => setCnStart(Number(e.target.value))}
                        className="w-full"
                      />
                    </div>
                    <div>
                      <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block mb-1">
                        Stop ({cnStop})
                      </label>
                      <input
                        type="range"
                        min={0}
                        max={1}
                        step={0.05}
                        value={cnStop}
                        onChange={(e) => setCnStop(Number(e.target.value))}
                        className="w-full"
                      />
                    </div>
                  </div>
                )}
              </div>

              {/* Reference Adapter */}
              {(modelConfig?.reference_adapter?.modes?.length || 0) > 1 && (
                <div className="rf-panel rounded-xl p-3 space-y-2">
                  <div className="font-semibold text-[var(--rf-text-muted)]">
                    {t("Reference adapter")}
                  </div>
                  <RfSelect
                    size="sm"
                    value={refAdapterMode}
                    onChange={(val) => {
                      setRefAdapterMode(val);
                      setRefAdapterModel("");
                      setRefAdapterVision("");
                    }}
                    options={modelConfig!.reference_adapter!.modes}
                    className="w-full"
                  />
                  {refAdapterMode !== "none" && (
                    <>
                      <div className="flex items-center gap-1.5">
                        <label className="rf-btn-secondary flex-1 py-1.5 flex items-center justify-center gap-1.5 cursor-pointer">
                          <Upload className="w-3.5 h-3.5" />
                          <span>{t("Adapter reference image")}</span>
                          <input
                            type="file"
                            accept="image/*"
                            className="hidden"
                            onChange={async (e) => {
                              const f = e.target.files?.[0];
                              if (!f) return;
                              const up = await uploadMedia(f);
                              setRefAdapterImg({ path: up.path, url: mediaUrl(up.url) });
                            }}
                          />
                        </label>
                        {refAdapterImg && (
                          <button
                            type="button"
                            onClick={() => setRefAdapterImg(null)}
                            className="rf-btn-secondary px-2 py-1.5 text-xs cursor-pointer"
                            title={t("Clear")}
                          >
                            <X className="w-3.5 h-3.5" />
                          </button>
                        )}
                      </div>
                      {refAdapterImg && (
                        <img
                          src={refAdapterImg.url}
                          alt="Adapter ref"
                          className="w-full h-24 object-contain rounded bg-[var(--rf-bg-input)]"
                        />
                      )}
                      <RfSelect
                        size="sm"
                        value={refAdapterModel}
                        onChange={(val) => setRefAdapterModel(val)}
                        options={[
                          { value: "", label: t("Select adapter model...") },
                          ...(modelConfig!.reference_adapter!.models[refAdapterMode] || []).map(
                            (m) => ({ value: m, label: m }),
                          ),
                        ]}
                        className="w-full"
                      />
                      {refAdapterMode === "photomaker" ? (
                        <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                          {t(
                            "PhotoMaker uses its native identity encoding. Include photomaker in your prompt.",
                          )}
                        </p>
                      ) : (
                        <>
                          <RfSelect
                            size="sm"
                            value={refAdapterVision}
                            onChange={(val) => setRefAdapterVision(val)}
                            options={[
                              { value: "", label: t("Select vision encoder...") },
                              ...(
                                modelConfig!.reference_adapter!.visions[refAdapterMode] || []
                              ).map((v) => ({ value: v, label: v })),
                            ]}
                            className="w-full"
                          />
                          <div className="flex items-center gap-2">
                            <span className="text-[var(--rf-text-muted)]">{t("Strength")}</span>
                            <input
                              type="range"
                              min={0}
                              max={4}
                              step={0.05}
                              value={refAdapterStrength}
                              onChange={(e) => setRefAdapterStrength(Number(e.target.value))}
                              className="flex-1"
                            />
                            <span className="w-10 text-right font-mono">
                              {refAdapterStrength.toFixed(2)}
                            </span>
                          </div>
                        </>
                      )}
                    </>
                  )}
                </div>
              )}

              {/* Scheduled LoRA */}
              {modelConfig?.lora_hooks?.model !== false && (
                <ScheduledLoraPanel
                  value={schedLora}
                  onChange={setSchedLora}
                  caps={modelConfig?.lora_hooks}
                  fallbackLoras={bootstrap?.loras || []}
                  fallbackCheckpoints={(bootstrap?.checkpoints || []).map((c) => c.value)}
                  t={t}
                />
              )}

              {/* Hypernetwork */}
              {modelConfig?.family_flags?.supports_gligen_hypernetwork &&
                (modelConfig.hypernetwork_models || []).length > 0 && (
                  <div className="rf-panel rounded-xl p-3 space-y-2">
                    <div className="font-semibold text-[var(--rf-text-muted)]">
                      {t("Hypernetwork")}
                    </div>
                    <RfSelect
                      size="sm"
                      value={hypernetworkModel}
                      onChange={(val) => setHypernetworkModel(val)}
                      options={[
                        { value: "", label: "Off" },
                        ...(modelConfig.hypernetwork_models || []).map((h) => ({
                          value: h,
                          label: h,
                        })),
                      ]}
                      className="w-full"
                    />
                    {hypernetworkModel && (
                      <div className="flex items-center gap-2">
                        <span className="text-[var(--rf-text-muted)]">Strength</span>
                        <input
                          type="range"
                          min={-2}
                          max={2}
                          step={0.05}
                          value={hypernetworkStrength}
                          onChange={(e) => setHypernetworkStrength(Number(e.target.value))}
                          className="flex-1"
                        />
                        <span className="w-10 text-right font-mono">
                          {hypernetworkStrength.toFixed(2)}
                        </span>
                      </div>
                    )}
                  </div>
                )}

              {/* GLIGEN Layout */}
              {modelConfig?.family_flags?.supports_gligen_hypernetwork &&
                (modelConfig.gligen_models || []).length > 0 && (
                  <div className="rf-panel rounded-xl p-3 space-y-2">
                    <div className="font-semibold text-[var(--rf-text-muted)]">
                      {t("GLIGEN Grounded Layout")}
                    </div>
                    <RfSelect
                      size="sm"
                      value={gligenModel}
                      onChange={(val) => setGligenModel(val)}
                      options={[
                        { value: "", label: "Off" },
                        ...(modelConfig.gligen_models || []).map((g) => ({
                          value: g,
                          label: g,
                        })),
                      ]}
                      className="w-full"
                    />
                    {gligenModel && (
                      <div className="space-y-2">
                        {gligenBoxes.map((box, idx) => (
                          <div
                            key={idx}
                            className="p-2 rounded bg-[var(--rf-bg-input)] border border-[var(--rf-border)] space-y-1.5"
                          >
                            <div className="flex gap-1">
                              <input
                                type="text"
                                value={box.text}
                                placeholder="Subject phrase"
                                onChange={(e) =>
                                  setGligenBoxes((prev) =>
                                    prev.map((b, i) =>
                                      i === idx ? { ...b, text: e.target.value } : b,
                                    ),
                                  )
                                }
                                className="rf-input flex-1 px-2 py-1 text-[0.6875rem]"
                              />
                              <button
                                type="button"
                                onClick={() =>
                                  setGligenBoxes((prev) => prev.filter((_, i) => i !== idx))
                                }
                                className="p-1 text-[var(--rf-danger)] cursor-pointer"
                              >
                                <X className="w-3 h-3" />
                              </button>
                            </div>
                            <div className="grid grid-cols-4 gap-1 text-[0.625rem]">
                              {(["x", "y", "width", "height"] as const).map((dim) => (
                                <input
                                  key={dim}
                                  type="number"
                                  value={box[dim]}
                                  min={0}
                                  max={2048}
                                  step={16}
                                  onChange={(e) =>
                                    setGligenBoxes((prev) =>
                                      prev.map((b, i) =>
                                        i === idx ? { ...b, [dim]: Number(e.target.value) } : b,
                                      ),
                                    )
                                  }
                                  className="rf-input px-1.5 py-0.5"
                                  title={dim}
                                />
                              ))}
                            </div>
                          </div>
                        ))}
                        <button
                          type="button"
                          onClick={() =>
                            setGligenBoxes((prev) => [
                              ...prev,
                              { text: "", x: 128, y: 128, width: 384, height: 384 },
                            ])
                          }
                          className="rf-btn-secondary w-full py-1 text-[0.6875rem] cursor-pointer"
                        >
                          {t("+ Add bounding box")}
                        </button>
                      </div>
                    )}
                  </div>
                )}
            </div>
          )}

          {shownTab === "prompt" && (
            <div className="space-y-3">
              <ObpOptionsLoader
                loaded={!!obpOptions}
                onLoad={(opts) => {
                  setObpOptions(opts);
                  if (opts.presets?.length) setObpPresets(opts.presets);
                }}
              />
              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
                  {t("One Button Prompt")}
                </div>
                <RfSelect
                  size="sm"
                  value={obpPreset}
                  onChange={(val) => {
                    setObpPreset(val);
                    setObpOverrides({});
                  }}
                  options={obpPresets}
                  className="w-full"
                />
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
                    onChange={(e) => {
                      setObpInsanity(Number(e.target.value));
                      setObpOverrides((prev) => ({
                        ...prev,
                        insanity_level: Number(e.target.value),
                      }));
                    }}
                    className="flex-1"
                  />
                  <span className="w-6 text-right font-mono">{obpInsanity}</span>
                </div>
                {obpOptions && (
                  <div className="space-y-2">
                    <button
                      type="button"
                      onClick={() => setObpMoreOpen((open) => !open)}
                      className="flex items-center gap-1 text-[0.6875rem] text-[var(--rf-text-muted)] cursor-pointer"
                    >
                      {obpMoreOpen ? (
                        <ChevronDown className="w-3 h-3" />
                      ) : (
                        <ChevronRight className="w-3 h-3" />
                      )}
                      {t("One Button Prompt options")}
                    </button>
                    {obpMoreOpen && (
                      <ObpOptionsForm
                        options={obpOptions}
                        presetValues={obpOptions.preset_values[obpPreset] || {}}
                        overrides={obpOverrides}
                        onChange={(field, val) =>
                          setObpOverrides((prev) => ({ ...prev, [field]: val }))
                        }
                        t={t}
                      />
                    )}
                  </div>
                )}
                <button
                  disabled={promptToolBusy}
                  onClick={async () => {
                    setPromptToolBusy(true);
                    try {
                      const res = await apiFetch<{ prompt: string }>(
                        "/api/v1/prompting/one-button",
                        {
                          method: "POST",
                          body: JSON.stringify({
                            preset: obpPreset,
                            subject: obpSubject,
                            checkpoint,
                            ...obpOverrides,
                          }),
                        },
                      );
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

              <EvolvePanel prompt={prompt} checkpoint={checkpoint} onPrompt={setPrompt} />

              {modelConfig?.family === "QwenImage21" && (
                <QwenRewritePanel prompt={prompt} onPrompt={setPrompt} />
              )}

              <div className="rf-panel rounded-xl p-3 space-y-2.5">
                <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
                  {t("Rewrite with chat model")}
                </div>
                {rewritePresets.length > 0 && (
                  <RfSelect
                    size="sm"
                    value={rewritePreset}
                    onChange={(val) => setRewritePreset(val)}
                    options={rewritePresets.map((rp) => ({ value: rp.name, label: rp.name }))}
                    className="w-full"
                  />
                )}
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
                  <div className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-2 text-[0.6875rem] space-y-1.5">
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

              {/* Image to Prompt Captioning */}
              <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
                <div className="font-semibold text-[var(--rf-text-muted)]">
                  {t("Image to prompt")}
                </div>
                <RfSelect
                  size="sm"
                  value={captionStyle}
                  onChange={(val) => setCaptionStyle(val)}
                  options={["Descriptive", "Tags", "Anime"]}
                  className="w-full"
                />
                <label className="rf-btn-secondary w-full py-1.5 flex items-center justify-center gap-1.5 cursor-pointer">
                  <Upload className="w-3.5 h-3.5" />
                  <span>{t("Caption uploaded image")}</span>
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      setPromptToolBusy(true);
                      try {
                        const up = await uploadMedia(file);
                        const res = await apiFetch<{ caption: string }>(
                          "/api/v1/prompting/caption",
                          {
                            method: "POST",
                            body: JSON.stringify({
                              image_path: up.path,
                              style: captionStyle,
                            }),
                          },
                        );
                        setCaptionResult(res.caption);
                      } catch (err) {
                        pushToast("error", err instanceof Error ? err.message : "Caption failed");
                      } finally {
                        setPromptToolBusy(false);
                      }
                    }}
                  />
                </label>
                {captionResult && (
                  <div className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-2 text-[0.6875rem] space-y-1.5">
                    <div>{captionResult}</div>
                    <button
                      onClick={() => setPrompt(captionResult)}
                      className="text-[var(--rf-accent)] hover:underline cursor-pointer"
                    >
                      {t("Apply to prompt")}
                    </button>
                  </div>
                )}
              </div>

              {/* Wildcards Quick Insert */}
              <div className="rf-panel rounded-xl p-3 space-y-2 text-xs">
                <div className="font-semibold text-[var(--rf-text-muted)]">{t("Wildcards")}</div>
                {wildcards.length === 0 ? (
                  <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("No wildcard files found in wildcards folder.")}
                  </div>
                ) : (
                  <div className="flex flex-wrap gap-1.5 max-h-36 overflow-y-auto">
                    {wildcards.map((wc) => {
                      const clean =
                        wc
                          .split(/[\\/]/)
                          .pop()
                          ?.replace(/\.txt$/i, "") || wc;
                      const token = `__${clean}__`;
                      return (
                        <button
                          key={wc}
                          type="button"
                          onClick={() => setPrompt((p) => (p ? `${p} ${token}` : token))}
                          className="rf-btn-secondary px-2 py-1 text-[0.6875rem] font-mono cursor-pointer"
                          title={`Insert ${token}`}
                        >
                          {token}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            </div>
          )}

          {shownTab === "details" && (
            <div className="space-y-3 text-xs">
              <div className="rf-panel rounded-xl p-3 space-y-1.5">
                <div className="font-semibold text-[var(--rf-text-muted)]">{t("Runtime")}</div>
                <div>Version: {bootstrap?.health?.version}</div>
                <div>ComfyUI: {bootstrap?.health?.comfy_revision?.slice(0, 10)}</div>
                <div>Platform: {bootstrap?.health?.torch_platform}</div>
              </div>
              {lastMeta && (
                <div className="rf-panel rounded-xl p-3 space-y-1.5">
                  <div className="font-semibold text-[var(--rf-text-muted)]">
                    {t("Last Image Metadata")}
                  </div>
                  <pre className="text-[0.6875rem] whitespace-pre-wrap break-all text-[var(--rf-text-muted)]">
                    {JSON.stringify(lastMeta, null, 2)}
                  </pre>
                </div>
              )}
              {changelogText && (
                <div className="rf-panel rounded-xl p-3 space-y-1.5">
                  <div className="font-semibold text-[var(--rf-text-muted)]">{t("Changelog")}</div>
                  <pre className="text-[0.6875rem] max-h-64 overflow-y-auto whitespace-pre-wrap break-words text-[var(--rf-text-muted)] font-sans leading-relaxed">
                    {changelogText}
                  </pre>
                </div>
              )}
            </div>
          )}
        </div>
      </aside>

      {lightboxUrl && (
        <div
          onClick={() => setLightboxUrl(null)}
          className="fixed inset-0 z-50 bg-black/90 flex items-center justify-center p-6 cursor-zoom-out"
        >
          <img
            src={lightboxUrl}
            alt="Full preview"
            className="max-h-full max-w-full object-contain"
          />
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
          {opt.info && <div className="text-[0.625rem] text-[var(--rf-text-dim)]">{opt.info}</div>}
        </div>
      </label>
    );
  }
  if (opt.kind === "COMBO") {
    return (
      <div className="space-y-1 text-xs">
        <label className="block text-[var(--rf-text-muted)]">{opt.label}</label>
        <RfSelect
          size="sm"
          value={String(value ?? "")}
          onChange={(val) => onChange(val)}
          options={opt.choices}
          className="w-full"
        />
        {opt.info && <div className="text-[0.625rem] text-[var(--rf-text-dim)]">{opt.info}</div>}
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
        {opt.info && <div className="text-[0.625rem] text-[var(--rf-text-dim)]">{opt.info}</div>}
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
      {opt.info && <div className="text-[0.625rem] text-[var(--rf-text-dim)]">{opt.info}</div>}
    </div>
  );
};

type ObpOptions = {
  subjects: string[];
  subtypes_object: string[];
  subtypes_humanoid: string[];
  subtypes_concept: string[];
  artists: string[];
  image_types: string[];
  genders: string[];
  prompt_enhancements: string[];
  formats: Array<{ label: string; value: string }>;
  presets: string[];
  preset_values: Record<string, Record<string, unknown>>;
};

/** Loads the One Button lists once, when the Prompt tools tab is first shown. */
const ObpOptionsLoader: React.FC<{ loaded: boolean; onLoad: (opts: ObpOptions) => void }> = ({
  loaded,
  onLoad,
}) => {
  useEffect(() => {
    if (loaded) return;
    apiFetch<ObpOptions>("/api/v1/prompting/one-button/options")
      .then(onLoad)
      .catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [loaded]);
  return null;
};

/** One Button's own options: each field shows the preset's value until changed. */
const ObpOptionsForm: React.FC<{
  options: ObpOptions;
  presetValues: Record<string, unknown>;
  overrides: Record<string, unknown>;
  onChange: (field: string, value: unknown) => void;
  t: (text: string) => string;
}> = ({ options, presetValues, overrides, onChange, t }) => {
  const current = (field: string, presetKey: string, fallback: unknown) =>
    overrides[field] ?? presetValues[presetKey] ?? fallback;
  const selects: Array<[string, string, string, string[]]> = [
    ["subject_type", "subject", "Subject Types", options.subjects],
    ["subtype_object", "chosensubjectsubtypeobject", "Type of object", options.subtypes_object],
    [
      "subtype_humanoid",
      "chosensubjectsubtypehumanoid",
      "Type of humanoids",
      options.subtypes_humanoid,
    ],
    ["subtype_concept", "chosensubjectsubtypeconcept", "Type of concept", options.subtypes_concept],
    ["gender", "chosengender", "gender", options.genders],
    ["artist", "artist", "Artists", options.artists],
    ["image_type", "imagetype", "type of image", options.image_types],
    ["prompt_enhance", "-", "Prompt enhancement", options.prompt_enhancements],
  ];
  const texts: Array<[string, string, string]> = [
    ["given_subject", "givensubject", "Overwrite subject: "],
    ["given_outfit", "givenoutfit", "Overwrite outfit: "],
    ["given_type_of_image", "giventypeofimage", "Overwrite type of image: "],
    ["prefix", "prefixprompt", "Place this in front of generated prompt (prefix)"],
    ["suffix", "suffixprompt", "Place this at back of generated prompt (suffix)"],
    [
      "antistring",
      "antistring",
      "Filter out following properties (comma seperated). Example film grain, purple, cat ",
    ],
  ];
  return (
    <div className="space-y-2 text-xs">
      <label className="block space-y-1">
        <span className="text-[var(--rf-text-muted)]">{t("Prompt format")}</span>
        <RfSelect
          size="sm"
          value={String(overrides.model_type ?? options.formats[0]?.value ?? "")}
          onChange={(val) => onChange("model_type", val)}
          options={options.formats.map((f) => ({ value: f.value, label: t(f.label) }))}
          className="w-full"
        />
      </label>
      {selects.map(([field, key, label, choices]) => (
        <label key={field} className="block space-y-1">
          <span className="text-[var(--rf-text-muted)]">{t(label)}</span>
          <RfSelect
            size="sm"
            value={String(current(field, key, choices[0] ?? ""))}
            onChange={(val) => onChange(field, val)}
            options={choices}
            className="w-full"
          />
        </label>
      ))}
      <label className="block space-y-1">
        <span className="text-[var(--rf-text-muted)]">
          {t("One in X chance to use special image type mode")}
        </span>
        <input
          type="number"
          min={1}
          max={100}
          value={Number(current("image_mode_chance", "imagemodechance", 20))}
          onChange={(e) => onChange("image_mode_chance", Number(e.target.value))}
          className="rf-input w-full px-2.5 py-1.5 text-xs"
        />
      </label>
      <label className="flex items-center gap-2">
        <input
          type="checkbox"
          checked={Boolean(current("smart_subject", "smartsubject", true))}
          onChange={(e) => onChange("smart_subject", e.target.checked)}
        />
        <span>{t("Smart subject")}</span>
      </label>
      {texts.map(([field, key, label]) => (
        <label key={field} className="block space-y-1">
          <span className="text-[var(--rf-text-muted)]">{t(label)}</span>
          <input
            type="text"
            value={String(current(field, key, ""))}
            onChange={(e) => onChange(field, e.target.value)}
            className="rf-input w-full px-2.5 py-1.5 text-xs"
          />
        </label>
      ))}
    </div>
  );
};
