import React, { useCallback, useEffect, useEffectEvent, useRef, useState } from "react";
import {
  Scan,
  Square,
  Undo2,
  Redo2,
  Upload,
  Sparkles,
  Play,
  BarChart3,
  SkipForward,
  XCircle,
  Loader2,
  FolderOpen,
  Save,
  Send,
  X,
  Download,
  Plus,
  Music,
  Box,
  Film,
} from "lucide-react";
import { maskFromImage } from "@/lib/maskFromImage";
import { apiFetch, mediaUrl, uploadMedia } from "@/api/client";
import { cancelJob } from "@/lib/stopJob";
import { backendWs } from "@/api/ws";
import { ToolColor, ToolField, ToolNumber } from "@/components/editor/ToolField";
import { MediaEditor, type MediaKind, type MediaSource } from "@/components/editor/MediaEditor";
import type { EditorCapabilities, EditorSnapshot, GalleryItem } from "@/api/types";
import {
  EditorCanvas,
  type CanvasMode,
  type SegmentBox,
  type SegmentPoint,
} from "@/components/editor/EditorCanvas";
import { RfSelect } from "@/components/RfSelect";
import { EditTasks } from "@/components/editor/EditTasks";
import {
  activeTask,
  betterPainted,
  spaceMargins,
  EXAMPLE_WORDS,
  takesExample,
  taskProblem,
  taskPrompt,
  type EditTask,
  type SpaceAmount,
  type SpaceSide,
} from "@/lib/editTasks";
import { TOOL_CHOICES, namedChoices } from "@/lib/editorTools";
import { ToolModelSelect } from "@/components/editor/ToolModelSelect";
import { downloadLabel } from "@/lib/toolDownloads";
import { useI18n } from "@/i18n/useI18n";
import { editorModels, filterCheckpointsForWorkspace } from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";
import { editOutcome } from "@/lib/editOutcome";
import { readEditorDraft, saveEditorDraft } from "@/lib/editorDraft";
import { sendImageTo, useHandoffTargets } from "@/lib/handoff";
import { WorkflowPanel, type WorkflowChoice } from "@/components/editor/WorkflowPanel";
import {
  CurvesEditor,
  type CurveInterpolation,
  type CurvesState,
} from "@/components/editor/CurvesEditor";

const createDefaultCurves = (): CurvesState => ({
  curve_master: [
    [0, 0],
    [1, 1],
  ],
  curve_red: [
    [0, 0],
    [1, 1],
  ],
  curve_green: [
    [0, 0],
    [1, 1],
  ],
  curve_blue: [
    [0, 0],
    [1, 1],
  ],
});

type EditorAction =
  | "edit"
  | "inpaint"
  | "outpaint"
  | "paint"
  | "upscale"
  | "rembg"
  | "detect"
  | "segment"
  | "wevisone-detect"
  | "wevisone-matte"
  | "restore-seedvr2"
  | "adjust-image"
  | "compose"
  | "generate-background"
  | "image-grid"
  | "image-transform"
  | "image-color"
  | "image-mask"
  | "template";

interface HistogramData {
  bins?: {
    rgb?: number[];
    luminance?: number[];
    red?: number[];
    green?: number[];
    blue?: number[];
  };
  source?: {
    width?: number;
    height?: number;
    working_mode?: string;
  };
}

const binsToPolyline = (bins: number[] | undefined, width = 280, height = 84): string => {
  if (!bins || bins.length === 0) return "";
  const maxVal = Math.max(1, ...bins);
  return bins
    .map((val, idx) => {
      const x = (idx / Math.max(1, bins.length - 1)) * width;
      const y = height - (val / maxVal) * (height - 6) - 2;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
};

// Files the media editor opens instead of the image editor, by suffix.
const MEDIA_SUFFIXES: Record<string, MediaKind> = Object.fromEntries([
  ...["mp4", "webm", "mov", "mkv", "avi", "gif"].map((s) => [s, "video" as const]),
  ...["flac", "mp3", "opus", "ogg", "wav", "m4a"].map((s) => [s, "audio" as const]),
  ...["glb", "gltf", "obj", "ply", "stl", "fbx", "spz", "splat", "ksplat"].map((s) => [
    s,
    "3d" as const,
  ]),
]);
const mediaKindOf = (path: string): MediaKind | null =>
  MEDIA_SUFFIXES[path.split("?")[0].split(".").pop()?.toLowerCase() || ""] ?? null;

const WORKFLOW_STEP_TO_ACTION: Record<string, EditorAction> = {
  rembg: "rembg",
  "generate-background": "generate-background",
  compose: "compose",
  edit: "edit",
  upscale: "upscale",
};

export const EditorPage: React.FC = () => {
  const { t } = useI18n();
  const bootstrap = useAppStore((s) => s.bootstrap);
  const pushToast = useAppStore((s) => s.pushToast);
  const pendingEditorPath = useAppStore((s) => s.pendingEditorPath);
  const clearPendingEditorPath = useAppStore((s) => s.clearPendingEditorPath);
  const replayInCreate = useAppStore((s) => s.replayInCreate);
  const handoffTargets = useHandoffTargets();

  const [capabilities, setCapabilities] = useState<EditorCapabilities | null>(null);
  // A video, audio clip or 3D model open in the media editor (null: the image editor).
  const [mediaSource, setMediaSource] = useState<MediaSource | null>(null);
  const [snapshot, setSnapshot] = useState<EditorSnapshot | null>(null);
  // The work from before a reload.
  const [kept] = useState(readEditorDraft);
  /** What the last run says about its result ("Nothing was found..."), kept by Run. */
  const [notice, setNotice] = useState("");
  // What a tool drew beside the picture (boxes, a depth map), which stays as it is.
  const [beside, setBeside] = useState<{ path: string; url: string } | null>(null);
  /** Another page's or program's job runs: this edit waits for it. */
  const waits = useAppStore((s) => {
    const jobs = Object.values(s.jobs);
    return (
      jobs.some((job) => job.status === "running" && job.origin !== "editor") ||
      (jobs.some((job) => job.origin === "editor" && job.status === "queued") &&
        !jobs.some((job) => job.origin === "editor" && job.status === "running"))
    );
  });
  /** This page's own run, to stop it. */
  const ownJob = useAppStore((s) =>
    Object.values(s.jobs).find(
      (job) => job.origin === "editor" && (job.status === "running" || job.status === "queued"),
    ),
  );
  // An edit run on this session from another tab (or window) shows here too.
  const sessionId = snapshot?.session_id;
  useEffect(() => {
    if (!sessionId) return;
    return backendWs.subscribe(({ type, payload }) => {
      if (type !== "editor.updated" || payload.session_id !== sessionId) return;
      const next = payload.snapshot as EditorSnapshot | undefined;
      if (next) setSnapshot(next);
    });
  }, [sessionId]);
  const [action, setAction] = useState<EditorAction>(
    (kept.action as EditorAction | undefined) ?? "inpaint",
  );
  const [taskId, setTaskId] = useState<string | null>(
    kept.task === undefined ? (kept.action ? null : "part") : kept.task,
  );
  const task = activeTask(taskId, action);
  const [taskTexts, setTaskTexts] = useState<Record<string, string>>({});
  const [spaceSides, setSpaceSides] = useState<SpaceSide[]>([]);
  const [spaceAmount, setSpaceAmount] = useState<SpaceAmount>("more");
  const [example, setExample] = useState<{ path: string; url: string } | null>(null);
  const [actionCategory, setActionCategory] = useState<
    "all" | "ai-edit" | "mask-cutout" | "restore-upscale" | "adjust-compose"
  >((kept.actionCategory as undefined) ?? "all");
  const [prompt, setPrompt] = useState(kept.prompt ?? "");
  const [negativePrompt, setNegativePrompt] = useState(kept.negativePrompt ?? "");
  const [checkpoint, setCheckpoint] = useState(kept.checkpoint ?? "");
  const [strength, setStrength] = useState(kept.strength ?? 0.55);

  // Inpaint & Edit options
  const [inpaintDenoise, setInpaintDenoise] = useState(kept.inpaintDenoise ?? 1.0);
  const [inpaintMaskGrow, setInpaintMaskGrow] = useState(kept.inpaintMaskGrow ?? 20);
  const [imageResizeMode, setImageResizeMode] = useState("preserve");
  const [workflowChoice, setWorkflowChoice] = useState<WorkflowChoice | null>(null);
  const [kreaStyleLora, setKreaStyleLora] = useState("krea2_style_reference.safetensors");
  const [kreaStyleStrength, setKreaStyleStrength] = useState(1);
  const [checkpointFamily, setCheckpointFamily] = useState("");
  /** The model follows an instruction (FLUX.2 Klein, MiniMax H3): it has no denoise; its
   * strength mixes the result with the original, and a painted area limits it. */
  const [byInstruction, setByInstruction] = useState(false);
  const exampleSent = byInstruction && takesExample(task) ? example : null;
  const [editStrength, setEditStrength] = useState<number | null>(kept.editStrength ?? null);
  const [keepRest, setKeepRest] = useState(kept.keepRest ?? true);
  // Model-specific edit options (Krea 2's style LoRA) need the model's family.
  useEffect(() => {
    if (!checkpoint) return;
    let cancelled = false;
    apiFetch<{ family: string; edits_by_instruction?: boolean }>(
      `/api/v1/generation/model-config?checkpoint=${encodeURIComponent(checkpoint)}`,
    )
      .then((cfg) => {
        if (cancelled) return;
        setCheckpointFamily(cfg.family);
        setByInstruction(Boolean(cfg.edits_by_instruction));
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [checkpoint]);
  const isKrea2 = checkpointFamily === "Krea2";

  // Upscale & SeedVR2 options
  const [upscaler, setUpscaler] = useState("");
  const [upscaleWidth, setUpscaleWidth] = useState(0);
  const [upscaleHeight, setUpscaleHeight] = useState(0);
  const [rembgModel, setRembgModel] = useState("");
  const [rembgForce, setRembgForce] = useState(false);
  const [visionModel, setVisionModel] = useState("");
  const [segmentModel, setSegmentModel] = useState("");
  const [wevisoneModel, setWevisoneModel] = useState("");
  const [wevisoneQuery, setWevisoneQuery] = useState("person");
  const [wevisoneMaxLength, setWevisoneMaxLength] = useState(4096);
  const [wevisoneOutput, setWevisoneOutput] = useState<"cutout" | "mask" | "overlay">("cutout");
  const [seedvr2Model, setSeedvr2Model] = useState("");
  const [seedvr2Seed, setSeedvr2Seed] = useState(0);

  // Depth Utility & per-mode options

  // Mask & Segment points
  const [maskData, setMaskData] = useState<string | null>(null);
  // A result used as the mask: the canvas starts with it, and the brush can change it.
  const [startMask, setStartMask] = useState<string | null>(null);
  const [segmentPoints, setSegmentPoints] = useState<SegmentPoint[]>([]);
  const [segmentOutput, setSegmentOutput] = useState<"cutout" | "mask">("cutout");
  const [segmentRefine, setSegmentRefine] = useState(2);
  // SAM prompts: points, boxes drawn on the image, or text categories (SAM 3).
  const [segmentBy, setSegmentBy] = useState<"points" | "boxes" | "text">("points");
  const [segmentBoxes, setSegmentBoxes] = useState<SegmentBox[]>([]);
  const [segmentText, setSegmentText] = useState("");
  const [segmentMaxInstances, setSegmentMaxInstances] = useState(16);
  const [segmentIndividual, setSegmentIndividual] = useState(false);
  const [detectClass, setDetectClass] = useState("all");
  const [visionThreshold, setVisionThreshold] = useState(0.5);
  const [detectMaxCount, setDetectMaxCount] = useState(100);

  // Outpaint margins
  const [outpaintTop, setOutpaintTop] = useState(kept.outpaint?.top ?? 0);
  const [outpaintBottom, setOutpaintBottom] = useState(kept.outpaint?.bottom ?? 0);
  const [outpaintLeft, setOutpaintLeft] = useState(kept.outpaint?.left ?? 128);
  const [outpaintRight, setOutpaintRight] = useState(kept.outpaint?.right ?? 128);
  const [outpaintFeather, setOutpaintFeather] = useState(kept.outpaint?.feather ?? 16);

  // Image Adjust / Shaders & Filters
  const [utilityType, setUtilityType] = useState("glsl-effect");
  const [shaderEffect, setShaderEffect] = useState("vibrance");
  const [shaderAmount, setShaderAmount] = useState(0.35);
  const [shaderLevels, setShaderLevels] = useState(6);
  const [shaderGamma, setShaderGamma] = useState(1.0);
  const [shaderBlack, setShaderBlack] = useState(0.0);
  const [shaderWhite, setShaderWhite] = useState(1.0);
  const [filterRadius, setFilterRadius] = useState(4);
  const [filterSigma, setFilterSigma] = useState(1.5);
  const [filterStrength, setFilterStrength] = useState(0.6);
  const [filterFactor, setFilterFactor] = useState(1.1);
  const [adjustMasked, setAdjustMasked] = useState(false);
  const [curves, setCurves] = useState<CurvesState>(() => createDefaultCurves());
  const [curveInterpolation, setCurveInterpolation] =
    useState<CurveInterpolation>("monotone_cubic");

  // Compose & Image Grid
  const [bgPath, setBgPath] = useState("");
  const [bgPreviewUrl, setBgPreviewUrl] = useState("");
  const [composeMode, setComposeMode] = useState("SRC_OVER");
  const [composeX, setComposeX] = useState(0);
  const [composeY, setComposeY] = useState(0);
  const [composeW, setComposeW] = useState(0);
  const [composeH, setComposeH] = useState(0);
  // Paint where the overlay shows; unpainted areas keep the background.
  const [composeMasked, setComposeMasked] = useState(false);
  const [gridImages, setGridImages] = useState<Array<{ path: string; url: string }>>([]);
  const [gridColumns, setGridColumns] = useState(2);
  const [gridCellWidth, setGridCellWidth] = useState(512);
  const [gridCellHeight, setGridCellHeight] = useState(512);
  const [gridPadding, setGridPadding] = useState(8);

  // Transform / FSR / Color / Mask Utilities
  const [transformOp, setTransformOp] = useState("resize");
  // 0: the picture's own size, so that Run never shrinks it unasked.
  const [transformOwnWidth, setTransformWidth] = useState(0);
  const [transformOwnHeight, setTransformHeight] = useState(0);
  const transformWidth = transformOwnWidth || snapshot?.current.frame?.width || 1024;
  const transformHeight = transformOwnHeight || snapshot?.current.frame?.height || 1024;
  const [transformX, setTransformX] = useState(0);
  const [transformY, setTransformY] = useState(0);
  const [transformFit, setTransformFit] = useState("contain");
  const [transformInterp, setTransformInterp] = useState("bicubic");
  const [transformFsrVer, setTransformFsrVer] = useState("fsr4");
  const [transformRotation, setTransformRotation] = useState("90 degrees");
  const [transformFlip, setTransformFlip] = useState("horizontal");
  const [transformAngle, setTransformAngle] = useState(0);
  const [transformPaddingStyle, setTransformPaddingStyle] = useState("transparent");
  const [transformPaddingColor, setTransformPaddingColor] = useState("#000000");

  const [colorOp, setColorOp] = useState("text-overlay");
  const [colorBlendMode, setColorBlendMode] = useState("normal");
  const [colorBlendFactor, setColorBlendFactor] = useState(0.5);
  const [colorTransferMethod, setColorTransferMethod] = useState("reinhard_lab");
  const [colorTransferStrength, setColorTransferStrength] = useState(1.0);
  const [colorRefPath, setColorRefPath] = useState("");
  const [colorQuantizeColors, setColorQuantizeColors] = useState(64);
  const [colorQuantizeDither, setColorQuantizeDither] = useState("none");
  const [colorText, setColorText] = useState("");
  const [colorTextPos, setColorTextPos] = useState("bottom");
  const [colorTextAlign, setColorTextAlign] = useState("center");
  const [colorTextHex, setColorTextHex] = useState("#FFFFFF");
  const [colorTextSize, setColorTextSize] = useState(5);
  const [colorMorphOp, setColorMorphOp] = useState("erode");
  const [colorMorphKernel, setColorMorphKernel] = useState(3);
  const [colorHdrLum, setColorHdrLum] = useState(650);

  const [maskOp, setMaskOp] = useState("grow");
  const [maskExpand, setMaskExpand] = useState(16);
  const [maskChannel, setMaskChannel] = useState("alpha");
  const [maskColorHex, setMaskColorHex] = useState("#000000");
  const [maskColorTol, setMaskColorTol] = useState(32);
  const [maskThreshold, setMaskThreshold] = useState(0.5);
  const [maskInvert, setMaskInvert] = useState(false);
  const [maskTapered, setMaskTapered] = useState(true);
  const [maskMargins, setMaskMargins] = useState({ left: 64, top: 64, right: 64, bottom: 64 });

  // Gallery modal
  const [galleryPickerTarget, setGalleryPickerTarget] = useState<
    null | "source" | "compose-bg" | "grid-add"
  >(null);
  const [galleryItems, setGalleryItems] = useState<GalleryItem[]>([]);
  const [galleryLoading, setGalleryLoading] = useState(false);

  const [busy, setBusy] = useState(false);
  const [histogram, setHistogram] = useState<HistogramData | null>(null);

  // Kept from the first picture on, so an unfinished start does not empty it.
  const openId = snapshot?.session_id;
  useEffect(() => {
    if (!openId) return;
    saveEditorDraft({
      sessionId: openId,
      task: taskId,
      action,
      actionCategory,
      prompt,
      negativePrompt,
      checkpoint,
      strength,
      editStrength,
      keepRest,
      inpaintDenoise,
      inpaintMaskGrow,
      outpaint: {
        top: outpaintTop,
        bottom: outpaintBottom,
        left: outpaintLeft,
        right: outpaintRight,
        feather: outpaintFeather,
      },
      mask: maskData,
    });
  }, [
    openId,
    taskId,
    action,
    actionCategory,
    prompt,
    negativePrompt,
    checkpoint,
    strength,
    editStrength,
    keepRest,
    inpaintDenoise,
    inpaintMaskGrow,
    outpaintTop,
    outpaintBottom,
    outpaintLeft,
    outpaintRight,
    outpaintFeather,
    maskData,
  ]);

  useEffect(() => {
    apiFetch<EditorCapabilities>("/api/v1/editor/capabilities")
      .then((caps) => {
        setCapabilities(caps);
        if (caps.upscalers?.length) {
          const valid = caps.upscalers.find((u) => u !== "Off") || caps.upscalers[0];
          setUpscaler(valid);
        }
        if (caps.rembg_models?.length) setRembgModel(caps.rembg_models[0]);
        if (caps.vision_models?.length) setVisionModel(caps.vision_models[0].value);
        if (caps.segment_models?.length) setSegmentModel(caps.segment_models[0].value);
        if (caps.wevisone_models?.length) setWevisoneModel(caps.wevisone_models[0].value);
        if (caps.seedvr2_models?.length) setSeedvr2Model(caps.seedvr2_models[0].value);
        if (caps.composition_modes?.length) setComposeMode(caps.composition_modes[0]);
      })
      .catch(() => {});
  }, []);

  const suggested = capabilities?.edit_models;
  const pickTask = (next: EditTask) => {
    // Each task has its own words: "the lamp" to remove is no wish for the next one.
    if (next.id !== taskId) {
      setTaskTexts({ ...taskTexts, [taskId ?? "tools"]: prompt });
      // "Paint the place" keeps the request it was offered for.
      if (!(next.id === "part" && betterPainted(task, prompt))) {
        setPrompt(taskTexts[next.id] ?? "");
      }
    }
    setTaskId(next.id);
    setAction(next.action);
    setKeepRest(next.id !== "redraw");
    setEditStrength(null);
    const model = next.model && suggested?.[next.model];
    if (model) setCheckpoint(model);
  };
  // The first visit starts with a task before the installed models are known.
  const [taskModelSet, setTaskModelSet] = useState(Boolean(kept.checkpoint));
  if (capabilities && !taskModelSet) {
    setTaskModelSet(true);
    const model = task?.model && suggested?.[task.model];
    if (model) setCheckpoint(model);
  }

  // A tool model finished downloading: list it and select it in its picker.
  const afterToolDownload = useCallback((filename: string) => {
    apiFetch<EditorCapabilities>("/api/v1/editor/capabilities")
      .then((caps) => {
        setCapabilities(caps);
        const pick = (list?: Array<{ value: string; label: string }>) =>
          list?.find((m) => m.value.endsWith(filename) || m.label.includes(filename))?.value;
        const rembg = caps.rembg_models?.find((name) => name === filename);
        if (rembg) setRembgModel(rembg);
        const vision = pick(caps.vision_models);
        if (vision) setVisionModel(vision);
        const segment = pick(caps.segment_models);
        if (segment) setSegmentModel(segment);
        const wevisone = pick(caps.wevisone_models);
        if (wevisone) setWevisoneModel(wevisone);
        const seedvr2 = pick(caps.seedvr2_models);
        if (seedvr2) setSeedvr2Model(seedvr2);
      })
      .catch(() => {});
  }, []);

  // Start from the profile's checkpoint when a bootstrap payload arrives and none is chosen
  // (adjusted during render instead of in an Effect).
  const [checkpointFrom, setCheckpointFrom] = useState<typeof bootstrap>(null);
  // An edit model picked on another page ("Use this model", a result's settings).
  const editorSetup = useAppStore((s) => s.pendingEditorSetup);
  const clearEditorSetup = useAppStore((s) => s.clearPendingEditorSetup);
  const [wantedTemplate, setWantedTemplate] = useState("");
  const applyEditorSetup = useEffectEvent((setup: NonNullable<typeof editorSetup>) => {
    setAction("template");
    setActionCategory("all");
    setCheckpoint(setup.checkpoint);
    setWantedTemplate(setup.template);
    if (setup.prompt) setPrompt(setup.prompt);
    if (setup.negative) setNegativePrompt(setup.negative);
    clearEditorSetup();
  });
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- takes over a choice made on another page
    if (editorSetup) applyEditorSetup(editorSetup);
  }, [editorSetup]);
  if (bootstrap && bootstrap !== checkpointFrom) {
    setCheckpointFrom(bootstrap);
    if (!checkpoint && bootstrap.selected_checkpoint) {
      setCheckpoint(bootstrap.selected_checkpoint);
    }
  }

  const syncActionWithWorkflow = (wfState: EditorSnapshot["guided_workflow"]) => {
    if (wfState?.active && wfState.steps[wfState.current_step]) {
      const mapped = WORKFLOW_STEP_TO_ACTION[wfState.steps[wfState.current_step].id];
      if (mapped) setAction(mapped);
    }
  };

  // The newest request wins: restoring the last picture right after a start answered
  // after an upload and put the old picture back.
  const openingRef = useRef(0);
  const openSession = async (
    source: "latest" | "gallery" | "upload",
    path?: string,
    silent = false,
    keepWords = false,
  ) => {
    const opening = ++openingRef.current;
    const kind = path ? mediaKindOf(path) : null;
    if (path && kind) {
      setMediaSource({ path, url: path, filename: path.split(/[\\/]/).pop() || path, kind });
      return;
    }
    try {
      const snap = await apiFetch<EditorSnapshot>("/api/v1/editor/sessions", {
        method: "POST",
        body: JSON.stringify({ source, path }),
      });
      if (opening !== openingRef.current) return;
      setSnapshot(snap);
      setBeside(null);
      setMediaSource(null);
      setHistogram(null);
      setSegmentPoints([]);
      setMaskData(null);
      setStartMask(null);
      if (!keepWords) {
        // A new picture: words about the last one would be sent unseen.
        setPrompt("");
        setTaskTexts({});
        setExample(null);
      }
    } catch (err) {
      if (!silent) {
        pushToast("error", err instanceof Error ? err.message : "Could not open Editor image.");
      }
    }
  };

  // Open the image sent from another page, or inspect Gallery first to avoid a blind 404 session probe.
  const openLatest = () => {
    const opening = openingRef.current;
    apiFetch<{ items?: GalleryItem[] }>("/api/v1/gallery?page_size=1&kind=image")
      .then((res) => {
        if (res.items && res.items.length > 0) {
          // Nothing was opened while the Gallery answered.
          if (opening === openingRef.current) void openSession("latest", undefined, true);
        }
      })
      .catch(() => {});
  };
  const openInitialSession = useEffectEvent((target: string | null, ready: boolean) => {
    if (target) {
      clearPendingEditorPath();
      void openSession("gallery", target, false, true);
    } else if (!snapshot && ready) {
      if (!kept.sessionId) return openLatest();
      const opening = ++openingRef.current;
      apiFetch<EditorSnapshot>(`/api/v1/editor/sessions/${kept.sessionId}`)
        .then((snap) => {
          if (opening !== openingRef.current) return;
          setSnapshot(snap);
          if (kept.mask) setStartMask(kept.mask);
        })
        // The server was restarted: that session is gone, the latest picture opens.
        .catch(() => opening === openingRef.current && openLatest());
    }
  });

  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- false positive: openSession only sets state after its await
    openInitialSession(pendingEditorPath, Boolean(bootstrap));
  }, [pendingEditorPath, bootstrap]);

  const openGalleryPicker = async (target: "source" | "compose-bg" | "grid-add") => {
    setGalleryPickerTarget(target);
    setGalleryLoading(true);
    try {
      // A new source may be any kind; backgrounds and grid cells are images.
      const kind = target === "source" ? "" : "&kind=image";
      const res = await apiFetch<{ items: GalleryItem[] }>(`/api/v1/gallery?page_size=48${kind}`);
      setGalleryItems(res.items || []);
    } catch {
      setGalleryItems([]);
    } finally {
      setGalleryLoading(false);
    }
  };

  const workflowMask = action === "template" && Boolean(workflowChoice?.usesMask);
  const canAdjustMasked = action === "adjust-image" && utilityType !== "image-curves";
  const cropsToMask = action === "image-transform" && transformOp === "crop-to-mask";
  // Color and channel read the picture; the other mask tools work on what is painted.
  const paintsMask = action === "image-mask" && maskOp !== "color" && maskOp !== "channel";
  const sendsMask =
    action === "inpaint" ||
    action === "rembg" ||
    workflowMask ||
    cropsToMask ||
    paintsMask ||
    (canAdjustMasked && adjustMasked);
  const marginFields = (
    <div className="grid grid-cols-2 gap-2">
      {(
        [
          ["Top", outpaintTop, setOutpaintTop],
          ["Bottom", outpaintBottom, setOutpaintBottom],
          ["Left", outpaintLeft, setOutpaintLeft],
          ["Right", outpaintRight, setOutpaintRight],
        ] as const
      ).map(([label, value, onValue]) => (
        <label key={label} className="space-y-1">
          <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t(label)}</span>
          <input
            type="number"
            min={0}
            max={1024}
            step={16}
            value={value}
            onChange={(e) => onValue(Number(e.target.value))}
            className="rf-input w-full px-2 py-1"
          />
        </label>
      ))}
    </div>
  );
  const featherField = (
    <label className="flex items-center justify-between gap-2">
      <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Feather")}</span>
      <input
        type="number"
        min={0}
        max={256}
        step={4}
        value={outpaintFeather}
        onChange={(e) => setOutpaintFeather(Number(e.target.value))}
        className="rf-input w-24 px-2 py-1"
      />
    </label>
  );
  const canvasMode: CanvasMode = sendsMask
    ? "mask"
    : action === "paint"
      ? "paint"
      : action === "segment"
        ? segmentBy === "boxes"
          ? "boxes"
          : segmentBy === "points"
            ? "points"
            : "view"
        : action === "compose" && composeMasked
          ? "mask"
          : "view";

  const handleRun = async () => {
    if (!snapshot || busy) return;
    if (action === "paint") {
      pushToast("info", t("Use 'Apply painting' in the canvas toolbar to commit brushstrokes."));
      return;
    }

    const problem = taskProblem(task, prompt, maskData);
    if (problem) {
      pushToast("info", t(problem));
      return;
    }

    let apiAction: string = action;
    let toolResource: string | undefined;
    let options: Record<string, unknown> = {};

    if (action === "template") {
      if (!workflowChoice) {
        pushToast("error", t("Choose a ComfyUI workflow."));
        return;
      }
      if (workflowChoice.missingImages > 0) {
        pushToast("warning", t("Choose the workflow's other images first."));
        return;
      }
      options = {
        ...workflowChoice.values,
        template: workflowChoice.template,
        as_is: workflowChoice.as_is,
        ...(workflowChoice.extraImages.length
          ? { reference_images: workflowChoice.extraImages }
          : {}),
      };
    } else if (action === "edit") {
      options = {
        image_resize_mode: imageResizeMode,
        ...(byInstruction ? { keep_rest: keepRest } : {}),
      };
      if (isKrea2) {
        options = {
          ...options,
          krea_style_lora: kreaStyleLora,
          krea_style_strength: kreaStyleStrength,
        };
      }
    } else if (action === "inpaint") {
      options = {
        // An untouched strength is left to the app, which hears "slightly".
        inpaint_denoise: byInstruction ? (editStrength ?? undefined) : inpaintDenoise,
        // Painted for a task: only what was painted, or the line below changes too.
        inpaint_mask_grow: task ? 8 : inpaintMaskGrow,
        image_resize_mode: imageResizeMode,
      };
    } else if (action === "upscale") {
      toolResource = upscaler || undefined;
    } else if (action === "rembg") {
      toolResource = rembgModel || undefined;
      options = { force: rembgForce };
    } else if (action === "restore-seedvr2") {
      toolResource = seedvr2Model || undefined;
      options = { seed: seedvr2Seed };
    } else if (action === "detect") {
      toolResource = visionModel || undefined;
      options = {
        detect_class: detectClass,
        vision_threshold: visionThreshold,
        detect_max_count: detectMaxCount,
      };
    } else if (action === "segment") {
      const usePoints = segmentBy === "points";
      const posPts = usePoints
        ? segmentPoints.filter((p) => p.positive).map(({ x, y }) => ({ x, y }))
        : [];
      const negPts = usePoints
        ? segmentPoints.filter((p) => !p.positive).map(({ x, y }) => ({ x, y }))
        : [];
      if (usePoints && posPts.length === 0 && negPts.length === 0) {
        pushToast(
          "warning",
          t("Click on the image to place at least one include or exclude point."),
        );
        return;
      }
      if (segmentBy === "boxes" && segmentBoxes.length === 0) {
        pushToast("warning", t("Draw at least one box on the image."));
        return;
      }
      if (segmentBy === "text" && !segmentText.trim()) {
        pushToast("warning", t("Describe what to segment, for example person:2, dog."));
        return;
      }
      toolResource = segmentModel || undefined;
      options = {
        segment_positive_points: JSON.stringify(posPts),
        segment_negative_points: JSON.stringify(negPts),
        segment_output: segmentOutput,
        segment_refine_iterations: segmentRefine,
        vision_threshold: visionThreshold,
        ...(segmentBy === "boxes" ? { segment_boxes: JSON.stringify(segmentBoxes) } : {}),
        ...(segmentBy === "text" ? { segment_text: segmentText.trim() } : {}),
        ...(segmentBy !== "points"
          ? {
              segment_max_instances: segmentMaxInstances,
              segment_individual_masks: segmentIndividual,
            }
          : {}),
      };
    } else if (action === "wevisone-detect" || action === "wevisone-matte") {
      if (!wevisoneModel) {
        pushToast("warning", t("Choose a WeVisOne-VL 2B or 4B model first."));
        return;
      }
      if (!wevisoneQuery.trim()) {
        pushToast("warning", t("Enter a subject description or object label first."));
        return;
      }
      toolResource = wevisoneModel;
      options = {
        wevisone_query: wevisoneQuery,
        wevisone_max_length: wevisoneMaxLength,
        ...(action === "wevisone-matte" ? { wevisone_output: wevisoneOutput } : {}),
      };
    } else if (task?.id === "extend") {
      const frame = snapshot.current.frame;
      if (!spaceSides.length || !frame) {
        pushToast("info", t("Choose where the space goes."));
        return;
      }
      options = spaceMargins(spaceSides, spaceAmount, frame.width, frame.height);
    } else if (action === "outpaint") {
      if (outpaintTop + outpaintBottom + outpaintLeft + outpaintRight <= 0) {
        pushToast("warning", t("Set at least one outpaint border margin above 0."));
        return;
      }
      options = {
        top: outpaintTop,
        bottom: outpaintBottom,
        left: outpaintLeft,
        right: outpaintRight,
        feather: outpaintFeather,
      };
    } else if (action === "adjust-image") {
      if (utilityType === "image-curves") {
        options = {
          utility_type: "image-curves",
          ...curves,
          curve_interpolation: curveInterpolation,
        };
      } else {
        options = {
          utility_type: utilityType,
          shader_effect: shaderEffect,
          shader_amount: shaderAmount,
          shader_levels: shaderLevels,
          shader_gamma: shaderGamma,
          shader_black: shaderBlack,
          shader_white: shaderWhite,
          filter_radius: filterRadius,
          filter_sigma: filterSigma,
          filter_strength: filterStrength,
          filter_factor: filterFactor,
        };
      }
    } else if (action === "compose") {
      // A background generated by the guided workflow is used when none is chosen.
      if (!bgPath && !snapshot?.guided_workflow?.background_path) {
        pushToast("warning", t("Choose or upload a background image first."));
        return;
      }
      options = {
        background_path: bgPath || undefined,
        composition_mode: composeMode,
        composition_x: composeX,
        composition_y: composeY,
        composition_width: composeW,
        composition_height: composeH,
      };
      if (composeMasked) {
        if (!maskData) {
          pushToast("warning", t("Paint where the overlay should show, or turn the mask off."));
          return;
        }
        options.composition_mask = maskData;
      }
    } else if (action === "image-grid") {
      if (!gridImages.length) {
        pushToast("warning", t("Add at least one more picture for a grid."));
        return;
      }
      options = {
        grid_paths: gridImages.map((g) => g.path),
        grid_columns: gridColumns,
        grid_cell_width: gridCellWidth,
        grid_cell_height: gridCellHeight,
        grid_padding: gridPadding,
      };
    } else if (action === "image-transform") {
      if (cropsToMask && !maskData) {
        pushToast("warning", t("Paint over the part to keep. The picture is cropped to it."));
        return;
      }
      options = {
        transform_operation: transformOp,
        transform_width: transformWidth,
        transform_height: transformHeight,
        transform_x: transformX,
        transform_y: transformY,
        transform_fit: transformFit,
        transform_interpolation: transformInterp,
        transform_fsr_version: transformFsrVer,
        transform_rotation: transformRotation,
        transform_flip: transformFlip,
        transform_angle: transformAngle,
        transform_padding_style: transformPaddingStyle,
        transform_padding_color: transformPaddingColor,
        transform_left: outpaintLeft,
        transform_top: outpaintTop,
        transform_right: outpaintRight,
        transform_bottom: outpaintBottom,
        transform_feather: outpaintFeather,
      };
    } else if (action === "image-color") {
      if ((colorOp === "blend" || colorOp === "transfer") && !colorRefPath) {
        pushToast("warning", t("Upload a reference image for blend or color transfer."));
        return;
      }
      options = {
        color_operation: colorOp,
        color_blend_mode: colorBlendMode,
        color_blend_factor: colorBlendFactor,
        color_transfer_method: colorTransferMethod,
        color_transfer_strength: colorTransferStrength,
        ...(colorRefPath ? { color_reference: colorRefPath } : {}),
        color_quantize_colors: colorQuantizeColors,
        color_quantize_dither: colorQuantizeDither,
        color_text: colorText,
        color_text_position: colorTextPos,
        color_text_align: colorTextAlign,
        color_text_color: colorTextHex,
        color_text_font_size: colorTextSize,
        color_morphology_operation: colorMorphOp,
        color_morphology_kernel: colorMorphKernel,
        color_hdr_luminance: colorHdrLum,
      };
    } else if (action === "image-mask") {
      if (paintsMask && !maskData) {
        pushToast("info", t("Paint the mask in the picture first."));
        return;
      }
      options = {
        mask_operation: maskOp,
        mask_expand: maskExpand,
        mask_tapered_corners: maskTapered,
        mask_left: maskMargins.left,
        mask_top: maskMargins.top,
        mask_right: maskMargins.right,
        mask_bottom: maskMargins.bottom,
        mask_channel: maskChannel,
        mask_color: maskColorHex,
        mask_color_tolerance: maskColorTol,
        mask_threshold: maskThreshold,
        mask_invert: maskInvert,
      };
    }

    // The closing message; a run that ended while another page was open says so.
    const announce = (result: "success" | "failure" | "cancelled", error = "") => {
      const outcome = editOutcome(result, useAppStore.getState().activeTab !== "images");
      if (outcome === "ready") pushToast("info", t("The edit is ready in Images."));
      else if (outcome === "done") pushToast("success", t("Edit step completed."));
      else if (outcome === "failedAway")
        pushToast(
          "error",
          t("The edit in Images failed: {error}", { error: error || t("Edit failed.") }),
        );
      else if (outcome === "failed") pushToast("error", error || t("Edit failed."));
    };
    setBusy(true);
    setNotice("");
    useAppStore.getState().setEditorBusy(true);
    try {
      const res = await apiFetch<{
        snapshot: EditorSnapshot;
        images?: Array<{ path: string; url: string }>;
        notice?: string | null;
      }>(`/api/v1/editor/sessions/${snapshot.session_id}/run`, {
        method: "POST",
        body: JSON.stringify({
          action: apiAction,
          prompt: taskPrompt(task, prompt, Boolean(exampleSent)),
          // A task hides this field: words left in it must not count unseen.
          negative_prompt: task ? "" : negativePrompt,
          checkpoint,
          mask_data: sendsMask ? maskData : null,
          strength: byInstruction ? editStrength : strength,
          upscale_width: action === "upscale" && upscaleWidth > 0 ? upscaleWidth : undefined,
          upscale_height: action === "upscale" && upscaleHeight > 0 ? upscaleHeight : undefined,
          tool_resource: toolResource,
          options: exampleSent ? { ...options, reference_images: [exampleSent.path] } : options,
        }),
      });
      const kept = res.snapshot.current_url === snapshot.current_url;
      setBeside((kept && !res.notice && res.images?.[0]) || null);
      setSnapshot(res.snapshot);
      setNotice(res.notice ? t(res.notice) : "");
      if (res.notice) pushToast("info", t(res.notice));
      // The run fetched a tool model offered as a download: list it as installed.
      const fetched = toolResource;
      if (
        fetched &&
        Object.values(capabilities?.downloads || {}).some((rows) =>
          rows?.some((row) => row.filename === fetched || fetched.endsWith(`/${row.filename}`)),
        )
      ) {
        afterToolDownload(fetched);
      }
      syncActionWithWorkflow(res.snapshot.guided_workflow);
      setMaskData(null);
      setStartMask(null);
      setSegmentPoints([]);
      setSegmentBoxes([]);
      // A remark ("nothing changed") takes the place of "completed".
      if (!res.notice) announce("success");
    } catch (err) {
      const aborted =
        (err instanceof DOMException && err.name === "AbortError") ||
        (err instanceof Error && "status" in err && err.status === 409);
      announce(aborted ? "cancelled" : "failure", err instanceof Error ? err.message : "");
    } finally {
      setBusy(false);
      useAppStore.getState().setEditorBusy(false);
    }
  };

  const handleSaveToGallery = async () => {
    if (!snapshot || busy) return null;
    try {
      const saved = await apiFetch<{
        path: string;
        filename: string;
        url: string;
        already?: boolean;
      }>(`/api/v1/editor/sessions/${snapshot.session_id}/save-to-gallery`, { method: "POST" });
      pushToast(
        "success",
        saved.already
          ? t("Already in the Gallery: {name}", { name: saved.filename })
          : `${t("Saved to Gallery")}: ${saved.filename}`,
      );
      return saved;
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Save to Gallery failed.");
      return null;
    }
  };

  // Make 3D / Animate take the edited picture: it is saved to the Gallery first,
  // so the 3D or video run reads a lasting file, not the session's working copy.
  const handleSendEditTo = async (workspace: "3d" | "video") => {
    const saved = await handleSaveToGallery();
    if (saved) sendImageTo(workspace, saved);
  };

  const handleSendToCreate = () => {
    if (!snapshot) return;
    const currentPath = snapshot.current?.path || snapshot.current?.result_path || "";
    if (!currentPath) {
      pushToast("error", t("No image path available for Create."));
      return;
    }
    replayInCreate({
      img2img_path: currentPath,
      img2img_url: mediaUrl(snapshot.current_url),
      prompt,
      negative: negativePrompt,
      // An edit model has no place on Generate: the model chosen there stays.
      ...(bootstrap?.checkpoints?.find((c) => c.value === checkpoint)?.edit_only
        ? {}
        : { base_model_name: checkpoint }),
    });
  };

  /** The result selects an area of the picture before it, ready to inpaint. */
  const handleUseAsMask = async () => {
    if (!snapshot?.can_undo) return;
    try {
      const mask = await maskFromImage(mediaUrl(snapshot.current_url));
      const before = await apiFetch<EditorSnapshot>(
        `/api/v1/editor/sessions/${snapshot.session_id}/undo`,
        { method: "POST" },
      );
      setSnapshot(before);
      setAction("inpaint");
      setActionCategory("all");
      setStartMask(mask);
      pushToast("info", t("The result is the mask now. Describe the change and run."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const handleUndo = async () => {
    if (!snapshot?.can_undo) return;
    try {
      const snap = await apiFetch<EditorSnapshot>(
        `/api/v1/editor/sessions/${snapshot.session_id}/undo`,
        { method: "POST" },
      );
      setSnapshot(snap);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Undo failed");
    }
  };

  const handleRedo = async () => {
    if (!snapshot?.can_redo) return;
    try {
      const snap = await apiFetch<EditorSnapshot>(
        `/api/v1/editor/sessions/${snapshot.session_id}/redo`,
        { method: "POST" },
      );
      setSnapshot(snap);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Redo failed");
    }
  };

  const wf = snapshot?.guided_workflow;

  const sourceButtons = (
    <div className="flex flex-wrap items-center gap-1.5">
      <button
        onClick={() => openSession("latest")}
        className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
      >
        <Sparkles className="w-3.5 h-3.5" />
        <span>{t("Latest generated")}</span>
      </button>
      <button
        onClick={() => openGalleryPicker("source")}
        className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
      >
        <FolderOpen className="w-3.5 h-3.5" />
        <span>{t("Choose from Gallery")}</span>
      </button>
      <label className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer">
        <Upload className="w-3.5 h-3.5" />
        <span>{t("Upload")}</span>
        <input
          type="file"
          accept={`image/*,video/*,audio/*,${Object.keys(MEDIA_SUFFIXES)
            .filter((s) => MEDIA_SUFFIXES[s] === "3d")
            .map((s) => "." + s)
            .join(",")}`}
          className="hidden"
          onChange={async (e) => {
            const file = e.target.files?.[0];
            if (!file) return;
            try {
              const uploaded = await uploadMedia(file);
              await openSession("upload", uploaded.path);
            } catch (err) {
              pushToast("error", err instanceof Error ? err.message : t("Failed"));
            }
          }}
        />
      </label>
    </div>
  );

  // Gallery Image Picker Modal
  const galleryPicker = galleryPickerTarget && (
    <div
      className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
      onClick={() => setGalleryPickerTarget(null)}
    >
      <div
        className="rf-elevated rounded-2xl max-w-3xl w-full max-h-[80vh] flex flex-col border overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-4 py-3 border-b flex items-center justify-between">
          <span className="font-semibold text-sm">
            {galleryPickerTarget === "compose-bg"
              ? t("Choose background image from Gallery")
              : galleryPickerTarget === "grid-add"
                ? t("Add image from Gallery to grid")
                : t("Choose image from Gallery")}
          </span>
          <button
            onClick={() => setGalleryPickerTarget(null)}
            className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="p-4 overflow-y-auto flex-1">
          {galleryLoading ? (
            <div className="py-12 flex items-center justify-center text-xs text-[var(--rf-text-dim)] gap-2">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>{t("Loading Gallery...")}</span>
            </div>
          ) : galleryItems.length === 0 ? (
            <div className="py-12 text-center text-xs text-[var(--rf-text-dim)]">
              {t("No generated images in Gallery yet.")}
            </div>
          ) : (
            <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-5 gap-2.5">
              {galleryItems.map((item) => (
                <button
                  key={item.path}
                  onClick={async () => {
                    const target = galleryPickerTarget;
                    setGalleryPickerTarget(null);
                    if (target === "compose-bg") {
                      setBgPath(item.path);
                      setBgPreviewUrl(mediaUrl(item.thumbnail_url || item.image_url));
                    } else if (target === "grid-add") {
                      setGridImages((prev) => [
                        ...prev,
                        {
                          path: item.path,
                          url: mediaUrl(item.thumbnail_url || item.image_url),
                        },
                      ]);
                    } else {
                      await openSession("gallery", item.path);
                    }
                  }}
                  className="aspect-square rounded-lg overflow-hidden border border-[var(--rf-border)] hover:border-[var(--rf-accent)] cursor-pointer bg-[var(--rf-bg-input)]"
                  title={item.filename}
                >
                  {item.kind === "audio" || item.kind === "3d" ? (
                    <div className="w-full h-full flex flex-col items-center justify-center gap-1 text-[0.625rem] text-[var(--rf-text-muted)]">
                      {item.kind === "audio" ? (
                        <Music className="w-6 h-6 text-[var(--rf-accent)]" />
                      ) : (
                        <Box className="w-6 h-6 text-[var(--rf-accent)]" />
                      )}
                      <span className="uppercase">{item.filename.split(".").pop()}</span>
                    </div>
                  ) : (
                    <img
                      src={mediaUrl(item.thumbnail_url || item.image_url)}
                      alt={item.filename}
                      className="w-full h-full object-cover"
                    />
                  )}
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );

  if (mediaSource) {
    return (
      <div className="flex-1 min-h-0 flex flex-col p-3 md:p-4 gap-3 overflow-hidden">
        <div className="rf-panel rounded-xl px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          {sourceButtons}
        </div>
        <MediaEditor source={mediaSource} onSource={setMediaSource} />
        {galleryPicker}
      </div>
    );
  }

  return (
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-y-auto lg:overflow-hidden">
      {/* Left/Center Canvas Area */}
      <div className="flex-1 min-w-0 min-h-[36rem] lg:min-h-0 flex flex-col p-3 md:p-4 gap-3">
        {/* Source & History Bar */}
        <div className="rf-panel rounded-xl px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          {sourceButtons}

          <div className="flex flex-wrap items-center gap-1.5">
            <button
              onClick={handleUndo}
              disabled={!snapshot?.can_undo || busy}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
            >
              <Undo2 className="w-3.5 h-3.5" />
              <span>{t("Undo")}</span>
            </button>
            <button
              onClick={handleRedo}
              disabled={!snapshot?.can_redo || busy}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
            >
              <Redo2 className="w-3.5 h-3.5" />
              <span>{t("Redo")}</span>
            </button>
            <button
              disabled={!snapshot || busy}
              onClick={async () => {
                if (!snapshot) return;
                try {
                  const data = await apiFetch<HistogramData>(
                    `/api/v1/editor/sessions/${snapshot.session_id}/histogram`,
                    { method: "POST" },
                  );
                  setHistogram(data);
                } catch (err) {
                  pushToast("error", err instanceof Error ? err.message : "Histogram failed");
                }
              }}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
            >
              <BarChart3 className="w-3.5 h-3.5" />
              <span>{t("Histogram")}</span>
            </button>
            <button
              disabled={!snapshot?.can_undo || busy}
              onClick={() => void handleUseAsMask()}
              title={t("Inpaint the picture before this result, where the result is bright")}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
            >
              <Scan className="w-3.5 h-3.5" />
              <span>{t("Use as mask")}</span>
            </button>
            <button
              disabled={!snapshot || busy}
              onClick={() => void handleSaveToGallery()}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
            >
              <Save className="w-3.5 h-3.5" />
              <span>{t("Save to Gallery")}</span>
            </button>
            <button
              disabled={!snapshot || busy}
              onClick={handleSendToCreate}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
            >
              <Send className="w-3.5 h-3.5" />
              <span>{t("Send to Generate")}</span>
            </button>
            {handoffTargets.make3d && (
              <button
                disabled={!snapshot || busy}
                onClick={() => void handleSendEditTo("3d")}
                title={t("Save the edit to the Gallery and make a 3D model from it")}
                className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
              >
                <Box className="w-3.5 h-3.5" />
                <span>{t("Make 3D")}</span>
              </button>
            )}
            {handoffTargets.animate && (
              <button
                disabled={!snapshot || busy}
                onClick={() => void handleSendEditTo("video")}
                title={t("Save the edit to the Gallery and make a video that starts from it")}
                className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
              >
                <Film className="w-3.5 h-3.5" />
                <span>{t("Animate")}</span>
              </button>
            )}
            {snapshot && (
              <a
                href={mediaUrl(snapshot.current_url)}
                download="ruinedfooocus-edit.png"
                className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1"
              >
                <Download className="w-3.5 h-3.5" />
                <span>{t("Download")}</span>
              </a>
            )}
          </div>
        </div>

        {snapshot && beside ? (
          <div className="rf-panel rounded-xl flex-1 min-h-64 flex flex-col gap-2 p-3">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="flex-1 min-w-40 text-[var(--rf-text-muted)]">
                {t("What the tool found. Your picture itself is unchanged.")}
              </span>
              <button
                type="button"
                onClick={() => setBeside(null)}
                className="rf-btn-primary px-2.5 py-1.5 cursor-pointer"
              >
                {t("Back to my picture")}
              </button>
              <button
                type="button"
                onClick={() => void openSession("gallery", beside.path)}
                className="rf-btn-secondary px-2.5 py-1.5 cursor-pointer"
              >
                {t("Continue with this one")}
              </button>
            </div>
            <img
              src={mediaUrl(beside.url)}
              alt={t("What the tool found. Your picture itself is unchanged.")}
              className="flex-1 min-h-0 w-full object-contain"
            />
          </div>
        ) : snapshot ? (
          <EditorCanvas
            imageUrl={mediaUrl(snapshot.current_url)}
            originalUrl={mediaUrl(snapshot.original_url)}
            mode={canvasMode}
            onExportMask={setMaskData}
            startMask={startMask}
            points={segmentPoints}
            onChangePoints={setSegmentPoints}
            boxes={segmentBoxes}
            onChangeBoxes={setSegmentBoxes}
            onApplyPaint={async (dataUrl) => {
              const updated = await apiFetch<EditorSnapshot>(
                `/api/v1/editor/sessions/${snapshot.session_id}/paint`,
                {
                  method: "POST",
                  body: JSON.stringify({ image_data: dataUrl, save_to_gallery: true }),
                },
              );
              setSnapshot(updated);
              pushToast("success", t("Painting applied and saved to Gallery."));
            }}
          />
        ) : (
          <div className="rf-panel rounded-xl flex-1 flex flex-col items-center justify-center text-sm text-[var(--rf-text-dim)] gap-2">
            <div>
              {t("Open an image from Gallery, Latest generated, or Upload to start editing.")}
            </div>
          </div>
        )}

        {/* History Filmstrip */}
        {snapshot && snapshot.steps && snapshot.steps.length > 0 && (
          <div className="flex items-center gap-2 overflow-x-auto pb-1 shrink-0">
            {[
              {
                id: snapshot.original?.artifact_id || "original",
                url: snapshot.original_url || "",
              },
              ...snapshot.steps.map((step, i) => ({
                id: step.result_id || step.artifact_id || String(i),
                url: step.thumbnail_url || step.url || "",
              })),
            ].map((item, i) => (
              <div
                key={item.id}
                className={`w-14 h-14 rounded-lg overflow-hidden border-2 shrink-0 bg-[var(--rf-surface)] ${
                  item.id === snapshot.current.artifact_id
                    ? "border-[var(--rf-accent)]"
                    : "border-[var(--rf-border)]"
                }`}
              >
                {item.url && (
                  <img
                    src={mediaUrl(item.url)}
                    alt={i === 0 ? t("Original image") : t("Step {n}", { n: i })}
                    className="w-full h-full object-cover"
                  />
                )}
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Right Edit Panel */}
      <aside className="rf-elevated w-full lg:h-auto min-h-0 lg:w-[24.375rem] border-t lg:border-t-0 lg:border-l p-3.5 space-y-3 lg:overflow-y-auto lg:shrink-0">
        <div>
          <h2 className="text-sm font-semibold mb-1">{t("Edit images")}</h2>
          <p className="text-xs text-[var(--rf-text-muted)]">
            {t("Change, extend, upscale or clean up an existing image.")}
          </p>
        </div>

        <EditTasks task={task} onPick={pickTask} />
        {task?.id === "cutout" && capabilities && !capabilities.rembg_models?.length && (
          <p className="text-xs text-[var(--rf-text-muted)]">
            {t("The first time it downloads its model, 444 MB.")}
          </p>
        )}
        <button
          type="button"
          aria-expanded={!task}
          onClick={() => (task ? setTaskId(null) : pickTask(activeTask("part", "inpaint")!))}
          className="text-xs text-[var(--rf-accent)] hover:underline cursor-pointer"
        >
          {task ? t("All tools and settings") : t("Back to the simple view")}
        </button>

        <div className="space-y-1.5" hidden={!!task}>
          <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
            {t("Image action")}
          </label>
          {(() => {
            const categories: Array<{
              id: typeof actionCategory;
              label: string;
            }> = [
              { id: "all", label: t("All") },
              { id: "ai-edit", label: t("AI Edit") },
              { id: "mask-cutout", label: t("Mask & Cutout") },
              { id: "restore-upscale", label: t("Restore & Upscale") },
              { id: "adjust-compose", label: t("Adjust & Compose") },
            ];
            const actionSpecs: Array<{
              value: EditorAction;
              label: string;
              cat: Exclude<typeof actionCategory, "all">;
            }> = [
              { value: "template", label: t("ComfyUI workflow"), cat: "ai-edit" },
              { value: "edit", label: t("Change by prompt"), cat: "ai-edit" },
              { value: "inpaint", label: t("Change the painted part"), cat: "ai-edit" },
              { value: "outpaint", label: t("Add space around"), cat: "ai-edit" },
              { value: "paint", label: t("Paint and crop"), cat: "ai-edit" },
              { value: "upscale", label: t("Enlarge"), cat: "restore-upscale" },
              { value: "restore-seedvr2", label: t("Restore (SeedVR2)"), cat: "restore-upscale" },
              { value: "rembg", label: t("Remove background"), cat: "mask-cutout" },
              { value: "detect", label: t("Detect objects (RT-DETR)"), cat: "mask-cutout" },
              { value: "segment", label: t("Segment (SAM)"), cat: "mask-cutout" },
              {
                value: "wevisone-detect",
                label: t("Detect objects (WeVisOne)"),
                cat: "mask-cutout",
              },
              {
                value: "wevisone-matte",
                label: t("Cut out finely (WeVisOne)"),
                cat: "mask-cutout",
              },
              {
                value: "image-mask",
                label: t("Make or change a mask"),
                cat: "mask-cutout",
              },
              {
                value: "adjust-image",
                label: t("Filters: sharpen, blur, light"),
                cat: "adjust-compose",
              },
              {
                value: "image-transform",
                label: t("Resize, crop, turn"),
                cat: "adjust-compose",
              },
              {
                value: "image-color",
                label: t("Colors and text"),
                cat: "adjust-compose",
              },
              {
                value: "compose",
                label: t("Put on a background"),
                cat: "adjust-compose",
              },
              { value: "image-grid", label: t("Image grid"), cat: "adjust-compose" },
            ];
            const visibleActions =
              actionCategory === "all"
                ? actionSpecs
                : actionSpecs.filter((item) => item.cat === actionCategory);
            return (
              <>
                <div className="flex flex-wrap gap-1">
                  {categories.map((cat) => (
                    <button
                      key={cat.id}
                      type="button"
                      onClick={() => {
                        setActionCategory(cat.id);
                        if (cat.id !== "all") {
                          const next = actionSpecs.filter((item) => item.cat === cat.id);
                          if (next.length > 0 && !next.some((item) => item.value === action)) {
                            setAction(next[0].value);
                          }
                        }
                      }}
                      className={`px-2 py-0.5 rounded text-[0.6875rem] border cursor-pointer transition-colors ${
                        actionCategory === cat.id
                          ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)] font-medium"
                          : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
                      }`}
                    >
                      {cat.label}
                    </button>
                  ))}
                </div>
                <RfSelect
                  value={action}
                  onChange={(val) => setAction(val as EditorAction)}
                  searchable={false}
                  options={visibleActions.map((item) => ({
                    value: item.value,
                    label: item.label,
                  }))}
                  className="w-full"
                />
              </>
            );
          })()}
        </div>

        {(action === "edit" ||
          action === "template" ||
          action === "inpaint" ||
          action === "outpaint" ||
          action === "generate-background") && (
          <>
            <div className="space-y-1.5">
              <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
                {t("Image model")}
              </label>
              {task && suggested?.quick && suggested.best && suggested.quick !== suggested.best && (
                <div className="grid grid-cols-2 gap-1.5">
                  {(["quick", "best"] as const).map((kind) => (
                    <button
                      key={kind}
                      type="button"
                      aria-pressed={checkpoint === suggested[kind]}
                      onClick={() => setCheckpoint(suggested[kind]!)}
                      className={`rounded-lg border px-2.5 py-1.5 text-xs cursor-pointer ${
                        checkpoint === suggested[kind]
                          ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)] font-medium"
                          : "bg-[var(--rf-bg-input)] border-[var(--rf-border)]"
                      }`}
                    >
                      {t(kind === "quick" ? "Quick" : "Best quality, takes minutes")}
                    </button>
                  ))}
                </div>
              )}
              {task?.model && capabilities && !suggested?.quick && (
                <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
                  {t(
                    "No model that edits by words is installed. FLUX.2 Klein is a good one: get it on the Models page.",
                  )}
                </p>
              )}
              <RfSelect
                size="sm"
                value={checkpoint}
                onChange={(val) => setCheckpoint(val)}
                searchable
                placeholder={t("No image models installed")}
                options={editorModels(bootstrap?.checkpoints, action !== "generate-background")}
                className="w-full"
              />
              {bootstrap &&
                filterCheckpointsForWorkspace(bootstrap.checkpoints, "images", "comfyui").length ===
                  0 && (
                  <button
                    type="button"
                    onClick={() => useAppStore.getState().openModels("images")}
                    className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline cursor-pointer"
                  >
                    {t("Browse models")}
                  </button>
                )}
            </div>
            {action === "template" && (
              <WorkflowPanel
                checkpoint={checkpoint}
                wanted={wantedTemplate}
                onChange={setWorkflowChoice}
                source={snapshot ? mediaUrl(snapshot.current_url) : null}
              />
            )}
            {action === "edit" && isKrea2 && (
              <div className="space-y-1.5">
                <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
                  {t("Krea2 style LoRA")}
                </label>
                <RfSelect
                  size="sm"
                  value={kreaStyleLora}
                  onChange={(val) => setKreaStyleLora(val)}
                  searchable
                  options={[
                    ...new Set([
                      "krea2_style_reference.safetensors",
                      ...(bootstrap?.loras || []).filter((l) => l.toLowerCase().includes("krea")),
                    ]),
                  ].map((name) => {
                    // The registered adapter not on disk yet: its size (prepared on Run).
                    const row = capabilities?.downloads?.["krea-style"]?.find(
                      (r) => r.filename === name,
                    );
                    return {
                      value: name,
                      label: row ? downloadLabel({ ...row, label: name }, t) : name,
                    };
                  })}
                  className="w-full"
                />
                <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
                  {t(
                    "Required model-only style adapter. Missing registered files are prepared on Run.",
                  )}
                </p>
                <label className="text-[0.6875rem] text-[var(--rf-text-muted)] block">
                  {t("Krea2 style strength")} ({kreaStyleStrength.toFixed(2)})
                  <input
                    type="range"
                    min={-10}
                    max={10}
                    step={0.05}
                    value={kreaStyleStrength}
                    onChange={(e) => setKreaStyleStrength(Number(e.target.value))}
                    className="w-full accent-[var(--rf-accent)]"
                  />
                </label>
              </div>
            )}
            {/* A ComfyUI workflow shows only the prompts it reads (an upscaler has none). */}
            {(action !== "template" || workflowChoice?.needsPrompt !== false) && (
              <div className="space-y-1.5" data-rf-field="prompt">
                <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
                  {t("Prompt")}
                </label>
                <textarea
                  rows={3}
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  placeholder={t(
                    exampleSent
                      ? EXAMPLE_WORDS
                      : (task?.example ?? "Describe what to change, outpaint, or fill..."),
                  )}
                  className="rf-input w-full px-3 py-2 text-xs"
                />
                {takesExample(task) && byInstruction && (
                  <div className="flex items-center gap-2 text-xs">
                    {example && (
                      <img
                        src={mediaUrl(example.url)}
                        alt=""
                        className="w-12 h-12 rounded-lg object-cover border border-[var(--rf-border)]"
                      />
                    )}
                    <label className="rf-btn-secondary px-2.5 py-1.5 cursor-pointer flex items-center gap-1.5">
                      <Upload className="w-3.5 h-3.5" />
                      {t(example ? "Another example" : "Add an example picture")}
                      <input
                        type="file"
                        accept="image/*"
                        className="hidden"
                        onChange={(e) => {
                          const file = e.target.files?.[0];
                          e.target.value = "";
                          if (!file) return;
                          uploadMedia(file)
                            .then((media) => setExample({ path: media.path, url: media.url }))
                            .catch((err) =>
                              pushToast("error", err instanceof Error ? err.message : t("Failed")),
                            );
                        }}
                      />
                    </label>
                    {example ? (
                      <>
                        <button
                          type="button"
                          aria-label={t("Remove")}
                          onClick={() => setExample(null)}
                          className="p-1 cursor-pointer text-[var(--rf-text-muted)]"
                        >
                          <X className="w-3.5 h-3.5" />
                        </button>
                        <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                          {t(
                            "Say what goes, and describe the new one: its color, the side you see.",
                          )}
                        </span>
                      </>
                    ) : (
                      <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {t("A photo of the exact product or person, so the model need not guess.")}
                      </span>
                    )}
                  </div>
                )}
                {betterPainted(task, prompt) && (
                  <div className="rf-panel rounded-xl p-3 space-y-2 text-xs">
                    <p>
                      {t(
                        "For a word, a text or one small thing, paint the place first: then the right one changes and nothing else.",
                      )}
                    </p>
                    <button
                      type="button"
                      onClick={() => pickTask(activeTask("part", "inpaint")!)}
                      className="rf-btn-secondary px-2.5 py-1.5 text-xs cursor-pointer"
                    >
                      {t("Paint the place")}
                    </button>
                  </div>
                )}
                {!task && (action !== "template" || workflowChoice?.takesNegative !== false) && (
                  <textarea
                    rows={2}
                    value={negativePrompt}
                    onChange={(e) => setNegativePrompt(e.target.value)}
                    placeholder={t("Negative prompt (optional)")}
                    className="rf-input w-full px-3 py-1.5 text-xs"
                  />
                )}
              </div>
            )}
            {!task && action === "edit" && byInstruction && (
              <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
                <label className="flex items-start gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={keepRest}
                    onChange={(e) => setKeepRest(e.target.checked)}
                    className="mt-0.5"
                  />
                  <span>
                    {t("Change only what I describe")}
                    <span className="block text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {t(
                        "Asks the model to keep the rest. To be sure, use Inpaint and paint the area: nothing outside it changes.",
                      )}
                    </span>
                  </span>
                </label>
                <label className="flex items-center gap-2">
                  <span className="text-[var(--rf-text-muted)]">{t("Strength")}</span>
                  <input
                    type="range"
                    min={0.1}
                    max={1}
                    step={0.05}
                    value={editStrength ?? 1}
                    onChange={(e) => setEditStrength(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="w-10 text-right font-mono">
                    {editStrength === null ? t("Auto") : editStrength.toFixed(2)}
                  </span>
                </label>
              </div>
            )}
            {action === "edit" && !byInstruction && !task && (
              <div className="flex items-center gap-2 text-xs">
                <span className="text-[var(--rf-text-muted)]">{t("Denoise")}</span>
                <input
                  type="range"
                  min={0.05}
                  max={1}
                  step={0.05}
                  value={strength}
                  onChange={(e) => setStrength(Number(e.target.value))}
                  className="flex-1"
                />
                <span className="w-10 text-right font-mono">{strength.toFixed(2)}</span>
              </div>
            )}
            {action === "inpaint" && !task && (
              <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
                <div className="font-semibold text-[var(--rf-text-muted)]">
                  {t("Inpaint options")}
                </div>
                <label className="flex items-center gap-2">
                  <span className="w-24 text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {byInstruction ? t("Strength") : t("Inpaint denoise")}
                  </span>
                  <input
                    type="range"
                    min={0.1}
                    max={1}
                    step={0.05}
                    value={byInstruction ? (editStrength ?? 1) : inpaintDenoise}
                    onChange={(e) =>
                      (byInstruction ? setEditStrength : setInpaintDenoise)(Number(e.target.value))
                    }
                    className="flex-1"
                  />
                  <span className="w-10 text-right font-mono">
                    {!byInstruction
                      ? inpaintDenoise.toFixed(2)
                      : editStrength === null
                        ? t("Auto")
                        : editStrength.toFixed(2)}
                  </span>
                </label>
                <label className="flex items-center justify-between gap-2">
                  <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Mask grow (px)")}
                  </span>
                  <input
                    type="number"
                    min={0}
                    max={128}
                    step={2}
                    value={inpaintMaskGrow}
                    onChange={(e) => setInpaintMaskGrow(Number(e.target.value))}
                    className="rf-input w-20 px-2 py-1"
                  />
                </label>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Resize mode")}
                  </span>
                  <RfSelect
                    size="sm"
                    value={imageResizeMode}
                    onChange={(val) => setImageResizeMode(val)}
                    options={[
                      { value: "preserve", label: "Preserve" },
                      { value: "pad", label: "Pad" },
                      { value: "crop", label: "Crop" },
                    ]}
                    className="min-w-[6.875rem]"
                  />
                </div>
                <label className="rf-btn-secondary w-full py-1.5 flex items-center justify-center gap-1.5 cursor-pointer">
                  <Upload className="w-3.5 h-3.5" />
                  <span>{maskData ? t("Replace mask PNG") : t("Upload mask PNG")}</span>
                  <input
                    type="file"
                    accept="image/png"
                    className="hidden"
                    onChange={(e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      const reader = new FileReader();
                      reader.onload = () => {
                        if (typeof reader.result === "string") {
                          setMaskData(reader.result);
                          pushToast("info", t("Loaded uploaded mask PNG."));
                        }
                      };
                      reader.readAsDataURL(file);
                    }}
                  />
                </label>
              </div>
            )}
          </>
        )}

        {task?.id === "extend" && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            <div className="font-semibold text-[var(--rf-text-muted)]">
              {t("Where should the space go?")}
            </div>
            <div className="grid grid-cols-4 gap-1.5">
              {(
                [
                  ["top", "Top"],
                  ["bottom", "Bottom"],
                  ["left", "Left"],
                  ["right", "Right"],
                ] as const
              ).map(([side, label]) => (
                <button
                  key={side}
                  type="button"
                  aria-pressed={spaceSides.includes(side)}
                  onClick={() =>
                    setSpaceSides(
                      spaceSides.includes(side)
                        ? spaceSides.filter((other) => other !== side)
                        : [...spaceSides, side],
                    )
                  }
                  className={`rounded-lg border px-1.5 py-1.5 cursor-pointer ${
                    spaceSides.includes(side)
                      ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)] font-medium"
                      : "bg-[var(--rf-bg-input)] border-[var(--rf-border)]"
                  }`}
                >
                  {t(label)}
                </button>
              ))}
            </div>
            <div className="grid grid-cols-3 gap-1.5">
              {(
                [
                  ["little", "A little"],
                  ["more", "More"],
                  ["lot", "A lot"],
                ] as const
              ).map(([amount, label]) => (
                <button
                  key={amount}
                  type="button"
                  aria-pressed={spaceAmount === amount}
                  onClick={() => setSpaceAmount(amount)}
                  className={`rounded-lg border px-1.5 py-1.5 cursor-pointer ${
                    spaceAmount === amount
                      ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)] font-medium"
                      : "bg-[var(--rf-bg-input)] border-[var(--rf-border)]"
                  }`}
                >
                  {t(label)}
                </button>
              ))}
            </div>
          </div>
        )}
        {action === "outpaint" && !task && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            <div className="font-semibold text-[var(--rf-text-muted)]">
              {t("Outpaint margins (px)")}
            </div>
            {marginFields}
            {featherField}
          </div>
        )}

        {action === "upscale" && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            <div className="space-y-1">
              <label className="font-semibold text-[var(--rf-text-muted)]">{t("Upscaler")}</label>
              {/* Installed upscalers, then the catalogue's with their size: those
                  download when the upscale runs. */}
              <ToolModelSelect
                value={upscaler}
                onChange={(val) => setUpscaler(val)}
                firstUse
                installed={(
                  capabilities?.installed_upscalers ||
                  capabilities?.upscalers ||
                  bootstrap?.upscalers ||
                  []
                )
                  .filter((u) => u !== "Off")
                  .map((u, _, all) => {
                    // As named before it was downloaded: the preset name, else the file
                    // name without its extension (kept when two files share a name).
                    const stem = u.replace(/\.[^./\\]+$/, "");
                    const shared = all.filter((other) => other.startsWith(`${stem}.`)).length > 1;
                    return {
                      value: u,
                      label: capabilities?.upscaler_labels?.[u] || (shared ? u : stem),
                    };
                  })}
                downloads={capabilities?.downloads?.upscale?.map((row) => ({
                  ...row,
                  label: capabilities?.upscaler_labels?.[row.filename] || row.label,
                }))}
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-1">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("Target W (0=auto)")}
                </span>
                <input
                  type="number"
                  min={0}
                  max={8192}
                  step={64}
                  value={upscaleWidth}
                  onChange={(e) => setUpscaleWidth(Number(e.target.value))}
                  className="rf-input w-full px-2 py-1"
                />
              </label>
              <label className="space-y-1">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("Target H (0=auto)")}
                </span>
                <input
                  type="number"
                  min={0}
                  max={8192}
                  step={64}
                  value={upscaleHeight}
                  onChange={(e) => setUpscaleHeight(Number(e.target.value))}
                  className="rf-input w-full px-2 py-1"
                />
              </label>
            </div>
          </div>
        )}

        {action === "rembg" && (
          <div className="space-y-1.5">
            <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
              {t("Background model")}
            </label>
            <ToolModelSelect
              value={rembgModel}
              onChange={(val) => setRembgModel(val)}
              installed={[
                { value: "", label: t("Default BiRefNet") },
                ...(capabilities?.rembg_models || []).map((name) => ({ value: name, label: name })),
              ]}
              // The default downloads BiRefNet when it runs; the others are offered here.
              downloads={capabilities?.downloads?.rembg?.filter(
                (row) => row.filename !== "birefnet.safetensors",
              )}
              onDownloaded={afterToolDownload}
            />
            <label
              className="flex items-center gap-2 text-[0.6875rem] text-[var(--rf-text-muted)] cursor-pointer"
              title={t("Run removal even when the image already has alpha.")}
            >
              <input
                type="checkbox"
                checked={rembgForce}
                onChange={(e) => setRembgForce(e.target.checked)}
                className="accent-[var(--rf-accent)]"
              />
              {t("Reprocess transparent images")}
            </label>
          </div>
        )}

        {action === "restore-seedvr2" && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            {((capabilities?.seedvr2_models?.length ?? 0) > 0 ||
              (capabilities?.downloads?.["restore-seedvr2"]?.length ?? 0) > 0) && (
              <div className="space-y-1">
                <label className="font-semibold text-[var(--rf-text-muted)]">
                  {t("SeedVR2 model")}
                </label>
                <ToolModelSelect
                  value={seedvr2Model}
                  onChange={(val) => setSeedvr2Model(val)}
                  installed={(capabilities?.seedvr2_models || []).map((m) => ({
                    value: m.value,
                    label: m.label,
                  }))}
                  downloads={capabilities?.downloads?.["restore-seedvr2"]}
                  onDownloaded={afterToolDownload}
                />
              </div>
            )}
            <label className="flex items-center justify-between gap-2">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Seed")}</span>
              <input
                type="number"
                value={seedvr2Seed}
                onChange={(e) => setSeedvr2Seed(Number(e.target.value))}
                className="rf-input w-28 px-2 py-1"
              />
            </label>
          </div>
        )}

        {(action === "detect" || action === "segment") && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            {((action === "segment" ? capabilities?.segment_models : capabilities?.vision_models)
              ?.length ?? 0) +
              (capabilities?.downloads?.[action]?.length ?? 0) >
              0 && (
              <div className="space-y-1">
                <label className="text-[0.6875rem] font-semibold text-[var(--rf-text-muted)]">
                  {t("Vision model")}
                </label>
                <ToolModelSelect
                  value={action === "segment" ? segmentModel : visionModel}
                  onChange={(val) =>
                    action === "segment" ? setSegmentModel(val) : setVisionModel(val)
                  }
                  installed={(
                    (action === "segment"
                      ? capabilities?.segment_models
                      : capabilities?.vision_models) || []
                  ).map((m) => ({
                    value: m.value,
                    label: m.label,
                  }))}
                  downloads={capabilities?.downloads?.[action]}
                  onDownloaded={afterToolDownload}
                />
              </div>
            )}

            {action === "detect" && (
              <>
                <div className="space-y-1">
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)]">
                    {t("Class filter")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={detectClass}
                    onChange={(val) => setDetectClass(val)}
                    searchable
                    options={["all", ...(capabilities?.coco_classes || [])]}
                    className="w-full"
                  />
                </div>
                <label className="flex items-center justify-between gap-2">
                  <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Max objects")}
                  </span>
                  <input
                    type="number"
                    min={1}
                    max={500}
                    value={detectMaxCount}
                    onChange={(e) => setDetectMaxCount(Number(e.target.value))}
                    className="rf-input w-20 px-2 py-1"
                  />
                </label>
              </>
            )}

            {action === "segment" && (
              <>
                <div className="space-y-1">
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)]">
                    {t("Segment by")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={segmentBy}
                    onChange={(val) => setSegmentBy(val as "points" | "boxes" | "text")}
                    options={[
                      { value: "points", label: t("Points") },
                      { value: "boxes", label: t("Boxes") },
                      { value: "text", label: t("Text (SAM 3)") },
                    ]}
                    className="w-full"
                  />
                </div>
                {segmentBy === "text" && (
                  <div className="space-y-1">
                    <input
                      type="text"
                      value={segmentText}
                      onChange={(e) => setSegmentText(e.target.value)}
                      placeholder={t("person:2, dog")}
                      className="rf-input w-full px-2 py-1"
                    />
                    <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {t("Comma-separated categories; :N asks for up to N of each.")}
                    </div>
                  </div>
                )}
                {segmentBy !== "points" && (
                  <div className="grid grid-cols-2 gap-2 items-center">
                    <label className="flex items-center justify-between gap-2">
                      <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {t("Max instances")}
                      </span>
                      <input
                        type="number"
                        min={1}
                        max={64}
                        value={segmentMaxInstances}
                        onChange={(e) => setSegmentMaxInstances(Number(e.target.value))}
                        className="rf-input w-16 px-2 py-1"
                      />
                    </label>
                    <label className="flex items-center gap-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={segmentIndividual}
                        onChange={(e) => setSegmentIndividual(e.target.checked)}
                      />
                      <span>{t("One image per object")}</span>
                    </label>
                  </div>
                )}
                <div className="space-y-1">
                  <label className="text-[0.6875rem] text-[var(--rf-text-muted)]">
                    {t("Output mode")}
                  </label>
                  <div className="flex gap-1.5">
                    {(["cutout", "mask"] as const).map((mode) => (
                      <button
                        key={mode}
                        type="button"
                        onClick={() => setSegmentOutput(mode)}
                        className={`flex-1 py-1 rounded capitalize cursor-pointer ${
                          segmentOutput === mode
                            ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-semibold"
                            : "rf-btn-secondary"
                        }`}
                      >
                        {mode}
                      </button>
                    ))}
                  </div>
                </div>
                <label className="flex items-center gap-2">
                  <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Refine passes")}
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={5}
                    step={1}
                    value={segmentRefine}
                    onChange={(e) => setSegmentRefine(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="w-5 text-right font-mono">{segmentRefine}</span>
                </label>
                <div
                  className="text-[0.6875rem] text-[var(--rf-text-dim)]"
                  hidden={segmentBy !== "points"}
                >
                  {t("Points placed")}:{" "}
                  <span className="text-emerald-400 font-semibold">
                    +{segmentPoints.filter((p) => p.positive).length}
                  </span>{" "}
                  /{" "}
                  <span className="text-rose-400 font-semibold">
                    −{segmentPoints.filter((p) => !p.positive).length}
                  </span>
                </div>
              </>
            )}

            <label className="flex items-center gap-2">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Threshold")}</span>
              <input
                type="range"
                min={0.05}
                max={0.95}
                step={0.05}
                value={visionThreshold}
                onChange={(e) => setVisionThreshold(Number(e.target.value))}
                className="flex-1"
              />
              <span className="w-9 text-right font-mono">{visionThreshold.toFixed(2)}</span>
            </label>
          </div>
        )}

        {(action === "wevisone-detect" || action === "wevisone-matte") && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            {(capabilities?.wevisone_models?.length ?? 0) > 0 ||
            (capabilities?.downloads?.wevisone?.length ?? 0) > 0 ? (
              <div className="space-y-1">
                <label className="text-[0.6875rem] font-semibold text-[var(--rf-text-muted)]">
                  {t("WeVisOne model")}
                </label>
                <ToolModelSelect
                  value={wevisoneModel}
                  onChange={(val) => setWevisoneModel(val)}
                  installed={(capabilities?.wevisone_models || []).map((m) => ({
                    value: m.value,
                    label: m.label,
                  }))}
                  downloads={capabilities?.downloads?.wevisone}
                  onDownloaded={afterToolDownload}
                />
              </div>
            ) : (
              <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                {t("No WeVisOne-VL 2B or 4B encoder installed in models/clip.")}
              </div>
            )}

            <div className="space-y-1">
              <label className="text-[0.6875rem] text-[var(--rf-text-muted)]">
                {action === "wevisone-detect" ? t("Object labels") : t("Subject description")}
              </label>
              <textarea
                rows={3}
                value={wevisoneQuery}
                onChange={(e) => setWevisoneQuery(e.target.value)}
                placeholder={
                  action === "wevisone-detect"
                    ? t("One object label per line (e.g. person)")
                    : t("Describe the subject to isolate (e.g. person)")
                }
                className="rf-input w-full px-2 py-1.5 text-xs resize-y"
              />
            </div>

            {action === "wevisone-matte" && (
              <div className="space-y-1">
                <label className="text-[0.6875rem] text-[var(--rf-text-muted)]">
                  {t("Output type")}
                </label>
                <RfSelect
                  size="sm"
                  value={wevisoneOutput}
                  onChange={(val) => setWevisoneOutput(val as "cutout" | "mask" | "overlay")}
                  searchable={false}
                  options={[
                    { value: "cutout", label: t("Cutout") },
                    { value: "mask", label: t("Grayscale matte") },
                    { value: "overlay", label: t("Overlay") },
                  ]}
                  className="w-full"
                />
              </div>
            )}

            <label className="flex items-center justify-between gap-2">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                {t("Max answer length")}
              </span>
              <input
                type="number"
                min={1}
                max={32768}
                step={64}
                value={wevisoneMaxLength}
                onChange={(e) =>
                  setWevisoneMaxLength(Math.max(1, Math.min(32768, Number(e.target.value) || 1)))
                }
                className="rf-input w-24 px-2 py-1"
              />
            </label>
          </div>
        )}

        {action === "adjust-image" && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            <div className="space-y-1">
              <label className="text-[0.6875rem] font-semibold text-[var(--rf-text-muted)]">
                {t("Adjustment mode")}
              </label>
              <RfSelect
                size="sm"
                value={utilityType}
                onChange={(val) => setUtilityType(val)}
                options={[
                  { value: "glsl-effect", label: t("Picture effects") },
                  { value: "image-curves", label: t("RGB curves") },
                  ...(capabilities?.filter_modes || []).map((m) => ({
                    value: m.id,
                    label: m.label,
                  })),
                ]}
                className="w-full"
              />
            </div>

            {utilityType === "image-curves" ? (
              <CurvesEditor
                curves={curves}
                onChange={setCurves}
                interpolation={curveInterpolation}
                onInterpolationChange={setCurveInterpolation}
                interpolationOptions={
                  capabilities?.curve_interpolations || ["monotone_cubic", "linear"]
                }
              />
            ) : utilityType === "glsl-effect" ? (
              <>
                <div className="space-y-1">
                  <label className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Effect")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={shaderEffect}
                    onChange={(val) => {
                      setShaderEffect(val);
                      const low =
                        capabilities?.shader_effects.find((e) => e.value === val)?.min ?? -1;
                      setShaderAmount((amount) => Math.max(amount, low));
                    }}
                    options={capabilities?.shader_effects || []}
                    className="w-full"
                  />
                </div>
                <label className="flex items-center gap-2">
                  <span className="w-16 text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Amount")}
                  </span>
                  <input
                    type="range"
                    min={
                      capabilities?.shader_effects.find((e) => e.value === shaderEffect)?.min ?? -1
                    }
                    max={1}
                    step={0.05}
                    value={shaderAmount}
                    onChange={(e) => setShaderAmount(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="w-10 text-right font-mono">{shaderAmount.toFixed(2)}</span>
                </label>
                {shaderEffect === "levels" && (
                  <>
                    <label className="flex items-center gap-2">
                      <span className="w-16 text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {t("Gamma")}
                      </span>
                      <input
                        type="range"
                        min={0.2}
                        max={3}
                        step={0.05}
                        value={shaderGamma}
                        onChange={(e) => setShaderGamma(Number(e.target.value))}
                        className="flex-1"
                      />
                      <span className="w-10 text-right font-mono">{shaderGamma.toFixed(2)}</span>
                    </label>
                    <div className="grid grid-cols-2 gap-2">
                      <label className="space-y-0.5">
                        <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                          {t("Black")}
                        </span>
                        <input
                          type="number"
                          min={0}
                          max={1}
                          step={0.05}
                          value={shaderBlack}
                          onChange={(e) => setShaderBlack(Number(e.target.value))}
                          className="rf-input w-full px-2 py-1"
                        />
                      </label>
                      <label className="space-y-0.5">
                        <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                          {t("White")}
                        </span>
                        <input
                          type="number"
                          min={0}
                          max={1}
                          step={0.05}
                          value={shaderWhite}
                          onChange={(e) => setShaderWhite(Number(e.target.value))}
                          className="rf-input w-full px-2 py-1"
                        />
                      </label>
                    </div>
                  </>
                )}
                {shaderEffect === "posterize" && (
                  <label className="flex items-center justify-between gap-2">
                    <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {t("Levels")}
                    </span>
                    <input
                      type="number"
                      min={2}
                      max={32}
                      value={shaderLevels}
                      onChange={(e) => setShaderLevels(Number(e.target.value))}
                      className="rf-input w-20 px-2 py-1"
                    />
                  </label>
                )}
              </>
            ) : (
              <>
                <label className="flex items-center gap-2">
                  <span className="w-16 text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Radius")}
                  </span>
                  <input
                    type="range"
                    min={1}
                    max={31}
                    step={1}
                    value={filterRadius}
                    onChange={(e) => setFilterRadius(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="w-8 text-right font-mono">{filterRadius}</span>
                </label>
                <label className="flex items-center gap-2">
                  <span className="w-16 text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Sigma")}
                  </span>
                  <input
                    type="range"
                    min={0.1}
                    max={10}
                    step={0.1}
                    value={filterSigma}
                    onChange={(e) => setFilterSigma(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="w-8 text-right font-mono">{filterSigma.toFixed(1)}</span>
                </label>
                <label className="flex items-center gap-2">
                  <span className="w-16 text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Strength")}
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={2}
                    step={0.05}
                    value={filterStrength}
                    onChange={(e) => setFilterStrength(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="w-10 text-right font-mono">{filterStrength.toFixed(2)}</span>
                </label>
                <label className="flex items-center gap-2">
                  <span className="w-16 text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Factor")}
                  </span>
                  <input
                    type="range"
                    min={0.1}
                    max={2}
                    step={0.05}
                    value={filterFactor}
                    onChange={(e) => setFilterFactor(Number(e.target.value))}
                    className="flex-1"
                  />
                  <span className="w-10 text-right font-mono">{filterFactor.toFixed(2)}</span>
                </label>
              </>
            )}

            {utilityType !== "image-curves" && (
              <label className="flex items-center gap-2 cursor-pointer pt-1 border-t border-[var(--rf-border)]">
                <input
                  type="checkbox"
                  checked={adjustMasked}
                  onChange={(e) => setAdjustMasked(e.target.checked)}
                />
                <span>{t("Limit adjustment to painted selection mask")}</span>
              </label>
            )}
          </div>
        )}

        {action === "compose" && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            <div className="font-semibold text-[var(--rf-text-muted)]">
              {t("Background layer (current image is overlay)")}
            </div>
            <div className="flex flex-wrap gap-1.5">
              <button
                type="button"
                onClick={() => openGalleryPicker("compose-bg")}
                className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
              >
                <FolderOpen className="w-3.5 h-3.5" />
                <span>{t("From Gallery")}</span>
              </button>
              <label className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer">
                <Upload className="w-3.5 h-3.5" />
                <span>{t("Upload background")}</span>
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={async (e) => {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    const up = await uploadMedia(file);
                    setBgPath(up.path);
                    setBgPreviewUrl(mediaUrl(up.url));
                  }}
                />
              </label>
            </div>
            {bgPreviewUrl && (
              <div className="relative h-20 rounded-lg overflow-hidden border border-[var(--rf-border)]">
                <img
                  src={bgPreviewUrl}
                  alt={t("Background")}
                  className="w-full h-full object-cover"
                />
              </div>
            )}
            <div className="space-y-1">
              <label className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                {t("Blend mode")}
              </label>
              <RfSelect
                size="sm"
                value={composeMode}
                onChange={(val) => setComposeMode(val)}
                options={namedChoices(
                  capabilities?.composition_modes?.filter((id) => id in TOOL_CHOICES.LAYERS),
                  TOOL_CHOICES.LAYERS,
                  t,
                )}
                className="w-full"
              />
            </div>
            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-0.5">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">X</span>
                <input
                  type="number"
                  value={composeX}
                  onChange={(e) => setComposeX(Number(e.target.value))}
                  className="rf-input w-full px-2 py-1"
                />
              </label>
              <label className="space-y-0.5">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">Y</span>
                <input
                  type="number"
                  value={composeY}
                  onChange={(e) => setComposeY(Number(e.target.value))}
                  className="rf-input w-full px-2 py-1"
                />
              </label>
              <label className="space-y-0.5">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("Width (0=auto)")}
                </span>
                <input
                  type="number"
                  min={0}
                  value={composeW}
                  onChange={(e) => setComposeW(Number(e.target.value))}
                  className="rf-input w-full px-2 py-1"
                />
              </label>
              <label className="space-y-0.5">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("Height (0=auto)")}
                </span>
                <input
                  type="number"
                  min={0}
                  value={composeH}
                  onChange={(e) => setComposeH(Number(e.target.value))}
                  className="rf-input w-full px-2 py-1"
                />
              </label>
            </div>
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={composeMasked}
                onChange={(e) => setComposeMasked(e.target.checked)}
              />
              <span>{t("Composition mask: paint where the overlay shows")}</span>
            </label>
          </div>
        )}

        {action === "image-grid" && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-[var(--rf-text-muted)]">
                {t("Grid tiles")} ({gridImages.length + 1})
              </span>
              <div className="flex gap-1">
                <button
                  type="button"
                  onClick={() => openGalleryPicker("grid-add")}
                  className="rf-btn-secondary px-2 py-1 flex items-center gap-1 cursor-pointer"
                >
                  <Plus className="w-3 h-3" />
                  <span>{t("Gallery")}</span>
                </button>
                <label className="rf-btn-secondary px-2 py-1 flex items-center gap-1 cursor-pointer">
                  <Upload className="w-3 h-3" />
                  <span>{t("Add")}</span>
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      if (!file) return;
                      const up = await uploadMedia(file);
                      setGridImages((prev) => [...prev, { path: up.path, url: mediaUrl(up.url) }]);
                    }}
                  />
                </label>
              </div>
            </div>
            {gridImages.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {gridImages.map((g, idx) => (
                  <div
                    key={`${g.path}-${idx}`}
                    className="relative w-12 h-12 rounded border overflow-hidden"
                  >
                    <img src={g.url} alt="" className="w-full h-full object-cover" />
                    <button
                      type="button"
                      onClick={() => setGridImages((prev) => prev.filter((_, i) => i !== idx))}
                      className="absolute top-0 right-0 bg-black/70 text-white p-0.5 cursor-pointer"
                    >
                      <X className="w-3 h-3" />
                    </button>
                  </div>
                ))}
              </div>
            )}
            <div className="grid grid-cols-2 gap-2">
              <label className="space-y-0.5">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Columns")}</span>
                <input
                  type="number"
                  min={1}
                  max={8}
                  value={gridColumns}
                  onChange={(e) => setGridColumns(Number(e.target.value))}
                  className="rf-input w-full px-2 py-1"
                />
              </label>
              <label className="space-y-0.5">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Padding")}</span>
                <input
                  type="number"
                  min={0}
                  max={128}
                  value={gridPadding}
                  onChange={(e) => setGridPadding(Number(e.target.value))}
                  className="rf-input w-full px-2 py-1"
                />
              </label>
              <label className="space-y-0.5">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("Cell width")}
                </span>
                <input
                  type="number"
                  min={64}
                  max={2048}
                  step={32}
                  value={gridCellWidth}
                  onChange={(e) => setGridCellWidth(Number(e.target.value))}
                  className="rf-input w-full px-2 py-1"
                />
              </label>
              <label className="space-y-0.5">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("Cell height")}
                </span>
                <input
                  type="number"
                  min={64}
                  max={2048}
                  step={32}
                  value={gridCellHeight}
                  onChange={(e) => setGridCellHeight(Number(e.target.value))}
                  className="rf-input w-full px-2 py-1"
                />
              </label>
            </div>
          </div>
        )}

        {action === "image-transform" && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            <div className="space-y-1">
              <label className="text-[0.6875rem] font-semibold text-[var(--rf-text-muted)]">
                {t("Transform operation")}
              </label>
              <RfSelect
                size="sm"
                value={transformOp}
                onChange={setTransformOp}
                options={namedChoices(
                  capabilities?.transform_operations,
                  TOOL_CHOICES.TRANSFORMS,
                  t,
                )}
                className="w-full"
              />
            </div>
            {(transformOp === "resize" || transformOp === "crop") && (
              <div className="grid grid-cols-2 gap-2">
                <label className="space-y-0.5">
                  <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Width")}</span>
                  <input
                    type="number"
                    min={0}
                    max={16384}
                    value={transformWidth}
                    onChange={(e) => setTransformWidth(Number(e.target.value))}
                    className="rf-input w-full px-2 py-1"
                  />
                </label>
                <label className="space-y-0.5">
                  <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Height")}</span>
                  <input
                    type="number"
                    min={0}
                    max={16384}
                    value={transformHeight}
                    onChange={(e) => setTransformHeight(Number(e.target.value))}
                    className="rf-input w-full px-2 py-1"
                  />
                </label>
              </div>
            )}
            {transformOp === "crop" && (
              <div className="grid grid-cols-2 gap-2">
                {(
                  [
                    ["X", transformX, setTransformX],
                    ["Y", transformY, setTransformY],
                  ] as const
                ).map(([label, value, onValue]) => (
                  <label key={label} className="space-y-0.5">
                    <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{label}</span>
                    <input
                      type="number"
                      min={0}
                      max={16384}
                      value={value}
                      onChange={(e) => onValue(Number(e.target.value))}
                      className="rf-input w-full px-2 py-1"
                    />
                  </label>
                ))}
              </div>
            )}
            {transformOp === "resize" && (
              <>
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-dim)] block mb-1">
                      {t("Fit")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={transformFit}
                      onChange={setTransformFit}
                      options={namedChoices(capabilities?.transform_fits, TOOL_CHOICES.FITS, t)}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-dim)] block mb-1">
                      {t("Interpolation")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={transformInterp}
                      onChange={setTransformInterp}
                      options={namedChoices(capabilities?.transform_interpolations, TOOL_CHOICES.SCALING, t)}
                      className="w-full"
                    />
                  </div>
                </div>
                {transformInterp === "amd-fsr" && (
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-dim)] block mb-1">
                      {t("AMD FSR version")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={transformFsrVer}
                      onChange={setTransformFsrVer}
                      options={
                        capabilities?.transform_fsr_versions || ["fsr4", "fsr3", "fsr2", "fsr1"]
                      }
                      className="w-full"
                    />
                  </div>
                )}
              </>
            )}
            {transformOp === "rotate" && (
              <div>
                <label className="text-[0.6875rem] text-[var(--rf-text-dim)] block mb-1">
                  {t("Rotation")}
                </label>
                <RfSelect
                  size="sm"
                  value={transformRotation}
                  onChange={setTransformRotation}
                  options={namedChoices(capabilities?.transform_rotations?.filter((id) => id !== "none"), TOOL_CHOICES.TURNS, t)}
                  className="w-full"
                />
              </div>
            )}
            {transformOp === "flip" && (
              <div>
                <label className="text-[0.6875rem] text-[var(--rf-text-dim)] block mb-1">
                  {t("Direction")}
                </label>
                <RfSelect
                  size="sm"
                  value={transformFlip}
                  onChange={setTransformFlip}
                  options={namedChoices(capabilities?.transform_flips, TOOL_CHOICES.FLIPS, t)}
                  className="w-full"
                />
              </div>
            )}
            {transformOp === "straighten" && (
              <label className="flex items-center gap-2">
                <span className="w-16 text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("Angle")}
                </span>
                <input
                  type="range"
                  min={-45}
                  max={45}
                  step={0.5}
                  value={transformAngle}
                  onChange={(e) => setTransformAngle(Number(e.target.value))}
                  className="flex-1"
                />
                <span className="w-12 text-right font-mono">{transformAngle}°</span>
              </label>
            )}
            {cropsToMask && (
              <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                {t("Paint over the part to keep. The picture is cropped to it.")}
              </p>
            )}
            {transformOp === "pad" && (
              <div className="space-y-2">
                {marginFields}
                {featherField}
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className="text-[0.6875rem] text-[var(--rf-text-dim)] block mb-1">
                      {t("Padding style")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={transformPaddingStyle}
                      onChange={setTransformPaddingStyle}
                      options={namedChoices(
                        capabilities?.transform_padding_styles,
                        TOOL_CHOICES.BORDERS,
                        t,
                      )}
                      className="w-full"
                    />
                  </div>
                  {transformPaddingStyle === "color" && (
                    <label className="space-y-0.5">
                      <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {t("Color")}
                      </span>
                      <input
                        type="text"
                        value={transformPaddingColor}
                        onChange={(e) => setTransformPaddingColor(e.target.value)}
                        className="rf-input w-full px-2 py-1"
                      />
                    </label>
                  )}
                </div>
              </div>
            )}
          </div>
        )}

        {action === "image-color" && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            <div className="space-y-1">
              <label className="text-[0.6875rem] font-semibold text-[var(--rf-text-muted)]">
                {t("Color operation")}
              </label>
              <RfSelect
                size="sm"
                value={colorOp}
                onChange={setColorOp}
                options={namedChoices(
                  capabilities?.color_operations?.filter((id) => id !== "sdr-to-hdr"),
                  TOOL_CHOICES.COLORS,
                  t,
                )}
                className="w-full"
              />
            </div>
            {(colorOp === "blend" || colorOp === "transfer") && (
              <div className="space-y-2">
                <label className="rf-btn-secondary w-full py-1.5 flex items-center justify-center gap-1.5 cursor-pointer">
                  <Upload className="w-3.5 h-3.5" />
                  <span>
                    {colorRefPath ? t("Change reference image") : t("Upload reference image")}
                  </span>
                  <input
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={async (e) => {
                      const f = e.target.files?.[0];
                      if (!f) return;
                      const up = await uploadMedia(f);
                      setColorRefPath(up.path);
                    }}
                  />
                </label>
                {colorOp === "blend" ? (
                  <>
                    <ToolField label={t("Blend mode")}>
                      <RfSelect
                        size="sm"
                        value={colorBlendMode}
                        onChange={setColorBlendMode}
                        options={namedChoices(
                          capabilities?.color_blend_modes,
                          TOOL_CHOICES.BLENDS,
                          t,
                        )}
                        className="w-full"
                      />
                    </ToolField>
                    <ToolNumber
                      label={t("Strength")}
                      min={0}
                      max={1}
                      step={0.05}
                      value={colorBlendFactor}
                      onChange={setColorBlendFactor}
                    />
                  </>
                ) : (
                  <>
                    <ToolField label={t("Method")}>
                      <RfSelect
                        size="sm"
                        value={colorTransferMethod}
                        onChange={setColorTransferMethod}
                        options={namedChoices(
                          capabilities?.color_transfer_methods,
                          TOOL_CHOICES.TRANSFERS,
                          t,
                        )}
                        className="w-full"
                      />
                    </ToolField>
                    <ToolNumber
                      label={t("Strength")}
                      min={0}
                      max={1}
                      step={0.05}
                      value={colorTransferStrength}
                      onChange={setColorTransferStrength}
                    />
                  </>
                )}
              </div>
            )}
            {colorOp === "quantize" && (
              <div className="space-y-2">
                <ToolNumber
                  label={t("Number of colors")}
                  min={2}
                  max={256}
                  value={colorQuantizeColors}
                  onChange={setColorQuantizeColors}
                />
                <ToolField label={t("Transitions")}>
                  <RfSelect
                    size="sm"
                    value={colorQuantizeDither}
                    onChange={setColorQuantizeDither}
                    options={namedChoices(capabilities?.color_dithers, TOOL_CHOICES.DITHERS, t)}
                    className="w-full"
                  />
                </ToolField>
              </div>
            )}
            {colorOp === "text-overlay" && (
              <div className="space-y-2">
                <input
                  type="text"
                  value={colorText}
                  onChange={(e) => setColorText(e.target.value)}
                  placeholder={t("Overlay caption text")}
                  className="rf-input w-full px-2 py-1"
                />
                <ToolNumber
                  label={t("Text size (% of the height)")}
                  min={0.5}
                  max={50}
                  step={0.5}
                  value={colorTextSize}
                  onChange={setColorTextSize}
                />
                <ToolField label={t("Position")}>
                  <RfSelect
                    size="sm"
                    value={colorTextPos}
                    onChange={setColorTextPos}
                    options={namedChoices(["top", "bottom"], TOOL_CHOICES.PLACES, t)}
                    className="w-full"
                  />
                </ToolField>
                <ToolField label={t("Alignment")}>
                  <RfSelect
                    size="sm"
                    value={colorTextAlign}
                    onChange={setColorTextAlign}
                    options={namedChoices(["left", "center", "right"], TOOL_CHOICES.PLACES, t)}
                    className="w-full"
                  />
                </ToolField>
                <ToolColor label={t("Color")} value={colorTextHex} onChange={setColorTextHex} />
              </div>
            )}
            {colorOp === "morphology" && (
              <div className="space-y-2">
                <ToolField label={t("Effect")}>
                  <RfSelect
                    size="sm"
                    value={colorMorphOp}
                    onChange={setColorMorphOp}
                    options={namedChoices(
                      capabilities?.color_morphology_operations,
                      TOOL_CHOICES.SHAPES,
                      t,
                    )}
                    className="w-full"
                  />
                </ToolField>
                <ToolNumber
                  label={t("Size (px)")}
                  min={1}
                  max={31}
                  step={2}
                  value={colorMorphKernel}
                  onChange={setColorMorphKernel}
                />
              </div>
            )}
            {colorOp === "sdr-to-hdr" && (
              <label className="flex items-center gap-2">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Luminance")}</span>
                <input
                  type="number"
                  min={100}
                  max={4000}
                  step={50}
                  value={colorHdrLum}
                  onChange={(e) => setColorHdrLum(Number(e.target.value))}
                  className="rf-input flex-1 px-2 py-1"
                />
              </label>
            )}
          </div>
        )}

        {action === "image-mask" && (
          <div className="rf-panel rounded-xl p-3 space-y-2.5 text-xs">
            <div className="space-y-1">
              <label className="text-[0.6875rem] font-semibold text-[var(--rf-text-muted)]">
                {t("Mask operation")}
              </label>
              <RfSelect
                size="sm"
                value={maskOp}
                onChange={setMaskOp}
                options={namedChoices(
                  capabilities?.mask_operations?.filter((m) => m !== "composite"),
                  TOOL_CHOICES.MASKS,
                  t,
                )}
                className="w-full"
              />
            </div>
            {maskOp === "grow" && (
              <label className="flex items-center justify-between gap-2">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("Expand (px)")}
                </span>
                <input
                  type="number"
                  min={-256}
                  max={256}
                  value={maskExpand}
                  onChange={(e) => setMaskExpand(Number(e.target.value))}
                  className="rf-input w-24 px-2 py-1"
                />
              </label>
            )}
            {maskOp === "grow" && (
              <label className="flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={maskTapered}
                  onChange={(e) => setMaskTapered(e.target.checked)}
                />
                <span>{t("Tapered corners")}</span>
              </label>
            )}
            {maskOp === "feather" && (
              <div className="grid grid-cols-4 gap-1.5">
                {(["left", "top", "right", "bottom"] as const).map((edge) => (
                  <label key={edge} className="space-y-0.5">
                    <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {
                        {
                          left: t("Left"),
                          top: t("Top"),
                          right: t("Right"),
                          bottom: t("Bottom"),
                        }[edge]
                      }
                    </span>
                    <input
                      type="number"
                      min={0}
                      max={16384}
                      value={maskMargins[edge]}
                      onChange={(e) =>
                        setMaskMargins((prev) => ({ ...prev, [edge]: Number(e.target.value) }))
                      }
                      className="rf-input w-full px-1.5 py-1"
                    />
                  </label>
                ))}
              </div>
            )}
            {maskOp === "channel" && (
              <ToolField label={t("Color channel")}>
                <RfSelect
                  size="sm"
                  value={maskChannel}
                  onChange={setMaskChannel}
                  options={namedChoices(capabilities?.mask_channels, TOOL_CHOICES.CHANNELS, t)}
                  className="w-full"
                />
              </ToolField>
            )}
            {maskOp === "color" && (
              <>
                <ToolColor label={t("Color")} value={maskColorHex} onChange={setMaskColorHex} />
                <ToolNumber
                  label={t("Similar colors (0 = only this one)")}
                  min={0}
                  max={255}
                  value={maskColorTol}
                  onChange={setMaskColorTol}
                />
              </>
            )}
            {maskOp === "threshold" && (
              <label className="flex items-center gap-2">
                <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Threshold")}</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={maskThreshold}
                  onChange={(e) => setMaskThreshold(Number(e.target.value))}
                  className="flex-1"
                />
                <span className="w-10 text-right font-mono">{maskThreshold.toFixed(2)}</span>
              </label>
            )}
            <label className="flex items-center gap-2 cursor-pointer">
              <input
                type="checkbox"
                checked={maskInvert}
                onChange={(e) => setMaskInvert(e.target.checked)}
              />
              <span>{t("Invert mask")}</span>
            </label>
          </div>
        )}

        <button
          onClick={handleRun}
          disabled={!snapshot || busy}
          className="rf-btn-primary w-full py-2.5 text-sm flex items-center justify-center gap-2 cursor-pointer"
        >
          {busy ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Play className="w-4 h-4 fill-current" />
          )}
          <span>
            {busy ? t(waits ? "Waiting for another job to finish..." : "Running...") : t("Run")}
          </span>
        </button>
        {busy && ownJob && (
          <button
            type="button"
            onClick={() => void cancelJob(ownJob.job_id).catch(() => undefined)}
            className="rf-btn-secondary w-full py-2 text-sm flex items-center justify-center gap-2 cursor-pointer"
          >
            <Square className="w-3.5 h-3.5 fill-current" />
            <span>{t("Stop")}</span>
          </button>
        )}
        {notice && !busy && (
          <p role="status" className="rf-panel rounded-xl p-3 text-xs text-[var(--rf-text-muted)]">
            {notice}
          </p>
        )}

        {/* Guided Workflow */}
        <div className="rf-panel rounded-xl p-3 space-y-2.5" hidden={!!task && !wf?.active}>
          <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
            {t("Guided workflow")}
          </div>
          {!wf || !wf.active ? (
            <div className="flex flex-col gap-1.5">
              <button
                disabled={!snapshot}
                onClick={async () => {
                  if (!snapshot) return;
                  const res = await apiFetch<{
                    guided_workflow: EditorSnapshot["guided_workflow"];
                  }>(`/api/v1/editor/sessions/${snapshot.session_id}/workflow/start`, {
                    method: "POST",
                    body: JSON.stringify({ workflow: "background_refine_upscale" }),
                  });
                  setSnapshot({ ...snapshot, guided_workflow: res.guided_workflow });
                  syncActionWithWorkflow(res.guided_workflow);
                }}
                className="rf-btn-secondary py-1.5 px-2.5 text-xs text-left cursor-pointer"
              >
                {t("New background, then refine and upscale")}
              </button>
              <button
                disabled={!snapshot}
                onClick={async () => {
                  if (!snapshot) return;
                  const res = await apiFetch<{
                    guided_workflow: EditorSnapshot["guided_workflow"];
                  }>(`/api/v1/editor/sessions/${snapshot.session_id}/workflow/start`, {
                    method: "POST",
                    body: JSON.stringify({
                      workflow: "background_refine_upscale",
                      background: "prompt",
                    }),
                  });
                  setSnapshot({ ...snapshot, guided_workflow: res.guided_workflow });
                  syncActionWithWorkflow(res.guided_workflow);
                }}
                className="rf-btn-secondary py-1.5 px-2.5 text-xs text-left cursor-pointer"
              >
                {t("Background from a prompt, then refine and upscale")}
              </button>
              <button
                disabled={!snapshot}
                onClick={async () => {
                  if (!snapshot) return;
                  const res = await apiFetch<{
                    guided_workflow: EditorSnapshot["guided_workflow"];
                  }>(`/api/v1/editor/sessions/${snapshot.session_id}/workflow/start`, {
                    method: "POST",
                    body: JSON.stringify({ workflow: "refine_upscale" }),
                  });
                  setSnapshot({ ...snapshot, guided_workflow: res.guided_workflow });
                  syncActionWithWorkflow(res.guided_workflow);
                }}
                className="rf-btn-secondary py-1.5 px-2.5 text-xs text-left cursor-pointer"
              >
                {t("Refine and upscale")}
              </button>
            </div>
          ) : (
            <div className="space-y-2 text-xs">
              <ol className="space-y-1">
                {wf.steps.map((step, i) => (
                  <li
                    key={step.id}
                    className={`px-2 py-1 rounded ${
                      i === wf.current_step
                        ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-semibold"
                        : i < wf.current_step
                          ? "text-[var(--rf-success)] line-through"
                          : "text-[var(--rf-text-muted)]"
                    }`}
                  >
                    {i + 1}. {step.label}
                  </li>
                ))}
              </ol>
              <div className="flex gap-2">
                <button
                  onClick={async () => {
                    if (!snapshot) return;
                    const res = await apiFetch<{
                      guided_workflow: EditorSnapshot["guided_workflow"];
                    }>(`/api/v1/editor/sessions/${snapshot.session_id}/workflow/skip`, {
                      method: "POST",
                    });
                    setSnapshot({ ...snapshot, guided_workflow: res.guided_workflow });
                    syncActionWithWorkflow(res.guided_workflow);
                  }}
                  className="rf-btn-secondary flex-1 py-1 text-xs flex items-center justify-center gap-1 cursor-pointer"
                >
                  <SkipForward className="w-3.5 h-3.5" />
                  <span>{t("Skip")}</span>
                </button>
                <button
                  onClick={async () => {
                    if (!snapshot) return;
                    await apiFetch(`/api/v1/editor/sessions/${snapshot.session_id}/workflow/end`, {
                      method: "POST",
                    });
                    setSnapshot({ ...snapshot, guided_workflow: null });
                  }}
                  className="rf-btn-secondary flex-1 py-1 text-xs flex items-center justify-center gap-1 cursor-pointer"
                >
                  <XCircle className="w-3.5 h-3.5" />
                  <span>{t("End workflow")}</span>
                </button>
              </div>
            </div>
          )}
        </div>

        {histogram && (
          <div className="rf-panel rounded-xl p-3 text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-[var(--rf-text-muted)]">
                {t("RGB Histogram")}
              </span>
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                {histogram.source?.width}×{histogram.source?.height} ·{" "}
                {histogram.source?.working_mode}
              </span>
            </div>
            {histogram.bins && (
              <svg
                viewBox="0 0 280 84"
                className="w-full h-24 rounded bg-[var(--rf-bg-input)] border border-[var(--rf-border)]"
              >
                {histogram.bins.luminance && (
                  <polyline
                    fill="none"
                    stroke="rgba(226,232,240,0.45)"
                    strokeWidth="1.2"
                    points={binsToPolyline(histogram.bins.luminance)}
                  />
                )}
                {histogram.bins.red && (
                  <polyline
                    fill="none"
                    stroke="rgba(248,113,113,0.85)"
                    strokeWidth="1.3"
                    points={binsToPolyline(histogram.bins.red)}
                  />
                )}
                {histogram.bins.green && (
                  <polyline
                    fill="none"
                    stroke="rgba(74,222,128,0.85)"
                    strokeWidth="1.3"
                    points={binsToPolyline(histogram.bins.green)}
                  />
                )}
                {histogram.bins.blue && (
                  <polyline
                    fill="none"
                    stroke="rgba(96,165,250,0.85)"
                    strokeWidth="1.3"
                    points={binsToPolyline(histogram.bins.blue)}
                  />
                )}
              </svg>
            )}
          </div>
        )}
      </aside>

      {galleryPicker}
    </div>
  );
};
