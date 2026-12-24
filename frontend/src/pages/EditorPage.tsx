import React, { useCallback, useEffect, useEffectEvent, useRef, useState } from "react";
import {
  ArrowLeft,
  BarChart3,
  Box,
  Download,
  Film,
  FolderOpen,
  ImagePlus,
  Loader2,
  Music,
  Play,
  Plus,
  Redo2,
  Save,
  Scan,
  Send,
  SlidersHorizontal,
  Sparkles,
  Square,
  Undo2,
  Upload,
  X,
} from "lucide-react";
import { maskFromImage } from "@/lib/maskFromImage";
import { apiFetch, mediaUrl, uploadMedia } from "@/api/client";
import { cancelJob } from "@/lib/stopJob";
import { backendWs } from "@/api/ws";
import {
  ToolCheck,
  ToolColor,
  ToolField,
  ToolNumber,
  ToolSelect,
  ToolSlider,
  ToolStep,
  ToolToggle,
  UploadButton,
} from "@/components/editor/ToolField";
import { EditHistory } from "@/components/editor/EditHistory";
import { GuidedProgress, GuidedStarts, type GuidedStart } from "@/components/editor/GuidedWorkflow";
import { Histogram, type HistogramData } from "@/components/editor/Histogram";
import { MoreMenu, type MenuAction } from "@/components/editor/MoreMenu";
import { MediaEditor, type MediaKind, type MediaSource } from "@/components/editor/MediaEditor";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { EmptyState } from "@/components/ui/EmptyState";
import { IconButton } from "@/components/ui/IconButton";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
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
  EDIT_TASKS,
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
import { TOOL_CHOICES, historyLine, namedChoices } from "@/lib/editorTools";
import { ToolModelSelect } from "@/components/editor/ToolModelSelect";
import { downloadLabel } from "@/lib/toolDownloads";
import { useI18n } from "@/i18n/useI18n";
import { editorModels, hasImageModel } from "@/lib/workspaceCapabilities";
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

/** What Upload takes: pictures, and the media files the media editor opens. */
const UPLOADS = `image/*,video/*,audio/*,${Object.keys(MEDIA_SUFFIXES)
  .filter((s) => MEDIA_SUFFIXES[s] === "3d")
  .map((s) => "." + s)
  .join(",")}`;

/** Every tool, in the groups of the tool menu. */
const TOOLS: Array<{ value: EditorAction; label: string; group: string }> = [
  { value: "edit", label: "Change by prompt", group: "AI Edit" },
  { value: "inpaint", label: "Change the painted part", group: "AI Edit" },
  { value: "outpaint", label: "Add space around", group: "AI Edit" },
  { value: "paint", label: "Paint on the picture", group: "AI Edit" },
  { value: "template", label: "ComfyUI workflow", group: "AI Edit" },
  { value: "rembg", label: "Remove background", group: "Mask & Cutout" },
  { value: "segment", label: "Segment (SAM)", group: "Mask & Cutout" },
  { value: "detect", label: "Detect objects (RT-DETR)", group: "Mask & Cutout" },
  { value: "wevisone-detect", label: "Detect objects (WeVisOne)", group: "Mask & Cutout" },
  { value: "wevisone-matte", label: "Cut out finely (WeVisOne)", group: "Mask & Cutout" },
  { value: "image-mask", label: "Make or change a mask", group: "Mask & Cutout" },
  { value: "upscale", label: "Enlarge", group: "Restore & Upscale" },
  { value: "restore-seedvr2", label: "Restore (SeedVR2)", group: "Restore & Upscale" },
  { value: "adjust-image", label: "Filters: sharpen, blur, light", group: "Adjust & Compose" },
  { value: "image-transform", label: "Resize, crop, turn", group: "Adjust & Compose" },
  { value: "image-color", label: "Colors and text", group: "Adjust & Compose" },
  { value: "compose", label: "Put on a background", group: "Adjust & Compose" },
  { value: "image-grid", label: "Image grid", group: "Adjust & Compose" },
];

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
  const [background, setBackground] = useState<{ path: string; url: string } | null>(null);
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
  const [transformX, setTransformX] = useState(0);
  const [transformY, setTransformY] = useState(0);
  const frame = snapshot?.current.frame;
  // A crop's own size ends at the picture's edge, wherever it starts.
  const cropped = transformOp === "crop";
  const transformWidth =
    transformOwnWidth || Math.max(1, (frame?.width || 1024) - (cropped ? transformX : 0));
  const transformHeight =
    transformOwnHeight || Math.max(1, (frame?.height || 1024) - (cropped ? transformY : 0));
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
  const [colorRef, setColorRef] = useState<{ path: string; url: string } | null>(null);
  const [colorQuantizeColors, setColorQuantizeColors] = useState(64);
  const [colorQuantizeDither, setColorQuantizeDither] = useState("none");
  const [colorText, setColorText] = useState("");
  const [colorTextPos, setColorTextPos] = useState("bottom");
  const [colorTextAlign, setColorTextAlign] = useState("center");
  const [colorTextHex, setColorTextHex] = useState("#FFFFFF");
  const [colorTextSize, setColorTextSize] = useState(5);
  const [colorMorphOp, setColorMorphOp] = useState("erode");
  const [colorMorphKernel, setColorMorphKernel] = useState(3);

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
  const [galleryPickerTarget, setGalleryPickerTarget] = useState<null | "source" | "grid-add">(
    null,
  );
  const [galleryItems, setGalleryItems] = useState<GalleryItem[]>([]);
  const [galleryLoading, setGalleryLoading] = useState(false);

  const [busy, setBusy] = useState(false);
  /** A picture is being opened. */
  const [opening, setOpening] = useState(true);
  /** Undo and redo steps are on their way. */
  const [moving, setMoving] = useState(false);
  const [histogram, setHistogram] = useState<HistogramData | null>(null);

  // Kept from the first picture on, so an unfinished start does not empty it.
  const openId = snapshot?.session_id;
  useEffect(() => {
    if (!openId) return;
    saveEditorDraft({
      sessionId: openId,
      task: taskId,
      action,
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
          const valid =
            caps.installed_upscalers?.find((u) => u !== "Off") ||
            caps.upscalers.find((u) => u !== "Off") ||
            caps.upscalers[0];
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
    if (!checkpointFrom && kept.task === undefined && !hasImageModel(bootstrap.checkpoints)) {
      // The first task needs an image model: start on one that works without.
      setTaskId("enlarge");
      setAction("upscale");
    }
  }

  const syncActionWithWorkflow = (wfState: EditorSnapshot["guided_workflow"]) => {
    if (wfState?.active && wfState.steps[wfState.current_step]) {
      const mapped = WORKFLOW_STEP_TO_ACTION[wfState.steps[wfState.current_step].id];
      if (mapped) {
        setTaskId(null);
        setAction(mapped);
      }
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
    const turn = ++openingRef.current;
    const kind = path ? mediaKindOf(path) : null;
    if (path && kind) {
      setOpening(false);
      setMediaSource({ path, url: path, filename: path.split(/[\\/]/).pop() || path, kind });
      return;
    }
    setOpening(true);
    try {
      const snap = await apiFetch<EditorSnapshot>("/api/v1/editor/sessions", {
        method: "POST",
        body: JSON.stringify({ source, path }),
      });
      if (turn !== openingRef.current) return;
      setSnapshot(snap);
      setNotice("");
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
        pushToast(
          "error",
          err instanceof Error ? err.message : t("The picture could not be opened."),
        );
      }
    } finally {
      if (turn === openingRef.current) setOpening(false);
    }
  };

  // Open the image sent from another page, or inspect Gallery first to avoid a blind 404 session probe.
  const openLatest = () => {
    const turn = openingRef.current;
    apiFetch<{ items?: GalleryItem[] }>("/api/v1/gallery?page_size=1&kind=image")
      .then((res) => {
        // Something else was opened while the Gallery answered.
        if (turn !== openingRef.current) return;
        if (res.items?.length) void openSession("latest", undefined, true);
        else setOpening(false);
      })
      .catch(() => turn === openingRef.current && setOpening(false));
  };
  const openInitialSession = useEffectEvent((target: string | null, ready: boolean) => {
    if (target) {
      clearPendingEditorPath();
      void openSession("gallery", target, false, true);
    } else if (!snapshot && ready) {
      if (!kept.sessionId) return openLatest();
      const turn = ++openingRef.current;
      apiFetch<EditorSnapshot>(`/api/v1/editor/sessions/${kept.sessionId}`)
        .then((snap) => {
          if (turn !== openingRef.current) return;
          setSnapshot(snap);
          setOpening(false);
          if (kept.mask) setStartMask(kept.mask);
        })
        // The server was restarted: that session is gone, the latest picture opens.
        .catch(() => turn === openingRef.current && openLatest());
    }
  });

  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- false positive: openSession only sets state after its await
    openInitialSession(pendingEditorPath, Boolean(bootstrap));
  }, [pendingEditorPath, bootstrap]);

  useEffect(() => {
    if (!galleryPickerTarget) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setGalleryPickerTarget(null);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [galleryPickerTarget]);

  const openGalleryPicker = async (target: "source" | "grid-add") => {
    setGalleryPickerTarget(target);
    setGalleryLoading(true);
    try {
      // A new source may be any kind; grid cells are images.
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
    <>
      <div className="grid grid-cols-2 gap-2">
        {(
          [
            ["Top", outpaintTop, setOutpaintTop],
            ["Bottom", outpaintBottom, setOutpaintBottom],
            ["Left", outpaintLeft, setOutpaintLeft],
            ["Right", outpaintRight, setOutpaintRight],
          ] as const
        ).map(([label, value, onValue]) => (
          <ToolNumber
            key={label}
            label={t(label)}
            stacked
            min={0}
            max={1024}
            step={16}
            value={value}
            onChange={onValue}
          />
        ))}
      </div>
      <ToolNumber
        label={t("Soft edge (px)")}
        min={0}
        max={256}
        step={4}
        value={outpaintFeather}
        onChange={setOutpaintFeather}
      />
    </>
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

  const problem =
    task?.id === "extend" && !spaceSides.length
      ? "Choose where the space goes."
      : taskProblem(task, prompt, maskData);

  const handleRun = async () => {
    if (!snapshot || busy) return;
    if (action === "paint") return; // "Apply painting" above the picture keeps it.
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
      if (!frame) return;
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
      if (!background && !snapshot?.guided_workflow?.background_path) {
        pushToast("warning", t("Choose or upload a background image first."));
        return;
      }
      options = {
        background_path: background?.path,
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
      if ((colorOp === "blend" || colorOp === "transfer") && !colorRef) {
        pushToast("warning", t("Choose the second picture first."));
        return;
      }
      options = {
        color_operation: colorOp,
        color_blend_mode: colorBlendMode,
        color_blend_factor: colorBlendFactor,
        color_transfer_method: colorTransferMethod,
        color_transfer_strength: colorTransferStrength,
        ...(colorRef ? { color_reference: colorRef.path } : {}),
        color_quantize_colors: colorQuantizeColors,
        color_quantize_dither: colorQuantizeDither,
        color_text: colorText,
        color_text_position: colorTextPos,
        color_text_align: colorTextAlign,
        color_text_color: colorTextHex,
        color_text_font_size: colorTextSize,
        color_morphology_operation: colorMorphOp,
        color_morphology_kernel: colorMorphKernel,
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
      pushToast("error", t("This result has no file to use."));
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
      setStartMask(mask);
      pushToast("info", t("The result is the mask now. Describe the change and run."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const history = snapshot ? historyLine(snapshot) : null;

  /** Moves `by` results back (negative) or forward: the server keeps one undo per result. */
  const moveInHistory = async (by: number) => {
    if (!snapshot || busy || moving || !by) return;
    setMoving(true);
    let shown = snapshot;
    try {
      for (let left = Math.abs(by); left > 0; left -= 1) {
        shown = await apiFetch<EditorSnapshot>(
          `/api/v1/editor/sessions/${snapshot.session_id}/${by < 0 ? "undo" : "redo"}`,
          { method: "POST" },
        );
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setSnapshot(shown);
      setBeside(null);
      setNotice("");
      setMoving(false);
    }
  };

  const showHistogram = async () => {
    if (!snapshot) return;
    try {
      setHistogram(
        await apiFetch<HistogramData>(`/api/v1/editor/sessions/${snapshot.session_id}/histogram`, {
          method: "POST",
        }),
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const guide = async (step: "start" | "skip" | "end", start?: GuidedStart) => {
    if (!snapshot) return;
    try {
      const res = await apiFetch<{ guided_workflow: EditorSnapshot["guided_workflow"] }>(
        `/api/v1/editor/sessions/${snapshot.session_id}/workflow/${step}`,
        { method: "POST", ...(start ? { body: JSON.stringify(start) } : {}) },
      );
      setSnapshot({ ...snapshot, guided_workflow: res.guided_workflow });
      syncActionWithWorkflow(res.guided_workflow);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const uploadSource = async (file: File) => {
    try {
      const uploaded = await uploadMedia(file);
      await openSession("upload", uploaded.path);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const wf = snapshot?.guided_workflow;

  const quiet = "rf-btn-ghost flex h-8 cursor-pointer items-center gap-1.5 px-2 text-xs";
  const locked = !snapshot || busy || moving;

  const moreActions: MenuAction[] = [
    {
      icon: Send,
      label: t("Send to Generate"),
      hint: t("Start a new picture from this one"),
      disabled: locked,
      onSelect: handleSendToCreate,
    },
    ...(handoffTargets.make3d
      ? [
          {
            icon: Box,
            label: t("Make 3D"),
            hint: t("Save the edit to the Gallery and make a 3D model from it"),
            disabled: locked,
            onSelect: () => void handleSendEditTo("3d"),
          },
        ]
      : []),
    ...(handoffTargets.animate
      ? [
          {
            icon: Film,
            label: t("Animate"),
            hint: t("Save the edit to the Gallery and make a video that starts from it"),
            disabled: locked,
            onSelect: () => void handleSendEditTo("video"),
          },
        ]
      : []),
    {
      icon: Scan,
      label: t("Use as mask"),
      hint: t("Inpaint the picture before this result, where the result is bright"),
      disabled: locked || !snapshot?.can_undo,
      onSelect: () => void handleUseAsMask(),
    },
    {
      icon: BarChart3,
      label: t("Histogram"),
      hint: t("How the picture's brightness and colors are spread"),
      disabled: locked,
      onSelect: () => void showHistogram(),
    },
  ];

  const usesModel =
    action === "edit" ||
    action === "template" ||
    action === "inpaint" ||
    action === "outpaint" ||
    action === "generate-background";
  const noEditModel = Boolean(task?.model && capabilities && !suggested?.quick);
  const noModel = Boolean(bootstrap) && !hasImageModel(bootstrap!.checkpoints);
  /** Whether nothing installed can run this tool; false while that is not known yet. */
  const toolNeedsDownload = (tool: EditorAction): boolean => {
    if (["edit", "inpaint", "outpaint", "generate-background"].includes(tool)) return noModel;
    const models = {
      rembg: capabilities?.rembg_models,
      segment: capabilities?.segment_models,
      detect: capabilities?.vision_models,
      "wevisone-detect": capabilities?.wevisone_models,
      "wevisone-matte": capabilities?.wevisone_models,
      "restore-seedvr2": capabilities?.seedvr2_models,
    }[tool as string];
    return Boolean(capabilities) && models !== undefined && models.length === 0;
  };
  const lacksModel = usesModel && noModel;
  const strengthHint = t("Lower keeps more of the picture, higher changes more.");
  const effectLow = (effect: string) =>
    capabilities?.shader_effects.find((e) => e.value === effect)?.min ?? -1;

  const uploadMask = async (file: File) => {
    const url = URL.createObjectURL(file);
    try {
      // Drawn on the canvas like a painted one, so it can be seen and changed.
      setStartMask(await maskFromImage(url));
      pushToast("info", t("Loaded uploaded mask PNG."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      URL.revokeObjectURL(url);
    }
  };

  const addToGrid = async (file: File) => {
    try {
      const up = await uploadMedia(file);
      setGridImages((prev) => [...prev, { path: up.path, url: mediaUrl(up.url) }]);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const promptField = (
    <div className="space-y-3" data-rf-field="prompt">
      <textarea
        rows={3}
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        aria-label={t(task?.say ?? "Prompt")}
        placeholder={t(
          exampleSent
            ? EXAMPLE_WORDS
            : (task?.example ?? "Describe what to change, outpaint, or fill..."),
        )}
        className="rf-input block w-full px-3 py-2 text-xs"
      />
      {betterPainted(task, prompt) && (
        <div className="space-y-2 rounded-lg bg-[var(--rf-accent-soft)] p-3 text-xs">
          <p>
            {t(
              "For a word, a text or one small thing, paint the place first: then the right one changes and nothing else.",
            )}
          </p>
          <button
            type="button"
            onClick={() => pickTask(activeTask("part", "inpaint")!)}
            className="rf-btn-secondary h-8 cursor-pointer px-2.5 text-xs"
          >
            {t("Paint the place")}
          </button>
        </div>
      )}
      {takesExample(task) && byInstruction && (
        <>
          <MediaDropZone
            kind="image"
            label={t("Example picture (optional)")}
            hint={t("A photo of the exact product or person, so the model need not guess.")}
            accept="image/*"
            pickFromGallery
            value={example}
            onChange={setExample}
          />
          {example && (
            <p className="rf-hint">
              {t("Say what goes, and describe the new one: its color, the side you see.")}
            </p>
          )}
        </>
      )}
    </div>
  );

  const toolbar = snapshot && (
    <div className="rf-panel flex flex-wrap items-center gap-1 rounded-xl p-1.5">
      <UploadButton accept={UPLOADS} onFile={(file) => void uploadSource(file)} className={quiet}>
        <Upload className="h-3.5 w-3.5" />
        {t("Upload")}
      </UploadButton>
      <button
        type="button"
        title={t("Choose from Gallery")}
        onClick={() => void openGalleryPicker("source")}
        className={quiet}
      >
        <FolderOpen className="h-3.5 w-3.5" />
        {t("Gallery")}
      </button>
      <button type="button" onClick={() => void openSession("latest")} className={quiet}>
        {opening ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
        ) : (
          <Sparkles className="h-3.5 w-3.5" />
        )}
        {t("Latest generated")}
      </button>
      <span className="h-5 w-px bg-[var(--rf-border-strong)]" />
      <IconButton
        icon={Undo2}
        label={t("Undo")}
        disabled={locked || !snapshot.can_undo}
        onClick={() => void moveInHistory(-1)}
      />
      <IconButton
        icon={Redo2}
        label={t("Redo")}
        disabled={locked || !snapshot.can_redo}
        onClick={() => void moveInHistory(1)}
      />
      <div className="ml-auto flex flex-wrap items-center gap-1">
        <MoreMenu actions={moreActions} />
        <a
          href={mediaUrl(snapshot.current_url)}
          download="ruinedfooocus-edit.png"
          aria-label={t("Download")}
          title={t("Download")}
          className="rf-btn-ghost grid h-8 w-8 place-items-center"
        >
          <Download className="h-4 w-4" />
        </a>
        <button
          type="button"
          disabled={locked}
          onClick={() => void handleSaveToGallery()}
          className="rf-btn-secondary flex h-8 cursor-pointer items-center gap-1.5 px-2.5 text-xs"
        >
          <Save className="h-3.5 w-3.5" />
          {t("Save to Gallery")}
        </button>
      </div>
    </div>
  );

  const galleryTitle =
    galleryPickerTarget === "grid-add"
      ? t("Add image from Gallery to grid")
      : t("Choose from Gallery");
  const galleryPicker = galleryPickerTarget && (
    <div
      className="fixed inset-0 z-50 bg-black/70 flex items-center justify-center p-4"
      onClick={() => setGalleryPickerTarget(null)}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label={galleryTitle}
        className="rf-elevated rounded-2xl max-w-3xl w-full max-h-[80vh] flex flex-col overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-4 py-2 border-b border-[var(--rf-border)] flex items-center justify-between">
          <h2 className="rf-heading">{galleryTitle}</h2>
          <IconButton
            icon={X}
            label={t("Close")}
            autoFocus
            onClick={() => setGalleryPickerTarget(null)}
          />
        </div>
        <div className="p-4 overflow-y-auto flex-1">
          {galleryLoading ? (
            <div className="py-12 flex items-center justify-center text-xs text-[var(--rf-text-dim)] gap-2">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>{t("Loading Gallery...")}</span>
            </div>
          ) : galleryItems.length === 0 ? (
            <div className="py-12 text-center text-xs text-[var(--rf-text-dim)]">
              {t("No matching files found in Gallery.")}
            </div>
          ) : (
            <div className="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-5 gap-2.5">
              {galleryItems.map((item) => (
                <button
                  key={item.path}
                  onClick={async () => {
                    const target = galleryPickerTarget;
                    setGalleryPickerTarget(null);
                    if (target === "grid-add") {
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
                    <div className="w-full h-full flex flex-col items-center justify-center gap-1 text-xs text-[var(--rf-text-muted)]">
                      {item.kind === "audio" ? (
                        <Music className="w-6 h-6 text-[var(--rf-accent-text)]" />
                      ) : (
                        <Box className="w-6 h-6 text-[var(--rf-accent-text)]" />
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
        <button
          type="button"
          onClick={() => setMediaSource(null)}
          className={`${quiet} self-start`}
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          {t(snapshot ? "Back to my picture" : "Back to pictures")}
        </button>
        <MediaEditor source={mediaSource} onSource={setMediaSource} />
      </div>
    );
  }

  return (
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-y-auto lg:overflow-hidden">
      {/* Left/Center Canvas Area */}
      <div className="flex-1 min-w-0 min-h-[36rem] lg:min-h-0 flex flex-col p-3 md:p-4 gap-3">
        {toolbar}

        {snapshot && beside ? (
          <div className="rf-panel rounded-xl flex-1 min-h-64 flex flex-col gap-2 p-3">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="flex-1 min-w-40 text-[var(--rf-text-muted)]">
                {t("What the tool found. Your picture itself is unchanged.")}
              </span>
              <button
                type="button"
                onClick={() => setBeside(null)}
                className="rf-btn-secondary h-8 px-2.5 cursor-pointer"
              >
                {t("Back to my picture")}
              </button>
              <button
                type="button"
                onClick={() => void openSession("gallery", beside.path)}
                className="rf-btn-ghost h-8 px-2.5 cursor-pointer"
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
              try {
                const updated = await apiFetch<EditorSnapshot>(
                  `/api/v1/editor/sessions/${snapshot.session_id}/paint`,
                  {
                    method: "POST",
                    body: JSON.stringify({ image_data: dataUrl, save_to_gallery: true }),
                  },
                );
                setSnapshot(updated);
                pushToast("success", t("Painting applied and saved to Gallery."));
              } catch (err) {
                pushToast("error", err instanceof Error ? err.message : t("Failed"));
              }
            }}
          />
        ) : (
          <div className="rf-panel rounded-xl flex-1 flex items-center justify-center">
            {opening ? (
              <div className="flex flex-col items-center gap-4">
                <p
                  role="status"
                  className="flex items-center gap-2 text-sm text-[var(--rf-text-muted)]"
                >
                  <Loader2 className="h-4 w-4 animate-spin" />
                  {t("Loading...")}
                </p>
                {/* No need to wait for the last picture to open another one. */}
                <UploadButton
                  accept={UPLOADS}
                  onFile={(file) => void uploadSource(file)}
                  className="rf-btn-secondary flex h-8 cursor-pointer items-center gap-1.5 px-2.5 text-xs"
                >
                  <Upload className="h-3.5 w-3.5" />
                  {t("Upload")}
                </UploadButton>
              </div>
            ) : (
              <EmptyState
                icon={ImagePlus}
                title={t("Choose a picture")}
                description={t("Upload one, take one from the Gallery, or drop a file here.")}
              >
                <UploadButton
                  accept={UPLOADS}
                  onFile={(file) => void uploadSource(file)}
                  className="rf-btn-primary flex h-10 cursor-pointer items-center gap-2 px-4 text-sm"
                >
                  <Upload className="h-4 w-4" />
                  {t("Upload")}
                </UploadButton>
                <button
                  type="button"
                  onClick={() => void openGalleryPicker("source")}
                  className="rf-btn-secondary flex h-10 cursor-pointer items-center gap-2 px-4 text-sm"
                >
                  <FolderOpen className="h-4 w-4" />
                  {t("Choose from Gallery")}
                </button>
                <button
                  type="button"
                  onClick={() => void openSession("latest")}
                  className="rf-btn-secondary flex h-10 cursor-pointer items-center gap-2 px-4 text-sm"
                >
                  <Sparkles className="h-4 w-4" />
                  {t("Latest generated")}
                </button>
              </EmptyState>
            )}
          </div>
        )}

        {history && history.steps.length > 1 && (
          <EditHistory
            steps={history.steps}
            current={history.current}
            disabled={busy || moving}
            onGo={(index) => void moveInHistory(index - history.current)}
          />
        )}
      </div>

      {/* Right Edit Panel */}
      <aside className="rf-elevated w-full min-h-0 space-y-4 border-t p-4 lg:h-auto lg:w-80 xl:w-[24.375rem] lg:shrink-0 lg:overflow-y-auto lg:border-l lg:border-t-0 lg:pb-0">
        {wf?.active && (
          <GuidedProgress
            state={wf}
            disabled={busy || moving}
            onSkip={() => void guide("skip")}
            onEnd={() => void guide("end")}
          />
        )}

        {task ? (
          <EditTasks
            task={task}
            // Not known yet counts as there: the buttons must not jump about.
            needsDownload={(item) => toolNeedsDownload(item.action)}
            onPick={pickTask}
          />
        ) : (
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-x-2">
              <h2 className="rf-heading">{t("All tools and settings")}</h2>
              <button
                type="button"
                onClick={() =>
                  pickTask(EDIT_TASKS.find((item) => item.action === action) ?? EDIT_TASKS[0])
                }
                className={`${quiet} -mx-2`}
              >
                <ArrowLeft className="h-3.5 w-3.5" />
                {t("Back to the simple view")}
              </button>
            </div>
            <div className="space-y-1">
              <span className="rf-label block">{t("Image action")}</span>
              <RfSelect
                value={action}
                onChange={(val) => setAction(val as EditorAction)}
                ariaLabel={t("Image action")}
                searchable
                options={[
                  // Opened by a guided workflow only.
                  ...(action === "generate-background"
                    ? [{ value: action, label: "Generate a background", group: "AI Edit" }]
                    : []),
                  // What works now comes first; the rest says that it downloads.
                  ...TOOLS.filter((tool) => !toolNeedsDownload(tool.value)),
                  ...TOOLS.filter((tool) => toolNeedsDownload(tool.value)).map((tool) => ({
                    ...tool,
                    group: "Need a download first",
                  })),
                ]}
                className="w-full"
              />
            </div>
          </div>
        )}
        {task?.id === "cutout" && capabilities && !capabilities.rembg_models?.length && (
          <p className="rf-hint">{t("The first time it downloads its model, 444 MB.")}</p>
        )}

        {task?.action === "inpaint" && !lacksModel && (
          <ToolStep n={1} title={t("Paint over it in the picture")} done={Boolean(maskData)} />
        )}

        {task?.id === "extend" && !lacksModel && (
          <ToolStep n={1} title={t("Where should the space go?")} done={spaceSides.length > 0}>
            <div className="grid grid-cols-4 gap-1.5">
              {(
                [
                  ["top", "Top"],
                  ["bottom", "Bottom"],
                  ["left", "Left"],
                  ["right", "Right"],
                ] as const
              ).map(([side, label]) => (
                <ToolToggle
                  key={side}
                  pressed={spaceSides.includes(side)}
                  onClick={() =>
                    setSpaceSides(
                      spaceSides.includes(side)
                        ? spaceSides.filter((other) => other !== side)
                        : [...spaceSides, side],
                    )
                  }
                >
                  {t(label)}
                </ToolToggle>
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
                <ToolToggle
                  key={amount}
                  pressed={spaceAmount === amount}
                  onClick={() => setSpaceAmount(amount)}
                >
                  {t(label)}
                </ToolToggle>
              ))}
            </div>
          </ToolStep>
        )}

        {task?.say && !lacksModel && (
          <ToolStep
            n={task.action === "inpaint" || task.id === "extend" ? 2 : undefined}
            title={t(task.say)}
            done={Boolean(prompt.trim())}
          >
            {promptField}
          </ToolStep>
        )}

        {lacksModel && (
          <p className="rf-hint">
            {t("This needs an image model. FLUX.2 Klein is a good one for changing pictures.")}
          </p>
        )}
        {usesModel && !lacksModel && (
          <div className="space-y-1.5">
            <span className="rf-label block">{t("Image model")}</span>
            {task && suggested?.quick && suggested.best && suggested.quick !== suggested.best && (
              <div className="grid grid-cols-2 gap-1.5">
                {(["quick", "best"] as const).map((kind) => (
                  <ToolToggle
                    key={kind}
                    pressed={checkpoint === suggested[kind]}
                    onClick={() => setCheckpoint(suggested[kind]!)}
                  >
                    {t(kind === "quick" ? "Quick" : "Best quality, takes minutes")}
                  </ToolToggle>
                ))}
              </div>
            )}
            <RfSelect
              size="sm"
              ariaLabel={t("Image model")}
              value={checkpoint}
              onChange={(val) => setCheckpoint(val)}
              searchable
              placeholder={t("No image models installed")}
              options={editorModels(bootstrap?.checkpoints, action !== "generate-background")}
              className="w-full"
            />
            {noEditModel && (
              <p className="rf-hint">
                {t(
                  "No model that edits by words is installed. FLUX.2 Klein is a good one: get it on the Models page.",
                )}
              </p>
            )}
            {noEditModel && (
              <button
                type="button"
                onClick={() => useAppStore.getState().openModels("images", true)}
                className="rf-btn-secondary h-8 cursor-pointer px-2.5 text-xs"
              >
                {t("Find a model")}
              </button>
            )}
          </div>
        )}

        {action === "template" && (
          <WorkflowPanel
            checkpoint={checkpoint}
            wanted={wantedTemplate}
            onChange={setWorkflowChoice}
            source={snapshot ? mediaUrl(snapshot.current_url) : null}
          />
        )}
        {action === "edit" && isKrea2 && (
          <>
            <ToolSelect
              label={t("Krea2 style LoRA")}
              hint={t(
                "Required model-only style adapter. Missing registered files are prepared on Run.",
              )}
              value={kreaStyleLora}
              onChange={setKreaStyleLora}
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
            />
            <ToolSlider
              label={t("Krea2 style strength")}
              min={-10}
              max={10}
              step={0.05}
              value={kreaStyleStrength}
              onChange={setKreaStyleStrength}
            />
          </>
        )}

        {/* A ComfyUI workflow shows only the prompts it reads (an upscaler has none). */}
        {!task && usesModel && (action !== "template" || workflowChoice?.needsPrompt !== false) && (
          <>
            <div className="space-y-1.5">
              <span className="rf-label block">{t("Prompt")}</span>
              {promptField}
            </div>
            {(action !== "template" || workflowChoice?.takesNegative !== false) && (
              <ToolField label={t("Negative prompt")} stacked>
                <textarea
                  rows={2}
                  value={negativePrompt}
                  onChange={(e) => setNegativePrompt(e.target.value)}
                  placeholder={t("What should not be in it (optional)")}
                  className="rf-input block w-full px-3 py-2 text-xs"
                />
              </ToolField>
            )}
          </>
        )}
        {!task && action === "edit" && byInstruction && (
          <>
            <ToolCheck
              label={t("Change only what I describe")}
              hint={t(
                'Asks the model to keep the rest. To be sure, use "{tool}": nothing outside the painted area changes.',
                { tool: t("Change the painted part") },
              )}
              checked={keepRest}
              onChange={setKeepRest}
            />
            <ToolSlider
              label={t("Strength")}
              hint={strengthHint}
              min={0.1}
              max={1}
              step={0.05}
              value={editStrength ?? 1}
              shown={editStrength === null ? t("Auto") : undefined}
              onChange={setEditStrength}
            />
          </>
        )}
        {!task && action === "edit" && !byInstruction && (
          <ToolSlider
            label={t("Denoise")}
            hint={strengthHint}
            min={0.05}
            max={1}
            step={0.05}
            value={strength}
            onChange={setStrength}
          />
        )}
        {!task && action === "inpaint" && (
          <>
            {byInstruction ? (
              <ToolSlider
                label={t("Strength")}
                hint={strengthHint}
                min={0.1}
                max={1}
                step={0.05}
                value={editStrength ?? 1}
                shown={editStrength === null ? t("Auto") : undefined}
                onChange={setEditStrength}
              />
            ) : (
              <ToolSlider
                label={t("Denoise")}
                hint={strengthHint}
                min={0.1}
                max={1}
                step={0.05}
                value={inpaintDenoise}
                onChange={setInpaintDenoise}
              />
            )}
            <ToolNumber
              label={t("Mask grow (px)")}
              hint={t("Adds room around the painted part, so the change blends in.")}
              min={0}
              max={128}
              step={2}
              value={inpaintMaskGrow}
              onChange={setInpaintMaskGrow}
            />
            <ToolSelect
              label={t("If the model needs another size")}
              value={imageResizeMode}
              onChange={setImageResizeMode}
              options={namedChoices(undefined, TOOL_CHOICES.RESIZES, t)}
            />
            <UploadButton
              accept="image/png"
              onFile={(file) => void uploadMask(file)}
              title={t("White changes, black stays")}
              className="rf-btn-secondary flex h-8 w-full cursor-pointer items-center justify-center gap-1.5 text-xs"
            >
              <Upload className="h-3.5 w-3.5" />
              {maskData ? t("Replace mask PNG") : t("Upload mask PNG")}
            </UploadButton>
          </>
        )}

        {action === "outpaint" && !task && marginFields}

        {action === "upscale" && (
          <>
            {/* Installed upscalers, then the catalogue's with their size: those
                download when the upscale runs. */}
            <ToolModelSelect
              label={t("Upscaler")}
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
            <div className="space-y-1">
              <div className="grid grid-cols-2 gap-2">
                <ToolNumber
                  label={t("Width")}
                  stacked
                  min={0}
                  max={8192}
                  step={64}
                  value={upscaleWidth}
                  onChange={setUpscaleWidth}
                />
                <ToolNumber
                  label={t("Height")}
                  stacked
                  min={0}
                  max={8192}
                  step={64}
                  value={upscaleHeight}
                  onChange={setUpscaleHeight}
                />
              </div>
              <p className="rf-hint">
                {t("0 enlarges by the upscaler's own factor. For another size, set both.")}
              </p>
            </div>
          </>
        )}

        {action === "rembg" && (
          <>
            <ToolModelSelect
              label={t("Background model")}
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
            <ToolCheck
              label={t("Reprocess transparent images")}
              hint={t("Run removal even when the image already has alpha.")}
              checked={rembgForce}
              onChange={setRembgForce}
            />
          </>
        )}

        {action === "restore-seedvr2" && (
          <>
            {((capabilities?.seedvr2_models?.length ?? 0) > 0 ||
              (capabilities?.downloads?.["restore-seedvr2"]?.length ?? 0) > 0) && (
              <ToolModelSelect
                label={t("SeedVR2 model")}
                value={seedvr2Model}
                onChange={(val) => setSeedvr2Model(val)}
                installed={capabilities?.seedvr2_models || []}
                downloads={capabilities?.downloads?.["restore-seedvr2"]}
                onDownloaded={afterToolDownload}
              />
            )}
            <ToolNumber
              label={t("Seed")}
              min={0}
              max={4294967295}
              value={seedvr2Seed}
              onChange={setSeedvr2Seed}
            />
          </>
        )}

        {(action === "detect" || action === "segment") && (
          <>
            {((action === "segment" ? capabilities?.segment_models : capabilities?.vision_models)
              ?.length ?? 0) +
              (capabilities?.downloads?.[action]?.length ?? 0) >
              0 && (
              <ToolModelSelect
                label={t("Vision model")}
                value={action === "segment" ? segmentModel : visionModel}
                onChange={(val) =>
                  action === "segment" ? setSegmentModel(val) : setVisionModel(val)
                }
                installed={
                  (action === "segment"
                    ? capabilities?.segment_models
                    : capabilities?.vision_models) || []
                }
                downloads={capabilities?.downloads?.[action]}
                onDownloaded={afterToolDownload}
              />
            )}

            {action === "detect" && (
              <>
                <ToolSelect
                  label={t("What to find")}
                  value={detectClass}
                  onChange={setDetectClass}
                  searchable
                  options={[
                    { value: "all", label: t("Everything it knows") },
                    ...(capabilities?.coco_classes || []),
                  ]}
                />
                <ToolNumber
                  label={t("Max objects")}
                  min={1}
                  max={500}
                  value={detectMaxCount}
                  onChange={setDetectMaxCount}
                />
              </>
            )}

            {action === "segment" && (
              <>
                <div className="space-y-1">
                  <span className="rf-label block">{t("Segment by")}</span>
                  <div className="grid grid-cols-3 gap-1.5">
                    {(
                      [
                        ["points", "Points"],
                        ["boxes", "Boxes"],
                        ["text", "Text (SAM 3)"],
                      ] as const
                    ).map(([by, label]) => (
                      <ToolToggle
                        key={by}
                        pressed={segmentBy === by}
                        onClick={() => setSegmentBy(by)}
                      >
                        {t(label)}
                      </ToolToggle>
                    ))}
                  </div>
                  {segmentBy === "points" && (
                    <p className="rf-hint tabular-nums">
                      {t("Points placed")}: +{segmentPoints.filter((p) => p.positive).length} / −
                      {segmentPoints.filter((p) => !p.positive).length}
                    </p>
                  )}
                </div>
                {segmentBy === "text" && (
                  <ToolField
                    label={t("What to find")}
                    hint={t("Comma-separated categories; :N asks for up to N of each.")}
                    stacked
                  >
                    <input
                      type="text"
                      value={segmentText}
                      onChange={(e) => setSegmentText(e.target.value)}
                      placeholder={t("person:2, dog")}
                      className="rf-input h-8 w-full px-2 text-xs"
                    />
                  </ToolField>
                )}
                {segmentBy !== "points" && (
                  <>
                    <ToolNumber
                      label={t("Max objects")}
                      min={1}
                      max={64}
                      value={segmentMaxInstances}
                      onChange={setSegmentMaxInstances}
                    />
                    <ToolCheck
                      label={t("One image per object")}
                      checked={segmentIndividual}
                      onChange={setSegmentIndividual}
                    />
                  </>
                )}
                <div className="space-y-1">
                  <span className="rf-label block">{t("Result")}</span>
                  <div className="grid grid-cols-2 gap-1.5">
                    {(
                      [
                        ["cutout", "Cutout"],
                        ["mask", "Mask"],
                      ] as const
                    ).map(([mode, label]) => (
                      <ToolToggle
                        key={mode}
                        pressed={segmentOutput === mode}
                        onClick={() => setSegmentOutput(mode)}
                      >
                        {t(label)}
                      </ToolToggle>
                    ))}
                  </div>
                </div>
                <ToolSlider
                  label={t("Refine passes")}
                  min={0}
                  max={5}
                  step={1}
                  value={segmentRefine}
                  onChange={setSegmentRefine}
                />
              </>
            )}

            <ToolSlider
              label={t("Threshold")}
              hint={t("Lower finds more, higher only what it is sure of.")}
              min={0.05}
              max={0.95}
              step={0.05}
              value={visionThreshold}
              onChange={setVisionThreshold}
            />
          </>
        )}

        {(action === "wevisone-detect" || action === "wevisone-matte") && (
          <>
            {(capabilities?.wevisone_models?.length ?? 0) > 0 ||
            (capabilities?.downloads?.wevisone?.length ?? 0) > 0 ? (
              <ToolModelSelect
                label={t("WeVisOne model")}
                value={wevisoneModel}
                onChange={(val) => setWevisoneModel(val)}
                installed={capabilities?.wevisone_models || []}
                downloads={capabilities?.downloads?.wevisone}
                onDownloaded={afterToolDownload}
              />
            ) : (
              <p className="rf-hint">
                {t("No WeVisOne-VL 2B or 4B encoder installed in models/clip.")}
              </p>
            )}
            <ToolField
              label={action === "wevisone-detect" ? t("Object labels") : t("Subject description")}
              stacked
            >
              <textarea
                rows={3}
                value={wevisoneQuery}
                onChange={(e) => setWevisoneQuery(e.target.value)}
                placeholder={
                  action === "wevisone-detect"
                    ? t("One object label per line (e.g. person)")
                    : t("Describe the subject to isolate (e.g. person)")
                }
                className="rf-input block w-full resize-y px-3 py-2 text-xs"
              />
            </ToolField>
            {action === "wevisone-matte" && (
              <ToolSelect
                label={t("Result")}
                value={wevisoneOutput}
                onChange={(val) => setWevisoneOutput(val as "cutout" | "mask" | "overlay")}
                searchable={false}
                options={[
                  { value: "cutout", label: t("Cutout") },
                  { value: "mask", label: t("Grayscale matte") },
                  { value: "overlay", label: t("Overlay") },
                ]}
              />
            )}
            <ToolNumber
              label={t("Max answer length")}
              min={1}
              max={32768}
              step={64}
              value={wevisoneMaxLength}
              onChange={setWevisoneMaxLength}
            />
          </>
        )}

        {action === "adjust-image" && (
          <>
            <ToolSelect
              label={t("Adjustment mode")}
              value={utilityType}
              onChange={setUtilityType}
              options={[
                { value: "glsl-effect", label: t("Picture effects") },
                { value: "image-curves", label: t("RGB curves") },
                ...(capabilities?.filter_modes || []).map((m) => ({
                  value: m.id,
                  label: m.label,
                })),
              ]}
            />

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
                <ToolSelect
                  label={t("Effect")}
                  value={shaderEffect}
                  onChange={(val) => {
                    // Effects without a minus side are on or off to a degree: in full at first.
                    const low = effectLow(val);
                    if (low !== effectLow(shaderEffect)) setShaderAmount(low < 0 ? 0.35 : 1);
                    setShaderEffect(val);
                  }}
                  options={capabilities?.shader_effects || []}
                />
                <ToolSlider
                  label={t("Amount")}
                  min={effectLow(shaderEffect)}
                  max={1}
                  step={0.05}
                  value={shaderAmount}
                  onChange={setShaderAmount}
                />
                {shaderEffect === "levels" && (
                  <>
                    <ToolSlider
                      label={t("Gamma")}
                      min={0.2}
                      max={3}
                      step={0.05}
                      value={shaderGamma}
                      onChange={setShaderGamma}
                    />
                    <div className="grid grid-cols-2 gap-2">
                      <ToolNumber
                        label={t("Black")}
                        stacked
                        min={0}
                        max={1}
                        step={0.05}
                        value={shaderBlack}
                        onChange={setShaderBlack}
                      />
                      <ToolNumber
                        label={t("White")}
                        stacked
                        min={0}
                        max={1}
                        step={0.05}
                        value={shaderWhite}
                        onChange={setShaderWhite}
                      />
                    </div>
                  </>
                )}
                {shaderEffect === "posterize" && (
                  <ToolNumber
                    label={t("Levels")}
                    min={2}
                    max={32}
                    value={shaderLevels}
                    onChange={setShaderLevels}
                  />
                )}
              </>
            ) : utilityType === "adjust-brightness" || utilityType === "adjust-contrast" ? (
              <ToolSlider
                label={t("Amount")}
                hint={t("1 leaves the picture as it is, lower is less, higher is more.")}
                min={0}
                max={2}
                step={0.05}
                value={filterFactor}
                onChange={setFilterFactor}
              />
            ) : (
              <>
                <ToolSlider
                  label={t("Radius")}
                  min={1}
                  max={31}
                  step={1}
                  value={filterRadius}
                  onChange={setFilterRadius}
                />
                <ToolSlider
                  label={t("Sigma")}
                  min={0.1}
                  max={10}
                  step={0.1}
                  value={filterSigma}
                  onChange={setFilterSigma}
                />
                {utilityType === "image-sharpen" && (
                  <ToolSlider
                    label={t("Strength")}
                    min={0}
                    max={2}
                    step={0.05}
                    value={filterStrength}
                    onChange={setFilterStrength}
                  />
                )}
              </>
            )}

            {utilityType !== "image-curves" && (
              <ToolCheck
                label={t("Only where I paint")}
                checked={adjustMasked}
                onChange={setAdjustMasked}
              />
            )}
          </>
        )}

        {action === "compose" && (
          <>
            <MediaDropZone
              kind="image"
              label={t("Background image")}
              hint={t("Your picture is laid on top of it.")}
              accept="image/*"
              pickFromGallery
              required={!wf?.background_path}
              value={background}
              onChange={setBackground}
            />
            <ToolSelect
              label={t("Blend mode")}
              value={composeMode}
              onChange={setComposeMode}
              options={namedChoices(
                capabilities?.composition_modes?.filter((id) => id in TOOL_CHOICES.LAYERS),
                TOOL_CHOICES.LAYERS,
                t,
              )}
            />
            <div className="space-y-1">
              <div className="grid grid-cols-2 gap-2">
                {(
                  [
                    ["From the left (px)", composeX, setComposeX],
                    ["From the top (px)", composeY, setComposeY],
                    ["Width", composeW, setComposeW],
                    ["Height", composeH, setComposeH],
                  ] as const
                ).map(([label, value, onValue]) => (
                  <ToolNumber
                    key={label}
                    label={t(label)}
                    stacked
                    min={0}
                    max={16384}
                    value={value}
                    onChange={onValue}
                  />
                ))}
              </div>
              <p className="rf-hint">{t("A width or height of 0 is set automatically.")}</p>
            </div>
            <ToolCheck
              label={t("Only where I paint")}
              checked={composeMasked}
              onChange={setComposeMasked}
            />
          </>
        )}

        {action === "image-grid" && (
          <>
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="rf-label">
                  {t("Grid tiles")} ({gridImages.length + 1})
                </span>
                <div className="flex gap-1">
                  <button
                    type="button"
                    onClick={() => void openGalleryPicker("grid-add")}
                    className={quiet}
                  >
                    <Plus className="h-3.5 w-3.5" />
                    {t("Gallery")}
                  </button>
                  <UploadButton
                    accept="image/*"
                    onFile={(file) => void addToGrid(file)}
                    className={quiet}
                  >
                    <Upload className="h-3.5 w-3.5" />
                    {t("Upload")}
                  </UploadButton>
                </div>
              </div>
              {gridImages.length > 0 ? (
                <div className="flex flex-wrap gap-1.5">
                  {gridImages.map((g, idx) => (
                    <div
                      key={`${g.path}-${idx}`}
                      className="relative h-16 w-16 overflow-hidden rounded-lg border border-[var(--rf-border)]"
                    >
                      <img src={g.url} alt="" className="h-full w-full object-cover" />
                      <button
                        type="button"
                        aria-label={`${t("Remove")} ${t("Image")} ${idx + 2}`}
                        title={t("Remove")}
                        onClick={() => setGridImages((prev) => prev.filter((_, i) => i !== idx))}
                        className="absolute right-0 top-0 grid h-6 w-6 cursor-pointer place-items-center rounded-bl-lg bg-black/70 text-white"
                      >
                        <X className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  ))}
                </div>
              ) : (
                <p className="rf-hint">{t("Your picture comes first. Add the others here.")}</p>
              )}
            </div>
            <div className="grid grid-cols-2 gap-2">
              <ToolNumber
                label={t("Columns")}
                stacked
                min={1}
                max={8}
                value={gridColumns}
                onChange={setGridColumns}
              />
              <ToolNumber
                label={t("Padding")}
                stacked
                min={0}
                max={50}
                value={gridPadding}
                onChange={setGridPadding}
              />
              <ToolNumber
                label={t("Cell width")}
                stacked
                min={64}
                max={2048}
                step={32}
                value={gridCellWidth}
                onChange={setGridCellWidth}
              />
              <ToolNumber
                label={t("Cell height")}
                stacked
                min={64}
                max={2048}
                step={32}
                value={gridCellHeight}
                onChange={setGridCellHeight}
              />
            </div>
          </>
        )}

        {action === "image-transform" && (
          <>
            <ToolSelect
              label={t("Transform operation")}
              hint={
                cropsToMask
                  ? t("Paint over the part to keep. The picture is cropped to it.")
                  : undefined
              }
              value={transformOp}
              onChange={setTransformOp}
              options={namedChoices(capabilities?.transform_operations, TOOL_CHOICES.TRANSFORMS, t)}
            />
            {(transformOp === "resize" || transformOp === "crop") && (
              <div className="grid grid-cols-2 gap-2">
                <ToolNumber
                  label={t("Width")}
                  stacked
                  min={0}
                  max={16384}
                  value={transformWidth}
                  onChange={setTransformWidth}
                />
                <ToolNumber
                  label={t("Height")}
                  stacked
                  min={0}
                  max={16384}
                  value={transformHeight}
                  onChange={setTransformHeight}
                />
                {transformOp === "crop" && (
                  <>
                    <ToolNumber
                      label={t("From the left (px)")}
                      stacked
                      min={0}
                      max={16384}
                      value={transformX}
                      onChange={setTransformX}
                    />
                    <ToolNumber
                      label={t("From the top (px)")}
                      stacked
                      min={0}
                      max={16384}
                      value={transformY}
                      onChange={setTransformY}
                    />
                  </>
                )}
              </div>
            )}
            {transformOp === "resize" && (
              <>
                <ToolSelect
                  label={t("Fit")}
                  value={transformFit}
                  onChange={setTransformFit}
                  options={namedChoices(capabilities?.transform_fits, TOOL_CHOICES.FITS, t)}
                />
                <ToolSelect
                  label={t("Method")}
                  value={transformInterp}
                  onChange={setTransformInterp}
                  options={namedChoices(
                    capabilities?.transform_interpolations,
                    TOOL_CHOICES.SCALING,
                    t,
                  )}
                />
                {transformInterp === "amd-fsr" && (
                  <ToolSelect
                    label={t("AMD FSR version")}
                    value={transformFsrVer}
                    onChange={setTransformFsrVer}
                    options={(
                      capabilities?.transform_fsr_versions || ["fsr4", "fsr3", "fsr2", "fsr1"]
                    ).map((id) => ({ value: id, label: id.replace(/^fsr/, "FSR ") }))}
                  />
                )}
              </>
            )}
            {transformOp === "rotate" && (
              <ToolSelect
                label={t("Rotation")}
                value={transformRotation}
                onChange={setTransformRotation}
                options={namedChoices(
                  capabilities?.transform_rotations?.filter((id) => id !== "none"),
                  TOOL_CHOICES.TURNS,
                  t,
                )}
              />
            )}
            {transformOp === "flip" && (
              <ToolSelect
                label={t("Direction")}
                value={transformFlip}
                onChange={setTransformFlip}
                options={namedChoices(capabilities?.transform_flips, TOOL_CHOICES.FLIPS, t)}
              />
            )}
            {transformOp === "straighten" && (
              <ToolSlider
                label={t("Angle")}
                min={-45}
                max={45}
                step={0.5}
                value={transformAngle}
                shown={`${transformAngle}°`}
                onChange={setTransformAngle}
              />
            )}
            {transformOp === "pad" && (
              <>
                {marginFields}
                <ToolSelect
                  label={t("Padding style")}
                  value={transformPaddingStyle}
                  onChange={setTransformPaddingStyle}
                  options={namedChoices(
                    capabilities?.transform_padding_styles,
                    TOOL_CHOICES.BORDERS,
                    t,
                  )}
                />
                {transformPaddingStyle === "color" && (
                  <ToolColor
                    label={t("Color")}
                    value={transformPaddingColor}
                    onChange={setTransformPaddingColor}
                  />
                )}
              </>
            )}
          </>
        )}

        {action === "image-color" && (
          <>
            <ToolSelect
              label={t("Color operation")}
              value={colorOp}
              onChange={setColorOp}
              options={namedChoices(
                capabilities?.color_operations?.filter((id) => id !== "sdr-to-hdr"),
                TOOL_CHOICES.COLORS,
                t,
              )}
            />
            {(colorOp === "blend" || colorOp === "transfer") && (
              <>
                <MediaDropZone
                  kind="image"
                  label={t("Second picture")}
                  accept="image/*"
                  pickFromGallery
                  required
                  value={colorRef}
                  onChange={setColorRef}
                />
                {colorOp === "blend" ? (
                  <>
                    <ToolSelect
                      label={t("Blend mode")}
                      value={colorBlendMode}
                      onChange={setColorBlendMode}
                      options={namedChoices(
                        capabilities?.color_blend_modes,
                        TOOL_CHOICES.BLENDS,
                        t,
                      )}
                    />
                    <ToolSlider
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
                    <ToolSelect
                      label={t("Method")}
                      value={colorTransferMethod}
                      onChange={setColorTransferMethod}
                      options={namedChoices(
                        capabilities?.color_transfer_methods,
                        TOOL_CHOICES.TRANSFERS,
                        t,
                      )}
                    />
                    <ToolSlider
                      label={t("Strength")}
                      min={0}
                      max={1}
                      step={0.05}
                      value={colorTransferStrength}
                      onChange={setColorTransferStrength}
                    />
                  </>
                )}
              </>
            )}
            {colorOp === "quantize" && (
              <>
                <ToolNumber
                  label={t("Number of colors")}
                  min={2}
                  max={256}
                  value={colorQuantizeColors}
                  onChange={setColorQuantizeColors}
                />
                <ToolSelect
                  label={t("Transitions")}
                  value={colorQuantizeDither}
                  onChange={setColorQuantizeDither}
                  options={namedChoices(capabilities?.color_dithers, TOOL_CHOICES.DITHERS, t)}
                />
              </>
            )}
            {colorOp === "text-overlay" && (
              <>
                <ToolField label={t("Text")} stacked>
                  <input
                    type="text"
                    value={colorText}
                    onChange={(e) => setColorText(e.target.value)}
                    placeholder={t("Overlay caption text")}
                    className="rf-input h-8 w-full px-2 text-xs"
                  />
                </ToolField>
                <ToolNumber
                  label={t("Text size (% of the height)")}
                  min={0.5}
                  max={50}
                  step={0.5}
                  value={colorTextSize}
                  onChange={setColorTextSize}
                />
                <div className="grid grid-cols-2 gap-2">
                  <ToolSelect
                    label={t("Position")}
                    value={colorTextPos}
                    onChange={setColorTextPos}
                    options={namedChoices(["top", "bottom"], TOOL_CHOICES.PLACES, t)}
                  />
                  <ToolSelect
                    label={t("Alignment")}
                    value={colorTextAlign}
                    onChange={setColorTextAlign}
                    options={namedChoices(["left", "center", "right"], TOOL_CHOICES.PLACES, t)}
                  />
                </div>
                <ToolColor label={t("Color")} value={colorTextHex} onChange={setColorTextHex} />
              </>
            )}
            {colorOp === "morphology" && (
              <>
                <ToolSelect
                  label={t("Effect")}
                  value={colorMorphOp}
                  onChange={setColorMorphOp}
                  options={namedChoices(
                    capabilities?.color_morphology_operations,
                    TOOL_CHOICES.SHAPES,
                    t,
                  )}
                />
                <ToolNumber
                  label={t("Size (px)")}
                  min={1}
                  max={31}
                  step={2}
                  value={colorMorphKernel}
                  onChange={setColorMorphKernel}
                />
              </>
            )}
          </>
        )}

        {action === "image-mask" && (
          <>
            <ToolSelect
              label={t("Mask operation")}
              hint={paintsMask ? t("Works on what you paint in the picture.") : undefined}
              value={maskOp}
              onChange={setMaskOp}
              options={namedChoices(
                capabilities?.mask_operations?.filter((m) => m !== "composite"),
                TOOL_CHOICES.MASKS,
                t,
              )}
            />
            {maskOp === "grow" && (
              <>
                <ToolNumber
                  label={t("Expand (px)")}
                  min={-256}
                  max={256}
                  value={maskExpand}
                  onChange={setMaskExpand}
                />
                <ToolCheck
                  label={t("Tapered corners")}
                  checked={maskTapered}
                  onChange={setMaskTapered}
                />
              </>
            )}
            {maskOp === "feather" && (
              <div className="grid grid-cols-4 gap-2">
                {(
                  [
                    ["left", "Left"],
                    ["top", "Top"],
                    ["right", "Right"],
                    ["bottom", "Bottom"],
                  ] as const
                ).map(([edge, label]) => (
                  <ToolNumber
                    key={edge}
                    label={t(label)}
                    stacked
                    min={0}
                    max={16384}
                    value={maskMargins[edge]}
                    onChange={(value) => setMaskMargins((prev) => ({ ...prev, [edge]: value }))}
                  />
                ))}
              </div>
            )}
            {maskOp === "channel" && (
              <ToolSelect
                label={t("Color channel")}
                value={maskChannel}
                onChange={setMaskChannel}
                options={namedChoices(capabilities?.mask_channels, TOOL_CHOICES.CHANNELS, t)}
              />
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
              <ToolSlider
                label={t("Threshold")}
                min={0}
                max={1}
                step={0.05}
                value={maskThreshold}
                onChange={setMaskThreshold}
              />
            )}
            <ToolCheck label={t("Invert mask")} checked={maskInvert} onChange={setMaskInvert} />
          </>
        )}

        {/* Always in reach, however long the tool's settings are. */}
        <div className="-mx-4 space-y-2 border-t border-[var(--rf-border)] bg-[var(--rf-bg-elevated)] px-4 py-3 lg:sticky lg:bottom-0 lg:z-10">
          {action === "paint" ? (
            <p className="rf-hint">
              {t("Draw on the picture, then press Apply painting above it.")}
            </p>
          ) : lacksModel ? (
            <button
              type="button"
              onClick={() => useAppStore.getState().openModels("images", true)}
              className="rf-btn-primary flex h-10 w-full cursor-pointer items-center justify-center gap-2 text-sm"
            >
              <Download className="h-4 w-4" />
              {t("Find a model")}
            </button>
          ) : (
            <>
              {(snapshot ? problem : !opening) && !busy && (
                <p className="rf-hint">
                  {t(problem && snapshot ? problem : "Open a picture first.")}
                </p>
              )}
              <button
                type="button"
                onClick={() => void handleRun()}
                disabled={locked}
                className="rf-btn-primary flex h-10 w-full cursor-pointer items-center justify-center gap-2 text-sm"
              >
                {busy ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <Play className="h-4 w-4 fill-current" />
                )}
                {busy ? t(waits ? "Waiting for another job to finish..." : "Running...") : t("Run")}
              </button>
              {busy && ownJob && (
                <button
                  type="button"
                  onClick={() => void cancelJob(ownJob.job_id).catch(() => undefined)}
                  className="rf-btn-secondary flex h-10 w-full cursor-pointer items-center justify-center gap-2 text-sm"
                >
                  <Square className="h-3.5 w-3.5 fill-current" />
                  {t("Stop")}
                </button>
              )}
            </>
          )}
          {notice && !busy && (
            <p role="status" className="text-xs text-[var(--rf-text-muted)]">
              {notice}
            </p>
          )}
        </div>

        {task && (
          <button
            type="button"
            aria-expanded={false}
            onClick={() => setTaskId(null)}
            className={`${quiet} w-full justify-center`}
          >
            <SlidersHorizontal className="h-3.5 w-3.5" />
            {t("All tools and settings")}
          </button>
        )}
        {!task && !wf?.active && (
          <CollapsibleSection title={t("Guided workflow")}>
            <GuidedStarts disabled={locked} onStart={(start) => void guide("start", start)} />
          </CollapsibleSection>
        )}
        {histogram && <Histogram data={histogram} onClose={() => setHistogram(null)} />}
        <div className="h-px" />
      </aside>

      {galleryPicker}
    </div>
  );
};
