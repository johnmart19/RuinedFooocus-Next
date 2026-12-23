import React, { useEffect, useEffectEvent, useRef, useState } from "react";
import {
  ChevronDown,
  Send,
  Square,
  Paperclip,
  Image as ImageIcon,
  Loader2,
  Bot,
  User,
  Power,
  Play,
  SlidersHorizontal,
  Plus,
  Pencil,
  Trash2,
  X,
  Copy,
  RotateCcw,
  MessageSquarePlus,
  Sparkles,
  FolderOpen,
  Wand2,
  Mic,
  MicOff,
  Volume2,
  VolumeX,
  AudioLines,
  Settings2,
  History,
} from "lucide-react";
import {
  apiFetch,
  getActiveLocale,
  getApiBaseUrl,
  getSessionToken,
  mediaUrl,
  uploadMedia,
} from "@/api/client";
import type { AssistantItem, ChatModelItem, GalleryItem, GenerationJob } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { ChatMarkdown } from "@/components/chat/ChatMarkdown";
import { ChatJobCard } from "@/components/chat/ChatJobCard";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { generateModels } from "@/lib/workspaceCapabilities";
import { downloadLabel } from "@/lib/toolDownloads";
import { useResultActions } from "@/hooks/useResultActions";
import { startRecording, speechParts, type Recording } from "@/lib/voice";
import { VoiceSettings } from "@/components/chat/VoiceSettings";
import { loadVoicePrefs, type VoicePrefs, type VoiceStatus } from "@/lib/voicePrefs";
import { ContextMeter } from "@/components/chat/ContextMeter";
import { MemoryPanel } from "@/components/chat/MemoryPanel";
import { needsCompaction, splitForCompaction, type ContextUsage } from "@/lib/chatContext";
import {
  chatJobIds,
  chatTitle,
  currentChatId,
  deleteChat,
  forgetEarlierJobs,
  loadChats,
  needsRepair,
  newChatId,
  saveChat,
  sentByPage,
  verdictWords,
  withThoughtOpened,
  type SavedChat,
} from "@/lib/chatHistory";

interface AttachmentSourceRef {
  id?: string;
  name?: string;
  start?: number;
  end?: number;
  page?: number;
}

interface ChatMsg {
  role: "user" | "assistant";
  content: string;
  images?: string[];
  reasoning?: string;
  sources?: AttachmentSourceRef[];
  promptProposal?: { prompt: string };
  /** Why this reply stopped or never started; shown in the reply, not sent back. */
  failed?: string;
  /** The compacted older messages: sent as part of the system prompt. */
  summary?: boolean;
  /** Summarized by a compaction: still shown, no longer sent to the model. */
  compacted?: boolean;
  /** Sent by the page itself, see sentByPage. */
  auto?: boolean;
}

interface VisionReviewerOption {
  value: string;
  label: string;
  kind: string;
  /** A captioner: whether its model is here, and what its first-use download takes. */
  installed?: boolean;
  bytes?: number | null;
  vram_bytes?: number | null;
}

interface CatalogueVariant {
  label: string;
  value: string;
  installed: boolean;
  vision?: boolean | null;
  category?: "chat" | "vision";
}

interface CatalogueGroup {
  name: string;
  label: string;
  variants: CatalogueVariant[];
}

interface ChatModelsResponse {
  models: ChatModelItem[];
  drafter_choices?: Record<string, string>;
  catalogue?: CatalogueGroup[];
  projectors: string[];
  selected: string;
  selected_projector?: string;
  active_model: string | null;
  image_tools_too_small?: boolean;
  runtime_snapshot?: Record<string, unknown> | null;
  load_state?: Record<string, unknown> | null;
  vision_projector: string | null;
  model_has_vision?: boolean;
  vision_reviewers?: VisionReviewerOption[];
  moe_cache?: Record<string, unknown>;
  runtime_info?: Record<string, unknown>;
  xllamacpp_backend?: string;
}

const renderMessageContent = (
  content: string,
  reasoning: string | undefined,
  onOpenEditor: (pathOrUrl: string) => void,
  thinkingLabel: string,
  onJobDone?: (job: GenerationJob) => void,
): React.ReactNode => {
  // Split <think>...</think> reasoning sections (also handles unclosed streaming <think>)
  const segments: Array<{ kind: "text" | "think"; body: string }> = [];
  if (reasoning && reasoning.trim()) {
    segments.push({ kind: "think", body: reasoning });
  }
  let rest = withThoughtOpened(content);
  while (rest.length > 0) {
    const startIdx = rest.indexOf("<think>");
    if (startIdx === -1) {
      segments.push({ kind: "text", body: rest });
      break;
    }
    if (startIdx > 0) {
      segments.push({ kind: "text", body: rest.slice(0, startIdx) });
    }
    const afterStart = rest.slice(startIdx + 7);
    const endIdx = afterStart.indexOf("</think>");
    if (endIdx === -1) {
      segments.push({ kind: "think", body: afterStart });
      break;
    }
    segments.push({ kind: "think", body: afterStart.slice(0, endIdx) });
    rest = afterStart.slice(endIdx + 8);
  }

  return segments.map((seg, idx) => {
    if (seg.kind === "think") {
      return (
        <details
          key={idx}
          className="my-1.5 rounded-lg border border-[var(--rf-border)] bg-[var(--rf-bg-input)] px-2.5 py-1.5 text-xs text-[var(--rf-text-muted)]"
        >
          <summary className="cursor-pointer font-medium select-none">{thinkingLabel}</summary>
          <div className="mt-1.5 whitespace-pre-wrap text-[0.6875rem] leading-relaxed">
            {seg.body.trim()}
          </div>
        </details>
      );
    }

    // A media tool's job ([[rf-job:12]]) shows live, then as its player or viewer.
    const parts = seg.body.split(/\[\[rf-job:(-?\d+)\]\]/);
    return (
      <React.Fragment key={idx}>
        {parts.map((part, i) =>
          i % 2 === 1 ? (
            <ChatJobCard
              key={i}
              jobId={Number(part)}
              onOpenEditor={onOpenEditor}
              onDone={onJobDone}
            />
          ) : part.trim() ? (
            <ChatMarkdown key={i} text={part} onOpenEditor={onOpenEditor} />
          ) : null,
        )}
      </React.Fragment>
    );
  });
};

export const ChatPage: React.FC = () => {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  // Voice chat: the microphone fills the message box (audio.cpp speech recognition);
  // replies may be read aloud (audio.cpp text to speech); voice mode does both
  // hands-free, listening again after each spoken reply.
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus | null>(null);
  const [voicePrefs, setVoicePrefs] = useState<VoicePrefs>(loadVoicePrefs);
  const [voicePanel, setVoicePanel] = useState(false);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [readAloud, setReadAloud] = useState(
    () => localStorage.getItem("rf_chat_read_aloud") === "1",
  );
  const [voiceMode, setVoiceMode] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const recordingRef = useRef<Recording | null>(null);
  const speechRunRef = useRef(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const voiceModeRef = useRef(false);
  const pushToast = useAppStore((s) => s.pushToast);
  const actions = useResultActions();
  const bootstrap = useAppStore((s) => s.bootstrap);
  const openInEditor = useAppStore((s) => s.openInEditor);
  const replayInCreate = useAppStore((s) => s.replayInCreate);
  const chatStatusTick = useAppStore((s) => s.chatStatusTick);

  const [models, setModels] = useState<ChatModelItem[]>([]);
  // Until the first list arrives, "no models" would be a false claim.
  const [modelsLoaded, setModelsLoaded] = useState(false);
  const [catalogue, setCatalogue] = useState<CatalogueGroup[]>([]);
  const [projectors, setProjectors] = useState<string[]>([]);
  const [selectedModel, setSelectedModel] = useState("");
  const [selectedProjector, setSelectedProjector] = useState("Auto");
  // Per model, saved in Settings (llm_drafter_choice); applies on the next load.
  const [drafterChoices, setDrafterChoices] = useState<Record<string, string>>({});
  const [activeModel, setActiveModel] = useState<string | null>(null);
  const [toolsTooSmall, setToolsTooSmall] = useState(false);
  // A model loaded from elsewhere (another tab, the API, MCP) becomes the picker's
  // choice too, so the picker and the loaded-model chip agree.
  const activeName = activeModel ? activeModel.split(/[\\/]/).pop() || "" : "";
  const [followedModel, setFollowedModel] = useState("");
  if (activeName && activeName !== followedModel) {
    setFollowedModel(activeName);
    setSelectedModel(activeName);
  }
  const [activeProjector, setActiveProjector] = useState<string | null>(null);
  const [modelHasVision, setModelHasVision] = useState(false);
  const [visionReviewers, setVisionReviewers] = useState<VisionReviewerOption[]>([]);
  const [visionReviewer, setVisionReviewer] = useState("auto");
  const [imageDetail, setImageDetail] = useState<"standard" | "high">("standard");
  const [moeCache, setMoeCache] = useState<Record<string, unknown> | null>(null);
  const [llamaBackend, setLlamaBackend] = useState("Auto");
  // A load or unload is busy until it fails, finishes, or the next chat status event arrives.
  const [busyAtTick, setBusyAtTick] = useState<number | null>(null);
  const modelBusy = busyAtTick === chatStatusTick;
  const setModelBusy = (busy: boolean) => setBusyAtTick(busy ? chatStatusTick : null);

  const [assistants, setAssistants] = useState<AssistantItem[]>([]);
  const [selectedAssistant, setSelectedAssistant] = useState("__normal__");
  const [startupAssistant, setStartupAssistant] = useState("__normal__");
  const startupApplied = useRef(false);
  // What Chat may make when asked (image, video, 3D, audio), each on its own; none
  // is plain text chat. Kept between visits.
  const [makes, setMakes] = useState<string[]>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("rf.chat.makes") || "null");
      return Array.isArray(saved) ? saved : [];
    } catch {
      return [];
    }
  });
  // With Draft only, Chat writes the image prompt and the reply offers it for the
  // Images page instead of making the picture.
  const [imageDraft, setImageDraft] = useState(
    () => localStorage.getItem("rf.chat.image_draft") === "on",
  );
  const imageOn = makes.includes("image");
  const imageToolMode: "text" | "run" = imageOn && !imageDraft ? "run" : "text";
  const updateCreatePrompt = imageOn && imageDraft;
  const mediaTools = makes.filter((m) => m !== "image");
  const toggleImageDraft = () =>
    setImageDraft((current) => {
      localStorage.setItem("rf.chat.image_draft", current ? "off" : "on");
      return !current;
    });
  const [visionOn, setVisionOn] = useState(() => localStorage.getItem("rf.chat.vision") !== "off");
  const toggleMedia = (media: string) =>
    setMakes((current) => {
      const next = current.includes(media)
        ? current.filter((m) => m !== media)
        : [...current, media];
      localStorage.setItem("rf.chat.makes", JSON.stringify(next));
      return next;
    });
  // A media kind Chat may make but has no model for yet: say so, with the way to one.
  const installedFor = (media: string) =>
    media === "audio"
      ? generateModels(bootstrap?.checkpoints, "audio", "comfyui").length +
        generateModels(bootstrap?.checkpoints, "audio", "audiocpp").length
      : generateModels(
          bootstrap?.checkpoints,
          media === "image" ? "images" : (media as "video" | "3d"),
          "comfyui",
        ).length;
  const toggleVision = () =>
    setVisionOn((current) => {
      localStorage.setItem("rf.chat.vision", current ? "off" : "on");
      return !current;
    });
  // After making an image, the model looks at it and says whether it fits.
  const [reviewOn, setReviewOn] = useState(() => localStorage.getItem("rf.chat.review") !== "off");
  const toggleReview = () =>
    setReviewOn((current) => {
      localStorage.setItem("rf.chat.review", current ? "off" : "on");
      return !current;
    });

  // Sampling & Reasoning controls
  const [samplingOpen, setSamplingOpen] = useState(false);
  const [temperature, setTemperature] = useState(0.7);
  // Reasoning models think before answering; 1024 tokens often ended them mid-thought.
  const [maxTokens, setMaxTokens] = useState(4096);
  const [topP, setTopP] = useState(0.95);
  const [topK, setTopK] = useState(40);
  const [repeatPenalty, setRepeatPenalty] = useState(1.1);
  const [minP, setMinP] = useState(0.05);
  const defaultReasoningEffort = String(
    bootstrap?.defaults?.llm_chat_reasoning_effort || "Auto",
  ).toLowerCase();
  const [reasoningEffortOverride, setReasoningEffortOverride] = useState<string | null>(null);
  const reasoningEffort = reasoningEffortOverride ?? defaultReasoningEffort;

  // Assistant Editor Modal
  const [assistantModalOpen, setAssistantModalOpen] = useState(false);
  const [editIdentity, setEditIdentity] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [editSystem, setEditSystem] = useState("");
  const [editAvatarData, setEditAvatarData] = useState<string | null>(null);
  const [savingAssistant, setSavingAssistant] = useState(false);

  // The open conversation, kept in the browser and restored after a reload.
  const [chatId, setChatId] = useState(() => currentChatId() || newChatId());
  const [messages, setMessages] = useState<ChatMsg[]>(
    () => loadChats<ChatMsg>().find((chat) => chat.id === currentChatId())?.messages ?? [],
  );
  const [historyOpen, setHistoryOpen] = useState(false);
  // What the last turn used of the model's context (kept with the chat).
  const [contextUsage, setContextUsage] = useState<ContextUsage | null>(
    () =>
      (
        loadChats<ChatMsg>().find((chat) => chat.id === currentChatId()) as
          (SavedChat<ChatMsg> & { usage?: ContextUsage }) | undefined
      )?.usage ?? null,
  );
  const [compacting, setCompacting] = useState(false);
  // The reply handler (defined first) reaches compactNow through this.
  const compactRef = useRef<((list: ChatMsg[]) => Promise<ChatMsg[]>) | null>(null);
  const [memoryOn, setMemoryOn] = useState(() => localStorage.getItem("rf.chat.memory") !== "off");
  const [memoryTick, setMemoryTick] = useState(0);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const compactAt = Number(bootstrap?.defaults?.llm_chat_compact_at ?? 75);
  const setCompactAt = async (value: number) => {
    try {
      await apiFetch("/api/v1/settings", {
        method: "PUT",
        body: JSON.stringify({ values: { llm_chat_compact_at: value } }),
      });
      await refreshBootstrap();
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Failed"));
    }
  };
  const historyRef = useRef<HTMLDivElement | null>(null);
  // Recent chats closes on a click outside it or Escape.
  useEffect(() => {
    if (!historyOpen) return;
    const close = (event: Event) => {
      if (
        event instanceof KeyboardEvent
          ? event.key === "Escape"
          : !historyRef.current?.contains(event.target as Node)
      )
        setHistoryOpen(false);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, [historyOpen]);
  const [savedChats, setSavedChats] = useState<SavedChat<ChatMsg>[]>([]);
  const serverRun = bootstrap?.server_run;
  // The messages this page began with. A job started before the server answered is new:
  // it was called gone too, and ran on unseen.
  const restoredCount = useRef(messages.length);
  const savedRun = useRef(loadChats().find((chat) => chat.id === currentChatId())?.run);
  // Job numbers restart with the backend: a chat saved in an earlier run must not show
  // (or review again) whatever job now has its number.
  useEffect(() => {
    if (!serverRun) return;
    if (savedRun.current && savedRun.current !== serverRun) {
      // oxlint-disable-next-line react/set-state-in-effect -- once, when the backend run is known
      setMessages((current) => forgetEarlierJobs(current, restoredCount.current));
    }
    savedRun.current = serverRun;
  }, [serverRun]);
  useEffect(() => {
    const timer = window.setTimeout(() => {
      saveChat<ChatMsg>({
        id: chatId,
        // A chat keeps its first title: compaction removes the first message.
        title:
          loadChats<ChatMsg>().find((chat) => chat.id === chatId)?.title || chatTitle(messages),
        updated: Date.now(),
        run: serverRun,
        messages,
        usage: contextUsage,
      } as SavedChat<ChatMsg>);
    }, 600);
    return () => window.clearTimeout(timer);
  }, [chatId, messages, serverRun, contextUsage]);
  const [input, setInput] = useState("");
  // The message box height: dragged on its top edge, remembered between visits.
  const [composerHeight, setComposerHeight] = useState(() => {
    const saved = Number(localStorage.getItem("rf.chat.composerHeight"));
    return Number.isFinite(saved) && saved >= 48 ? saved : 64;
  });
  const startComposerResize = (event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    const startY = event.clientY;
    const startHeight = composerHeight;
    let latest = startHeight;
    const move = (moveEvent: PointerEvent) => {
      latest = Math.round(
        Math.min(window.innerHeight * 0.6, Math.max(48, startHeight + startY - moveEvent.clientY)),
      );
      setComposerHeight(latest);
    };
    const stop = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", stop);
      localStorage.setItem("rf.chat.composerHeight", String(latest));
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", stop);
  };
  const [attachedImages, setAttachedImages] = useState<string[]>([]);
  // Uploads are stored under a random name; the chip shows the user's own.
  const [imageNames, setImageNames] = useState<Record<string, string>>({});
  // Uploaded documents: the stored path and the file's own name (shown and cited).
  const [attachedDocs, setAttachedDocs] = useState<Array<{ path: string; name: string }>>([]);
  const [streaming, setStreaming] = useState(false);
  const [galleryPickerOpen, setGalleryPickerOpen] = useState(false);
  const [galleryItems, setGalleryItems] = useState<GalleryItem[]>([]);
  const [galleryLoading, setGalleryLoading] = useState(false);

  const threadEndRef = useRef<HTMLDivElement | null>(null);

  const refreshModels = async () => {
    try {
      const res = await apiFetch<ChatModelsResponse>("/api/v1/chat/models");
      setModels(res.models || []);
      setModelsLoaded(true);
      setCatalogue(res.catalogue || []);
      setProjectors(res.projectors || []);
      setActiveModel(res.active_model || null);
      setToolsTooSmall(Boolean(res.image_tools_too_small));
      setActiveProjector(res.vision_projector || null);
      setModelHasVision(Boolean(res.model_has_vision));
      setVisionReviewers(res.vision_reviewers || []);
      setMoeCache(res.moe_cache || null);
      if (res.xllamacpp_backend) setLlamaBackend(res.xllamacpp_backend);
      if (res.selected_projector) setSelectedProjector(res.selected_projector);
      if (res.drafter_choices) setDrafterChoices(res.drafter_choices);
      const firstCatVal = res.catalogue?.[0]?.variants?.[0]?.value || "";
      // The model last picked here, even if it was never loaded with the Load button.
      const picked = localStorage.getItem("rf.chat.model");
      const last = res.models.some((m) => m.name === picked || m.path === picked) ? picked : "";
      setSelectedModel(
        (prev) => prev || last || res.selected || res.models[0]?.name || firstCatVal || "",
      );
    } catch {
      // keep existing
    }
  };

  const refreshAssistants = async () => {
    try {
      const res = await apiFetch<{ assistants: AssistantItem[]; startup?: string }>(
        "/api/v1/chat/assistants",
      );
      setAssistants(res.assistants || []);
      setStartupAssistant(res.startup || "__normal__");
      // The first time only: an open conversation keeps its assistant.
      if (!startupApplied.current) {
        startupApplied.current = true;
        if (res.startup && !messages.length) setSelectedAssistant(res.startup);
      }
    } catch {
      // ignore
    }
  };

  // Effects call the refreshers through Effect Events, so they always see current state.
  const loadOnOpen = useEffectEvent(() => {
    refreshModels();
    refreshAssistants();
  });
  const onChatStatus = useEffectEvent(() => {
    refreshModels();
  });

  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- false positive: the refreshers only set state after their await
    loadOnOpen();
  }, []);

  // A chat status event refreshes the model state.
  useEffect(() => {
    if (chatStatusTick > 0) {
      // oxlint-disable-next-line react/set-state-in-effect -- false positive: refreshModels only sets state after its await
      onChatStatus();
    }
  }, [chatStatusTick]);

  useEffect(() => {
    threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const currentAssistantObj = assistants.find((a) => a.identity === selectedAssistant);
  // General chat keeps the plain icon.
  const assistantPicture =
    selectedAssistant !== "__normal__" && currentAssistantObj?.avatar_url
      ? `${mediaUrl(currentAssistantObj.avatar_url)}&thumb=1`
      : "";
  // Whether the chosen model reads pictures itself: only then (or for a file RF does
  // not know, when projectors exist) does picking a projector mean anything.
  const selectedVision = (() => {
    const local = models.find((m) => m.name === selectedModel || m.path === selectedModel);
    if (local) return local.vision ?? null;
    for (const group of catalogue) {
      const variant = group.variants.find((v) => v.value === selectedModel);
      if (variant) return variant.vision ?? null;
    }
    return null;
  })();
  const showProjector =
    selectedVision === true || (selectedVision === null && projectors.length > 0);
  // Review looks at the images Chat made, so it needs Image on and not Draft only.
  const reviewAllowed = imageToolMode === "run";
  const toolButton = (on: boolean, allowed: boolean) =>
    `px-2 py-1 rounded ${
      !allowed
        ? "text-[var(--rf-text-dim)] opacity-50 cursor-not-allowed"
        : on
          ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-medium cursor-pointer"
          : "text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] cursor-pointer"
    }`;

  const selectedModelItem = models.find(
    (m) => m.name === selectedModel || m.path === selectedModel,
  );
  const drafterChoice = (selectedModelItem && drafterChoices[selectedModelItem.name]) || "Auto";
  const chooseDrafter = async (value: string) => {
    if (!selectedModelItem) return;
    const next = { ...drafterChoices, [selectedModelItem.name]: value };
    setDrafterChoices(next);
    try {
      await apiFetch("/api/v1/settings", {
        method: "PUT",
        body: JSON.stringify({ values: { llm_drafter_choice: next } }),
      });
      pushToast("info", t("Drafter saved: it is used the next time this model loads."));
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Could not save the drafter."));
    }
  };

  // Phone width: whether the model and assistant settings are open.
  const [setupOpen, setSetupOpen] = useState(false);
  const [benchRunning, setBenchRunning] = useState(false);
  const findFastest = async () => {
    if (!selectedModelItem) return;
    setBenchRunning(true);
    try {
      await apiFetch("/api/v1/chat/drafter-benchmark", {
        method: "POST",
        body: JSON.stringify({ model: selectedModelItem.name }),
      });
      pushToast("info", t("Measuring drafters: Chat is unloaded until this ends."));
      type Bench = {
        running: boolean;
        error?: string | null;
        result?: {
          best: string;
          results: Array<{
            choice: string;
            label: string;
            tokens_per_second?: number;
            failed?: boolean;
          }>;
        } | null;
      };
      let state: Bench = { running: true };
      while (state.running) {
        await new Promise((resolve) => setTimeout(resolve, 2000));
        state = await apiFetch<Bench>("/api/v1/chat/drafter-benchmark");
      }
      if (state.error || !state.result) {
        pushToast("error", state.error || t("The measurement did not finish."));
        return;
      }
      const summary = state.result.results
        .map((row) =>
          row.failed ? `${row.label}: -` : `${row.label}: ${row.tokens_per_second} tok/s`,
        )
        .join(", ");
      const best =
        state.result.best === "None"
          ? t("No drafter")
          : (state.result.results.find((row) => row.choice === state.result!.best)?.label ??
            state.result.best);
      pushToast("success", t("Fastest: {best} ({summary})", { best, summary }));
      setDrafterChoices((prev) => ({ ...prev, [selectedModelItem.name]: state.result!.best }));
      await refreshModels();
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Could not measure."));
    } finally {
      setBenchRunning(false);
    }
  };

  const selectedIsInstalled =
    models.some((m) => m.name === selectedModel || m.path === selectedModel) ||
    catalogue.some((g) => g.variants.some((v) => v.value === selectedModel && v.installed));

  const handleLoadModel = async () => {
    if (!selectedModel || modelBusy) return;
    setModelBusy(true);
    try {
      await apiFetch("/api/v1/chat/load", {
        method: "POST",
        body: JSON.stringify({
          model: selectedModel,
          projector: selectedProjector === "Auto" ? "Auto" : selectedProjector || null,
        }),
      });
      pushToast(
        "info",
        selectedIsInstalled
          ? `${t("Loading chat model")}: ${selectedModel}`
          : `${t("Preparing & loading GGUF")}: ${selectedModel}`,
      );
      setTimeout(refreshModels, 2000);
    } catch (err) {
      setModelBusy(false);
      pushToast("error", err instanceof Error ? err.message : "Failed to load chat model.");
    }
  };

  const handleUnloadModel = async () => {
    setModelBusy(true);
    try {
      await apiFetch("/api/v1/chat/unload", { method: "POST" });
      pushToast("info", t("Unloading chat model..."));
      setTimeout(refreshModels, 800);
    } finally {
      setModelBusy(false);
    }
  };

  const openAssistantModal = (mode: "create" | "edit") => {
    if (mode === "edit" && currentAssistantObj) {
      setEditIdentity(currentAssistantObj.identity);
      setEditName(currentAssistantObj.name);
      setEditSystem(currentAssistantObj.system);
      setEditAvatarData(null);
    } else {
      setEditIdentity(null);
      setEditName("");
      setEditSystem("");
      setEditAvatarData(null);
    }
    setAssistantModalOpen(true);
  };

  const handleSaveAssistant = async () => {
    if (!editName.trim() || savingAssistant) return;
    setSavingAssistant(true);
    try {
      const res = await apiFetch<{ identity: string }>("/api/v1/chat/assistants", {
        method: "POST",
        body: JSON.stringify({
          identity: editIdentity,
          name: editName.trim(),
          system: editSystem,
          avatar_data: editAvatarData,
        }),
      });
      await refreshAssistants();
      setSelectedAssistant(res.identity);
      setAssistantModalOpen(false);
      pushToast("success", t("Saved assistant."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not save assistant.");
    } finally {
      setSavingAssistant(false);
    }
  };

  const saveStartupAssistant = async (identity: string) => {
    try {
      await apiFetch("/api/v1/chat/assistants/startup", {
        method: "PUT",
        body: JSON.stringify({ identity }),
      });
      setStartupAssistant(identity);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const handleDeleteAssistant = async () => {
    if (!editIdentity || !editIdentity.startsWith("user:")) return;
    if (
      !window.confirm(
        t("Delete the assistant {name} and what it remembers? This cannot be undone.", {
          name: editName,
        }),
      )
    )
      return;
    try {
      await apiFetch(`/api/v1/chat/assistants/${encodeURIComponent(editIdentity)}`, {
        method: "DELETE",
      });
      await refreshAssistants();
      setSelectedAssistant("__normal__");
      setAssistantModalOpen(false);
      pushToast("success", t("Deleted assistant."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not delete assistant.");
    }
  };

  const handleOpenImageInEditor = (src: string) => {
    try {
      if (src.includes("path=")) {
        const parsed = new URL(src, "http://localhost");
        const pathParam = parsed.searchParams.get("path");
        if (pathParam) {
          openInEditor(pathParam);
          return;
        }
      }
    } catch {
      // fall through
    }
    openInEditor(src);
  };

  const handleAttachLatestImage = async () => {
    try {
      const res = await apiFetch<{ items: GalleryItem[] }>(
        "/api/v1/gallery?page_size=1&kind=image",
      );
      const first = res.items?.[0];
      if (!first?.path) {
        pushToast("warning", t("No generated images in Gallery yet."));
        return;
      }
      setAttachedImages((prev) => (prev.includes(first.path) ? prev : [...prev, first.path]));
    } catch (err) {
      pushToast(
        "error",
        err instanceof Error ? err.message : "Could not load latest Gallery image.",
      );
    }
  };

  const openGalleryPicker = async () => {
    setGalleryPickerOpen(true);
    setGalleryLoading(true);
    try {
      const res = await apiFetch<{ items: GalleryItem[] }>(
        "/api/v1/gallery?page_size=48&kind=image",
      );
      setGalleryItems(res.items || []);
    } catch {
      setGalleryItems([]);
    } finally {
      setGalleryLoading(false);
    }
  };

  const streamCompletion = async (
    historyForApi: ChatMsg[],
    imgs: string[],
    docs: Array<{ path: string; name: string }>,
  ): Promise<string> => {
    stoppedRef.current = false;
    setMessages([...historyForApi, { role: "assistant", content: "" }]);
    setStreaming(true);

    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      const token = getSessionToken();
      if (token) headers["X-RF-Token"] = token;
      headers["X-RF-Locale"] = getActiveLocale();

      const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/completions`, {
        method: "POST",
        headers,
        credentials: "include",
        body: JSON.stringify({
          model: selectedModel || undefined,
          messages: historyForApi
            // A reply that failed before any words is not part of the conversation.
            .filter((m) => !m.compacted && !(m.failed && !m.content))
            .map((m) => ({
              role: m.role,
              content: m.content,
              ...(m.summary ? { summary: true } : {}),
            })),
          assistant: selectedAssistant,
          memory: memoryOn,
          image_tool_mode: imageToolMode,
          media_tools: mediaTools,
          vision: visionOn,
          review_results: reviewOn,
          vision_reviewer: visionReviewer,
          image_detail: imageDetail,
          force_image: false,
          update_create_prompt: updateCreatePrompt,
          images: imgs,
          attachments: docs.map((doc) => doc.path),
          attachment_names: docs.map((doc) => doc.name),
          temperature,
          max_tokens: maxTokens,
          top_p: topP,
          top_k: topK,
          repeat_penalty: repeatPenalty,
          min_p: minP,
          reasoning_effort: reasoningEffort === "auto" ? null : reasoningEffort,
          stream: true,
        }),
      });
      if (!resp.ok || !resp.body) {
        let detail = `Chat failed (${resp.status})`;
        try {
          const errJson = await resp.json();
          if (errJson?.detail) detail = String(errJson.detail);
        } catch {
          // keep status message
        }
        throw new Error(detail);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let accumulated = "";
      let accumulatedReasoning = "";
      let sources: AttachmentSourceRef[] | undefined;
      let promptProposal: { prompt: string } | undefined;
      let latestUsage: ContextUsage | null = null;
      let cutOff = false;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        for (const line of lines) {
          const trimmed = line.trim();
          if (!trimmed.startsWith("data:")) continue;
          const dataStr = trimmed.slice(5).trim();
          if (dataStr === "[DONE]") continue;
          try {
            const parsed = JSON.parse(dataStr);
            if (parsed.error) {
              throw new Error(parsed.error);
            }
            if (Array.isArray(parsed.rf_attachment_sources)) {
              sources = parsed.rf_attachment_sources;
            }
            if (parsed.context && typeof parsed.context.prompt === "number") {
              latestUsage = parsed.context as ContextUsage;
              setContextUsage(latestUsage);
              continue;
            }
            if (parsed.prompt_proposal && typeof parsed.prompt_proposal.prompt === "string") {
              promptProposal = { prompt: parsed.prompt_proposal.prompt };
            }
            const deltaObj = parsed?.choices?.[0]?.delta;
            if (typeof deltaObj?.reasoning_content === "string") {
              accumulatedReasoning += deltaObj.reasoning_content;
            }
            if (typeof deltaObj?.content === "string") {
              accumulated += deltaObj.content;
            }
            if (typeof parsed.replace === "string") {
              // The turn started over after a tool call: its text so far is new.
              accumulated = parsed.replace;
            }
            const finalContent = parsed?.result?.choices?.[0]?.message?.content;
            if (parsed.done && typeof finalContent === "string") {
              accumulated = finalContent;
            }
            if (parsed?.choices?.[0]?.finish_reason === "length") cutOff = true;
            setMessages((prev) => {
              const copy = [...prev];
              copy[copy.length - 1] = {
                role: "assistant",
                content: accumulated,
                reasoning: accumulatedReasoning || undefined,
                sources,
                promptProposal,
              };
              return copy;
            });
          } catch (e) {
            if (e instanceof Error && e.message !== "Unexpected end of JSON input") {
              throw e;
            }
          }
        }
      }
      if (cutOff) {
        // Say why it stops mid-sentence or (a reasoning model) before its answer: the
        // context has no room left, or Max tokens ended it.
        const usage = latestUsage as ContextUsage | null;
        const full = usage?.context && usage.prompt + usage.reply >= usage.context * 0.98;
        const why = full
          ? t(
              "The context is full. Start a new chat, or choose a larger context window in Settings.",
            )
          : t(
              "The reply reached its token limit. Raise Max tokens in Sampling for a longer answer.",
            );
        accumulated += `${accumulated ? "\n\n" : ""}*${why}*`;
        setMessages((prev) => [
          ...prev.slice(0, -1),
          { ...prev[prev.length - 1], content: accumulated },
        ]);
      }
      if (!accumulated && !accumulatedReasoning) {
        // Stopped before the first word: say so instead of leaving an empty bubble.
        setMessages((prev) => {
          const next = [...prev];
          const last = next[next.length - 1];
          if (last?.role === "assistant")
            next[next.length - 1] = { ...last, failed: t("Stopped.") };
          return next;
        });
      }
      refreshModels();
      if (memoryOn) setMemoryTick((n) => n + 1);
      if (needsCompaction(latestUsage, compactAt, "", maxTokens)) {
        // Compact while the chat is idle, so the next message starts with room.
        window.setTimeout(() => void compactRef.current?.(messagesRef.current), 0);
      }
      if (voiceStatus?.tts && (readAloud || voiceModeRef.current)) {
        void speakReply(accumulated);
      } else if (voiceModeRef.current) {
        void startListening();
      }
      return accumulated;
    } catch (err) {
      const reason = err instanceof Error ? err.message : t("Chat request failed.");
      // The reply says why it stopped, so no empty bubble is left behind.
      setMessages((prev) => {
        const next = [...prev];
        const last = next[next.length - 1];
        if (last?.role === "assistant") next[next.length - 1] = { ...last, failed: reason };
        return next;
      });
      pushToast("error", reason);
      return "";
    } finally {
      setStreaming(false);
    }
  };

  /** Upload a file for the message; a refused one (empty, too large) says why. */
  const attach = async (file: File) => {
    try {
      return await uploadMedia(file);
    } catch (err) {
      pushToast("error", err instanceof Error ? t(err.message) : t("Failed"));
      return null;
    }
  };

  const refreshVoice = async () => {
    const fresh = await apiFetch<VoiceStatus>("/api/v1/chat/voice").catch(() => null);
    setVoiceStatus(fresh);
    return fresh;
  };
  useEffect(() => {
    let alive = true;
    apiFetch<VoiceStatus>("/api/v1/chat/voice")
      .then((fresh) => alive && setVoiceStatus(fresh))
      .catch(() => alive && setVoiceStatus(null));
    return () => {
      alive = false;
    };
  }, []);
  const changeVoicePrefs = (next: VoicePrefs) => {
    setVoicePrefs(next);
    localStorage.setItem("rf_chat_voice", JSON.stringify(next));
  };
  // The main language of speech: the chosen one, else the app's.
  const mainLanguage = () =>
    voicePrefs.language === "auto" ? locale.split("-")[0].toLowerCase() : voicePrefs.language;

  const voiceHeaders = (type: string) => {
    const headers: Record<string, string> = { "Content-Type": type };
    const token = getSessionToken();
    if (token) headers["X-RF-Token"] = token;
    headers["X-RF-Locale"] = getActiveLocale();
    return headers;
  };

  const errorDetail = async (resp: Response) => {
    try {
      const body = await resp.json();
      return String(body?.detail || resp.status);
    } catch {
      return String(resp.status);
    }
  };

  const stopSpeaking = () => {
    speechRunRef.current += 1;
    const audio = audioRef.current;
    audioRef.current = null;
    if (audio) {
      audio.pause();
      audio.dispatchEvent(new Event("ended"));
    }
    setSpeaking(false);
  };

  const fetchSpeech = async (text: string) => {
    const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/voice/speak`, {
      method: "POST",
      headers: voiceHeaders("application/json"),
      credentials: "include",
      // Each language of the text is read by a voice model that speaks it.
      body: JSON.stringify({
        text,
        language: mainLanguage(),
        model: voicePrefs.tts === "Auto" ? null : voicePrefs.tts,
        voice: voicePrefs.voice,
      }),
    });
    if (!resp.ok) throw new Error(await errorDetail(resp));
    return URL.createObjectURL(await resp.blob());
  };

  // Reads a reply aloud part by part: the next part is made while one plays.
  const speakReply = async (text: string) => {
    stopSpeaking();
    const run = speechRunRef.current;
    const words = text
      .replace(/<think>[\s\S]*?<\/think>/g, " ")
      .replace(/```[\s\S]*?```/g, " ")
      // The prompt shown in italics above an image is not read: the picture is.
      .replace(/\*[^*\n]+\*\s*(?=\n\s*!\[)/g, " ")
      .replace(/!\[[^\]]*\]\([^)]*\)/g, " ")
      .replace(/\[\[rf-job:\d+\]\]/g, " ");
    const parts = speechParts(words);
    if (!parts.length) {
      if (voiceModeRef.current) void startListening();
      return;
    }
    setSpeaking(true);
    try {
      let next = fetchSpeech(parts[0]);
      for (let index = 0; index < parts.length; index++) {
        const url = await next;
        if (run !== speechRunRef.current) {
          URL.revokeObjectURL(url);
          return;
        }
        if (index + 1 < parts.length) next = fetchSpeech(parts[index + 1]);
        await new Promise<void>((resolve) => {
          const audio = new Audio(url);
          audioRef.current = audio;
          audio.addEventListener("ended", () => resolve(), { once: true });
          audio.addEventListener("error", () => resolve(), { once: true });
          audio.play().catch(() => resolve());
        });
        URL.revokeObjectURL(url);
        if (run !== speechRunRef.current) return;
      }
    } catch (error) {
      pushToast(
        "error",
        t("Could not read the reply aloud: {reason}", {
          reason: error instanceof Error ? error.message : String(error),
        }),
      );
    } finally {
      if (run === speechRunRef.current) {
        setSpeaking(false);
        audioRef.current = null;
        if (voiceModeRef.current) void startListening();
      }
    }
  };

  const startListening = async () => {
    if (recordingRef.current) return;
    stopSpeaking();
    try {
      recordingRef.current = await startRecording({
        onLevel: setMicLevel,
        // Voice mode sends after a pause; the microphone button waits for a click.
        silenceMs: voiceModeRef.current ? 1300 : undefined,
        onSilence: () => void finishListening(),
        maxMs: 120000,
      });
      setRecording(true);
    } catch (error) {
      voiceModeRef.current = false;
      setVoiceMode(false);
      pushToast(
        "error",
        t("The microphone is not available: {reason}", {
          reason: error instanceof Error ? error.message : String(error),
        }),
      );
    }
  };

  const finishListening = async () => {
    const rec = recordingRef.current;
    if (!rec) return;
    recordingRef.current = null;
    setRecording(false);
    setMicLevel(0);
    const clip = await rec.stop();
    setTranscribing(true);
    try {
      const query = new URLSearchParams({
        language: voicePrefs.language,
        fallback: locale.split("-")[0].toLowerCase(),
        ...(voicePrefs.asr === "Auto" ? {} : { model: voicePrefs.asr }),
      });
      const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/voice/transcribe?${query}`, {
        method: "POST",
        headers: voiceHeaders("audio/wav"),
        credentials: "include",
        body: clip,
      });
      if (!resp.ok) throw new Error(await errorDetail(resp));
      const heard = String((await resp.json())?.text || "").trim();
      if (!heard) {
        if (voiceModeRef.current) void startListening();
        else pushToast("info", t("Nothing was heard."));
        return;
      }
      if (voiceModeRef.current) await handleSend(heard);
      else setInput((prev) => (prev.trim() ? `${prev.trimEnd()} ${heard}` : heard));
    } catch (error) {
      voiceModeRef.current = false;
      setVoiceMode(false);
      pushToast(
        "error",
        t("Could not transcribe the recording: {reason}", {
          reason: error instanceof Error ? error.message : String(error),
        }),
      );
    } finally {
      setTranscribing(false);
    }
  };

  const toggleVoiceMode = () => {
    const next = !voiceModeRef.current;
    voiceModeRef.current = next;
    setVoiceMode(next);
    if (next) {
      void startListening();
    } else {
      recordingRef.current?.cancel();
      recordingRef.current = null;
      setRecording(false);
      setMicLevel(0);
      stopSpeaking();
    }
  };

  // After a video or 3D job Chat started finishes, the chat model looks at a
  // picture of it (three frames, four views) and says whether it fits; on a FIX it
  // may make it again. At most MEDIA_REVIEWS per message the user sent.
  const MEDIA_REVIEWS = 2;
  const messagesRef = useRef(messages);
  useEffect(() => {
    messagesRef.current = messages;
  }, [messages]);
  const mediaReviewsRef = useRef(0);
  const stoppedRef = useRef(false);
  // Jobs in a restored chat were reviewed when they finished: never again.
  const [restoredJobs] = useState(() => new Set<number>(chatJobIds(messages)));
  const reviewedJobsRef = useRef(restoredJobs);
  const openChat = (chat: SavedChat<ChatMsg>) => {
    const shown =
      chat.run && chat.run !== serverRun ? forgetEarlierJobs(chat.messages) : chat.messages;
    for (const id of chatJobIds(shown)) reviewedJobsRef.current.add(id);
    setChatId(chat.id);
    setMessages(shown);
    restoredCount.current = 0; // Already sorted out above.
    setContextUsage((chat as SavedChat<ChatMsg> & { usage?: ContextUsage }).usage ?? null);
    setAttachedImages([]);
    setAttachedDocs([]);
    setHistoryOpen(false);
  };
  const [finishedJob, setFinishedJob] = useState<GenerationJob | null>(null);
  const reviewMediaJob = useEffectEvent((job: GenerationJob) => {
    if (!reviewOn || reviewedJobsRef.current.has(job.job_id)) return;
    reviewedJobsRef.current.add(job.job_id);
    const file = job.images.find((item) =>
      /\.(glb|gltf|mp4|webm|mov|mkv)$/i.test(item.filename || item.path),
    );
    if (!file || mediaReviewsRef.current >= MEDIA_REVIEWS) return;
    mediaReviewsRef.current += 1;
    const kind = /\.(glb|gltf)$/i.test(file.filename || file.path) ? t("3D") : t("Video");
    void (async () => {
      try {
        const preview = await apiFetch<{ path: string }>("/api/v1/chat/media-preview", {
          method: "POST",
          body: JSON.stringify({ path: file.path }),
        });
        const review: ChatMsg = {
          role: "user",
          content: t(
            "Check this {kind} result (pictures of it are attached) against my request. First line MATCH if it fits, otherwise FIX: and what to change, then make it again with the fix.",
            { kind },
          ),
          images: [preview.path],
          auto: true,
        };
        const asked = [...messagesRef.current, review];
        const verdict = await streamCompletion(asked, [preview.path], []);
        if (needsRepair(verdict) && !stoppedRef.current) {
          // It named the mistake and left the repair to the user: ask for it once.
          const repair: ChatMsg = {
            role: "user",
            content: t(
              "Make it again now with that fix: call the same tool with the complete corrected request.",
            ),
            auto: true,
          };
          await streamCompletion(
            [...asked, { role: "assistant", content: verdict }, repair],
            [],
            [],
          );
        }
      } catch (error) {
        pushToast(
          "error",
          t("Could not review the result: {reason}", {
            reason: error instanceof Error ? error.message : String(error),
          }),
        );
      }
    })();
  });
  useEffect(() => {
    if (finishedJob) reviewMediaJob(finishedJob);
  }, [finishedJob]);

  // Older messages become one summary the model keeps reading (the latest exchange
  // stays as written); with memory on, the model also updates memories from them.
  const compactNow = async (list: ChatMsg[]): Promise<ChatMsg[]> => {
    const { older, kept } = splitForCompaction(list);
    if (!older.length || compacting) return list;
    setCompacting(true);
    try {
      const headers: Record<string, string> = { "Content-Type": "application/json" };
      const token = getSessionToken();
      if (token) headers["X-RF-Token"] = token;
      headers["X-RF-Locale"] = getActiveLocale();
      const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/completions`, {
        method: "POST",
        headers,
        credentials: "include",
        body: JSON.stringify({
          model: selectedModel || undefined,
          messages: older
            .filter((m) => !m.compacted && !(m.failed && !m.content))
            .map((m) => ({
              role: m.role,
              content: m.content,
              ...(m.summary ? { summary: true } : {}),
            })),
          assistant: selectedAssistant,
          memory: memoryOn,
          compact: true,
          stream: true,
        }),
      });
      if (!resp.ok || !resp.body) throw new Error(`Compaction failed (${resp.status})`);
      const text = await resp.text();
      let summary = "";
      for (const line of text.split("\n")) {
        const data = line.trim().startsWith("data:") ? line.trim().slice(5).trim() : "";
        if (!data || data === "[DONE]") continue;
        try {
          const parsed = JSON.parse(data);
          if (parsed.error) throw new Error(String(parsed.error));
          const final = parsed?.result?.choices?.[0]?.message?.content;
          if (parsed.done && typeof final === "string") summary = final;
        } catch (error) {
          if (error instanceof Error && !(error instanceof SyntaxError)) throw error;
        }
      }
      summary =
        summary
          .replace(/<think>[\s\S]*?<\/think>/g, "")
          .split("</think>")
          .pop()
          ?.trim() ?? "";
      if (!summary) throw new Error(t("The model wrote no summary; the chat was not compacted."));
      // Older messages stay in the chat (you keep your pictures and replies) but are
      // no longer sent; the summary stands in for them from here on.
      const olderSet = new Set(older);
      const next: ChatMsg[] = [];
      for (const message of list) {
        if (message === kept[0]) next.push({ role: "assistant", content: summary, summary: true });
        next.push(olderSet.has(message) ? { ...message, compacted: true } : message);
      }
      setMessages(next);
      // The meter is measured again with the next turn; until then the summary's size.
      setContextUsage((usage) =>
        usage ? { ...usage, prompt: Math.ceil(summary.length / 3.5), reply: 0, cached: 0 } : usage,
      );
      if (memoryOn) setMemoryTick((n) => n + 1);
      pushToast("info", t("Older messages were compacted into a summary."));
      return next;
    } catch (error) {
      pushToast(
        "error",
        t("Could not compact the chat: {reason}", {
          reason: error instanceof Error ? error.message : String(error),
        }),
      );
      return list;
    } finally {
      setCompacting(false);
    }
  };

  useEffect(() => {
    compactRef.current = compactNow;
  });

  const handleSend = async (spoken?: string) => {
    const text = (spoken ?? input).trim();
    if (!text || streaming) return;
    stopSpeaking();
    mediaReviewsRef.current = 0;
    const imgs = [...attachedImages];
    const docs = [...attachedDocs];
    const userMsg: ChatMsg = {
      role: "user",
      content: text,
      ...(imgs.length ? { images: imgs } : {}),
    };
    if (spoken === undefined) setInput("");
    setAttachedImages([]);
    // Documents stay for the next questions about them, until the user removes them.
    // A long message (or a context near its limit) is sent after a compaction.
    const base = needsCompaction(contextUsage, compactAt, text, maxTokens)
      ? await compactNow(messages)
      : messages;
    await streamCompletion([...base, userMsg], imgs, docs);
  };

  const handleRegenerate = async () => {
    if (streaming || messages.length === 0) return;
    const base =
      messages[messages.length - 1].role === "assistant" ? messages.slice(0, -1) : [...messages];
    if (base.length === 0) return;
    await streamCompletion(base, [], []);
  };

  return (
    <div className="flex-1 min-h-0 flex flex-col overflow-hidden relative">
      {/* Top Bar */}
      <div className="rf-elevated border-b px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 shrink-0">
        <div className="flex flex-wrap items-center gap-2">
          <RfSelect
            size="sm"
            value={selectedModel}
            onChange={(val) => {
              setSelectedModel(val);
              localStorage.setItem("rf.chat.model", val);
              // A projector belongs to one model: switching models must not carry
              // the last one over (Muse's to Qwen4). Its own, else Auto.
              const chosen = models.find((m) => m.path === val || m.name === val);
              setSelectedProjector(chosen?.suggested_projector || "Auto");
            }}
            placeholder={modelsLoaded ? t("No local GGUF chat models") : t("Loading...")}
            searchable
            options={[
              ...(modelsLoaded && models.length === 0 && catalogue.length === 0
                ? [{ value: "", label: t("No local GGUF chat models") }]
                : []),
              // An installed catalogue model is listed once, under Installed, with
              // its catalogue name.
              // Chat models first, then vision models: each group under one heading.
              ...[...models]
                .sort((x, y) => Number(x.category === "vision") - Number(y.category === "vision"))
                .map((m) => {
                  const known = catalogue
                    .flatMap((group) => group.variants.map((v) => ({ group, v })))
                    .find(({ v }) => v.installed && v.value === m.path);
                  return {
                    value: m.name,
                    label: known ? `${known.group.label} (${known.v.label})` : m.name,
                    // Vision models read pictures; they are listed apart from chat models.
                    group:
                      m.category === "vision"
                        ? t("Installed vision models")
                        : t("Installed local GGUF"),
                  };
                }),
              ...catalogue
                .flatMap((group) => group.variants.map((v) => ({ group, v })))
                .sort(
                  (x, y) => Number(x.v.category === "vision") - Number(y.v.category === "vision"),
                )
                .flatMap(({ group, v }) =>
                  [v]
                    .filter((v) => !(v.installed && models.some((m) => m.path === v.value)))
                    .map((v) => ({
                      value: v.value,
                      label: `${group.label} (${v.label})`,
                      group:
                        v.category === "vision"
                          ? t("Vision model catalogue")
                          : t("Chat GGUF Catalogue"),
                    })),
                ),
            ]}
            className="max-w-[14.375rem] min-w-[11.25rem]"
          />

          <button
            type="button"
            aria-expanded={setupOpen}
            aria-label={t("Chat setup")}
            title={t("Chat setup")}
            onClick={() => setSetupOpen((open) => !open)}
            className="rf-btn-secondary size-8 flex sm:hidden items-center justify-center cursor-pointer"
          >
            <ChevronDown className={`w-4 h-4 ${setupOpen ? "rotate-180" : ""}`} />
          </button>
          {/* On a phone the rest opens with the button, so the conversation has room. */}
          <div className={setupOpen ? "contents" : "hidden sm:contents"}>
            {(selectedModelItem?.drafters?.length ?? 0) > 0 && (
              <RfSelect
                size="sm"
                ariaLabel={t("Drafter")}
                value={drafterChoice}
                onChange={(val) => void chooseDrafter(val)}
                options={[
                  {
                    value: "Auto",
                    label: t("Drafter: Auto ({name})", {
                      name: selectedModelItem?.drafter ?? t("none"),
                    }),
                  },
                  { value: "None", label: t("No drafter") },
                  ...(selectedModelItem?.drafters ?? []).map((name) => ({
                    value: name,
                    label: name === "Built-in" ? t("Built-in MTP") : name,
                  })),
                  // Find fastest may save a drafter with the depth that won ("Built-in@3").
                  ...(drafterChoice.includes("@")
                    ? [
                        {
                          value: drafterChoice,
                          label: t("{name}, {count} tokens per step", {
                            name:
                              drafterChoice.split("@")[0] === "Built-in"
                                ? t("Built-in MTP")
                                : drafterChoice.split("@")[0],
                            count: drafterChoice.split("@")[1],
                          }),
                        },
                      ]
                    : []),
                ]}
                className="max-w-[11rem] min-w-[8rem]"
              />
            )}
            {(selectedModelItem?.drafters?.length ?? 0) > 0 && (
              <button
                type="button"
                onClick={() => void findFastest()}
                disabled={benchRunning}
                title={t(
                  "Measures no drafter and each drafter on this PC (Chat unloads meanwhile) and keeps the fastest.",
                )}
                className="rf-btn-secondary min-h-8 px-2 py-1 text-xs cursor-pointer disabled:opacity-60"
              >
                {benchRunning ? t("Measuring...") : t("Find fastest")}
              </button>
            )}

            {showProjector && (
              <RfSelect
                size="sm"
                value={selectedProjector}
                onChange={(val) => setSelectedProjector(val)}
                options={[
                  { value: "Auto", label: t("Projector: Auto") },
                  { value: "None", label: t("No vision projector") },
                  ...projectors.map((p) => ({
                    value: p,
                    // The projector named for the selected model (dropped in by hand).
                    label:
                      models.find((m) => m.path === selectedModel || m.name === selectedModel)
                        ?.suggested_projector === p
                        ? t("{name} · matches this model", { name: p })
                        : p,
                  })),
                ]}
                className="max-w-[10rem] min-w-[8.125rem]"
              />
            )}

            <button
              onClick={handleLoadModel}
              disabled={!selectedModel || modelBusy}
              className="rf-btn-secondary min-h-8 px-2.5 py-1.5 text-xs flex items-center gap-1 cursor-pointer"
            >
              {modelBusy ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Play className="w-3.5 h-3.5" />
              )}
              <span>{selectedIsInstalled || !modelsLoaded ? t("Load") : t("Download & Load")}</span>
            </button>

            <div className="flex items-center gap-1">
              <RfSelect
                size="sm"
                value={selectedAssistant}
                onChange={(val) => setSelectedAssistant(val)}
                options={assistants.map((a) => ({ value: a.identity, label: a.name }))}
                className="min-w-[8.125rem]"
              />
              {currentAssistantObj?.editable && (
                <button
                  type="button"
                  onClick={() => openAssistantModal("edit")}
                  className="rf-btn-secondary size-8 flex items-center justify-center cursor-pointer"
                  title={t("Edit assistant")}
                >
                  <Pencil className="w-3.5 h-3.5" />
                </button>
              )}
              <button
                type="button"
                onClick={() => openAssistantModal("create")}
                className="rf-btn-secondary size-8 flex items-center justify-center cursor-pointer"
                title={t("Create new assistant")}
              >
                <Plus className="w-3.5 h-3.5" />
              </button>
            </div>

            <div
              className="flex items-center gap-1 bg-[var(--rf-bg-input)] p-0.5 rounded-lg border border-[var(--rf-border)] text-xs"
              role="group"
              aria-label={t("Media Chat may make")}
              title={t("Media Chat may make with installed models when you ask for them")}
            >
              <button
                type="button"
                aria-pressed={imageOn}
                onClick={() => toggleMedia("image")}
                title={t("Let Chat generate or edit images when requested")}
                className={toolButton(imageOn, true)}
              >
                {t("Image")}
              </button>
              {imageOn && (
                <button
                  type="button"
                  aria-pressed={imageDraft}
                  onClick={toggleImageDraft}
                  title={t("Write the image prompt for the Images page without making the picture")}
                  className={`px-1.5 py-1 rounded cursor-pointer text-[0.6875rem] ${
                    imageDraft
                      ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-medium"
                      : "text-[var(--rf-text-dim)]"
                  }`}
                >
                  {t("Draft only")}
                </button>
              )}
              {(
                [
                  ["video", t("Video"), t("Let Chat make videos when requested")],
                  ["3d", t("3D"), t("Let Chat make 3D models when requested")],
                  ["audio", t("Audio"), t("Let Chat make speech, music or sounds when requested")],
                ] as const
              ).map(([media, label, hint]) => (
                <button
                  key={media}
                  type="button"
                  aria-pressed={mediaTools.includes(media)}
                  title={
                    bootstrap && installedFor(media) === 0
                      ? `${hint}. ${t("No model for this is installed yet.")}`
                      : hint
                  }
                  onClick={() => toggleMedia(media)}
                  className={toolButton(mediaTools.includes(media), true)}
                >
                  {label}
                </button>
              ))}
              <span className="w-px self-stretch my-1 bg-[var(--rf-border)]" aria-hidden="true" />
              <button
                type="button"
                aria-pressed={visionOn}
                onClick={toggleVision}
                title={
                  selectedVision === false
                    ? t(
                        "Attached pictures are read by the Vision model, then passed to this text-only model",
                      )
                    : t("Let the chat model read attached pictures")
                }
                className={toolButton(visionOn, true)}
              >
                {t("Vision")}
              </button>
              <button
                type="button"
                aria-pressed={reviewAllowed && reviewOn}
                disabled={!reviewAllowed}
                onClick={toggleReview}
                title={
                  reviewAllowed
                    ? t(
                        "After making an image, the model looks at it (its own vision or the Vision model) and says whether it matches",
                      )
                    : t("Turn on Image (not Draft only): Review checks the images Chat makes")
                }
                className={toolButton(reviewOn, reviewAllowed)}
              >
                {t("Review")}
              </button>
            </div>
          </div>
        </div>

        {bootstrap &&
          [...(imageOn ? ["image"] : []), ...mediaTools]
            .filter((media) => installedFor(media) === 0)
            .map((media) => (
              <p key={media} className="text-[0.6875rem] text-[var(--rf-text-muted)] w-full">
                {t("Chat may make {kind}, but no model for it is installed yet.", {
                  kind: t(
                    media === "image"
                      ? "Image"
                      : media === "3d"
                        ? "3D"
                        : media === "video"
                          ? "Video"
                          : "Audio",
                  ),
                })}{" "}
                <button
                  type="button"
                  onClick={() =>
                    useAppStore.getState().openModels(media === "image" ? "images" : media, true)
                  }
                  className="text-[var(--rf-accent)] hover:underline cursor-pointer"
                >
                  {t("Browse models")}
                </button>
              </p>
            ))}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span
            className={`px-2 py-1 rounded border text-[0.6875rem] max-w-[13.125rem] truncate ${
              activeModel || streaming || setupOpen ? "" : "hidden sm:block"
            } ${
              activeModel
                ? "bg-emerald-500/15 text-emerald-400 border-emerald-500/30"
                : "bg-[var(--rf-bg-input)] border-[var(--rf-border)] text-[var(--rf-text-muted)]"
            }`}
            title={t("llama.cpp backend: {backend}", { backend: llamaBackend })}
          >
            {activeModel
              ? `${activeModel.split(/[\\/]/).pop()}${activeProjector ? ` + ${t("Vision")}` : ""}`
              : streaming
                ? // Text already written means the model loaded; while a tool makes a
                  // picture or clip the chat model is set aside to free the GPU.
                  messages.at(-1)?.role === "assistant" && messages.at(-1)?.content
                  ? t("llama.cpp ({backend}) · Running a tool...", { backend: llamaBackend })
                  : t("llama.cpp ({backend}) · Loading the model...", { backend: llamaBackend })
                : t("llama.cpp ({backend}) · Idle", { backend: llamaBackend })}
          </span>
          {activeModel && toolsTooSmall && (
            <span
              className="text-[0.6875rem] text-[var(--rf-text-muted)]"
              title={t(
                "Models under 1.5B weights call image tools unreliably. Load a larger chat model to make or edit pictures from Chat.",
              )}
            >
              {t("Text only: too small for image tools")}
            </span>
          )}
          {Boolean(moeCache?.enabled) && (
            <span className="px-2 py-1 rounded bg-[var(--rf-bg-input)] border border-[var(--rf-border)] text-[0.6875rem] text-[var(--rf-text-muted)]">
              MoE Cache
            </span>
          )}
          <button
            type="button"
            disabled={streaming}
            onClick={() => {
              // The finished chat stays in Recent chats.
              setChatId(newChatId());
              restoredCount.current = 0;
              setMessages([]);
              setContextUsage(null);
              setAttachedImages([]);
              setAttachedDocs([]);
            }}
            className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer disabled:opacity-50"
            title={t("New chat")}
          >
            <MessageSquarePlus className="w-3.5 h-3.5" />
            <span>{t("New chat")}</span>
          </button>
          <div className="relative" ref={historyRef}>
            <button
              type="button"
              disabled={streaming}
              aria-expanded={historyOpen}
              onClick={() => {
                setSavedChats(loadChats<ChatMsg>());
                setHistoryOpen((open) => !open);
              }}
              className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer disabled:opacity-50"
              title={t("Recent chats")}
            >
              <History className="w-3.5 h-3.5" />
              <span>{t("Recent chats")}</span>
            </button>
            {historyOpen && (
              <div
                role="menu"
                className="fixed inset-x-4 sm:absolute sm:inset-x-auto z-30 mt-1 sm:w-80 max-h-96 overflow-y-auto rf-panel rounded-lg p-1 shadow-lg"
              >
                {savedChats.length === 0 ? (
                  <p className="px-2 py-1.5 text-[var(--rf-text-muted)]">
                    {t("No saved chats yet.")}
                  </p>
                ) : (
                  savedChats.map((chat) => (
                    <div
                      key={chat.id}
                      className={`flex items-center gap-1 rounded ${
                        chat.id === chatId
                          ? "bg-[var(--rf-accent-soft)]"
                          : "hover:bg-[var(--rf-bg-input)]"
                      }`}
                    >
                      <button
                        type="button"
                        role="menuitem"
                        onClick={() => openChat(chat)}
                        className="flex-1 min-w-0 text-left px-2 py-1.5 cursor-pointer"
                      >
                        <div className="truncate">{chat.title || t("New chat")}</div>
                        <div className="text-[0.625rem] text-[var(--rf-text-dim)]">
                          {new Date(chat.updated).toLocaleString()}
                        </div>
                      </button>
                      <button
                        type="button"
                        aria-label={t("Delete {name}", { name: chat.title || t("New chat") })}
                        onClick={() => {
                          deleteChat(chat.id);
                          setSavedChats(loadChats<ChatMsg>());
                          if (chat.id === chatId) {
                            setChatId(newChatId());
                            restoredCount.current = 0;
                            setMessages([]);
                          }
                        }}
                        className="p-1.5 text-[var(--rf-text-dim)] hover:text-[var(--rf-danger)] cursor-pointer"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))
                )}
              </div>
            )}
          </div>
          <ContextMeter
            usage={contextUsage}
            threshold={compactAt}
            onThreshold={(value) => void setCompactAt(value)}
            onCompact={() => void compactNow(messages)}
            compacting={compacting}
            canCompact={!streaming && splitForCompaction(messages).older.length > 0}
          />
          <MemoryPanel
            enabled={memoryOn}
            onEnabled={(value) => {
              setMemoryOn(value);
              localStorage.setItem("rf.chat.memory", value ? "on" : "off");
            }}
            refreshTick={memoryTick}
            assistant={selectedAssistant}
          />
          <button
            type="button"
            onClick={() => setSamplingOpen((v) => !v)}
            className={`px-2.5 py-1.5 rounded items-center gap-1 cursor-pointer ${setupOpen ? "flex" : "hidden sm:flex"} ${
              samplingOpen
                ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]"
                : "rf-btn-secondary"
            }`}
          >
            <SlidersHorizontal className="w-3.5 h-3.5" />
            <span>{t("Sampling")}</span>
          </button>
          <button
            onClick={handleUnloadModel}
            disabled={modelBusy || !activeModel}
            title={activeModel ? undefined : t("No chat model is loaded")}
            className={`rf-btn-secondary px-2.5 py-1.5 items-center gap-1.5 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${setupOpen ? "flex" : "hidden sm:flex"}`}
          >
            <Power className="w-3.5 h-3.5" />
            <span>{t("Unload")}</span>
          </button>
        </div>
      </div>

      {/* Collapsible Sampling, Vision & Reasoning Bar */}
      {samplingOpen && (
        <div className="bg-[var(--rf-bg-panel)] border-b border-[var(--rf-border)] px-4 py-3 space-y-3 text-xs shrink-0">
          <div className="grid grid-cols-2 sm:grid-cols-4 md:grid-cols-7 gap-3">
            <label className="space-y-1">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Temp")}</span>
              <input
                type="number"
                min={0}
                max={2}
                step={0.05}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="rf-input w-full px-2 py-1"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Max tokens")}</span>
              <input
                type="number"
                min={64}
                max={32768}
                step={128}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
                className="rf-input w-full px-2 py-1"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">Top P</span>
              <input
                type="number"
                min={0}
                max={1}
                step={0.05}
                value={topP}
                onChange={(e) => setTopP(Number(e.target.value))}
                className="rf-input w-full px-2 py-1"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">Top K</span>
              <input
                type="number"
                min={0}
                max={200}
                step={1}
                value={topK}
                onChange={(e) => setTopK(Number(e.target.value))}
                className="rf-input w-full px-2 py-1"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Repeat pen.")}</span>
              <input
                type="number"
                min={0.8}
                max={2}
                step={0.05}
                value={repeatPenalty}
                onChange={(e) => setRepeatPenalty(Number(e.target.value))}
                className="rf-input w-full px-2 py-1"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">Min P</span>
              <input
                type="number"
                min={0}
                max={1}
                step={0.01}
                value={minP}
                onChange={(e) => setMinP(Number(e.target.value))}
                className="rf-input w-full px-2 py-1"
              />
            </label>
            <label className="space-y-1">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t("Reasoning")}</span>
              <RfSelect
                size="sm"
                value={reasoningEffort}
                onChange={(val) => setReasoningEffortOverride(val)}
                options={[
                  { value: "auto", label: "Auto" },
                  { value: "low", label: "Low" },
                  { value: "medium", label: "Medium" },
                  { value: "high", label: "High" },
                ]}
                className="w-full"
              />
            </label>
          </div>
          <div className="flex flex-wrap items-center gap-4 pt-2 border-t border-[var(--rf-border)]">
            <div className="flex items-center gap-2 min-w-[16rem]">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)] shrink-0">
                {t("Vision fallback")}
              </span>
              <RfSelect
                size="sm"
                value={visionReviewer}
                onChange={(val) => setVisionReviewer(val)}
                disabled={!visionOn}
                searchable={false}
                options={
                  visionReviewers.length > 0
                    ? visionReviewers.map((r) => ({
                        value: r.value,
                        // A captioner not downloaded yet: what its first use downloads.
                        label:
                          r.installed === false
                            ? downloadLabel(
                                {
                                  label: r.label,
                                  bytes: r.bytes ?? null,
                                  vram_bytes: r.vram_bytes ?? null,
                                },
                                t,
                              )
                            : r.label,
                      }))
                    : [
                        {
                          value: "auto",
                          label: t("Auto (Built-in vision / Vision LLM / Florence-2)"),
                        },
                      ]
                }
                className="flex-1"
              />
            </div>
            <div className="flex items-center gap-2 min-w-[11rem]">
              <span className="text-[0.6875rem] text-[var(--rf-text-dim)] shrink-0">
                {t("Image detail")}
              </span>
              <RfSelect
                size="sm"
                value={imageDetail}
                onChange={(val) => setImageDetail(val as "standard" | "high")}
                searchable={false}
                options={[
                  { value: "standard", label: t("Standard (1024 px)") },
                  { value: "high", label: t("High detail (2048 px)") },
                ]}
                className="flex-1"
              />
            </div>
            <span className="text-[0.6875rem] text-[var(--rf-text-muted)] ml-auto">
              {!visionOn
                ? t("Vision is off: attached pictures are not read, only passed to tools.")
                : modelHasVision
                  ? t("Selected chat model supports built-in vision.")
                  : t("Text-only chat model: image attachments use your Vision fallback.")}
            </span>
          </div>
        </div>
      )}

      {/* Thread */}
      <div
        className="flex-1 overflow-y-auto p-4 space-y-4"
        onLoadCapture={(e) => {
          // A picture grows the thread after the scroll to its end: show all of it, unless
          // the user has scrolled up to read.
          const box = e.currentTarget;
          const grown = (e.target as HTMLElement).clientHeight ?? 0;
          if (box.scrollHeight - box.scrollTop - box.clientHeight < grown + 160)
            threadEndRef.current?.scrollIntoView({ behavior: "smooth" });
        }}
      >
        {messages.length === 0 && (
          <div className="h-full flex flex-col items-center justify-center text-sm text-[var(--rf-text-dim)] gap-2">
            <Bot className="w-10 h-10 opacity-30" />
            <div>{t("Chat locally with your installed GGUF models (llama.cpp).")}</div>
          </div>
        )}
        {messages.map((m, idx) =>
          m.summary && m.compacted ? null : m.summary ? (
            <details
              key={idx}
              className="max-w-3xl 2xl:max-w-5xl mx-auto rounded-lg border border-dashed border-[var(--rf-border)] px-3 py-2 text-xs text-[var(--rf-text-muted)]"
            >
              <summary className="cursor-pointer select-none font-medium">
                {t("The messages above are summarized for the model from here on")}
              </summary>
              <div className="mt-2 whitespace-pre-wrap leading-relaxed">{m.content}</div>
            </details>
          ) : m.role === "user" && sentByPage(m) ? (
            <details
              key={idx}
              className="max-w-3xl 2xl:max-w-5xl text-xs text-[var(--rf-text-muted)]"
            >
              <summary className="cursor-pointer select-none">
                {m.images?.length ? t("Chat checks its result") : t("Chat makes it again")}
              </summary>
              <div className="mt-2 space-y-2">
                {m.images?.map((picture) => (
                  <img
                    key={picture}
                    src={mediaUrl(picture)}
                    alt={t("Chat checks its result")}
                    className="max-h-64 max-w-full rounded-lg border border-[var(--rf-border)]"
                  />
                ))}
                <div>{m.content}</div>
              </div>
            </details>
          ) : (
            <div
              key={idx}
              className={`flex gap-3 max-w-3xl 2xl:max-w-5xl group ${m.role === "user" ? "ml-auto flex-row-reverse" : ""} ${m.compacted ? "opacity-60" : ""}`}
            >
              <div className="w-8 h-8 rounded-lg rf-panel flex items-center justify-center shrink-0">
                {m.role === "user" ? (
                  <User className="w-4 h-4" />
                ) : assistantPicture ? (
                  <img
                    src={assistantPicture}
                    alt={currentAssistantObj?.name ?? ""}
                    className="size-full rounded-lg object-cover"
                  />
                ) : (
                  <Bot className="w-4 h-4 text-[var(--rf-accent)]" />
                )}
              </div>
              <div className="space-y-1 min-w-0">
                <div
                  className={`rounded-xl px-4 py-2.5 text-sm break-words ${
                    m.role === "user"
                      ? "whitespace-pre-wrap bg-[var(--rf-accent-soft)] border border-[var(--rf-accent)]/30"
                      : "rf-panel"
                  }`}
                >
                  {m.role === "user" && m.images && m.images.length > 0 && (
                    <div className="flex flex-wrap gap-2 mb-2">
                      {m.images.map((imgPath) => (
                        <img
                          key={imgPath}
                          src={mediaUrl(imgPath)}
                          alt=""
                          onClick={() => handleOpenImageInEditor(imgPath)}
                          className="w-20 h-20 object-cover rounded-lg border border-[var(--rf-border)] cursor-pointer"
                        />
                      ))}
                    </div>
                  )}
                  {m.content || m.reasoning
                    ? m.role === "assistant"
                      ? renderMessageContent(
                          idx > 0 && sentByPage(messages[idx - 1])
                            ? verdictWords(
                                m.content,
                                t("It fits your request."),
                                t("Not right yet:"),
                              )
                            : m.content,
                          m.reasoning,
                          handleOpenImageInEditor,
                          t("Thinking process"),
                          idx === messages.length - 1 ? setFinishedJob : undefined,
                        )
                      : m.content
                    : streaming &&
                      idx === messages.length - 1 && (
                        <span className="inline-flex items-center gap-2 text-xs text-[var(--rf-text-muted)]">
                          <Loader2 className="w-4 h-4 animate-spin" />
                          {/* Before the first words: loading another model, or thinking. */}
                          {selectedModel &&
                          activeName !== (selectedModel.split(/[\\/]/).pop() || "")
                            ? `${t("Loading")} ${selectedModel.split(/[\\/]/).pop()}...`
                            : t("Thinking...")}
                        </span>
                      )}
                  {m.failed && (
                    <div
                      role="alert"
                      className={`text-xs text-[var(--rf-danger)] whitespace-pre-wrap ${m.content ? "mt-2" : ""}`}
                    >
                      {m.content
                        ? t("The reply stopped: {reason}", { reason: m.failed })
                        : t("No reply: {reason}", { reason: m.failed })}
                    </div>
                  )}
                  {m.promptProposal && (
                    <div className="mt-2 pt-2 border-t border-[var(--rf-border)] flex items-center justify-between gap-2 text-xs">
                      <span className="truncate text-[var(--rf-text-muted)]">
                        {m.promptProposal.prompt}
                      </span>
                      <button
                        type="button"
                        onClick={() =>
                          replayInCreate({ prompt: m.promptProposal!.prompt, prompt_only: true })
                        }
                        className="rf-btn-secondary px-2.5 py-1 flex items-center gap-1 shrink-0 cursor-pointer"
                      >
                        <Wand2 className="w-3 h-3" />
                        <span>{t("Apply prompt to Images")}</span>
                      </button>
                    </div>
                  )}
                </div>
                {m.sources && m.sources.length > 0 && (
                  <div className="flex flex-wrap gap-1.5 text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {m.sources.map((src, sIdx) => (
                      <span
                        key={sIdx}
                        className="px-2 py-0.5 rounded bg-[var(--rf-bg-input)] border border-[var(--rf-border)]"
                      >
                        [{src.id || sIdx + 1}] {src.name}
                        {src.page ? ` p.${src.page}` : ""}
                      </span>
                    ))}
                  </div>
                )}
                {m.content && !streaming && (
                  <div className="flex items-center gap-2 text-[0.6875rem] text-[var(--rf-text-dim)] opacity-0 group-hover:opacity-100 transition-opacity">
                    <button
                      type="button"
                      onClick={() => void actions.copy(m.content, "Copied message")}
                      className="inline-flex items-center gap-1 hover:text-[var(--rf-text)] cursor-pointer"
                    >
                      <Copy className="w-3 h-3" />
                      <span>{t("Copy")}</span>
                    </button>
                    {m.role === "assistant" && voiceStatus?.tts && (
                      <button
                        type="button"
                        onClick={() => void speakReply(m.content)}
                        className="inline-flex items-center gap-1 hover:text-[var(--rf-text)] cursor-pointer"
                      >
                        <Volume2 className="w-3 h-3" />
                        <span>{t("Read aloud")}</span>
                      </button>
                    )}
                    {m.role === "assistant" && idx === messages.length - 1 && (
                      <button
                        type="button"
                        onClick={handleRegenerate}
                        className="inline-flex items-center gap-1 hover:text-[var(--rf-text)] cursor-pointer"
                      >
                        <RotateCcw className="w-3 h-3" />
                        <span>{t("Regenerate")}</span>
                      </button>
                    )}
                  </div>
                )}
              </div>
            </div>
          ),
        )}
        <div ref={threadEndRef} />
      </div>

      {/* Composer */}
      <div className="rf-elevated border-t p-3 space-y-2 shrink-0">
        {(attachedImages.length > 0 || attachedDocs.length > 0) && (
          <div className="flex flex-wrap gap-2 text-xs">
            {attachedImages.map((p) => (
              <span key={p} className="rf-panel px-2 py-1 rounded flex items-center gap-1.5">
                <img src={mediaUrl(p)} alt="" className="w-5 h-5 object-cover rounded" />
                <span className="truncate max-w-32" title={imageNames[p]}>
                  {imageNames[p] ?? p.split(/[\\/]/).pop()}
                </span>
                <button
                  type="button"
                  onClick={() => setAttachedImages((prev) => prev.filter((x) => x !== p))}
                  className="text-[var(--rf-text-dim)] hover:text-[var(--rf-danger)] cursor-pointer"
                >
                  <X className="w-3 h-3" />
                </button>
              </span>
            ))}
            {attachedDocs.map((doc) => (
              <span key={doc.path} className="rf-panel px-2 py-1 rounded flex items-center gap-1.5">
                <Paperclip className="w-3 h-3 shrink-0" />
                <span
                  className="truncate max-w-60"
                  title={`${doc.name}\n${t("Stays for your next questions, until you remove it.")}`}
                >
                  {doc.name}
                </span>
                <button
                  type="button"
                  onClick={() => setAttachedDocs((prev) => prev.filter((x) => x.path !== doc.path))}
                  className="text-[var(--rf-text-dim)] hover:text-[var(--rf-danger)] cursor-pointer"
                >
                  <X className="w-3 h-3" />
                </button>
              </span>
            ))}
          </div>
        )}
        {voicePanel && voiceStatus && (
          <div className="rf-input rounded-xl p-3">
            <VoiceSettings
              status={voiceStatus}
              prefs={voicePrefs}
              onChange={changeVoicePrefs}
              onRefresh={refreshVoice}
            />
          </div>
        )}
        {/* One panel: the message on top, attachments left and Send right below it.
            Its top edge drags to set the message height. */}
        <div className="relative rf-input rounded-xl p-0 flex flex-col">
          <div
            role="separator"
            aria-orientation="horizontal"
            aria-label={t("Resize the message box")}
            onPointerDown={startComposerResize}
            className="absolute -top-1.5 left-0 right-0 h-2.5 cursor-row-resize z-10 rounded-t-xl hover:bg-[var(--rf-accent)]/30"
          />
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                handleSend();
              }
            }}
            placeholder={t("Message local Chat...")}
            style={{ height: composerHeight }}
            className="w-full bg-transparent px-3 pt-2.5 pb-1 text-sm resize-none outline-none"
          />
          <div className="flex items-end gap-1.5 px-2 pb-2">
            <div className="flex flex-1 min-w-0 flex-wrap items-center gap-1 sm:gap-1.5">
              <button
                type="button"
                onClick={handleAttachLatestImage}
                className="rf-btn-secondary p-2 cursor-pointer"
                title={t("Attach latest generated image")}
              >
                <Sparkles className="w-4 h-4" />
              </button>
              <button
                type="button"
                onClick={openGalleryPicker}
                className="rf-btn-secondary p-2 cursor-pointer"
                title={t("Attach image from Gallery")}
              >
                <FolderOpen className="w-4 h-4" />
              </button>
              <label className="rf-btn-secondary p-2 cursor-pointer" title={t("Attach image")}>
                <ImageIcon className="w-4 h-4" />
                <input
                  type="file"
                  accept="image/*"
                  className="hidden"
                  onChange={async (e) => {
                    const file = e.target.files?.[0];
                    e.target.value = "";
                    const up = file && (await attach(file));
                    if (!up) return;
                    setImageNames((prev) => ({ ...prev, [up.path]: file.name }));
                    setAttachedImages((prev) => [...prev, up.path]);
                  }}
                />
              </label>
              <label className="rf-btn-secondary p-2 cursor-pointer" title={t("Attach document")}>
                <Paperclip className="w-4 h-4" />
                <input
                  type="file"
                  accept=".txt,.md,.pdf,.docx,.csv,.json,.rag"
                  className="hidden"
                  onChange={async (e) => {
                    const file = e.target.files?.[0];
                    e.target.value = "";
                    const up = file && (await attach(file));
                    if (!up) return;
                    setAttachedDocs((prev) => [...prev, { path: up.path, name: file.name }]);
                  }}
                />
              </label>
              {voiceStatus?.asr && (
                <button
                  type="button"
                  onClick={() => (recording ? void finishListening() : void startListening())}
                  disabled={transcribing || voiceMode}
                  aria-pressed={recording}
                  className={`p-2 rounded-lg cursor-pointer ${recording ? "bg-[var(--rf-danger)] text-white" : "rf-btn-secondary"}`}
                  style={
                    recording
                      ? { boxShadow: `0 0 0 ${2 + micLevel * 6}px rgba(239,68,68,0.35)` }
                      : undefined
                  }
                  title={
                    recording
                      ? t("Stop and turn the recording into text")
                      : t("Speak your message ({model})", { model: voiceStatus.asr })
                  }
                >
                  {transcribing ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : recording ? (
                    <MicOff className="w-4 h-4" />
                  ) : (
                    <Mic className="w-4 h-4" />
                  )}
                </button>
              )}
              {voiceStatus?.tts && (
                <button
                  type="button"
                  onClick={() => {
                    const next = !readAloud;
                    setReadAloud(next);
                    localStorage.setItem("rf_chat_read_aloud", next ? "1" : "0");
                    if (!next) stopSpeaking();
                  }}
                  aria-pressed={readAloud}
                  className={`p-2 rounded-lg cursor-pointer ${readAloud ? "rf-btn-primary" : "rf-btn-secondary"}`}
                  title={
                    readAloud
                      ? t("Replies are read aloud ({model}); click to stop", {
                          model: voiceStatus.tts,
                        })
                      : t("Read replies aloud ({model})", { model: voiceStatus.tts })
                  }
                >
                  {readAloud ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
                </button>
              )}
              {voiceStatus?.asr && voiceStatus?.tts && (
                <button
                  type="button"
                  onClick={toggleVoiceMode}
                  aria-pressed={voiceMode}
                  className={`p-2 rounded-lg cursor-pointer ${voiceMode ? "rf-btn-primary" : "rf-btn-secondary"}`}
                  title={
                    voiceMode
                      ? t(
                          "Voice conversation on: speak, pause to send, the reply is read aloud. Click to end.",
                        )
                      : t("Start a voice conversation (hands-free)")
                  }
                >
                  <AudioLines className="w-4 h-4" />
                </button>
              )}
              {voiceStatus?.runtime && (
                <button
                  type="button"
                  onClick={() => setVoicePanel((open) => !open)}
                  aria-pressed={voicePanel}
                  className={`p-2 rounded-lg cursor-pointer ${voicePanel ? "rf-btn-primary" : "rf-btn-secondary"}`}
                  title={t("Voice settings: models, language and voice")}
                >
                  <Settings2 className="w-4 h-4" />
                </button>
              )}
              {speaking && (
                <button
                  type="button"
                  onClick={stopSpeaking}
                  className="rf-btn-secondary px-2 py-1 text-xs cursor-pointer"
                >
                  {t("Stop reading")}
                </button>
              )}
            </div>
            {streaming ? (
              <button
                onClick={() => {
                  stoppedRef.current = true;
                  void apiFetch("/api/v1/chat/stop", { method: "POST" });
                }}
                aria-label={t("Stop")}
                title={t("Stop")}
                className="bg-[var(--rf-danger)] text-white p-2 rounded-lg cursor-pointer"
              >
                <Square className="w-4 h-4 fill-current" />
              </button>
            ) : (
              <button
                onClick={() => void handleSend()}
                disabled={!input.trim()}
                aria-label={t("Send")}
                title={t("Send")}
                className="rf-btn-primary p-2 cursor-pointer"
              >
                <Send className="w-4 h-4" />
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Gallery Picker Modal */}
      {galleryPickerOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setGalleryPickerOpen(false)}
        >
          <div
            className="rf-elevated rounded-2xl max-w-3xl w-full max-h-[80vh] flex flex-col border overflow-hidden text-xs"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-3 border-b flex items-center justify-between">
              <span className="font-semibold text-sm">{t("Choose image from Gallery")}</span>
              <button
                type="button"
                onClick={() => setGalleryPickerOpen(false)}
                className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-4 overflow-y-auto grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 gap-2.5">
              {galleryLoading ? (
                <div className="col-span-full py-10 text-center text-[var(--rf-text-muted)]">
                  <Loader2 className="w-5 h-5 animate-spin mx-auto" />
                </div>
              ) : galleryItems.length === 0 ? (
                <div className="col-span-full py-10 text-center text-[var(--rf-text-muted)]">
                  {t("No generated images in Gallery yet.")}
                </div>
              ) : (
                galleryItems.map((item) => (
                  <button
                    key={item.path}
                    type="button"
                    onClick={() => {
                      setAttachedImages((prev) =>
                        prev.includes(item.path) ? prev : [...prev, item.path],
                      );
                      setGalleryPickerOpen(false);
                    }}
                    className="aspect-square rounded-lg overflow-hidden border border-[var(--rf-border)] hover:border-[var(--rf-accent)] cursor-pointer bg-[var(--rf-surface)]"
                  >
                    <img
                      src={mediaUrl(item.thumbnail_url || item.image_url)}
                      alt={item.filename}
                      className="w-full h-full object-cover"
                    />
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {/* Assistant Editor Modal */}
      {assistantModalOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => {
            // A click beside the window must not throw away what was typed.
            if (!editName.trim() && !editSystem.trim()) setAssistantModalOpen(false);
          }}
        >
          <div
            className="rf-elevated rounded-2xl max-w-lg w-full border overflow-hidden text-xs"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-3 border-b flex items-center justify-between">
              <span className="font-semibold text-sm">
                {editIdentity ? t("Edit assistant") : t("Create new assistant")}
              </span>
              <button
                onClick={() => setAssistantModalOpen(false)}
                className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-4 space-y-3">
              <div>
                <label className="block text-[var(--rf-text-muted)] mb-1">{t("Name")}</label>
                <input
                  type="text"
                  value={editName}
                  onChange={(e) => setEditName(e.target.value)}
                  placeholder={t("My Creative Assistant")}
                  className="rf-input w-full px-3 py-2"
                />
              </div>
              <div>
                <label className="block text-[var(--rf-text-muted)] mb-1">
                  {t("System instructions")}
                </label>
                <textarea
                  rows={5}
                  value={editSystem}
                  onChange={(e) => setEditSystem(e.target.value)}
                  placeholder={t("Define assistant persona and instructions...")}
                  className="rf-input w-full px-3 py-2"
                />
              </div>
              <div>
                <label className="block text-[var(--rf-text-muted)] mb-1">
                  {t("Avatar (optional)")}
                </label>
                <div className="flex items-center gap-2">
                  {(editAvatarData || (editIdentity && assistantPicture)) && (
                    <img
                      src={editAvatarData || assistantPicture}
                      alt=""
                      className="w-9 h-9 rounded-lg object-cover"
                    />
                  )}
                  <label className="rf-btn-secondary px-2.5 py-1.5 cursor-pointer flex items-center gap-1.5">
                    <ImageIcon className="w-3.5 h-3.5" />
                    {t("Choose a picture")}
                    <input
                      type="file"
                      accept="image/*"
                      className="hidden"
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        e.target.value = "";
                        if (!file) return;
                        const reader = new FileReader();
                        reader.onload = () => {
                          if (typeof reader.result === "string") setEditAvatarData(reader.result);
                        };
                        reader.readAsDataURL(file);
                      }}
                    />
                  </label>
                </div>
              </div>
            </div>
            <div className="px-4 py-3 border-t flex items-center justify-between gap-2">
              {editIdentity && (
                <label className="flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={startupAssistant === editIdentity}
                    onChange={(e) =>
                      void saveStartupAssistant(e.target.checked ? editIdentity : "__normal__")
                    }
                    className="accent-[var(--rf-accent)]"
                  />
                  <span>{t("Use for new chats at startup")}</span>
                </label>
              )}
              {editIdentity?.startsWith("user:") ? (
                <button
                  type="button"
                  onClick={handleDeleteAssistant}
                  className="text-[var(--rf-danger)] hover:underline inline-flex items-center gap-1 cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                  <span>{t("Delete")}</span>
                </button>
              ) : (
                <span />
              )}
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => setAssistantModalOpen(false)}
                  className="rf-btn-secondary px-3 py-1.5 cursor-pointer"
                >
                  {t("Cancel")}
                </button>
                <button
                  type="button"
                  disabled={!editName.trim() || savingAssistant}
                  onClick={handleSaveAssistant}
                  className="rf-btn-primary px-4 py-1.5 cursor-pointer"
                >
                  {savingAssistant ? t("Saving...") : t("Save")}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
