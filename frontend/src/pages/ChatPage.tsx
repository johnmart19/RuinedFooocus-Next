import React, { useCallback, useEffect, useEffectEvent, useRef, useState } from "react";
import {
  ArrowDown,
  AudioLines,
  Ellipsis,
  FolderOpen,
  Image as ImageIcon,
  Loader2,
  MessageSquarePlus,
  Mic,
  MicOff,
  Paperclip,
  Pencil,
  Play,
  Plus,
  Send,
  Settings2,
  SlidersHorizontal,
  Sparkles,
  Square,
  Volume2,
  X,
} from "lucide-react";
import {
  apiFetch,
  errorText,
  getApiBaseUrl,
  mediaUrl,
  requestHeaders,
  uploadMedia,
} from "@/api/client";
import type { AssistantItem, ChatModelItem, GalleryItem, GenerationJob } from "@/api/types";
import { steadily } from "@/lib/steadily";
import { ask } from "@/lib/ask";
import { RfSelect } from "@/components/RfSelect";
import { AssistantEditor } from "@/components/chat/AssistantEditor";
import { ChatAbilities } from "@/components/chat/ChatAbilities";
import { ChatMessage, type AttachmentSourceRef, type ChatMsg } from "@/components/chat/ChatMessage";
import { ChatPopover, MenuItem } from "@/components/chat/ChatPopover";
import {
  AnswerSettings,
  ChatSettingsPanel,
  ModelSettings,
  ReadyBadge,
  SettingsGroup,
  VoiceSettingsLink,
  type SettingsSection,
} from "@/components/chat/ChatSettingsPanel";
import { SAMPLING } from "@/components/chat/sampling";
import { ChatStart } from "@/components/chat/ChatStart";
import { RecentChats } from "@/components/chat/RecentChats";
import { Badge } from "@/components/ui/Badge";
import { Field } from "@/components/ui/Field";
import { GalleryPickerDialog } from "@/components/ui/GalleryPicker";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { generateModels } from "@/lib/workspaceCapabilities";
import { followDrag } from "@/lib/followDrag";
import { formatSize } from "@/lib/formatSize";
import { pathFromMediaUrl } from "@/lib/handoff";
import { latestOnly } from "@/lib/latest";
import { useResultActions } from "@/hooks/useResultActions";
import { startRecording, speechParts, type Recording } from "@/lib/voice";
import { VoiceSettings } from "@/components/chat/VoiceSettings";
import {
  loadVoicePrefs,
  saveVoicePrefs,
  VOICE_SAMPLES,
  type VoicePrefs,
  withVoiceModel,
  type VoiceStatus,
} from "@/lib/voicePrefs";
import { usePictureReader } from "@/hooks/usePictureReader";
import { useVoiceInstall } from "@/hooks/useVoiceInstall";
import { catalogueTitle, fileTitle, plainModelName } from "@/lib/chatModelNames";
import { ContextButton, ContextMeter } from "@/components/chat/ContextMeter";
import { MemoryPanel } from "@/components/chat/MemoryPanel";
import { PictureQuestion } from "@/components/chat/PictureQuestion";
import {
  estimateTokens,
  needsCompaction,
  splitForCompaction,
  usageWith,
  type ContextUsage,
} from "@/lib/chatContext";
import {
  chatJobIds,
  chatTitle,
  currentChatId,
  forgetEarlierJobs,
  loadChats,
  needsRepair,
  newChatId,
  saveChat,
  sentByPage,
  verdictWords,
  withMessageEdited,
  type SavedChat,
} from "@/lib/chatHistory";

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
  vision_reviewers?: VisionReviewerOption[];
  moe_cache?: Record<string, unknown>;
  runtime_info?: Record<string, unknown>;
  llama_backend?: string;
}

/** A saved chat with what its last turn used of the model's context. */
type KeptChat = SavedChat<ChatMsg> & { usage?: ContextUsage | null };

/** Whether a reply holds words: until they come it is only the thinking sign. */
const saysSomething = (text?: string) => Boolean(text?.replace("🤔", "").trim());

/** Why the server refused, in its own words when it gave any. */
const errorDetail = async (resp: Response, otherwise = String(resp.status)): Promise<string> =>
  errorText((await resp.json().catch(() => null))?.detail) || otherwise;

export const ChatPage: React.FC = () => {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  // Voice chat: the microphone fills the message box (audio.cpp speech recognition);
  // replies may be read aloud (audio.cpp text to speech); voice mode does both
  // hands-free, listening again after each spoken reply.
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus | null>(null);
  const [voicePrefs, setVoicePrefs] = useState<VoicePrefs>(loadVoicePrefs);
  // A voice conversation runs on from the turn it began with: it reads the newest here.
  const voicePrefsRef = useRef(voicePrefs);
  const [recording, setRecording] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [readAloud, setReadAloud] = useState(
    () => localStorage.getItem("rf_chat_read_aloud") === "1",
  );
  const readAloudRef = useRef(readAloud);
  const [voiceMode, setVoiceMode] = useState(false);
  const [speaking, setSpeaking] = useState(false);
  const recordingRef = useRef<Recording | null>(null);
  // The question to the browser for the microphone that is still open, if any.
  const askingRef = useRef<symbol | null>(null);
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
  // "Use in Chat" on the Models page, also while this page waits in the background.
  const requested = useAppStore((s) => s.chatModelRequest);
  const [taken, setTaken] = useState<typeof requested>(null);
  if (requested && requested !== taken) {
    setTaken(requested);
    setSelectedModel(requested.model);
  }
  const [activeProjector, setActiveProjector] = useState<string | null>(null);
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
  const [sampling, setSampling] = useState(SAMPLING);
  const maxTokens = sampling.max_tokens;
  const defaultReasoningEffort = String(
    bootstrap?.defaults?.llm_chat_reasoning_effort || "Auto",
  ).toLowerCase();
  const [reasoningEffortOverride, setReasoningEffortOverride] = useState<string | null>(null);
  const reasoningEffort = reasoningEffortOverride ?? defaultReasoningEffort;

  const [assistantEditor, setAssistantEditor] = useState<"create" | "edit" | null>(null);

  // The settings beside the conversation: the section it was opened for, or closed.
  const [settingsFor, setSettingsFor] = useState<SettingsSection | "voice" | null>(null);
  const settingsOpener = useRef<HTMLElement | null>(null);
  const [openSections, setOpenSections] = useState<SettingsSection[]>(["model"]);
  const toggleSection = (id: SettingsSection, open: boolean) =>
    setOpenSections((current) => (open ? [...current, id] : current.filter((item) => item !== id)));
  const openSettings = (section: SettingsSection | "voice") => {
    // From one panel to the other, the button that opened the first one stays the way back.
    if (!settingsFor) settingsOpener.current = document.activeElement as HTMLElement | null;
    if (section === "voice") void refreshVoice();
    else {
      setOpenSections((current) => (current.includes(section) ? current : [...current, section]));
    }
    setSettingsFor(section);
  };
  const closeSettings = () => {
    setSettingsFor(null);
    const opener = settingsOpener.current;
    (opener?.isConnected && opener !== document.body ? opener : inputRef.current)?.focus();
  };

  // The open conversation, kept in the browser and restored after a reload.
  const [restored] = useState(() => {
    const id = currentChatId();
    return loadChats<ChatMsg>().find((chat) => chat.id === id) as KeptChat | undefined;
  });
  const [chatId, setChatId] = useState(() => currentChatId() || newChatId());
  const [messages, showMessages] = useState<ChatMsg[]>(restored?.messages ?? []);
  // The newest messages, also while another page is shown: React runs no effects here then.
  const messagesRef = useRef(messages);
  const setMessages = useCallback((change: ChatMsg[] | ((current: ChatMsg[]) => ChatMsg[])) => {
    messagesRef.current = typeof change === "function" ? change(messagesRef.current) : change;
    showMessages(messagesRef.current);
  }, []);
  // What the last turn used of the model's context (kept with the chat).
  const [contextUsage, setContextUsage] = useState<ContextUsage | null>(restored?.usage ?? null);
  const retitle = useRef(false);
  const [compacting, setCompacting] = useState(false);
  const compactingRef = useRef(false);
  // The reply handler (defined first) reaches compactNow through this.
  const compactRef = useRef<((list: ChatMsg[]) => Promise<ChatMsg[]>) | null>(null);
  // Sending from a recording: with the files and settings of now, not of when it began.
  const sendRef = useRef<((spoken?: string) => Promise<void>) | null>(null);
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
  const serverRun = bootstrap?.server_run;
  // The messages this page began with. A job started before the server answered is new:
  // it was called gone too, and ran on unseen.
  const restoredCount = useRef(messages.length);
  const savedRun = useRef(restored?.run);
  // Job numbers restart with the backend: a chat saved in an earlier run must not show
  // (or review again) whatever job now has its number.
  useEffect(() => {
    if (!serverRun) return;
    if (savedRun.current && savedRun.current !== serverRun) {
      // oxlint-disable-next-line react/set-state-in-effect -- once, when the backend run is known
      setMessages((current) => forgetEarlierJobs(current, restoredCount.current));
    }
    savedRun.current = serverRun;
  }, [serverRun, setMessages]);
  const keepChat = (messages: ChatMsg[]) => {
    const kept: KeptChat = {
      id: chatId,
      // A chat keeps its first title, unless its first message was edited.
      title:
        (!retitle.current && loadChats<ChatMsg>().find((chat) => chat.id === chatId)?.title) ||
        chatTitle(messages),
      updated: Date.now(),
      run: serverRun,
      messages,
      usage: contextUsage,
    };
    saveChat<ChatMsg>(kept);
    retitle.current = false;
  };
  const keepShownChat = useEffectEvent(() => keepChat(messages));
  useEffect(() => {
    const timer = window.setTimeout(() => keepShownChat(), 600);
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
    followDrag(move, () => localStorage.setItem("rf.chat.composerHeight", String(latest)));
  };
  const [attachedImages, setAttachedImages] = useState<string[]>([]);
  // Uploads are stored under a random name; the chip shows the user's own.
  const [imageNames, setImageNames] = useState<Record<string, string>>({});
  // Uploaded documents: the stored path and the file's own name (shown and cited).
  // The files being uploaded or opened: Send waits, or the message would go without them.
  const [attachingFiles, setAttachingFiles] = useState<File[]>([]);
  const attaching = attachingFiles.map((file) => file.name).join(", ");
  const attachingRef = useRef(0);
  const [attachedDocs, setAttachedDocs] = useState<Array<{ path: string; name: string }>>([]);
  const [streaming, setStreaming] = useState(false);
  const [galleryPickerOpen, setGalleryPickerOpen] = useState(false);

  const threadRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLTextAreaElement | null>(null);
  const pictureInputRef = useRef<HTMLInputElement | null>(null);
  const docInputRef = useRef<HTMLInputElement | null>(null);
  // The thread follows a reply being written, until the user scrolls up to read.
  const [atEnd, setAtEnd] = useState(true);
  const followRef = useRef(true);
  const scrollToEnd = () => {
    const box = threadRef.current;
    if (box) box.scrollTop = box.scrollHeight;
  };

  const [modelRequests] = useState(latestOnly);
  const refreshModels = async () => {
    const request = modelRequests.start();
    try {
      const res = await apiFetch<ChatModelsResponse>("/api/v1/chat/models");
      if (!modelRequests.isCurrent(request)) return; // It would show a model just unloaded.
      setModels(res.models || []);
      setModelsLoaded(true);
      setCatalogue(res.catalogue || []);
      setProjectors(res.projectors || []);
      setActiveModel(res.active_model || null);
      setToolsTooSmall(Boolean(res.image_tools_too_small));
      setActiveProjector(res.vision_projector || null);
      setVisionReviewers(res.vision_reviewers || []);
      setMoeCache(res.moe_cache || null);
      if (res.llama_backend) setLlamaBackend(res.llama_backend);
      if (res.selected_projector) setSelectedProjector(res.selected_projector);
      if (res.drafter_choices) setDrafterChoices(res.drafter_choices);
      // The model last picked here, even if it was never loaded with the Load button.
      const picked = localStorage.getItem("rf.chat.model");
      const last = res.models.some((m) => m.name === picked || m.path === picked) ? picked : "";
      setSelectedModel(
        // Nothing installed: the person chooses. The first of the catalogue was a 17 GB file.
        (prev) => prev || last || res.selected || res.models[0]?.name || "",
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
    if (followRef.current && messages.length) scrollToEnd();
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
  // Review looks at the pictures, videos and 3D models Chat made (not a draft or sound).
  const reviewAllowed =
    imageToolMode === "run" || mediaTools.includes("video") || mediaTools.includes("3d");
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

  // The model's own picture reader: asked about once a picture waits, or in the settings.
  const pictureReader = usePictureReader(
    selectedModel,
    (visionOn && attachedImages.length > 0) || (settingsFor !== null && settingsFor !== "voice"),
    () => void refreshModels(),
  );
  // A model not on this PC yet comes with its reader, unless the tick is taken away.
  const [withReader, setWithReader] = useState(true);
  const pictureHelper =
    visionReviewer !== "auto"
      ? (visionReviewers.find((r) => r.value === visionReviewer)?.label ?? visionReviewer)
      : pictureReader.is?.helper
        ? fileTitle(pictureReader.is.helper)
        : "Florence-2";

  const handleLoadModel = async () => {
    if (!selectedModel || modelBusy) return;
    setModelBusy(true);
    try {
      await apiFetch("/api/v1/chat/load", {
        method: "POST",
        body: JSON.stringify({
          model: selectedModel,
          projector: selectedProjector === "Auto" ? "Auto" : selectedProjector || null,
          own_reader: !selectedIsInstalled && withReader,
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
      pushToast("error", err instanceof Error ? err.message : t("Failed to load chat model."));
    }
  };

  const [unloading, setUnloading] = useState(false);
  const handleUnloadModel = async () => {
    setModelBusy(true);
    setUnloading(true);
    try {
      await apiFetch("/api/v1/chat/unload", { method: "POST" });
      pushToast("info", t("Unloading chat model..."));
      setTimeout(refreshModels, 800);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setUnloading(false);
      setModelBusy(false);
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

  const handleOpenImageInEditor = (src: string) => openInEditor(pathFromMediaUrl(src) || src);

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
        err instanceof Error ? err.message : t("Could not load latest Gallery image."),
      );
    }
  };

  const stoppedRef = useRef(false);

  const streamCompletion = async (
    historyForApi: ChatMsg[],
    imgs: string[],
    docs: Array<{ path: string; name: string }>,
  ): Promise<string> => {
    stoppedRef.current = false;
    followRef.current = true;
    setMessages([...historyForApi, { role: "assistant", content: "" }]);
    setStreaming(true);
    useAppStore.setState({ chatReplying: true });
    let shown = steadily(() => {});

    try {
      const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/completions`, {
        method: "POST",
        headers: requestHeaders("application/json"),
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
          // Its own reader is downloaded only when the user says so.
          own_reader: false,
          image_detail: imageDetail,
          force_image: false,
          update_create_prompt: updateCreatePrompt,
          images: imgs,
          attachments: docs.map((doc) => doc.path),
          attachment_names: docs.map((doc) => doc.name),
          ...sampling,
          reasoning_effort: reasoningEffort === "auto" ? null : reasoningEffort,
          stream: true,
        }),
      });
      if (!resp.ok || !resp.body) {
        throw new Error(await errorDetail(resp, `Chat failed (${resp.status})`));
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
      let answering = false;
      shown = steadily(() => {
        const reply: ChatMsg = {
          role: "assistant",
          content: accumulated,
          reasoning: accumulatedReasoning || undefined,
          sources,
          promptProposal,
        };
        setMessages((prev) => [...prev.slice(0, -1), reply]);
      });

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
            if (!answering && (accumulatedReasoning || saysSomething(accumulated))) {
              // The first words: the model this message loaded is ready now.
              answering = true;
              void refreshModels();
            }
            shown.soon();
          } catch (e) {
            if (e instanceof Error && e.message !== "Unexpected end of JSON input") {
              throw e;
            }
          }
        }
      }
      shown.now();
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
              "The reply reached its token limit. Raise Max tokens in Chat settings for a longer answer.",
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
          if (last?.role === "assistant") next[next.length - 1] = { ...last, failed: "Stopped." };
          return next;
        });
      }
      refreshModels();
      if (memoryOn) setMemoryTick((n) => n + 1);
      if (needsCompaction(latestUsage, compactAt, "", maxTokens)) {
        // Compact while the chat is idle, so the next message starts with room.
        window.setTimeout(() => {
          // A repair the page asked for may be written by now; it compacts after that one.
          if (!useAppStore.getState().chatReplying) void compactRef.current?.(messagesRef.current);
        }, 0);
      }
      if (useAppStore.getState().activeTab !== "chat") {
        // Nobody is at the chat: it neither reads aloud nor listens.
      } else if (voiceStatus?.tts && (readAloudRef.current || voiceModeRef.current)) {
        void speakReply(accumulated);
      } else if (voiceModeRef.current) {
        void startListening();
      }
      return accumulated;
    } catch (err) {
      shown.now(); // What arrived before it broke stays.
      const reason =
        err instanceof TypeError
          ? // The browser's own words for a lost connection ("Failed to fetch") help nobody.
            "RuinedFooocus does not answer. Check that it is still running, then try again."
          : err instanceof Error
            ? err.message
            : "Chat request failed.";
      // The reply says why it stopped, so no empty bubble is left behind.
      setMessages((prev) => {
        const next = [...prev];
        const last = next[next.length - 1];
        if (last?.role === "assistant") next[next.length - 1] = { ...last, failed: reason };
        return next;
      });
      // The reply shows it; a message is for someone who went to another page meanwhile.
      if (useAppStore.getState().activeTab !== "chat") pushToast("error", reason);
      return "";
    } finally {
      // Answered while another page is shown: saved here, or closing RF now would lose it.
      if (useAppStore.getState().activeTab !== "chat") keepChat(messagesRef.current);
      setStreaming(false);
      useAppStore.setState({ chatReplying: false });
    }
  };

  /** Upload a file for the message; a refused one (empty, too large) says why. */
  const attach = async (
    file: File,
    readable?: (path: string, name: string) => Promise<string | null>,
  ) => {
    attachingRef.current += 1;
    setAttachingFiles((current) => [...current, file]);
    try {
      const { path } = await uploadMedia(file);
      return readable ? await readable(path, file.name) : path;
    } catch (err) {
      pushToast("error", err instanceof Error ? t(err.message) : t("Failed"));
      return null;
    } finally {
      attachingRef.current -= 1;
      setAttachingFiles((current) => current.filter((item) => item !== file));
    }
  };

  /** The path to read a document from: a protected PDF asks for its password first. */
  const readablePath = async (path: string, name: string) => {
    if (!/\.pdf$/i.test(name)) return path;
    let password: string | null = null;
    for (let wrong = false; ; wrong = true) {
      try {
        const found = await apiFetch<{ locked: boolean; path?: string }>(
          "/api/v1/chat/documents/unlock",
          { method: "POST", body: JSON.stringify({ path, password }) },
        );
        if (!found.locked) return found.path ?? path;
      } catch {
        return path; // Damaged or too large: the reply says why.
      }
      password = await ask({
        title: t("This PDF is protected"),
        text: wrong ? t("That password is not right. Try again.") : name,
        field: { label: t("Password"), value: "", secret: true },
        actions: [{ value: "open", label: t("Open"), tone: "primary" }],
      });
      if (password === null) return null;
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
    voicePrefsRef.current = next;
    setVoicePrefs(next);
    saveVoicePrefs(next);
    if (audioRef.current) audioRef.current.playbackRate = next.speed;
  };
  // The main language of speech: the chosen one, else the app's.
  const voiceInstall = useVoiceInstall(refreshVoice, (task, id) =>
    changeVoicePrefs(withVoiceModel(voicePrefsRef.current, task, id)),
  );
  const mainLanguage = (prefs: VoicePrefs) =>
    prefs.language === "auto" ? locale.split("-")[0].toLowerCase() : prefs.language;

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

  const fetchSpeech = async (text: string, language?: string) => {
    const prefs = voicePrefsRef.current;
    const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/voice/speak`, {
      method: "POST",
      headers: requestHeaders("application/json"),
      credentials: "include",
      // Each language of the text is read by a voice model that speaks it.
      body: JSON.stringify({
        text,
        language: language ?? mainLanguage(prefs),
        model: prefs.tts === "Auto" ? null : prefs.tts,
        voice: prefs.voice,
      }),
    });
    if (!resp.ok) throw new Error(await errorDetail(resp));
    return URL.createObjectURL(await resp.blob());
  };

  // Reads a reply aloud part by part: the next part is made while one plays.
  const speakReply = async (text: string, language?: string) => {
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
    // The part made ahead; its failure is told when its turn comes.
    let next: Promise<string> | null = null;
    const fetchNext = (part: string) => {
      next = fetchSpeech(part, language);
      next.catch(() => {});
      return next;
    };
    try {
      let coming = fetchNext(parts[0]);
      for (let index = 0; index < parts.length; index++) {
        const url = await coming;
        next = null;
        if (run !== speechRunRef.current) {
          URL.revokeObjectURL(url);
          return;
        }
        if (index + 1 < parts.length) coming = fetchNext(parts[index + 1]);
        await new Promise<void>((resolve, reject) => {
          const audio = new Audio(url);
          // Stopping ends it too; anything else that keeps it silent is told.
          const failed = (reason?: string) =>
            run === speechRunRef.current ? reject(new Error(reason || t("Failed"))) : resolve();
          audioRef.current = audio;
          audio.playbackRate = voicePrefsRef.current.speed;
          audio.addEventListener("ended", () => resolve(), { once: true });
          audio.addEventListener("error", () => failed(audio.error?.message), { once: true });
          audio.play().catch((error: Error) => failed(error.message));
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
      // Stopped before the part made ahead was played.
      void (next as Promise<string> | null)?.then(
        (url) => URL.revokeObjectURL(url),
        () => {},
      );
      if (run === speechRunRef.current) {
        setSpeaking(false);
        audioRef.current = null;
        if (voiceModeRef.current) void startListening();
      }
    }
  };

  const startListening = async () => {
    // One recording at a time, also while the browser asks for the microphone: a second one
    // would leave the first on, with nothing to stop it.
    if (recordingRef.current || askingRef.current) return;
    stopSpeaking();
    const asking = Symbol("microphone");
    askingRef.current = asking;
    try {
      const started = await startRecording({
        onLevel: setMicLevel,
        // Voice mode sends after a pause; the microphone button waits for a click.
        silenceMs: voiceModeRef.current ? 1300 : undefined,
        onSilence: () => void finishListening(),
        maxMs: 120000,
      });
      if (askingRef.current !== asking || useAppStore.getState().activeTab !== "chat") {
        started.cancel(); // Switched off, or left, while the browser asked.
        return;
      }
      recordingRef.current = started;
      setRecording(true);
    } catch (error) {
      if (askingRef.current !== asking) return;
      voiceModeRef.current = false;
      setVoiceMode(false);
      pushToast(
        "error",
        t("The microphone is not available: {reason}", {
          reason: t(error instanceof Error ? error.message : String(error)),
        }),
      );
    } finally {
      if (askingRef.current === asking) askingRef.current = null;
    }
  };

  const writeSpoken = (heard: string) =>
    setInput((prev) => (prev.trim() ? `${prev.trimEnd()} ${heard}` : heard));
  const finishListening = async () => {
    const rec = recordingRef.current;
    if (!rec) return;
    recordingRef.current = null;
    setRecording(false);
    setMicLevel(0);
    const clip = await rec.stop();
    setTranscribing(true);
    try {
      const prefs = voicePrefsRef.current;
      const query = new URLSearchParams({
        language: prefs.language,
        fallback: locale.split("-")[0].toLowerCase(),
        ...(prefs.asr === "Auto" ? {} : { model: prefs.asr }),
      });
      const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/voice/transcribe?${query}`, {
        method: "POST",
        headers: requestHeaders("audio/wav"),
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
      if (voiceModeRef.current && attachingRef.current) {
        // A file attached while the recording ran goes with it: once it is on the page.
        const wait = () => new Promise((resolve) => setTimeout(resolve, 100));
        while (attachingRef.current) await wait();
        await wait();
      }
      if (voiceModeRef.current) await sendRef.current?.(heard);
      else writeSpoken(heard);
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
    if (next) void startListening();
    else hush();
  };
  const hush = () => {
    askingRef.current = null;
    recordingRef.current?.cancel();
    recordingRef.current = null;
    setRecording(false);
    setMicLevel(0);
    stopSpeaking();
  };
  // Leaving Chat switches the microphone and the voice off: nothing on another page would
  // show that they are on, or stop them.
  const leave = useEffectEvent(() => {
    voiceModeRef.current = false;
    setVoiceMode(false);
    hush();
  });
  useEffect(() => () => leave(), []);

  // After a video or 3D job Chat started finishes, the chat model looks at a
  // picture of it (three frames, four views) and says whether it fits; on a FIX it
  // may make it again. At most MEDIA_REVIEWS per message the user sent.
  const MEDIA_REVIEWS = 2;
  const mediaReviewsRef = useRef(0);
  // Jobs in a restored chat were reviewed when they finished: never again.
  const [restoredJobs] = useState(() => new Set<number>(chatJobIds(messages)));
  const reviewedJobsRef = useRef(restoredJobs);
  const openChat = (chat: SavedChat<ChatMsg>) => {
    const shown =
      chat.run && chat.run !== serverRun ? forgetEarlierJobs(chat.messages) : chat.messages;
    for (const id of chatJobIds(shown)) reviewedJobsRef.current.add(id);
    followRef.current = true;
    setChatId(chat.id);
    setMessages(shown);
    restoredCount.current = 0; // Already sorted out above.
    setContextUsage((chat as KeptChat).usage ?? null);
    setAttachedImages([]);
    setAttachedDocs([]);
  };
  const startNewChat = () => {
    // The finished chat stays in Recent chats.
    setChatId(newChatId());
    restoredCount.current = 0;
    setMessages([]);
    setContextUsage(null);
    setAttachedImages([]);
    setAttachedDocs([]);
    inputRef.current?.focus();
  };
  const [finishedJob, setFinishedJob] = useState<GenerationJob | null>(null);
  const reviewMediaJob = useEffectEvent((job: GenerationJob) => {
    // Only while it is what the chat is about: the user may have written on, or opened
    // another chat.
    const current = () => chatJobIds(messagesRef.current.slice(-1)).includes(job.job_id);
    if (!reviewOn || reviewedJobsRef.current.has(job.job_id) || !current()) return;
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
        if (!current() || useAppStore.getState().chatReplying || compactingRef.current) return;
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
  // Not into a reply that is still being written, nor into a compaction: after it.
  const occupied = streaming || compacting;
  useEffect(() => {
    if (finishedJob && !occupied) reviewMediaJob(finishedJob);
  }, [finishedJob, occupied]);

  // Older messages become one summary the model keeps reading (the latest exchange
  // stays as written); with memory on, the model also updates memories from them.
  const compactNow = async (list: ChatMsg[]): Promise<ChatMsg[]> => {
    const { older, kept } = splitForCompaction(list);
    if (!older.length || compactingRef.current) return list;
    compactingRef.current = true;
    setCompacting(true);
    try {
      const resp = await fetch(`${getApiBaseUrl()}/api/v1/chat/completions`, {
        method: "POST",
        headers: requestHeaders("application/json"),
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
        usage ? { ...usage, prompt: estimateTokens(summary), reply: 0, cached: 0 } : usage,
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
      compactingRef.current = false;
      setCompacting(false);
    }
  };

  useEffect(() => {
    compactRef.current = compactNow;
  });

  const handleSend = async (spoken?: string) => {
    const text = (spoken ?? input).trim();
    if (!text || streaming || compacting || attaching) {
      if (spoken) writeSpoken(spoken); // Not now: the words stay in the box.
      return;
    }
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
    // In voice mode this runs from a recording that began before the last reply.
    const sofar = messagesRef.current;
    const base = needsCompaction(contextUsage, compactAt, text, maxTokens)
      ? await compactNow(sofar)
      : sofar;
    await streamCompletion([...base, userMsg], imgs, docs);
  };

  useEffect(() => {
    sendRef.current = handleSend;
  });

  const stopReply = () => {
    stoppedRef.current = true;
    apiFetch("/api/v1/chat/stop", { method: "POST" }).catch((err: unknown) =>
      pushToast("error", err instanceof Error ? err.message : t("Failed")),
    );
  };

  const handleRegenerate = async () => {
    if (streaming || compacting || messages.length === 0) return;
    const base =
      messages[messages.length - 1].role === "assistant" ? messages.slice(0, -1) : [...messages];
    if (base.length === 0) return;
    // The question's pictures and documents go with it again.
    const question = base[base.length - 1];
    await streamCompletion(base, question.images ?? [], attachedDocs);
  };

  /** One of the user's messages, asked differently: the chat goes on from there. */
  const handleEdit = async (index: number, text: string) => {
    if (streaming || compacting) return;
    stopSpeaking();
    mediaReviewsRef.current = 0;
    if (index === messages.findIndex((message) => message.role === "user")) retitle.current = true;
    const edited = withMessageEdited(messages, index, text);
    const question = edited[index];
    inputRef.current?.focus({ preventScroll: true });
    // Messages the dropped summary stood in for may fill the context again.
    let base = edited.slice(0, index);
    const usage = usageWith(contextUsage, base);
    setContextUsage(usage);
    if (needsCompaction(usage, compactAt, text, maxTokens)) base = await compactNow(base);
    await streamCompletion([...base, question], question.images ?? [], attachedDocs);
  };

  const selectedFile = selectedModel.split(/[\\/]/).pop() || "";
  const selectedTitle = (() => {
    for (const group of catalogue) {
      const variant = group.variants.find(
        (v) => v.value === selectedModel || v.value === selectedModelItem?.path,
      );
      if (variant) return catalogueTitle(group.label, variant.label).label;
    }
    return fileTitle(selectedFile);
  })();
  const ready = Boolean(activeName) && activeName === selectedFile;
  const lastMessage = messages.at(-1);
  // Before the first words the model loads or thinks. With words already there, a tool
  // makes something: the chat model is set aside meanwhile to free the GPU.
  const hasWords = Boolean(lastMessage?.reasoning || saysSomething(lastMessage?.content));
  const waitingFor = !streaming
    ? ""
    : !hasWords
      ? selectedModel && !ready
        ? `${t("Loading")} ${selectedFile}...`
        : t("Thinking...")
      : saysSomething(lastMessage?.content) && !activeModel
        ? t("Making it now...")
        : "";
  const loadingState = unloading
    ? t("Unloading model…")
    : modelBusy || (streaming && !activeModel && !hasWords)
      ? t("Loading model…")
      : streaming && !activeModel
        ? t("Making it now...")
        : "";
  const chatSettingsOpen = settingsFor !== null && settingsFor !== "voice";
  const seesPictures = (ready && Boolean(activeProjector)) || selectedVision === true;
  const noModel = modelsLoaded && models.length === 0;
  const toggleReadAloud = () => {
    const next = !readAloud;
    readAloudRef.current = next;
    setReadAloud(next);
    localStorage.setItem("rf_chat_read_aloud", next ? "1" : "0");
    if (!next) stopSpeaking();
  };

  return (
    <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
      <h1 className="sr-only">{t("Chat")}</h1>
      <header className="flex shrink-0 flex-wrap items-center gap-2 border-b border-[var(--rf-border)] px-4 py-2.5">
        <RfSelect
          size="sm"
          ariaLabel={t("Local chat model")}
          menuWidth={352}
          value={selectedModel}
          onChange={(val) => {
            setSelectedModel(val);
            localStorage.setItem("rf.chat.model", val);
            // A projector belongs to one model: switching models must not carry
            // the last one over (Muse's to Qwen4). Its own, else Auto.
            const chosen = models.find((m) => m.path === val || m.name === val);
            setSelectedProjector(chosen?.suggested_projector || "Auto");
          }}
          placeholder={modelsLoaded ? t("Choose a model") : t("Loading...")}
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
                  ...(known
                    ? catalogueTitle(known.group.label, known.v.label)
                    : { label: fileTitle(m.name) }),
                  // Vision models read pictures; they are listed apart from chat models.
                  group:
                    m.category === "vision"
                      ? t("Installed vision models")
                      : t("Installed local GGUF"),
                };
              }),
            ...catalogue
              .flatMap((group) => group.variants.map((v) => ({ group, v })))
              .sort((x, y) => Number(x.v.category === "vision") - Number(y.v.category === "vision"))
              .filter(({ v }) => !(v.installed && models.some((m) => m.path === v.value)))
              .map(({ group, v }) => ({
                value: v.value,
                ...catalogueTitle(group.label, v.label),
                group:
                  v.category === "vision" ? t("Vision model catalogue") : t("Chat GGUF Catalogue"),
              })),
          ]}
          className="w-52 xl:w-72"
        />
        {loadingState ? (
          <Badge>
            <Loader2 className="h-3 w-3 animate-spin" />
            {loadingState}
          </Badge>
        ) : ready ? (
          <ReadyBadge title={activeModel ?? ""} />
        ) : !selectedModel ? null : (
          <button
            type="button"
            onClick={() => void handleLoadModel()}
            disabled={!selectedModel}
            title={t("Not loaded: it loads when you send a message.")}
            className="rf-btn-ghost flex h-8 cursor-pointer items-center gap-1.5 px-2.5 text-[0.8125rem]"
          >
            <Play className="h-3.5 w-3.5" />
            {selectedIsInstalled || !modelsLoaded ? t("Load now") : t("Download & Load")}
          </button>
        )}

        <div className="flex items-center gap-0.5 md:ml-2">
          <RfSelect
            size="sm"
            ariaLabel={t("Assistant")}
            value={selectedAssistant}
            placeholder={t("Loading...")}
            onChange={(val) => setSelectedAssistant(val)}
            options={assistants.map((a) => ({ value: a.identity, label: a.name }))}
            className="w-36 xl:w-44"
          />
          {currentAssistantObj?.editable && (
            <IconButton
              icon={Pencil}
              label={t("Edit assistant")}
              onClick={() => setAssistantEditor("edit")}
            />
          )}
          <IconButton
            icon={Plus}
            label={t("Create new assistant")}
            onClick={() => setAssistantEditor("create")}
          />
        </div>

        <div className="ml-auto flex items-center gap-1.5">
          <button
            type="button"
            disabled={streaming || compacting}
            onClick={startNewChat}
            aria-label={t("New chat")}
            title={t("New chat")}
            className="rf-btn-secondary flex h-8 min-w-8 cursor-pointer items-center justify-center gap-1.5 px-2 text-[0.8125rem] xl:px-2.5"
          >
            <MessageSquarePlus className="h-4 w-4 shrink-0" />
            <span className="hidden xl:inline">{t("New chat")}</span>
          </button>
          <RecentChats<ChatMsg>
            currentId={chatId}
            disabled={streaming || compacting}
            onOpen={openChat}
            onDeletedCurrent={startNewChat}
          />
          <button
            type="button"
            aria-expanded={chatSettingsOpen}
            aria-label={t("Chat settings")}
            title={t("Chat settings")}
            data-active={chatSettingsOpen}
            onClick={() => (chatSettingsOpen ? closeSettings() : openSettings("model"))}
            className="rf-btn-secondary flex h-8 min-w-8 cursor-pointer items-center justify-center gap-1.5 px-2 text-[0.8125rem] xl:px-2.5"
          >
            <SlidersHorizontal className="h-4 w-4 shrink-0" />
            <span className="hidden xl:inline">{t("Chat settings")}</span>
          </button>
        </div>
      </header>

      <div className="relative flex min-h-0 flex-1">
        <div className="flex min-w-0 flex-1 flex-col">
          <div className="relative min-h-0 flex-1">
            <div
              ref={threadRef}
              className="h-full overflow-y-auto px-4"
              onScroll={(e) => {
                const box = e.currentTarget;
                const near = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
                followRef.current = near;
                setAtEnd(near);
              }}
              // A picture grows the thread after the scroll to its end.
              onLoadCapture={() => {
                if (followRef.current && messages.length) scrollToEnd();
              }}
            >
              {messages.length === 0 && (
                <div className="flex min-h-full flex-col justify-center py-6">
                  <ChatStart
                    noModel={noModel}
                    makes={makes}
                    visionOn={visionOn}
                    onExample={(text) => {
                      setInput(text);
                      inputRef.current?.focus();
                    }}
                    onAttachPicture={() => pictureInputRef.current?.click()}
                  />
                </div>
              )}
              {messages.length > 0 && (
                <div className="mx-auto max-w-3xl space-y-2 py-6">
                  {messages.map((m, idx) =>
                    m.summary && m.compacted ? null : m.summary ? (
                      <details
                        key={idx}
                        className="rounded-xl border border-dashed border-[var(--rf-border-strong)] px-3 py-2 text-[0.8125rem] text-[var(--rf-text-muted)]"
                      >
                        <summary className="cursor-pointer select-none">
                          {t("The messages above are summarized for the model from here on")}
                        </summary>
                        <div className="mt-2 whitespace-pre-wrap leading-relaxed">{m.content}</div>
                      </details>
                    ) : m.role === "user" && sentByPage(m) ? (
                      <details
                        key={idx}
                        className="pl-11 text-[0.8125rem] text-[var(--rf-text-muted)]"
                      >
                        <summary className="cursor-pointer select-none">
                          {m.images?.length
                            ? t("Chat checks its result")
                            : t("Chat makes it again")}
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
                      <ChatMessage
                        key={`${chatId}-${idx}`}
                        message={m}
                        shownContent={
                          idx > 0 && sentByPage(messages[idx - 1])
                            ? verdictWords(
                                m.content,
                                t("It fits your request."),
                                t("Not right yet:"),
                              )
                            : m.content
                        }
                        last={idx === messages.length - 1}
                        streaming={streaming}
                        waitingFor={waitingFor}
                        assistantName={currentAssistantObj?.name ?? ""}
                        assistantPicture={assistantPicture}
                        onOpenEditor={handleOpenImageInEditor}
                        onJobDone={idx === messages.length - 1 ? setFinishedJob : undefined}
                        onCopy={() => void actions.copy(m.content, "Copied message")}
                        onReadAloud={
                          m.role === "assistant" && voiceStatus?.tts
                            ? () => void speakReply(m.content)
                            : undefined
                        }
                        onRegenerate={() => void handleRegenerate()}
                        onEdit={(text) => void handleEdit(idx, text)}
                        onApplyPrompt={(prompt) => replayInCreate({ prompt, prompt_only: true })}
                      />
                    ),
                  )}
                </div>
              )}
            </div>
            {!atEnd && messages.length > 0 && (
              <div className="pointer-events-none absolute inset-x-0 bottom-3 flex justify-center">
                <IconButton
                  icon={ArrowDown}
                  label={t("Go to the latest message")}
                  variant="secondary"
                  className="pointer-events-auto rounded-full! shadow-lg"
                  onClick={scrollToEnd}
                />
              </div>
            )}
          </div>

          {/* Without a model there is nobody to write to. */}
          <div className={`shrink-0 px-4 pb-4 pt-1 ${noModel ? "hidden" : ""}`}>
            <div className="mx-auto max-w-3xl space-y-2">
              {(voiceMode || speaking || recording || transcribing) && (
                <div
                  role="status"
                  className="flex min-h-10 items-center justify-between gap-3 rounded-xl bg-[var(--rf-accent-soft)] py-1 pl-3 pr-1.5 text-[0.8125rem]"
                >
                  <span className="flex min-w-0 items-center gap-2">
                    {voiceMode || !speaking ? (
                      <AudioLines className="h-4 w-4 shrink-0 text-[var(--rf-accent-text)]" />
                    ) : (
                      <Volume2 className="h-4 w-4 shrink-0 text-[var(--rf-accent-text)]" />
                    )}
                    {voiceMode
                      ? t("Voice conversation: speak, then pause to send. The reply is read aloud.")
                      : speaking
                        ? t("Reading aloud")
                        : recording
                          ? t("Listening. Press the microphone again to turn it into text.")
                          : t("Turning your words into text...")}
                  </span>
                  <span className="flex shrink-0 items-center gap-1">
                    <IconButton
                      icon={Settings2}
                      label={t("Voice settings")}
                      onClick={() => openSettings("voice")}
                    />
                    {speaking && (
                      <button
                        type="button"
                        onClick={stopSpeaking}
                        className="rf-btn-ghost h-8 cursor-pointer px-2.5"
                      >
                        {t("Stop reading")}
                      </button>
                    )}
                    {voiceMode && (
                      <button
                        type="button"
                        onClick={toggleVoiceMode}
                        className="rf-btn-secondary h-8 cursor-pointer px-2.5"
                      >
                        {t("End")}
                      </button>
                    )}
                  </span>
                </div>
              )}

              {visionOn &&
                attachedImages.length > 0 &&
                selectedIsInstalled &&
                pictureReader.is?.state === "available" &&
                (pictureReader.percent !== null || !pictureReader.helperChosen) && (
                  <PictureQuestion
                    model={plainModelName(selectedTitle)}
                    helper={plainModelName(pictureHelper)}
                    bytes={pictureReader.is.reader?.bytes ?? null}
                    percent={pictureReader.percent}
                    onInstall={() => void pictureReader.install()}
                    onHelper={pictureReader.useHelper}
                  />
                )}

              {/* One panel: attachments, the message, then its buttons. Its top edge
                  drags to set the message height. */}
              <div className="rf-input relative flex flex-col rounded-2xl! p-0 focus-within:border-[var(--rf-accent)]">
                <div
                  role="separator"
                  aria-orientation="horizontal"
                  aria-label={t("Resize the message box")}
                  onPointerDown={startComposerResize}
                  className="absolute -top-1.5 left-4 right-4 z-10 h-2.5 cursor-row-resize rounded-full hover:bg-[var(--rf-accent)]/30"
                />
                {(attachedImages.length > 0 || attachedDocs.length > 0 || attaching) && (
                  <div className="flex flex-wrap gap-2 px-3 pt-3 text-xs">
                    {attachedImages.map((path) => {
                      const name = imageNames[path] ?? path.split(/[\\/]/).pop() ?? "";
                      return (
                        <AttachmentChip
                          key={path}
                          name={name}
                          title={name}
                          onRemove={() =>
                            setAttachedImages((prev) => prev.filter((item) => item !== path))
                          }
                        >
                          <img
                            src={mediaUrl(path)}
                            alt=""
                            className="h-8 w-8 rounded object-cover"
                          />
                        </AttachmentChip>
                      );
                    })}
                    {attachedDocs.map((doc) => (
                      <AttachmentChip
                        key={doc.path}
                        name={doc.name}
                        title={`${doc.name}\n${t("Stays for your next questions, until you remove it.")}`}
                        onRemove={() =>
                          setAttachedDocs((prev) => prev.filter((item) => item.path !== doc.path))
                        }
                      >
                        <Paperclip className="ml-1 h-4 w-4 shrink-0" />
                      </AttachmentChip>
                    ))}
                    {attaching && (
                      <span
                        role="status"
                        className="flex min-h-8 items-center gap-2 rounded-lg border border-dashed border-[var(--rf-border-strong)] px-2 text-[var(--rf-text-muted)]"
                      >
                        <Loader2 className="h-4 w-4 shrink-0 animate-spin" />
                        <span className="max-w-48 truncate">{attaching}</span>
                      </span>
                    )}
                  </div>
                )}
                <textarea
                  ref={inputRef}
                  value={input}
                  aria-label={t("Message")}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={(e) => {
                    // Enter also picks a word in Japanese, Chinese and Korean input.
                    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                      e.preventDefault();
                      void handleSend();
                    }
                  }}
                  placeholder={t("Write a message. Enter sends, Shift+Enter starts a new line.")}
                  style={{ height: composerHeight }}
                  className="w-full resize-none bg-transparent px-4 pb-1 pt-3 text-sm leading-relaxed outline-none"
                />
                <div className="flex items-center gap-0.5 px-2 pb-2">
                  <input
                    ref={docInputRef}
                    type="file"
                    accept=".txt,.md,.pdf,.docx,.csv,.json"
                    className="hidden"
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      e.target.value = "";
                      const path = file && (await attach(file, readablePath));
                      if (!path) return;
                      setAttachedDocs((prev) => [...prev, { path, name: file.name }]);
                    }}
                  />
                  <input
                    ref={pictureInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={async (e) => {
                      const file = e.target.files?.[0];
                      e.target.value = "";
                      const path = file && (await attach(file));
                      if (!path) return;
                      setImageNames((prev) => ({ ...prev, [path]: file.name }));
                      setAttachedImages((prev) => [...prev, path]);
                    }}
                  />
                  <IconButton
                    icon={Paperclip}
                    label={t("Attach document")}
                    onClick={() => docInputRef.current?.click()}
                  />
                  <IconButton
                    icon={ImageIcon}
                    label={t("Attach image")}
                    onClick={() => pictureInputRef.current?.click()}
                  />
                  {voiceStatus?.asr &&
                    (transcribing ? (
                      <span className="grid h-8 w-8 place-items-center" role="status">
                        <Loader2 className="h-4 w-4 animate-spin" />
                      </span>
                    ) : (
                      <IconButton
                        icon={recording ? MicOff : Mic}
                        label={
                          recording
                            ? t("Stop and turn the recording into text")
                            : t("Speak your message")
                        }
                        variant={recording ? "danger" : "ghost"}
                        disabled={voiceMode}
                        aria-pressed={recording}
                        onClick={() => (recording ? void finishListening() : void startListening())}
                        style={
                          recording
                            ? {
                                boxShadow: `0 0 0 ${2 + micLevel * 6}px color-mix(in srgb, var(--rf-danger) 35%, transparent)`,
                              }
                            : undefined
                        }
                      />
                    ))}
                  <ChatPopover
                    icon={Ellipsis}
                    label={t("More options")}
                    role="menu"
                    variant="ghost"
                    width="w-72"
                    up
                  >
                    {(close) => (
                      <>
                        <MenuItem
                          icon={Sparkles}
                          label={t("Attach latest generated image")}
                          onClick={() => {
                            void handleAttachLatestImage();
                            close();
                          }}
                        />
                        <MenuItem
                          icon={FolderOpen}
                          label={t("Attach image from Gallery")}
                          onClick={() => {
                            setGalleryPickerOpen(true);
                            close();
                          }}
                        />
                        <hr className="mx-2.5 my-1.5 border-[var(--rf-border)]" />
                        {voiceStatus?.tts && (
                          <MenuItem
                            icon={Volume2}
                            label={t("Read replies aloud")}
                            checked={readAloud}
                            onClick={toggleReadAloud}
                          />
                        )}
                        {voiceStatus?.asr && voiceStatus?.tts && (
                          <MenuItem
                            icon={AudioLines}
                            label={t("Start a voice conversation (hands-free)")}
                            disabled={voiceMode}
                            onClick={() => {
                              toggleVoiceMode();
                              close();
                            }}
                          />
                        )}
                        <MenuItem
                          icon={Settings2}
                          label={t("Voice settings")}
                          onClick={() => {
                            close();
                            openSettings("voice");
                          }}
                        />
                      </>
                    )}
                  </ChatPopover>
                  {readAloud && voiceStatus?.tts && (
                    <IconButton
                      icon={Volume2}
                      label={t("Replies are read aloud; click to stop")}
                      aria-pressed
                      onClick={toggleReadAloud}
                    />
                  )}
                  <span className="mx-1 h-5 w-px shrink-0 bg-[var(--rf-border-strong)]" />
                  <ChatAbilities
                    makes={makes}
                    onToggleMedia={toggleMedia}
                    installed={(media) => !bootstrap || installedFor(media) > 0}
                    imageDraft={imageDraft}
                    onToggleDraft={toggleImageDraft}
                    visionOn={visionOn}
                    onToggleVision={toggleVision}
                    textOnlyModel={selectedVision === false}
                    reviewOn={reviewOn}
                    reviewAllowed={reviewAllowed}
                    onToggleReview={toggleReview}
                  />
                  <span className="flex-1" />
                  <ContextButton
                    usage={contextUsage}
                    threshold={compactAt}
                    compacting={compacting}
                    onOpen={() => openSettings("context")}
                  />
                  {streaming ? (
                    <button
                      type="button"
                      onClick={stopReply}
                      aria-label={t("Stop")}
                      title={t("Stop")}
                      className="rf-btn-danger grid h-9 w-9 shrink-0 cursor-pointer place-items-center"
                    >
                      <Square className="h-4 w-4 fill-current" />
                    </button>
                  ) : (
                    <button
                      type="button"
                      onClick={() => void handleSend()}
                      disabled={!input.trim() || Boolean(attaching)}
                      aria-label={t("Send")}
                      title={t("Send")}
                      className="rf-btn-primary grid h-9 w-9 shrink-0 cursor-pointer place-items-center"
                    >
                      <Send className="h-4 w-4" />
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>

        {settingsFor === "voice" && (
          <ChatSettingsPanel key="voice" title={t("Voice settings")} onClose={closeSettings}>
            <VoiceSettings
              status={voiceStatus}
              prefs={voicePrefs}
              onChange={changeVoicePrefs}
              mainLanguage={mainLanguage(voicePrefs)}
              downloading={voiceInstall.downloading}
              onInstall={voiceInstall.install}
              readAloud={readAloud}
              onReadAloud={toggleReadAloud}
              speaking={speaking}
              listening={recording || transcribing}
              onTry={(language) => void speakReply(VOICE_SAMPLES[language], language)}
              onStop={stopSpeaking}
              conversation={voiceMode}
              onConversation={toggleVoiceMode}
            />
          </ChatSettingsPanel>
        )}
        {settingsFor && settingsFor !== "voice" && (
          <ChatSettingsPanel
            key="chat"
            title={t("Chat settings")}
            shown={settingsFor}
            onClose={closeSettings}
          >
            <SettingsGroup
              id="model"
              title={t("Model")}
              open={openSections}
              onToggle={toggleSection}
            >
              <ModelSettings
                name={selectedTitle}
                file={selectedFile}
                state={
                  loadingState ? (
                    loadingState
                  ) : ready ? (
                    <ReadyBadge title={activeModel ?? ""} />
                  ) : selectedIsInstalled ? (
                    t("Not loaded: it loads when you send a message.")
                  ) : (
                    t("Not installed")
                  )
                }
                notes={[
                  ...(ready && activeProjector ? [t("Vision")] : []),
                  ...(ready && toolsTooSmall
                    ? [
                        t(
                          "Models under 1.5B weights call image tools unreliably. Load a larger chat model to make or edit pictures from Chat.",
                        ),
                      ]
                    : []),
                ]}
                runtime={[
                  t("llama.cpp backend: {backend}", { backend: llamaBackend }),
                  ...(moeCache?.enabled ? ["MoE Cache"] : []),
                ]}
                model={selectedModelItem}
                installed={selectedIsInstalled || !modelsLoaded}
                loaded={Boolean(activeModel)}
                busy={modelBusy}
                onLoad={() => void handleLoadModel()}
                onUnload={() => void handleUnloadModel()}
                projector={selectedProjector}
                projectors={projectors}
                showProjector={showProjector}
                onProjector={setSelectedProjector}
                reader={
                  pictureReader.is?.state === "available" && pictureReader.is.reader
                    ? {
                        bytes: pictureReader.is.reader.bytes,
                        percent: pictureReader.percent,
                        wanted: withReader,
                        onWanted: setWithReader,
                        onInstall: () => void pictureReader.install(),
                      }
                    : null
                }
                drafter={drafterChoice}
                onDrafter={(value) => void chooseDrafter(value)}
                measuring={benchRunning}
                onMeasure={() => void findFastest()}
              />
            </SettingsGroup>
            <SettingsGroup
              id="answers"
              title={t("Replies")}
              open={openSections}
              onToggle={toggleSection}
            >
              <AnswerSettings
                sampling={sampling}
                onSampling={setSampling}
                reasoning={reasoningEffort}
                onReasoning={setReasoningEffortOverride}
              />
            </SettingsGroup>
            <SettingsGroup
              id="pictures"
              title={t("Attached pictures")}
              open={openSections}
              onToggle={toggleSection}
            >
              <Field
                label={t("Vision fallback")}
                hint={
                  !visionOn
                    ? t("Vision is off: attached pictures are not read, only passed to tools.")
                    : seesPictures
                      ? t("Not needed now: this chat model reads pictures itself.")
                      : selectedVision === false
                        ? t(
                            "This chat model cannot see. The model chosen here describes pictures to it.",
                          )
                        : t("Describes pictures to a chat model that cannot see them itself.")
                }
              >
                <RfSelect
                  size="sm"
                  ariaLabel={t("Vision fallback")}
                  value={visionReviewer}
                  onChange={(val) => setVisionReviewer(val)}
                  disabled={!visionOn}
                  searchable={false}
                  options={[
                    {
                      value: "auto",
                      label: t("Auto"),
                      detail: t("An installed vision model, else Florence-2"),
                    },
                    ...visionReviewers
                      .filter((r) => r.value !== "auto")
                      .map((r) =>
                        r.kind === "vlm"
                          ? { value: r.value, label: fileTitle(r.value), detail: t("Vision model") }
                          : {
                              value: r.value,
                              label: r.label,
                              // Not downloaded yet: what its first use downloads.
                              detail:
                                r.installed !== false
                                  ? undefined
                                  : r.bytes == null
                                    ? t("Download")
                                    : t("Download ({size})", { size: formatSize(r.bytes) }),
                            },
                      ),
                  ]}
                  className="w-full"
                />
              </Field>
              <Field label={t("Image detail")}>
                <RfSelect
                  size="sm"
                  ariaLabel={t("Image detail")}
                  value={imageDetail}
                  onChange={(val) => setImageDetail(val as "standard" | "high")}
                  searchable={false}
                  options={[
                    { value: "standard", label: t("Standard (1024 px)") },
                    { value: "high", label: t("High detail (2048 px)") },
                  ]}
                  className="w-full"
                />
              </Field>
            </SettingsGroup>
            <SettingsGroup
              id="context"
              title={t("Context")}
              open={openSections}
              onToggle={toggleSection}
            >
              <ContextMeter
                usage={contextUsage}
                threshold={compactAt}
                onThreshold={(value) => void setCompactAt(value)}
                onCompact={() => void compactNow(messages)}
                compacting={compacting}
                canCompact={!streaming && splitForCompaction(messages).older.length > 0}
              />
            </SettingsGroup>
            <SettingsGroup
              id="memory"
              title={t("Memory")}
              open={openSections}
              onToggle={toggleSection}
            >
              <MemoryPanel
                enabled={memoryOn}
                onEnabled={(value) => {
                  setMemoryOn(value);
                  localStorage.setItem("rf.chat.memory", value ? "on" : "off");
                }}
                refreshTick={memoryTick}
                assistant={selectedAssistant}
              />
            </SettingsGroup>
            <VoiceSettingsLink onOpen={() => openSettings("voice")} />
          </ChatSettingsPanel>
        )}
      </div>

      {galleryPickerOpen && (
        <GalleryPickerDialog
          kind="image"
          onClose={() => setGalleryPickerOpen(false)}
          onPick={(item) => {
            setAttachedImages((prev) => (prev.includes(item.path) ? prev : [...prev, item.path]));
            setGalleryPickerOpen(false);
          }}
        />
      )}

      {assistantEditor && (
        <AssistantEditor
          assistant={assistantEditor === "edit" ? (currentAssistantObj ?? null) : null}
          picture={assistantPicture}
          startup={startupAssistant}
          onStartup={saveStartupAssistant}
          onSaved={async (identity) => {
            await refreshAssistants();
            setSelectedAssistant(identity);
          }}
          onDeleted={async () => {
            await refreshAssistants();
            setSelectedAssistant("__normal__");
          }}
          onClose={() => setAssistantEditor(null)}
        />
      )}
    </div>
  );
};

/** A file that goes with the next message, and the way to take it off. */
function AttachmentChip({
  name,
  title,
  onRemove,
  children,
}: {
  name: string;
  title: string;
  onRemove: () => void;
  children: React.ReactNode;
}) {
  const { t } = useI18n();
  return (
    <span className="flex items-center gap-2 rounded-lg border border-[var(--rf-border-strong)] bg-[var(--rf-bg-panel)] p-1">
      {children}
      <span className="max-w-48 truncate" title={title}>
        {name}
      </span>
      <button
        type="button"
        aria-label={t("Remove {name}", { name })}
        title={t("Remove {name}", { name })}
        onClick={onRemove}
        className="rf-btn-ghost grid h-6 w-6 cursor-pointer place-items-center"
      >
        <X className="h-3.5 w-3.5" />
      </button>
    </span>
  );
}
