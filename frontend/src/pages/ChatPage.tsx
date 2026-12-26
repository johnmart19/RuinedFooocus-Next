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
} from "lucide-react";
import { apiFetch, getApiBaseUrl, mediaUrl, requestHeaders } from "@/api/client";
import type { AssistantItem, ChatModelItem, GenerationJob } from "@/api/types";
import { steadily } from "@/lib/steadily";
import { RfSelect } from "@/components/RfSelect";
import { AssistantEditor } from "@/components/chat/AssistantEditor";
import { AttachedFiles } from "@/components/chat/AttachedFiles";
import { ChatAbilities } from "@/components/chat/ChatAbilities";
import { ChatMessage, type AttachmentSourceRef, type ChatMsg } from "@/components/chat/ChatMessage";
import { ChatModelPicker, type CatalogueGroup } from "@/components/chat/ChatModelPicker";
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
import { MissingModel } from "@/components/chat/MissingModel";
import {
  PictureSettings,
  type ImageDetail,
  type VisionReviewerOption,
} from "@/components/chat/PictureSettings";
import { useChatFiles } from "@/components/chat/useChatFiles";
import { useChatVoice } from "@/components/chat/useChatVoice";
import { useDrafters } from "@/components/chat/useDrafters";
import { SAMPLING } from "@/components/chat/sampling";
import { ChatStart } from "@/components/chat/ChatStart";
import { RecentChats } from "@/components/chat/RecentChats";
import { Badge } from "@/components/ui/Badge";
import { GalleryPickerDialog } from "@/components/ui/GalleryPicker";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { generateModels } from "@/lib/workspaceCapabilities";
import { followDrag } from "@/lib/followDrag";
import { pathFromMediaUrl } from "@/lib/handoff";
import { latestOnly } from "@/lib/latest";
import { useResultActions } from "@/hooks/useResultActions";
import { VoiceSettings } from "@/components/chat/VoiceSettings";
import { VOICE_SAMPLES } from "@/lib/voicePrefs";
import { usePictureReader } from "@/hooks/usePictureReader";
import { catalogueTitle, downloadSize, fileTitle, plainModelName } from "@/lib/chatModelNames";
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
import { errorDetail } from "@/lib/chatErrors";
import { DOCUMENT_FILES, PICTURE_FILES } from "@/lib/chatFiles";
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

const COMPOSER_MIN = 48;
const composerMax = () => Math.round(window.innerHeight * 0.6);
const clampComposer = (height: number) =>
  Math.round(Math.min(composerMax(), Math.max(COMPOSER_MIN, height)));
const keepComposerHeight = (height: number) =>
  localStorage.setItem("rf.chat.composerHeight", String(height));

/** Whether a reply holds words: until they come it is only the thinking sign. */
const saysSomething = (text?: string) => Boolean(text?.replace("🤔", "").trim());

export const ChatPage: React.FC = () => {
  const { t } = useI18n();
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
  // Kept between visits; one that is gone since then is Auto again.
  const [chosenReviewer, setChosenReviewer] = useState(
    () => localStorage.getItem("rf.chat.reviewer") || "auto",
  );
  const visionReviewer = visionReviewers.some((r) => r.value === chosenReviewer)
    ? chosenReviewer
    : "auto";
  const chooseReviewer = (value: string) => {
    setChosenReviewer(value);
    localStorage.setItem("rf.chat.reviewer", value);
  };
  const [imageDetail, setImageDetail] = useState<ImageDetail>(() =>
    localStorage.getItem("rf.chat.image_detail") === "high" ? "high" : "standard",
  );
  const chooseImageDetail = (value: ImageDetail) => {
    setImageDetail(value);
    localStorage.setItem("rf.chat.image_detail", value);
  };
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
    if (section === "voice") void voice.refresh();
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
  const writeSpoken = (heard: string) =>
    setInput((prev) => (prev.trim() ? `${prev.trimEnd()} ${heard}` : heard));
  // The message box height: dragged on its top edge, remembered between visits. A longer
  // message makes the box grow by itself.
  const [composerHeight, setComposerHeight] = useState(() => {
    const saved = Number(localStorage.getItem("rf.chat.composerHeight"));
    return Number.isFinite(saved) && saved >= COMPOSER_MIN ? saved : 64;
  });
  const startComposerResize = (event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    const startY = event.clientY;
    const startHeight = composerHeight;
    let latest = startHeight;
    const move = (moveEvent: PointerEvent) => {
      latest = clampComposer(startHeight + startY - moveEvent.clientY);
      setComposerHeight(latest);
    };
    followDrag(move, () => keepComposerHeight(latest));
  };
  const files = useChatFiles();
  const voice = useChatVoice({ onWords: writeSpoken, sendRef, isAttaching: files.isAttaching });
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
  const drafters = useDrafters(selectedModelItem, drafterChoices, setDrafterChoices, () =>
    refreshModels(),
  );

  const selectedIsInstalled =
    models.some((m) => m.name === selectedModel || m.path === selectedModel) ||
    catalogue.some((g) => g.variants.some((v) => v.value === selectedModel && v.installed));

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
  // Chosen from the catalogue and not on this PC: it is downloaded when the user says so,
  // not by sending a message.
  const missingModel = selectedIsInstalled
    ? undefined
    : catalogue.flatMap((g) => g.variants).find((v) => v.value === selectedModel);
  const modelDownload = useAppStore((s) =>
    missingModel
      ? Object.values(s.downloads).find(
          (item) => item.filename === missingModel.value && item.status === "downloading",
        )
      : undefined,
  );
  const mustDownload = () => {
    if (!missingModel) return false;
    pushToast(
      "info",
      t("{name} is not on this PC yet. Download it first, then send your message.", {
        name: selectedTitle,
      }),
    );
    return true;
  };

  // The model's own picture reader: asked about once a picture waits, or in the settings.
  const pictureReader = usePictureReader(
    selectedModel,
    Boolean(missingModel) ||
      (visionOn && files.pictures.length > 0) ||
      (settingsFor !== null && settingsFor !== "voice"),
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
          ? `${t("Loading chat model")}: ${selectedTitle}`
          : t("Downloading {name}. Follow it under Downloads.", { name: selectedTitle }),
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
      // Nobody at the chat: it neither reads aloud nor listens.
      if (useAppStore.getState().activeTab === "chat") voice.afterReply(accumulated);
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
    files.clear();
  };
  const startNewChat = () => {
    // The finished chat stays in Recent chats.
    setChatId(newChatId());
    restoredCount.current = 0;
    setMessages([]);
    setContextUsage(null);
    files.clear();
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
    if (!text || streaming || compacting || files.attaching) {
      if (spoken) writeSpoken(spoken); // Not now: the words stay in the box.
      return;
    }
    if (mustDownload()) {
      if (spoken) writeSpoken(spoken);
      return;
    }
    voice.stopSpeaking();
    mediaReviewsRef.current = 0;
    const imgs = files.pictures;
    const docs = files.documents;
    const userMsg: ChatMsg = {
      role: "user",
      content: text,
      ...(imgs.length ? { images: imgs } : {}),
    };
    if (spoken === undefined) setInput("");
    files.clearPictures();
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
    if (streaming || compacting || messages.length === 0 || mustDownload()) return;
    const base =
      messages[messages.length - 1].role === "assistant" ? messages.slice(0, -1) : [...messages];
    if (base.length === 0) return;
    // The question's pictures and documents go with it again.
    const question = base[base.length - 1];
    await streamCompletion(base, question.images ?? [], files.documents);
  };

  /** One of the user's messages, asked differently: the chat goes on from there. */
  const handleEdit = async (index: number, text: string) => {
    if (streaming || compacting || mustDownload()) return;
    voice.stopSpeaking();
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
    await streamCompletion([...base, question], question.images ?? [], files.documents);
  };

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
      ? t("Loading chat model")
      : streaming && !activeModel
        ? t("Making it now...")
        : "";
  const chatSettingsOpen = settingsFor !== null && settingsFor !== "voice";
  const seesPictures = (ready && Boolean(activeProjector)) || selectedVision === true;
  const noModel = modelsLoaded && models.length === 0;
  return (
    <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
      <h1 className="sr-only">{t("Chat")}</h1>
      <header className="flex shrink-0 flex-wrap items-center gap-2 border-b border-[var(--rf-border)] px-4 py-2.5">
        <ChatModelPicker
          value={selectedModel}
          models={models}
          catalogue={catalogue}
          loaded={modelsLoaded}
          onChange={(val) => {
            setSelectedModel(val);
            localStorage.setItem("rf.chat.model", val);
            // A projector belongs to one model: switching models must not carry
            // the last one over (Muse's to Qwen4). Its own, else Auto.
            const chosen = models.find((m) => m.path === val || m.name === val);
            setSelectedProjector(chosen?.suggested_projector || "Auto");
          }}
        />
        {loadingState ? (
          <Badge>
            <Loader2 className="h-3 w-3 animate-spin" />
            {loadingState}
          </Badge>
        ) : ready ? (
          <ReadyBadge title={activeModel ?? ""} />
        ) : !selectedModel || missingModel ? null : (
          <button
            type="button"
            onClick={() => void handleLoadModel()}
            title={t("Not loaded: it loads when you send a message.")}
            className="rf-btn-ghost flex h-8 cursor-pointer items-center gap-1.5 px-2.5 text-[0.8125rem]"
          >
            <Play className="h-3.5 w-3.5" />
            {t("Load now")}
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
        <div
          className="relative flex min-w-0 flex-1 flex-col"
          {...(noModel ? {} : files.dropHandlers)}
        >
          {files.dragging && (
            <div className="pointer-events-none absolute inset-2 z-20 grid place-items-center rounded-2xl border-2 border-dashed border-[var(--rf-accent)] bg-[color-mix(in_srgb,var(--rf-bg)_80%,transparent)] text-sm font-medium">
              {t("Drop pictures or documents to attach them")}
            </div>
          )}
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
                    canMakePictures={installedFor("image") > 0}
                    onExample={(text, media) => {
                      // Choosing to have something made switches that ability on.
                      if (media && !makes.includes(media)) toggleMedia(media);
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
                          m.role === "assistant" && voice.status?.tts
                            ? () => void voice.speakReply(m.content)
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

          {missingModel && (
            <div className="shrink-0 px-4 pb-1">
              <MissingModel
                name={selectedTitle}
                size={downloadSize(missingModel.label)}
                reader={
                  pictureReader.is?.state === "available" && pictureReader.is.reader
                    ? { bytes: pictureReader.is.reader.bytes, wanted: withReader }
                    : null
                }
                onReader={setWithReader}
                percent={modelDownload ? Math.round((modelDownload.progress ?? 0) * 100) : null}
                busy={modelBusy}
                onDownload={() => void handleLoadModel()}
              />
            </div>
          )}

          {/* Without a model there is nobody to write to. */}
          <div className={`shrink-0 px-4 pb-4 pt-1 ${noModel ? "hidden" : ""}`}>
            <div className="mx-auto max-w-3xl space-y-2">
              {(voice.conversation || voice.speaking || voice.recording || voice.transcribing) && (
                <div
                  role="status"
                  className="flex min-h-10 items-center justify-between gap-3 rounded-xl bg-[var(--rf-accent-soft)] py-1 pl-3 pr-1.5 text-[0.8125rem]"
                >
                  <span className="flex min-w-0 items-center gap-2">
                    {voice.conversation || !voice.speaking ? (
                      <AudioLines className="h-4 w-4 shrink-0 text-[var(--rf-accent-text)]" />
                    ) : (
                      <Volume2 className="h-4 w-4 shrink-0 text-[var(--rf-accent-text)]" />
                    )}
                    {voice.conversation
                      ? t("Voice conversation: speak, then pause to send. The reply is read aloud.")
                      : voice.speaking
                        ? t("Reading aloud")
                        : voice.recording
                          ? t("Listening. Press the microphone again to turn it into text.")
                          : t("Turning your words into text...")}
                  </span>
                  <span className="flex shrink-0 items-center gap-1">
                    <IconButton
                      icon={Settings2}
                      label={t("Voice settings")}
                      onClick={() => openSettings("voice")}
                    />
                    {voice.speaking && (
                      <button
                        type="button"
                        onClick={voice.stopSpeaking}
                        className="rf-btn-ghost h-8 cursor-pointer px-2.5"
                      >
                        {t("Stop reading")}
                      </button>
                    )}
                    {voice.conversation && (
                      <button
                        type="button"
                        onClick={voice.toggleConversation}
                        className="rf-btn-secondary h-8 cursor-pointer px-2.5"
                      >
                        {t("End")}
                      </button>
                    )}
                  </span>
                </div>
              )}

              {visionOn &&
                files.pictures.length > 0 &&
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
                  tabIndex={0}
                  aria-valuemin={COMPOSER_MIN}
                  aria-valuemax={composerMax()}
                  aria-valuenow={composerHeight}
                  onKeyDown={(event) => {
                    const step = { ArrowUp: 24, ArrowDown: -24 }[event.key];
                    if (!step) return;
                    event.preventDefault();
                    const height = clampComposer(composerHeight + step);
                    setComposerHeight(height);
                    keepComposerHeight(height);
                  }}
                  onPointerDown={startComposerResize}
                  className="absolute -top-1.5 left-4 right-4 z-10 h-2.5 cursor-row-resize rounded-full hover:bg-[var(--rf-accent)]/30"
                />
                <AttachedFiles files={files} />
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
                  onPaste={files.onPaste}
                  style={{ minHeight: composerHeight, maxHeight: `max(40vh, ${composerHeight}px)` }}
                  className="field-sizing-content w-full resize-none bg-transparent px-4 pb-1 pt-3 text-sm leading-relaxed outline-none"
                />
                <div className="flex items-center gap-0.5 px-2 pb-2">
                  <input
                    ref={docInputRef}
                    type="file"
                    multiple
                    accept={DOCUMENT_FILES}
                    className="hidden"
                    onChange={(e) => {
                      const chosen = Array.from(e.target.files ?? []);
                      e.target.value = "";
                      void files.add(chosen);
                    }}
                  />
                  <input
                    ref={pictureInputRef}
                    type="file"
                    multiple
                    accept={PICTURE_FILES}
                    className="hidden"
                    onChange={(e) => {
                      const chosen = Array.from(e.target.files ?? []);
                      e.target.value = "";
                      void files.add(chosen);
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
                  {voice.status?.asr &&
                    (voice.transcribing ? (
                      <span className="grid h-8 w-8 place-items-center" role="status">
                        <Loader2 className="h-4 w-4 animate-spin" />
                      </span>
                    ) : (
                      <IconButton
                        icon={voice.recording ? MicOff : Mic}
                        label={
                          voice.recording
                            ? t("Stop and turn the recording into text")
                            : t("Speak your message")
                        }
                        variant={voice.recording ? "danger" : "ghost"}
                        disabled={voice.conversation}
                        aria-pressed={voice.recording}
                        onClick={() =>
                          voice.recording
                            ? void voice.finishListening()
                            : void voice.startListening()
                        }
                        style={
                          voice.recording
                            ? {
                                boxShadow: `0 0 0 ${2 + voice.micLevel * 6}px color-mix(in srgb, var(--rf-danger) 35%, transparent)`,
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
                            void files.addLatestPicture();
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
                        {voice.status?.tts && (
                          <MenuItem
                            icon={Volume2}
                            label={t("Read replies aloud")}
                            checked={voice.readAloud}
                            onClick={voice.toggleReadAloud}
                          />
                        )}
                        {voice.status?.asr && voice.status?.tts && (
                          <MenuItem
                            icon={AudioLines}
                            label={t("Start a voice conversation (hands-free)")}
                            disabled={voice.conversation}
                            onClick={() => {
                              voice.toggleConversation();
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
                  {voice.readAloud && voice.status?.tts && (
                    <IconButton
                      icon={Volume2}
                      label={t("Replies are read aloud; click to stop")}
                      aria-pressed
                      onClick={voice.toggleReadAloud}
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
                      disabled={!input.trim() || Boolean(files.attaching) || Boolean(missingModel)}
                      aria-label={t("Send")}
                      title={missingModel ? t("Download the model first") : t("Send")}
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
              status={voice.status}
              prefs={voice.prefs}
              onChange={voice.changePrefs}
              mainLanguage={voice.mainLanguage}
              downloading={voice.install.downloading}
              onInstall={voice.install.install}
              readAloud={voice.readAloud}
              onReadAloud={voice.toggleReadAloud}
              speaking={voice.speaking}
              listening={voice.recording || voice.transcribing}
              onTry={(language) => void voice.speakReply(VOICE_SAMPLES[language], language)}
              onStop={voice.stopSpeaking}
              conversation={voice.conversation}
              onConversation={voice.toggleConversation}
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
                drafter={drafters.choice}
                onDrafter={(value) => void drafters.choose(value)}
                measuring={drafters.measuring}
                onMeasure={() => void drafters.findFastest()}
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
              <PictureSettings
                visionOn={visionOn}
                seesPictures={seesPictures}
                textOnlyModel={selectedVision === false}
                reviewers={visionReviewers}
                reviewer={visionReviewer}
                onReviewer={chooseReviewer}
                detail={imageDetail}
                onDetail={chooseImageDetail}
              />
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
            files.addPicture(item.path);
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
