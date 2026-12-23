import { familyLabel } from "@/lib/familyLabel";
import React, { useEffect, useEffectEvent, useRef, useState } from "react";
import {
  Search,
  Download,
  RefreshCw,
  ShieldCheck,
  X,
  Cpu,
  Layers,
  Loader2,
  ExternalLink,
  Link2,
  FolderTree,
  LayoutGrid,
  List,
  Play,
} from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import type { CatalogueModelItem, InstalledModelItem } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { canUseModel, createWithModel } from "@/lib/handoff";
import { useAppStore } from "@/stores/useAppStore";
import { AudioCppBrowser } from "@/components/models/AudioCppBrowser";
import { ChatDiscover } from "@/components/models/ChatDiscover";
import { ModelCompare } from "@/components/models/ModelCompare";
import { ModelPlaceholder } from "@/components/models/ModelPlaceholder";
import { TaskBrowser } from "@/components/models/TaskBrowser";
import { formatSize } from "@/lib/formatSize";

interface ComponentRow {
  key: string;
  label?: string;
  status?: string;
  locked?: boolean;
  selection?: string;
  download_available?: boolean;
  location?: string | null;
  source?: string | null;
}

interface ComponentsPayload {
  checkpoint: string;
  family: string;
  /** Only changes a given picture (Qwen Image Edit). */
  edit_only?: boolean;
  choices: Record<string, string | null>;
  inventory?: { rows?: ComponentRow[] };
  /** Installed files that could fill each slot; incompatible ones are not offered. */
  candidates?: Record<
    string,
    Array<{ name: string; compatibility?: "compatible" | "incompatible" | "unknown" }>
  >;
}

interface QuantizePlanPayload {
  checkpoint: string;
  plan: Record<string, unknown> | null;
  reason?: string;
}

interface MediaSortPlan {
  moves: Array<{ source: string; target: string; media: string; folder: boolean; bytes: number }>;
  kept: Array<{ path: string; reason: string }>;
  total_bytes: number;
  by_media: Record<string, number>;
}

interface PopularPayload {
  source: string;
  category: string;
  sort: string;
  status: string;
  sources: string[];
  categories: Record<string, string[]>;
  sorts: Record<string, string[]>;
  periods: string[];
  items: Array<Record<string, unknown>>;
}

type DownloadTabSource =
  "Tasks" | "AudioCpp" | "Discover" | "Civitai" | "Hugging Face" | "Catalogue";
/** Sources whose own component loads and lists their models. */
const SELF_LISTING: DownloadTabSource[] = ["Tasks", "AudioCpp", "Discover"];

/** Models are kept by what they make (models/<media>/<type>); the page follows. */
type ModelMedia = "images" | "video" | "3d" | "audio" | "chat";

const MEDIA_TABS: Array<{ value: ModelMedia; label: string }> = [
  { value: "images", label: "Images" },
  { value: "video", label: "Video" },
  { value: "3d", label: "3D" },
  { value: "audio", label: "Audio" },
  { value: "chat", label: "Chat" },
];

/** The types each media's models come in. */
const INSTALLED_KINDS: Record<ModelMedia, Array<{ value: string; label: string }>> = {
  images: [
    { value: "all", label: "All types" },
    { value: "checkpoints", label: "Checkpoints" },
    { value: "loras", label: "LoRAs" },
    { value: "embeddings", label: "Embeddings" },
    { value: "text_encoders", label: "Text Encoders" },
    { value: "vae", label: "VAE" },
    { value: "controlnets", label: "ControlNets" },
    { value: "model_patches", label: "Model patches" },
    { value: "hypernetworks", label: "Hypernetworks" },
    { value: "clip_vision", label: "CLIP vision" },
    { value: "upscalers", label: "Upscalers" },
  ],
  video: [
    { value: "all", label: "All types" },
    { value: "checkpoints", label: "Video models" },
    { value: "loras", label: "LoRAs" },
    { value: "text_encoders", label: "Text Encoders" },
    { value: "vae", label: "VAE" },
    { value: "clip_vision", label: "CLIP vision" },
    { value: "upscalers", label: "Upscalers" },
    { value: "frame_interpolation", label: "Frame interpolation" },
  ],
  "3d": [
    { value: "all", label: "All types" },
    { value: "checkpoints", label: "3D models" },
    { value: "loras", label: "LoRAs" },
    { value: "vae", label: "VAE" },
    { value: "clip_vision", label: "CLIP vision" },
  ],
  audio: [
    { value: "all", label: "All types" },
    { value: "checkpoints", label: "Audio models" },
    { value: "loras", label: "LoRAs" },
    { value: "text_encoders", label: "Text Encoders" },
    { value: "vae", label: "VAE" },
    { value: "audio_encoders", label: "Audio encoders" },
  ],
  chat: [{ value: "chat", label: "Chat (GGUF)" }],
};

/** Where each media's models can be downloaded from. */
const MEDIA_SOURCES: Record<ModelMedia, DownloadTabSource[]> = {
  // A model's parts (text encoders, VAEs) download with it, or before it runs.
  images: ["Tasks", "Civitai"],
  video: ["Tasks", "Civitai"],
  "3d": ["Tasks"],
  audio: ["Tasks", "AudioCpp"],
  // Discover finds chat models like LM Studio (curated, newest, trending, search).
  chat: ["Discover", "Catalogue"],
};

/** Civitai categories by the type names civitai.com uses. */
const CIVITAI_TYPE_LABELS: Record<string, string> = {
  "Image models": "Checkpoint",
  LoRAs: "LoRA",
  Embeddings: "Embedding",
  VAE: "VAE",
  ControlNet: "ControlNet",
  Upscalers: "Upscaler",
};

/** The kind badge on an installed model without a family. */
const KIND_LABELS: Record<string, string> = {
  checkpoints: "Image model",
  diffusion_models: "Image model",
  loras: "LoRA",
  embeddings: "Embedding",
  vae: "VAE",
  text_encoders: "Text encoder",
  controlnets: "ControlNet",
  clip_vision: "CLIP vision",
  upscalers: "Upscaler",
  model_patches: "Model patch",
  hypernetworks: "Hypernetwork",
  audio_encoders: "Audio encoder",
  llm: "Chat model",
  chat: "Chat model",
  audio_cpp: "Audio.cpp model",
};

export const ModelsPage: React.FC = () => {
  const { t } = useI18n();
  const downloads = useAppStore((s) => s.downloads);
  const openDownloads = useAppStore((s) => s.setDownloadsOpen);
  const downloadsOpen = useAppStore((s) => s.downloadsOpen);
  const artworkTick = useAppStore((s) => s.artworkTick);
  const pushToast = useAppStore((s) => s.pushToast);

  // "More models" in a workspace opens its medium, on its downloads.
  const [subTab, setSubTab] = useState<"installed" | "download">(() =>
    useAppStore.getState().modelsDownload ? "download" : "installed",
  );
  const [media, setMedia] = useState<ModelMedia>(
    () => (useAppStore.getState().modelsMedia as ModelMedia | null) || "images",
  );
  // A workspace's "More models" request, read below once chooseMedia exists.
  const requestedMedia = useAppStore((s) => s.modelsMedia) as ModelMedia | null;
  const [handledRequest, setHandledRequest] = useState<ModelMedia | null>(null);
  useEffect(() => {
    if (requestedMedia)
      useAppStore.setState({
        modelsMedia: null,
        modelsDownload: false,
        modelsSource: null,
        modelsFilter: null,
      });
  }, [requestedMedia]);
  const [sortPlan, setSortPlan] = useState<MediaSortPlan | null>(null);
  const [sorting, setSorting] = useState(false);
  const [downloadSource, setDownloadSource] = useState<DownloadTabSource>("Tasks");
  const [catalogueCategory, setCatalogueCategory] = useState("all");
  const [kind, setKind] = useState("all");
  const [query, setQuery] = useState("");
  const [installed, setInstalled] = useState<InstalledModelItem[]>([]);
  const wanted = query.trim().toLowerCase();
  const shownModels = wanted
    ? installed.filter((item) =>
        [item.name, item.display_name, item.civitai_name, ...item.trigger_words]
          .join(" ")
          .toLowerCase()
          .includes(wanted),
      )
    : installed;
  const [catalogue, setCatalogue] = useState<CatalogueModelItem[]>([]);
  // The quantization chosen on each Recommended chat model's card, by model name.
  const [catalogueChoice, setCatalogueChoice] = useState<Record<string, string>>({});
  const [popular, setPopular] = useState<PopularPayload | null>(null);
  const [popularCategory, setPopularCategory] = useState("");
  const [popularSort, setPopularSort] = useState("");
  const [popularPeriod, setPopularPeriod] = useState("This month");
  // One switch with Settings, remembered: also shows installed mature previews unblurred.
  const includeMature = useAppStore((s) => s.showMature);
  const setIncludeMature = useAppStore((s) => s.setShowMature);
  const [includePaid, setIncludePaid] = useState(false);
  // Civitai: only what is made for one installed model's class ("" = any).
  const [popularBase, setPopularBase] = useState("");
  // True until the first list arrives: no "nothing installed" flash on opening.
  const [loading, setLoading] = useState(true);
  const [browseError, setBrowseError] = useState<string | null>(null);
  const browseRequest = useRef(0);

  // Download from URL modal
  const [urlModalOpen, setUrlModalOpen] = useState(false);
  const [customUrl, setCustomUrl] = useState("");
  const [customFilename, setCustomFilename] = useState("");
  const [customPathKey, setCustomPathKey] = useState("modelfile_path");

  const [selectedModel, setSelectedModel] = useState<InstalledModelItem | null>(null);
  const [inspectSummary, setInspectSummary] = useState<string | null>(null);
  const [componentsData, setComponentsData] = useState<ComponentsPayload | null>(null);
  const [componentOverrides, setComponentOverrides] = useState<Record<string, string | null>>({});
  const [quantizePlan, setQuantizePlan] = useState<QuantizePlanPayload | null>(null);
  const [convertingDtype, setConvertingDtype] = useState<string | null>(null);
  const [componentDownloadPending, setComponentDownloadPending] = useState(false);
  const [refreshTick, setRefreshTick] = useState(0);
  // Old flat-folder models to sort: the button shows only when there are some.
  const [sortPending, setSortPending] = useState(false);
  useEffect(() => {
    if (subTab !== "installed") return;
    let live = true;
    apiFetch<MediaSortPlan>("/api/v1/models/media-sort")
      .then((plan) => live && setSortPending(plan.moves.length > 0))
      .catch(() => live && setSortPending(false));
    return () => {
      live = false;
    };
  }, [subTab, refreshTick]);
  const [resourceView, setResourceView] = useState<"cards" | "compact">(() => {
    const saved = localStorage.getItem("rf_resource_view");
    return saved === "list" || saved === "compact" ? "compact" : "cards";
  });
  const cardView = resourceView === "cards";
  const setViewMode = (next: "cards" | "compact") => {
    localStorage.setItem("rf_resource_view", next);
    setResourceView(next);
  };

  const loadInstalled = async () => {
    const request = ++browseRequest.current;
    setBrowseError(null);
    setLoading(true);
    try {
      const res = await apiFetch<{ items: InstalledModelItem[] }>(
        `/api/v1/models/installed?kind=${encodeURIComponent(kind)}&media=${media}`,
      );
      if (request !== browseRequest.current) return;
      setInstalled(res.items ?? []);
    } catch (err) {
      if (request === browseRequest.current)
        setBrowseError(err instanceof Error ? err.message : "Failed to load installed models.");
    } finally {
      if (request === browseRequest.current) setLoading(false);
    }
  };

  const loadCatalogue = async (cat = catalogueCategory) => {
    const request = ++browseRequest.current;
    setBrowseError(null);
    setLoading(true);
    try {
      const res = await apiFetch<{ items: CatalogueModelItem[] }>(
        `/api/v1/models/catalogue?category=${encodeURIComponent(cat)}&q=${encodeURIComponent(query)}`,
      );
      if (request !== browseRequest.current) return;
      setCatalogue(res.items ?? []);
    } catch (err) {
      if (request === browseRequest.current)
        setBrowseError(err instanceof Error ? err.message : "Failed to load model catalogue.");
    } finally {
      if (request === browseRequest.current) setLoading(false);
    }
  };

  const loadPopular = async (
    src = downloadSource,
    cat = popularCategory,
    sort = popularSort,
    period = popularPeriod,
    mature = includeMature,
    base = popularBase,
  ) => {
    if (src === "Catalogue") {
      await loadCatalogue();
      return;
    }
    const request = ++browseRequest.current;
    setBrowseError(null);
    setLoading(true);
    try {
      const params = new URLSearchParams({
        source: src,
        q: query,
        period,
        include_mature: String(mature),
      });
      if (cat) params.set("category", cat);
      if (sort) params.set("sort", sort);
      if (src === "Civitai") {
        params.set("media", media === "video" ? "video" : "images");
        if (base) params.set("base", base);
      }
      const res = await apiFetch<PopularPayload>(`/api/v1/models/popular?${params.toString()}`);
      if (request !== browseRequest.current) return;
      setPopular(res);
      setPopularCategory(res.category);
      setPopularSort(res.sort);
    } catch (err) {
      if (request === browseRequest.current)
        setBrowseError(err instanceof Error ? err.message : "Failed to load models.");
    } finally {
      if (request === browseRequest.current) setLoading(false);
    }
  };

  // The loaders read the current filters; the Effects below decide when to run them.
  const loadView = useEffectEvent(
    (tab: typeof subTab, source: typeof downloadSource, category: typeof catalogueCategory) => {
      if (tab === "installed") {
        loadInstalled();
      } else if (source === "Catalogue") {
        loadCatalogue(category);
      } else if (!SELF_LISTING.includes(source)) {
        // The type and sort chosen with the source (empty after a source button).
        loadPopular(source, popularCategory, popularSort, popularPeriod, includeMature);
      }
    },
  );
  const refreshPopular = useEffectEvent(() => {
    if (subTab === "download" && !["Catalogue", ...SELF_LISTING].includes(downloadSource)) {
      loadPopular(downloadSource, popularCategory, popularSort, popularPeriod, includeMature);
    }
  });

  // Reload when the view changes; `kind` filters the installed list inside loadInstalled.
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- the loaders raise their loading flag before fetching
    loadView(subTab, downloadSource, catalogueCategory);
  }, [subTab, kind, media, downloadSource, catalogueCategory]);

  // A new media tab starts on all of its types and its first download source.
  const chooseMedia = (next: ModelMedia) => {
    // The last tab's models must not stand under this one while its own load.
    if (next !== media) setInstalled([]);
    setMedia(next);
    setKind(next === "chat" ? "chat" : "all");
    setDownloadSource(MEDIA_SOURCES[next][0]);
    setPopularCategory("");
    setPopularSort("");
    if (next === "chat") setCatalogueCategory("chat");
    else if (catalogueCategory === "chat") setCatalogueCategory("all");
  };

  // Each request is used once, also when the page is already open in the background;
  // the sidebar's Models button opens the page as it was.
  if (requestedMedia && requestedMedia !== handledRequest) {
    setHandledRequest(requestedMedia);
    if (requestedMedia !== media) chooseMedia(requestedMedia);
    if (useAppStore.getState().modelsDownload) setSubTab("download");
    const source = useAppStore.getState().modelsSource as DownloadTabSource | null;
    if (source && MEDIA_SOURCES[requestedMedia]?.includes(source)) setDownloadSource(source);
    // "LoRAs for this model": open Civitai on that type, for that model family.
    const filter = useAppStore.getState().modelsFilter;
    if (filter?.category) setPopularCategory(filter.category);
    if (filter?.base !== undefined) setPopularBase(filter.base || "");
  } else if (!requestedMedia && handledRequest) {
    setHandledRequest(null);
  }

  const openSortPlan = async () => {
    try {
      setSortPlan(await apiFetch<MediaSortPlan>("/api/v1/models/media-sort"));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const runSort = async () => {
    setSorting(true);
    try {
      const res = await apiFetch<{
        moved: number;
        failed: Array<{ source: string; error: string }>;
      }>("/api/v1/models/media-sort", { method: "POST" });
      setSortPlan(null);
      setSortPending(res.failed.length > 0);
      pushToast(
        res.failed.length ? "info" : "success",
        res.failed.length
          ? t("Moved {moved} files; {failed} are in use and stayed where they are.", {
              moved: res.moved,
              failed: res.failed.length,
            })
          : t("Moved {moved} files into media folders.", { moved: res.moved }),
      );
      await loadInstalled();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setSorting(false);
    }
  };

  // Searching runs a moment after typing stops.
  const searchView = useEffectEvent(() => {
    if (subTab === "installed") return; // Filtered below, as you type.
    if (downloadSource === "Catalogue") loadCatalogue();
    // The task view and audio.cpp's list filter on the client as you type.
    else if (!SELF_LISTING.includes(downloadSource)) loadPopular();
  });
  const searched = useRef(query);
  useEffect(() => {
    if (searched.current === query) return;
    const timer = window.setTimeout(() => {
      searched.current = query;
      searchView();
    }, 350);
    return () => window.clearTimeout(timer);
  }, [query]);

  const loadCheckpointDetails = async (name: string) => {
    try {
      const [comp, qplan] = await Promise.all([
        apiFetch<ComponentsPayload>(
          `/api/v1/models/checkpoints/${encodeURIComponent(name)}/components`,
        ),
        apiFetch<QuantizePlanPayload>(
          `/api/v1/models/checkpoints/${encodeURIComponent(name)}/quantize-plan`,
        ),
      ]);
      setComponentsData(comp);
      setComponentOverrides(comp.choices || {});
      setQuantizePlan(qplan);
    } catch {
      setComponentsData(null);
      setQuantizePlan(null);
    }
  };
  const refreshSelectedCheckpoint = useEffectEvent(() => {
    if (selectedModel?.kind === "checkpoints") {
      void loadCheckpointDetails(selectedModel.name);
    }
  });

  // A finished download shows as installed without pressing Refresh.
  const completedDownloads = Object.values(downloads).filter(
    (d) => d.status === "completed",
  ).length;
  const seenCompleted = useRef(completedDownloads);
  useEffect(() => {
    if (completedDownloads <= seenCompleted.current) return;
    seenCompleted.current = completedDownloads;
    // oxlint-disable-next-line react/set-state-in-effect -- the loaders raise their loading flag before fetching
    searchView();
    refreshSelectedCheckpoint();
  }, [completedDownloads]);

  // Fresh artwork from the server refreshes the popular list.
  useEffect(() => {
    if (artworkTick > 0) {
      // oxlint-disable-next-line react/set-state-in-effect -- loadPopular raises its loading flag before fetching
      refreshPopular();
    }
  }, [artworkTick]);

  // Selecting a different model resets its details and loads a checkpoint's components.
  const selectModel = (item: InstalledModelItem | null) => {
    const sameName = item?.name === selectedModel?.name;
    setSelectedModel(item);
    if (sameName) return;
    setInspectSummary(null);
    if (!item || item.kind !== "checkpoints") {
      setComponentsData(null);
      setQuantizePlan(null);
      return;
    }
    loadCheckpointDetails(item.name);
  };

  const handleSaveOverrides = async (nextOverrides: Record<string, string | null>) => {
    if (!selectedModel) return;
    setComponentOverrides(nextOverrides);
    try {
      const res = await apiFetch<{
        choices: Record<string, string | null>;
        inventory: { rows?: ComponentRow[] };
      }>(`/api/v1/models/checkpoints/${encodeURIComponent(selectedModel.name)}/components`, {
        method: "PUT",
        body: JSON.stringify({ overrides: nextOverrides }),
      });
      setComponentsData((prev) =>
        prev ? { ...prev, choices: res.choices, inventory: res.inventory } : prev,
      );
      pushToast("success", t("Saved component selection."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not update component.");
    }
  };

  const handleConvert = async (target_dtype: "fp16" | "bf16" | "int8" | "fp8") => {
    if (!selectedModel || convertingDtype) return;
    setConvertingDtype(target_dtype);
    try {
      const res = await apiFetch<{ filename: string }>(
        `/api/v1/models/checkpoints/${encodeURIComponent(selectedModel.name)}/convert`,
        { method: "POST", body: JSON.stringify({ target_dtype }) },
      );
      pushToast(
        "success",
        t("Created {dtype} copy: {name}", {
          dtype: target_dtype.toUpperCase(),
          name: res.filename,
        }),
      );
      loadInstalled();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Conversion failed.");
    } finally {
      setConvertingDtype(null);
    }
  };

  const activeCount = Object.values(downloads).filter(
    (item) => item.status === "downloading" || item.status === "paused",
  ).length;

  const handleCustomUrlDownload = async () => {
    const cleanUrl = customUrl.trim();
    if (!cleanUrl) return;
    let derivedName = customFilename.trim();
    if (!derivedName) {
      try {
        const parsed = new URL(cleanUrl);
        const civitai =
          ["civitai.com", "civitai.red"].includes(parsed.hostname) &&
          /^\/(?:models\/|api\/download\/models\/)/.test(parsed.pathname);
        if (!civitai) derivedName = parsed.pathname.split("/").pop() || "";
      } catch {
        derivedName = "model.safetensors";
      }
    }
    try {
      const result = await apiFetch<{ download: { filename: string } }>(
        "/api/v1/models/downloads",
        {
          method: "POST",
          body: JSON.stringify({
            url: cleanUrl,
            filename: derivedName || undefined,
            path_key: customPathKey,
            media: media === "chat" ? null : media,
          }),
        },
      );
      pushToast("info", t("Started download: {name}", { name: result.download.filename }));
      setUrlModalOpen(false);
      setCustomUrl("");
      setCustomFilename("");
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not start URL download.");
    }
  };

  // The installed models' classes: the For model menu of Civitai and Components.
  const installedFamilies = Array.from(
    new Set(
      installed
        .filter((item) => item.kind === "checkpoints" && item.family)
        .map((item) => String(item.family)),
    ),
  ).sort();

  const formatBytes = (bytes: number | null | undefined) => (bytes ? formatSize(bytes) : "");

  const refreshCurrent = async () => {
    if (subTab === "installed") {
      await apiFetch("/api/v1/models/refresh", { method: "POST" });
      await loadInstalled();
      if (selectedModel?.kind === "checkpoints") {
        await loadCheckpointDetails(selectedModel.name);
      }
    } else if (downloadSource === "Catalogue") {
      await loadCatalogue();
    } else if (SELF_LISTING.includes(downloadSource)) {
      setRefreshTick((n) => n + 1);
    } else {
      await loadPopular();
    }
  };

  const currentPopular = popular?.source === downloadSource ? popular : null;
  // A Civitai model's workflow may also load a text encoder and VAE: what that adds,
  // per base model, before downloading (skipped later if the file carries them).
  const [partsByBase, setPartsByBase] = useState<Record<string, number | null>>({});
  useEffect(() => {
    if (downloadSource !== "Civitai" || popularCategory !== "Image models") return;
    const bases = Array.from(
      new Set(
        (currentPopular?.items || [])
          .map((entry) => String(entry.base || ""))
          .filter((base) => base && !(base in partsByBase)),
      ),
    );
    if (bases.length === 0) return;
    let live = true;
    Promise.all(
      bases.map((base) =>
        apiFetch<{ bytes: number | null }>(
          `/api/v1/models/companions?base=${encodeURIComponent(base)}`,
        )
          .then((res) => [base, res.bytes] as const)
          .catch(() => [base, null] as const),
      ),
    ).then((rows) => {
      if (live) setPartsByBase((prev) => ({ ...prev, ...Object.fromEntries(rows) }));
    });
    return () => {
      live = false;
    };
  }, [currentPopular, downloadSource, popularCategory, partsByBase]);

  return (
    <div className="relative flex-1 min-h-0 flex flex-col overflow-hidden">
      <div className="rf-elevated border-b px-4 py-3 flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div className="flex flex-wrap items-center gap-4">
          <div>
            <h1 className="text-base font-semibold">{t("Models")}</h1>
            <p className="text-xs text-[var(--rf-text-muted)]">
              {t(
                "Models are kept by what they make. Drop any model file into models/autodetect and it moves to its folder.",
              )}
            </p>
          </div>
          <div className="flex gap-1 bg-[var(--rf-bg-input)] p-1 rounded-lg border border-[var(--rf-border)]">
            <button
              onClick={() => setSubTab("installed")}
              className={`px-3 py-1 rounded text-xs font-medium cursor-pointer ${
                subTab === "installed"
                  ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]"
                  : "text-[var(--rf-text-muted)]"
              }`}
            >
              {t("Installed")}
            </button>
            <button
              onClick={() => setSubTab("download")}
              className={`px-3 py-1 rounded text-xs font-medium cursor-pointer ${
                subTab === "download"
                  ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]"
                  : "text-[var(--rf-text-muted)]"
              }`}
            >
              {t("Download")}
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 absolute left-2.5 top-2.5 text-[var(--rf-text-dim)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && refreshCurrent()}
              placeholder={t("Search models...")}
              className="rf-input pl-8 pr-3 py-1.5 text-xs w-56"
            />
          </div>
          {subTab === "installed" && (
            <>
              <RfSelect
                size="sm"
                value={kind}
                onChange={(val) => setKind(val)}
                options={INSTALLED_KINDS[media].map((k) => ({ value: k.value, label: t(k.label) }))}
                className="min-w-[8.75rem]"
              />
              <div className="rf-segmented shrink-0">
                <button
                  type="button"
                  onClick={() => setViewMode("cards")}
                  data-active={cardView ? "true" : "false"}
                  title={t("Cards")}
                  className="rf-segmented-btn px-2 py-1 text-xs flex items-center gap-1"
                >
                  <LayoutGrid className="w-3.5 h-3.5" />
                  <span>{t("Cards")}</span>
                </button>
                <button
                  type="button"
                  onClick={() => setViewMode("compact")}
                  data-active={!cardView ? "true" : "false"}
                  title={t("Compact")}
                  className="rf-segmented-btn px-2 py-1 text-xs flex items-center gap-1"
                >
                  <List className="w-3.5 h-3.5" />
                  <span>{t("Compact")}</span>
                </button>
              </div>
            </>
          )}
          {subTab === "download" && (
            <button
              type="button"
              onClick={() => setUrlModalOpen(true)}
              className="rf-btn-secondary min-h-8 px-2.5 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
            >
              <Link2 className="w-3.5 h-3.5" />
              <span>{t("Download from URL")}</span>
            </button>
          )}
          <button
            type="button"
            data-downloads-trigger
            aria-expanded={downloadsOpen}
            onClick={() => openDownloads(!downloadsOpen)}
            className="rf-btn-secondary min-h-8 px-2.5 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
          >
            <Download className="size-3.5" />
            {t("Downloads")}
            {activeCount > 0 && <span className="tabular-nums">({activeCount})</span>}
          </button>
          <button
            onClick={refreshCurrent}
            className="rf-btn-secondary min-h-8 px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>{t("Refresh")}</span>
          </button>
        </div>
      </div>

      <div
        role="tablist"
        aria-label={t("Model media")}
        className="bg-[var(--rf-bg-panel)] border-b border-[var(--rf-border)] px-4 pt-2 flex flex-wrap items-end gap-1 shrink-0"
      >
        {MEDIA_TABS.map((tab) => (
          <button
            key={tab.value}
            role="tab"
            aria-selected={media === tab.value}
            onClick={() => chooseMedia(tab.value)}
            className={`px-4 py-1.5 text-xs font-medium rounded-t-md border-b-2 cursor-pointer ${
              media === tab.value
                ? "border-[var(--rf-accent)] text-[var(--rf-accent)]"
                : "border-transparent text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
            }`}
          >
            {t(tab.label)}
          </button>
        ))}
        {subTab === "installed" && media !== "chat" && sortPending && (
          <button
            type="button"
            onClick={openSortPlan}
            className="ml-auto mb-1 rf-btn-secondary px-2.5 py-1 text-xs flex items-center gap-1.5 cursor-pointer"
            title={t(
              "Move models from the old flat folders into the Images, Video, 3D and Audio folders",
            )}
          >
            <FolderTree className="w-3.5 h-3.5" />
            {t("Sort into media folders")}
          </button>
        )}
      </div>

      {sortPlan && (
        <div className="absolute inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="rf-panel rounded-2xl w-full max-w-3xl max-h-[85vh] flex flex-col p-5 gap-3 text-xs">
            <h2 className="text-sm font-semibold">{t("Sort into media folders")}</h2>
            {sortPlan.moves.length === 0 ? (
              <p className="text-[var(--rf-text-muted)]">
                {t("Everything is already in its media folder.")}
              </p>
            ) : (
              <>
                <p className="text-[var(--rf-text-muted)]">
                  {t(
                    "These files move from the old flat folders into models/<media>/<type>. Names stay the same and everything keeps working; on the same drive nothing is copied.",
                  )}
                </p>
                <div className="flex flex-wrap gap-2">
                  {Object.entries(sortPlan.by_media)
                    .filter(([, n]) => n > 0)
                    .map(([m, n]) => (
                      <span key={m} className="rounded px-2 py-0.5 bg-[var(--rf-bg-hover)]">
                        {t(MEDIA_TABS.find((tab) => tab.value === m)?.label || m)}: {n}
                      </span>
                    ))}
                  <span className="rounded px-2 py-0.5 bg-[var(--rf-bg-hover)]">
                    {formatBytes(sortPlan.total_bytes)}
                  </span>
                </div>
                <div className="flex-1 min-h-0 overflow-y-auto rounded-lg border border-[var(--rf-border)] divide-y divide-[var(--rf-border)] font-mono text-[0.6875rem]">
                  {sortPlan.moves.map((m) => (
                    <div key={m.source} className="px-3 py-1.5 flex gap-2">
                      <span className="w-14 shrink-0 font-sans text-[var(--rf-text-dim)]">
                        {t(MEDIA_TABS.find((tab) => tab.value === m.media)?.label || m.media)}
                      </span>
                      <span className="truncate" title={`${m.source} → ${m.target}`}>
                        {m.target.split(/[\\/]models[\\/]/).pop()}
                      </span>
                    </div>
                  ))}
                </div>
                {sortPlan.kept.length > 0 && (
                  <p className="text-[var(--rf-text-dim)]">
                    {t(
                      "{n} files stay where they are, because a file of that name is already there.",
                      {
                        n: sortPlan.kept.length,
                      },
                    )}
                  </p>
                )}
              </>
            )}
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setSortPlan(null)}
                className="rf-btn-secondary px-3 py-1.5"
              >
                {t("Cancel")}
              </button>
              {sortPlan.moves.length > 0 && (
                <button
                  type="button"
                  disabled={sorting}
                  onClick={runSort}
                  className="rf-btn-primary px-3 py-1.5 disabled:opacity-50"
                >
                  {sorting ? t("Moving...") : t("Move {n} files", { n: sortPlan.moves.length })}
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Download Sub-Toolbar (hidden when a media has only one source & no extra filters) */}
      {subTab === "download" &&
        (MEDIA_SOURCES[media].length > 1 ||
          downloadSource === "Catalogue" ||
          (!SELF_LISTING.includes(downloadSource) && Boolean(currentPopular))) && (
          <div className="bg-[var(--rf-bg-panel)] border-b border-[var(--rf-border)] px-4 py-2 flex flex-wrap items-center justify-between gap-2 text-xs shrink-0">
            {MEDIA_SOURCES[media].length > 1 && (
              <div className="flex flex-wrap items-center gap-1">
                {MEDIA_SOURCES[media].map((src) => (
                  <button
                    key={src}
                    onClick={() => {
                      setDownloadSource(src);
                      setPopularCategory("");
                      setPopularSort("");
                    }}
                    className={`px-3 py-1 rounded-md cursor-pointer ${
                      downloadSource === src
                        ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-semibold"
                        : "rf-btn-secondary"
                    }`}
                  >
                    {src === "Tasks" || src === "Catalogue"
                      ? t("Recommended")
                      : src === "AudioCpp"
                        ? "audio.cpp"
                        : src === "Discover"
                          ? t("Discover")
                          : src}
                  </button>
                ))}
              </div>
            )}

            {downloadSource !== "Catalogue" &&
              !SELF_LISTING.includes(downloadSource) &&
              currentPopular && (
                <div className="flex flex-wrap items-center gap-2">
                  {downloadSource === "Civitai" ? (
                    // Civitai's model types, in its own names (LoRA includes LyCORIS
                    // and DoRA), as chips like civitai.com.
                    <div className="flex flex-wrap items-center gap-1" role="group">
                      {(currentPopular.categories[downloadSource] || []).map((cat) => (
                        <button
                          key={cat}
                          type="button"
                          aria-pressed={popularCategory === cat}
                          onClick={() => {
                            setPopularCategory(cat);
                            loadPopular(
                              downloadSource,
                              cat,
                              popularSort,
                              popularPeriod,
                              includeMature,
                            );
                          }}
                          className={`px-2.5 py-1 rounded-full cursor-pointer ${
                            popularCategory === cat
                              ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-semibold"
                              : "rf-btn-secondary"
                          }`}
                        >
                          {t(CIVITAI_TYPE_LABELS[cat] || cat)}
                        </button>
                      ))}
                    </div>
                  ) : (
                    <RfSelect
                      size="sm"
                      value={popularCategory}
                      onChange={(val) => {
                        setPopularCategory(val);
                        loadPopular(downloadSource, val, popularSort, popularPeriod, includeMature);
                      }}
                      options={currentPopular.categories[downloadSource] || []}
                      className="min-w-[7.5rem]"
                    />
                  )}
                  {downloadSource === "Civitai" && (
                    <RfSelect
                      size="sm"
                      value={popularBase}
                      onChange={(val) => {
                        setPopularBase(val);
                        loadPopular(
                          downloadSource,
                          popularCategory,
                          popularSort,
                          popularPeriod,
                          includeMature,
                          val,
                        );
                      }}
                      options={[
                        { value: "", label: t("For any model") },
                        // A family asked for by a link (Settings > Model Library) is
                        // listed even when no model of it is installed yet.
                        ...[
                          ...installedFamilies,
                          ...(popularBase && !installedFamilies.includes(popularBase)
                            ? [popularBase]
                            : []),
                        ].map((family) => ({
                          value: family,
                          label: t("For {model}", { model: familyLabel(family) }),
                        })),
                      ]}
                      className="min-w-[8.5rem]"
                    />
                  )}
                  <RfSelect
                    size="sm"
                    value={popularSort}
                    onChange={(val) => {
                      setPopularSort(val);
                      loadPopular(
                        downloadSource,
                        popularCategory,
                        val,
                        popularPeriod,
                        includeMature,
                      );
                    }}
                    options={currentPopular.sorts[downloadSource] || []}
                    className="min-w-[7.5rem]"
                  />
                  {downloadSource === "Civitai" && (
                    <>
                      <RfSelect
                        size="sm"
                        value={popularPeriod}
                        onChange={(val) => {
                          setPopularPeriod(val);
                          loadPopular(
                            downloadSource,
                            popularCategory,
                            popularSort,
                            val,
                            includeMature,
                          );
                        }}
                        options={currentPopular.periods || []}
                        className="min-w-[6.875rem]"
                      />
                      <label
                        className="flex items-center gap-1 cursor-pointer select-none"
                        title={t("Lists mature models and shows mature previews without blur.")}
                      >
                        <input
                          type="checkbox"
                          checked={includeMature}
                          onChange={(e) => {
                            const val = e.target.checked;
                            setIncludeMature(val);
                            loadPopular(
                              downloadSource,
                              popularCategory,
                              popularSort,
                              popularPeriod,
                              val,
                            );
                          }}
                        />
                        <span>{t("Mature")}</span>
                      </label>
                      <label
                        className="flex items-center gap-1 cursor-pointer select-none"
                        title={t("Models Civitai sells or keeps in early access")}
                      >
                        <input
                          type="checkbox"
                          checked={includePaid}
                          onChange={(e) => setIncludePaid(e.target.checked)}
                        />
                        <span>{t("Paid")}</span>
                      </label>
                    </>
                  )}
                </div>
              )}
          </div>
        )}

      <div className="flex-1 min-h-0 flex overflow-hidden">
        <div className="flex-1 overflow-y-auto p-4">
          {(subTab === "installed" || !SELF_LISTING.includes(downloadSource)) &&
            (browseError ? (
              <div role="alert" className="rf-panel rounded-lg p-3 mb-3 text-sm space-y-2">
                <p>{browseError}</p>
                <button
                  type="button"
                  className="rf-btn-secondary px-3 py-1.5"
                  onClick={refreshCurrent}
                >
                  {t("Retry")}
                </button>
              </div>
            ) : subTab === "download" &&
              (loading ||
                (downloadSource === "Catalogue"
                  ? !catalogue.length
                  : !currentPopular?.items.length)) ? (
              <p role="status" className="p-3 text-sm text-[var(--rf-text-muted)]">
                {t(loading ? "Loading..." : "No results")}
              </p>
            ) : null)}
          {subTab === "installed" ? (
            shownModels.length === 0 && loading ? (
              <p role="status" className="py-12 text-center text-xs text-[var(--rf-text-dim)]">
                {t("Loading...")}
              </p>
            ) : shownModels.length === 0 ? (
              <div className="py-12 text-center text-xs text-[var(--rf-text-dim)] space-y-2">
                <div>{t("No installed models match the current filter.")}</div>
                {query && (
                  <button
                    type="button"
                    onClick={() => setQuery("")}
                    className="rf-btn-secondary min-h-8 px-3 text-xs"
                  >
                    {t("Clear search")}
                  </button>
                )}
              </div>
            ) : cardView ? (
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 2xl:grid-cols-6 min-[2200px]:grid-cols-7 gap-3 items-stretch">
                {shownModels.map((item) => (
                  <button
                    key={`${item.kind}-${item.name}-${item.path}`}
                    onClick={() => selectModel(item)}
                    title={item.display_name}
                    aria-pressed={
                      selectedModel?.name === item.name && selectedModel?.kind === item.kind
                    }
                    className={`rf-panel rounded-xl overflow-hidden text-left transition-all cursor-pointer flex flex-col w-full h-full ${
                      selectedModel?.name === item.name && selectedModel?.kind === item.kind
                        ? "ring-2 ring-[var(--rf-accent)]"
                        : "hover:border-[var(--rf-border-strong)]"
                    }`}
                  >
                    <div className="w-full aspect-[4/3] bg-[var(--rf-bg-input)] overflow-hidden relative shrink-0">
                      {/* Without a preview the card shows what kind of file it is. */}
                      <ModelPlaceholder media={media} kind={item.kind} />
                      {item.preview_url && (
                        <img
                          src={mediaUrl(item.preview_url)}
                          alt={item.display_name}
                          onError={(e) => {
                            e.currentTarget.style.display = "none";
                          }}
                          className={`relative w-full h-full object-cover ${item.mature_preview ? "rf-mature" : ""}`}
                        />
                      )}
                      <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-[0.625rem] text-white">
                        {familyLabel(item.family) || t(KIND_LABELS[item.kind] || item.kind)}
                        {item.edit_only ? ` · ${t("Edit")}` : ""}
                      </span>
                    </div>
                    <div className="p-2.5 flex-1 flex flex-col justify-between gap-0.5 w-full min-w-0">
                      <div className="text-xs font-medium line-clamp-2">{item.display_name}</div>
                      <div className="text-[0.6875rem] text-[var(--rf-text-dim)] truncate">
                        {formatBytes(item.size_bytes) || item.kind}
                      </div>
                    </div>
                  </button>
                ))}
              </div>
            ) : (
              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2">
                {shownModels.map((item) => (
                  <button
                    key={`${item.kind}-${item.name}-${item.path}`}
                    onClick={() => selectModel(item)}
                    title={item.display_name}
                    aria-pressed={
                      selectedModel?.name === item.name && selectedModel?.kind === item.kind
                    }
                    className={`rf-panel rounded-lg p-2 text-left transition-all cursor-pointer flex items-center gap-2.5 w-full ${
                      selectedModel?.name === item.name && selectedModel?.kind === item.kind
                        ? "ring-2 ring-[var(--rf-accent)]"
                        : "hover:border-[var(--rf-border-strong)]"
                    }`}
                  >
                    <div className="size-11 rounded-md bg-[var(--rf-bg-input)] overflow-hidden relative shrink-0">
                      <ModelPlaceholder media={media} kind={item.kind} className="!w-4 !h-4" />
                      {item.preview_url && (
                        <img
                          src={mediaUrl(item.preview_url)}
                          alt={item.display_name}
                          onError={(e) => {
                            e.currentTarget.style.display = "none";
                          }}
                          className={`relative w-full h-full object-cover ${item.mature_preview ? "rf-mature" : ""}`}
                        />
                      )}
                    </div>
                    <div className="min-w-0 flex-1 space-y-0.5">
                      <div className="text-xs font-medium truncate">{item.display_name}</div>
                      <div className="text-[0.6875rem] text-[var(--rf-text-dim)] truncate">
                        {familyLabel(item.family) || t(KIND_LABELS[item.kind] || item.kind)}
                        {item.edit_only ? ` · ${t("Edit")}` : ""} ·{" "}
                        {formatBytes(item.size_bytes) || item.kind}
                      </div>
                    </div>
                  </button>
                ))}
              </div>
            )
          ) : downloadSource === "Tasks" ? (
            <TaskBrowser
              key={media}
              query={query}
              media={media}
              refreshTick={refreshTick}
              family={popularBase}
              onClearFamily={() => setPopularBase("")}
            />
          ) : downloadSource === "AudioCpp" ? (
            <AudioCppBrowser query={query} refreshTick={refreshTick} />
          ) : downloadSource === "Discover" ? (
            <ChatDiscover query={query} />
          ) : downloadSource === "Catalogue" ? (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 2xl:grid-cols-6 min-[2200px]:grid-cols-7 gap-3">
              {/* One card per model; its quantizations are a menu, as on audio.cpp. */}
              {Object.values(
                catalogue.reduce<Record<string, CatalogueModelItem[]>>((groups, entry) => {
                  (groups[entry.name] ||= []).push(entry);
                  return groups;
                }, {}),
              ).map((group) => {
                const name = group[0].name;
                const entry =
                  group.find((item) => item.key === catalogueChoice[name]) ||
                  group.find((item) => item.installed) ||
                  group.find((item) => /^Q8/i.test(item.quant || "")) ||
                  group[0];
                const sizes = group
                  .map((item) => item.size_bytes)
                  .filter((value): value is number => Boolean(value));
                const low = Math.min(...sizes);
                const high = Math.max(...sizes);
                return (
                  <div key={name} className="rf-panel rounded-xl overflow-hidden flex flex-col">
                    <div className="aspect-[4/3] bg-[var(--rf-bg-input)] overflow-hidden relative">
                      <ModelPlaceholder media={media} />
                      {entry.preview_url && (
                        <img
                          src={mediaUrl(entry.preview_url)}
                          alt={name}
                          onError={(e) => {
                            e.currentTarget.style.display = "none";
                          }}
                          className="relative w-full h-full object-cover"
                        />
                      )}
                      <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-[0.625rem] text-white">
                        {entry.category}
                      </span>
                    </div>
                    <div className="p-2.5 flex-1 flex flex-col justify-between gap-2">
                      <div className="min-w-0 space-y-1">
                        <div className="text-xs font-medium line-clamp-2 [overflow-wrap:anywhere]">
                          {name}
                        </div>
                        <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                          {sizes.length === 0
                            ? ""
                            : low === high
                              ? formatBytes(low)
                              : `${formatBytes(low)}–${formatBytes(high)}`}
                        </div>
                        {group.length > 1 && (
                          <RfSelect
                            size="sm"
                            value={entry.key}
                            onChange={(key) =>
                              setCatalogueChoice((prev) => ({ ...prev, [name]: key }))
                            }
                            options={group.map((item) => ({
                              value: item.key,
                              label: [
                                item.quant || item.filename,
                                formatBytes(item.size_bytes),
                                item.installed ? `✓ ${t("Installed")}` : "",
                              ]
                                .filter(Boolean)
                                .join(" · "),
                            }))}
                            className="w-full"
                          />
                        )}
                      </div>
                      <button
                        disabled={entry.installed}
                        onClick={async () => {
                          try {
                            await apiFetch("/api/v1/models/downloads", {
                              method: "POST",
                              body: JSON.stringify({ key: entry.key }),
                            });
                            pushToast(
                              "info",
                              t("Started download: {name}", { name: entry.filename }),
                            );
                          } catch (err) {
                            pushToast(
                              "error",
                              err instanceof Error ? err.message : "Download failed to start.",
                            );
                          }
                        }}
                        className={`w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer ${
                          entry.installed ? "rf-btn-secondary opacity-60" : "rf-btn-primary"
                        }`}
                      >
                        <Download className="w-3.5 h-3.5" />
                        <span>{entry.installed ? t("Installed") : t("Download")}</span>
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="space-y-3">
              {currentPopular?.status && (
                <div className="text-xs text-[var(--rf-text-muted)]">{currentPopular.status}</div>
              )}
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 2xl:grid-cols-6 min-[2200px]:grid-cols-7 gap-3">
                {(currentPopular?.items || [])
                  // Paid models stay hidden unless the Paid switch is on.
                  .filter((entry) => includePaid || !entry.paid)
                  .map((entry, idx) => {
                    // A ComfyUI template's title in the UI language (others stay as named).
                    const title = t(
                      String(entry.name || entry.title || entry.filename || `Item ${idx}`),
                    );
                    const family = String(entry.family || entry.base || entry.category || "");
                    const preview = typeof entry.preview_url === "string" ? entry.preview_url : "";
                    const isInst = Boolean(entry.installed);
                    // Civitai serves some files only to signed-in users; RF cannot download them.
                    const needsLogin = Boolean(entry.needs_login);
                    // Sold on Civitai: it downloads once the account has bought access.
                    const paid = Boolean(entry.paid);
                    const sizeVal =
                      typeof entry.bytes === "number"
                        ? entry.bytes
                        : typeof entry.size === "number"
                          ? entry.size
                          : null;
                    const pageUrl = typeof entry.page === "string" ? entry.page : "";
                    return (
                      <div
                        key={`${title}-${idx}`}
                        className="rf-panel rounded-xl overflow-hidden flex flex-col"
                      >
                        <div className="aspect-[4/3] bg-[var(--rf-bg-input)] overflow-hidden relative">
                          <ModelPlaceholder media={media} />
                          {preview && (
                            <img
                              src={`${mediaUrl(preview)}${artworkTick > 0 ? `&v=${artworkTick}` : ""}`}
                              alt={title}
                              onError={(e) => {
                                e.currentTarget.style.display = "none";
                              }}
                              className="relative w-full h-full object-cover"
                            />
                          )}
                          {family && (
                            <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-[0.625rem] text-white">
                              {familyLabel(family)}
                            </span>
                          )}
                        </div>
                        <div className="p-2.5 flex-1 flex flex-col justify-between gap-2">
                          <div className="space-y-0.5">
                            <div className="text-xs font-medium line-clamp-2">{title}</div>
                            {typeof entry.description === "string" && entry.description && (
                              <p className="text-[0.6875rem] text-[var(--rf-text-dim)] line-clamp-2">
                                {entry.description}
                              </p>
                            )}
                            <div className="flex items-center justify-between text-[0.6875rem] text-[var(--rf-text-dim)]">
                              <span
                                title={
                                  partsByBase[String(entry.base || "")]
                                    ? t(
                                        "Its workflow also loads a text encoder and VAE; they download with it unless the file carries them.",
                                      )
                                    : undefined
                                }
                              >
                                {formatBytes(sizeVal)}
                                {partsByBase[String(entry.base || "")]
                                  ? ` + ${t("up to {size} of parts", {
                                      size: formatBytes(partsByBase[String(entry.base || "")]),
                                    })}`
                                  : ""}
                              </span>
                              {pageUrl && (
                                <a
                                  href={pageUrl}
                                  target="_blank"
                                  rel="noreferrer"
                                  className="inline-flex items-center gap-0.5 text-[var(--rf-accent)] hover:underline"
                                >
                                  <span>{t("Info")}</span>
                                  <ExternalLink className="w-2.5 h-2.5" />
                                </a>
                              )}
                            </div>
                          </div>
                          <button
                            disabled={isInst || needsLogin}
                            title={
                              needsLogin
                                ? t("Civitai only serves this file to signed-in users.")
                                : paid
                                  ? t("A paid file: buy access on its Civitai page first.")
                                  : undefined
                            }
                            onClick={async () => {
                              try {
                                const res = await apiFetch<{ started?: string[] }>(
                                  "/api/v1/models/popular/download",
                                  {
                                    method: "POST",
                                    body: JSON.stringify({
                                      source: downloadSource,
                                      entry,
                                    }),
                                  },
                                );
                                const count = res.started?.length ?? 1;
                                pushToast(
                                  "info",
                                  t("Queued {count} download(s) for {name}", {
                                    count,
                                    name: title,
                                  }),
                                );
                              } catch (err) {
                                pushToast(
                                  "error",
                                  err instanceof Error ? err.message : "Download failed to start.",
                                );
                              }
                            }}
                            className={`w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer ${
                              isInst || needsLogin
                                ? "rf-btn-secondary opacity-60"
                                : "rf-btn-primary"
                            }`}
                          >
                            <Download className="w-3.5 h-3.5" />
                            <span>
                              {isInst
                                ? t("Installed")
                                : needsLogin
                                  ? t("Needs a Civitai login")
                                  : paid
                                    ? t("Paid on Civitai · Download")
                                    : t("Download")}
                            </span>
                          </button>
                        </div>
                      </div>
                    );
                  })}
              </div>
            </div>
          )}
        </div>

        {/* Model Details Drawer */}
        {selectedModel && subTab === "installed" && (
          <aside className="rf-elevated w-80 lg:w-96 border-l p-4 overflow-y-auto shrink-0 space-y-3 text-xs">
            <div className="flex items-center justify-between">
              <h2 className="font-semibold truncate">{selectedModel.display_name}</h2>
              <button
                onClick={() => selectModel(null)}
                className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="text-[0.6875rem] text-[var(--rf-text-muted)] break-all">
              {selectedModel.name}
            </div>
            {selectedModel.trigger_words.length > 0 && (
              <div className="rf-panel rounded-lg p-2.5 space-y-1">
                <div className="font-semibold text-[var(--rf-text-muted)]">
                  {t("Trigger words")}
                </div>
                <div className="flex flex-wrap gap-1">
                  {selectedModel.trigger_words.map((w) => (
                    <span
                      key={w}
                      className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)] border border-[var(--rf-border)] text-[0.6875rem]"
                    >
                      {w}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {canUseModel(selectedModel, media) && (
              <button
                onClick={() => createWithModel(selectedModel, installed)}
                className="rf-btn-primary w-full py-1.5 px-3 flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" />
                <span>
                  {selectedModel.kind === "loras"
                    ? t("Create with this LoRA")
                    : t("Create with this model")}
                </span>
              </button>
            )}

            {selectedModel.kind === "checkpoints" && (
              <>
                <div className="space-y-2">
                  {selectedModel.family && (media === "images" || media === "video") && (
                    // Civitai's LoRAs made for this model's class.
                    <button
                      onClick={() => {
                        setPopularBase(String(selectedModel.family));
                        setPopularCategory("LoRAs");
                        setPopularSort("");
                        setDownloadSource("Civitai");
                        setSelectedModel(null);
                        setSubTab("download");
                      }}
                      className="rf-btn-secondary w-full py-1.5 px-3 flex items-center justify-center gap-1.5 cursor-pointer"
                    >
                      <Download className="w-3.5 h-3.5" />
                      <span>{t("Find LoRAs for this model")}</span>
                    </button>
                  )}
                  <button
                    onClick={async () => {
                      const res = await apiFetch<{ summary: string }>(
                        `/api/v1/models/checkpoints/${encodeURIComponent(selectedModel.name)}/inspect`,
                        { method: "POST" },
                      );
                      setInspectSummary(res.summary);
                    }}
                    className="rf-btn-secondary w-full py-1.5 px-3 flex items-center justify-center gap-1.5 cursor-pointer"
                  >
                    <ShieldCheck className="w-3.5 h-3.5" />
                    <span>{t("Inspect & check weights")}</span>
                  </button>

                  <div className="rf-panel rounded-lg p-2.5 space-y-1.5">
                    <div className="font-semibold text-[var(--rf-text-muted)] flex items-center gap-1.5">
                      <Cpu className="w-3.5 h-3.5" />
                      <span>{t("Create optimized / quantized copy")}</span>
                    </div>
                    <div className="grid grid-cols-2 gap-1.5">
                      {(["fp16", "bf16", "int8", "fp8"] as const).map((dtype) => {
                        const isQuant = dtype === "int8" || dtype === "fp8";
                        const disabled =
                          convertingDtype !== null || (isQuant && !quantizePlan?.plan);
                        return (
                          <button
                            key={dtype}
                            disabled={disabled}
                            onClick={() => handleConvert(dtype)}
                            title={
                              isQuant && !quantizePlan?.plan
                                ? quantizePlan?.reason || t("Not eligible for quantization")
                                : t("Create {dtype} copy", { dtype: dtype.toUpperCase() })
                            }
                            className="rf-btn-secondary py-1.5 px-2 flex items-center justify-center gap-1 cursor-pointer disabled:opacity-50"
                          >
                            {convertingDtype === dtype && (
                              <Loader2 className="w-3 h-3 animate-spin" />
                            )}
                            <span className="uppercase">{dtype}</span>
                          </button>
                        );
                      })}
                    </div>
                    {quantizePlan?.reason && (
                      <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {quantizePlan.reason}
                      </div>
                    )}
                  </div>
                  <ModelCompare key={selectedModel.name} model={selectedModel} models={installed} />
                </div>

                {inspectSummary && (
                  <pre className="rf-panel rounded-lg p-2.5 text-[0.6875rem] whitespace-pre-wrap [overflow-wrap:anywhere]">
                    {inspectSummary}
                  </pre>
                )}

                {componentsData && (
                  <div className="rf-panel rounded-lg p-2.5 space-y-2.5">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold flex items-center gap-1">
                        <Layers className="w-3.5 h-3.5" />
                        {t("Component overrides")}
                      </span>
                      {(componentsData.inventory?.rows || []).some(
                        (row) => row.download_available === true && Boolean(row.location),
                      ) && (
                        <button
                          type="button"
                          disabled={componentDownloadPending}
                          onClick={async () => {
                            setComponentDownloadPending(true);
                            try {
                              const res = await apiFetch<{ started: string[] }>(
                                `/api/v1/models/checkpoints/${encodeURIComponent(selectedModel.name)}/components/download`,
                                { method: "POST" },
                              );
                              if (res.started.length) {
                                pushToast("info", t("Queued missing components."));
                              }
                            } catch (err) {
                              pushToast(
                                "error",
                                err instanceof Error ? err.message : t("Download failed to start."),
                              );
                            } finally {
                              setComponentDownloadPending(false);
                            }
                          }}
                          className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline cursor-pointer disabled:opacity-50"
                        >
                          {t("Download missing")}
                        </button>
                      )}
                    </div>
                    <div className="space-y-2 text-[0.6875rem]">
                      {(componentsData.inventory?.rows || []).map((row, idx) => {
                        const key = row.key;
                        const cands = componentsData.candidates?.[key] || [];
                        const currentVal = componentOverrides[key] ?? "";
                        return (
                          <div key={`${key}-${idx}`} className="space-y-1">
                            <div className="flex justify-between gap-2 text-[var(--rf-text-muted)]">
                              <span className="truncate font-medium">
                                {String(row.label || key)}
                              </span>
                              <span className="shrink-0">{String(row.status || "")}</span>
                            </div>
                            {!row.locked && cands.length > 0 && (
                              <RfSelect
                                size="sm"
                                value={currentVal || ""}
                                onChange={(raw) => {
                                  const val = raw || null;
                                  handleSaveOverrides({ ...componentOverrides, [key]: val });
                                }}
                                options={[
                                  { value: "", label: t("Automatic (default)") },
                                  ...cands
                                    .filter((c) => c.compatibility !== "incompatible")
                                    .map((c) => ({
                                      value: c.name,
                                      label:
                                        c.compatibility === "unknown"
                                          ? `${c.name} (${t("untested")})`
                                          : c.name,
                                    })),
                                ]}
                                className="w-full"
                              />
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}
              </>
            )}
          </aside>
        )}
      </div>

      {/* Download from URL Modal */}
      {urlModalOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4"
          onClick={() => setUrlModalOpen(false)}
        >
          <div
            className="rf-elevated rounded-2xl max-w-lg w-full border overflow-hidden text-xs"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-3 border-b flex items-center justify-between">
              <span className="font-semibold text-sm">{t("Download model from URL")}</span>
              <button
                onClick={() => setUrlModalOpen(false)}
                className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-4 space-y-3">
              <div>
                <label className="block text-[var(--rf-text-muted)] mb-1">
                  {t("Direct file URL")}
                </label>
                <input
                  type="url"
                  value={customUrl}
                  onChange={(e) => setCustomUrl(e.target.value)}
                  placeholder="https://huggingface.co/.../resolve/main/model.safetensors"
                  className="rf-input w-full px-3 py-2"
                />
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1">
                    {t("Save folder")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={customPathKey}
                    onChange={(val) => setCustomPathKey(val)}
                    options={[
                      { value: "checkpoints", label: t("Checkpoints") },
                      { value: "diffusion_models", label: t("Diffusion Models / UNET") },
                      { value: "loras", label: t("LoRAs") },
                      { value: "controlnet", label: t("ControlNets") },
                      { value: "vae", label: t("VAE") },
                      { value: "clip", label: t("Text Encoders (CLIP)") },
                      { value: "upscalers", label: t("Upscalers") },
                      { value: "embeddings", label: t("Embeddings") },
                      { value: "llm", label: t("Chat Models (GGUF)") },
                      { value: "vision", label: t("Vision Projectors (GGUF)") },
                      { value: "workflows", label: t("Workflow files (JSON or ZIP)") },
                    ]}
                    className="w-full"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1">
                    {t("Filename (optional)")}
                  </label>
                  <input
                    type="text"
                    value={customFilename}
                    onChange={(e) => setCustomFilename(e.target.value)}
                    placeholder={t("Auto from URL")}
                    className="rf-input w-full px-3 py-2"
                  />
                </div>
              </div>
            </div>
            <div className="px-4 py-3 border-t flex justify-end gap-2">
              <button
                onClick={() => setUrlModalOpen(false)}
                className="rf-btn-secondary px-3 py-1.5 cursor-pointer"
              >
                {t("Cancel")}
              </button>
              <button
                disabled={!customUrl.trim()}
                onClick={handleCustomUrlDownload}
                className="rf-btn-primary px-4 py-1.5 cursor-pointer"
              >
                {t("Start download")}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
