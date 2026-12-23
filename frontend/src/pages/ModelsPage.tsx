import React, { useEffect, useEffectEvent, useRef, useState } from "react";
import {
  Download,
  FolderTree,
  HardDrive,
  LayoutGrid,
  Link2,
  List,
  PackageOpen,
  RefreshCw,
  Search,
  SearchX,
} from "lucide-react";
import { apiFetch } from "@/api/client";
import type { CatalogueModelItem, InstalledModelItem } from "@/api/types";
import { AudioCppBrowser } from "@/components/models/AudioCppBrowser";
import { ChatCatalogue } from "@/components/models/ChatCatalogue";
import { ChatDiscover } from "@/components/models/ChatDiscover";
import { CivitaiFilters } from "@/components/models/CivitaiFilters";
import { InstalledModels } from "@/components/models/InstalledModels";
import { ListState } from "@/components/models/ListState";
import { ModelDetails } from "@/components/models/ModelDetails";
import { ModelDialog } from "@/components/models/ModelDialog";
import { PopularModels, type PopularPayload } from "@/components/models/PopularModels";
import { TaskBrowser } from "@/components/models/TaskBrowser";
import { UrlDownloadDialog } from "@/components/models/UrlDownloadDialog";
import { RfSelect } from "@/components/RfSelect";
import { Badge } from "@/components/ui/Badge";
import { EmptyState } from "@/components/ui/EmptyState";
import { PageHeader } from "@/components/ui/PageHeader";
import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

interface MediaSortPlan {
  moves: Array<{ source: string; target: string; media: string; folder: boolean; bytes: number }>;
  kept: Array<{ path: string; reason: string }>;
  total_bytes: number;
  by_media: Record<string, number>;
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

const SOURCE_LABELS: Partial<Record<DownloadTabSource, string>> = {
  Tasks: "Recommended",
  Catalogue: "Recommended",
  AudioCpp: "audio.cpp",
  Discover: "Discover",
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

  const [urlDialogOpen, setUrlDialogOpen] = useState(false);
  const [selectedModel, setSelectedModel] = useState<InstalledModelItem | null>(null);
  // Bumped when files on disk may have changed: the open details load again.
  const [detailsTick, setDetailsTick] = useState(0);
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
        setBrowseError(err instanceof Error ? err.message : t("Failed to load installed models."));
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
        setBrowseError(err instanceof Error ? err.message : t("Failed to load models."));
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
        setBrowseError(err instanceof Error ? err.message : t("Failed to load models."));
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
    if (next !== media) {
      setInstalled([]);
      setSelectedModel(null);
    }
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
    setDetailsTick((n) => n + 1);
  }, [completedDownloads]);

  // Fresh artwork from the server refreshes the popular list.
  useEffect(() => {
    if (artworkTick > 0) {
      // oxlint-disable-next-line react/set-state-in-effect -- loadPopular raises its loading flag before fetching
      refreshPopular();
    }
  }, [artworkTick]);

  const activeCount = Object.values(downloads).filter(
    (item) => item.status === "downloading" || item.status === "paused",
  ).length;

  // The installed models' classes: the For model menu of Civitai and Components.
  const installedFamilies = Array.from(
    new Set(
      installed
        .filter((item) => item.kind === "checkpoints" && item.family)
        .map((item) => String(item.family)),
    ),
  ).sort();

  const refreshCurrent = async () => {
    if (subTab === "installed") {
      try {
        await apiFetch("/api/v1/models/refresh", { method: "POST" });
      } catch (err) {
        pushToast("error", err instanceof Error ? err.message : t("Refresh failed."));
      }
      await loadInstalled();
      setDetailsTick((n) => n + 1);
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

  // Lists this page loads itself; the others load inside their own component.
  const ownList = subTab === "installed" || !SELF_LISTING.includes(downloadSource);
  const listEmpty =
    subTab === "installed"
      ? shownModels.length === 0
      : downloadSource === "Catalogue"
        ? catalogue.length === 0
        : !currentPopular?.items.length;
  const chooseSource = (source: DownloadTabSource) => {
    setDownloadSource(source);
    setPopularCategory("");
    setPopularSort("");
  };
  const mediaLabel = (value: string) =>
    t(MEDIA_TABS.find((tab) => tab.value === value)?.label || value);

  return (
    <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden">
      <PageHeader
        title={t("Models")}
        description={t(
          "Models are kept by what they make. Drop any model file into models/autodetect and it moves to its folder.",
        )}
        actions={
          <>
            <button
              type="button"
              data-downloads-trigger
              aria-expanded={downloadsOpen}
              onClick={() => openDownloads(!downloadsOpen)}
              className="rf-btn-secondary flex min-h-8 cursor-pointer items-center gap-1.5 px-3 text-xs"
            >
              <Download className="h-3.5 w-3.5" />
              {t("Downloads")}
              {activeCount > 0 && <Badge tone="accent">{activeCount}</Badge>}
            </button>
            <button
              type="button"
              onClick={refreshCurrent}
              aria-label={t("Refresh")}
              title={t("Refresh")}
              className="rf-btn-ghost grid h-8 w-8 cursor-pointer place-items-center"
            >
              <RefreshCw className={`h-4 w-4 ${loading && ownList ? "animate-spin" : ""}`} />
            </button>
          </>
        }
      >
        {/* The page's two halves: what is here, and what can be added. */}
        <div role="group" aria-label={t("Models")} className="rf-segmented">
          {(
            [
              ["installed", "Installed", HardDrive],
              ["download", "Download", Download],
            ] as const
          ).map(([value, label, Icon]) => (
            <button
              key={value}
              type="button"
              aria-pressed={subTab === value}
              data-active={subTab === value}
              onClick={() => setSubTab(value)}
              className="rf-segmented-btn flex min-h-9! items-center gap-2 px-5! text-sm! font-semibold!"
            >
              <Icon
                className={`h-4 w-4 ${subTab === value ? "text-[var(--rf-accent-text)]" : ""}`}
              />
              {t(label)}
            </button>
          ))}
        </div>
        <div className="relative min-w-48 flex-1 sm:max-w-sm">
          <Search
            aria-hidden
            className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-[var(--rf-text-dim)]"
          />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && refreshCurrent()}
            aria-label={t("Search models...")}
            placeholder={t("Search models...")}
            className="rf-input min-h-9 w-full py-1.5 pr-2 pl-8 text-xs"
          />
        </div>
        {subTab === "download" && (
          <button
            type="button"
            onClick={() => setUrlDialogOpen(true)}
            className="rf-btn-secondary ml-auto flex min-h-8 cursor-pointer items-center gap-1.5 px-3 text-xs"
          >
            <Link2 className="h-3.5 w-3.5" />
            <span>{t("Download from URL")}</span>
          </button>
        )}
      </PageHeader>

      <div className="flex shrink-0 flex-wrap items-center gap-x-4 gap-y-2 border-b border-[var(--rf-border)] px-4">
        <div role="tablist" aria-label={t("Model media")} className="flex flex-wrap gap-1">
          {MEDIA_TABS.map((tab) => (
            <button
              key={tab.value}
              type="button"
              role="tab"
              aria-selected={media === tab.value}
              onClick={() => chooseMedia(tab.value)}
              className={`-mb-px min-h-10 cursor-pointer border-b-2 px-3 text-[0.8125rem] font-medium ${
                media === tab.value
                  ? "border-[var(--rf-accent)] text-[var(--rf-text)]"
                  : "border-transparent text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
              }`}
            >
              {t(tab.label)}
            </button>
          ))}
        </div>
        {subTab === "installed" ? (
          <div className="ml-auto flex flex-wrap items-center gap-2 py-1">
            {media !== "chat" && sortPending && (
              <button
                type="button"
                onClick={openSortPlan}
                className="rf-btn-secondary flex min-h-8 cursor-pointer items-center gap-1.5 px-2.5 text-xs"
                title={t(
                  "Move models from the old flat folders into the Images, Video, 3D and Audio folders",
                )}
              >
                <FolderTree className="h-3.5 w-3.5" />
                {t("Sort into media folders")}
              </button>
            )}
            {INSTALLED_KINDS[media].length > 1 && (
              <RfSelect
                size="sm"
                ariaLabel={t("Type")}
                value={kind}
                onChange={(val) => setKind(val)}
                options={INSTALLED_KINDS[media].map((k) => ({ value: k.value, label: t(k.label) }))}
                className="min-w-[8.75rem]"
              />
            )}
            <div role="group" aria-label={t("View")} className="flex">
              {(
                [
                  ["cards", "Cards", LayoutGrid],
                  ["compact", "Compact", List],
                ] as const
              ).map(([value, label, Icon]) => (
                <button
                  key={value}
                  type="button"
                  onClick={() => setViewMode(value)}
                  aria-pressed={resourceView === value}
                  aria-label={t(label)}
                  title={t(label)}
                  className="rf-btn-ghost grid h-8 w-8 cursor-pointer place-items-center"
                >
                  <Icon className="h-4 w-4" />
                </button>
              ))}
            </div>
          </div>
        ) : (
          MEDIA_SOURCES[media].length > 1 && (
            <div className="ml-auto flex items-center gap-2 py-1">
              <span className="rf-hint">{t("Source")}</span>
              <div role="group" aria-label={t("Source")} className="rf-segmented p-0.5!">
                {MEDIA_SOURCES[media].map((source) => (
                  <button
                    key={source}
                    type="button"
                    aria-pressed={downloadSource === source}
                    data-active={downloadSource === source}
                    onClick={() => chooseSource(source)}
                    className="rf-segmented-btn min-h-7!"
                  >
                    {t(SOURCE_LABELS[source] ?? source)}
                  </button>
                ))}
              </div>
            </div>
          )
        )}
      </div>

      <div className="flex min-h-0 flex-1 overflow-hidden">
        <div className="min-w-0 flex-1 space-y-4 overflow-y-auto p-4">
          {subTab === "download" && downloadSource === "Civitai" && currentPopular && (
            <CivitaiFilters
              payload={currentPopular}
              category={popularCategory}
              base={popularBase}
              sort={popularSort}
              period={popularPeriod}
              families={installedFamilies}
              mature={includeMature}
              paid={includePaid}
              onCategory={(val) => {
                setPopularCategory(val);
                loadPopular(downloadSource, val);
              }}
              onBase={(val) => {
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
              onSort={(val) => {
                setPopularSort(val);
                loadPopular(downloadSource, popularCategory, val);
              }}
              onPeriod={(val) => {
                setPopularPeriod(val);
                loadPopular(downloadSource, popularCategory, popularSort, val);
              }}
              onMature={(val) => {
                setIncludeMature(val);
                loadPopular(downloadSource, popularCategory, popularSort, popularPeriod, val);
              }}
              onPaid={setIncludePaid}
            />
          )}

          {ownList && (browseError || listEmpty) ? (
            subTab === "installed" && !browseError && !loading ? (
              wanted ? (
                <EmptyState
                  icon={SearchX}
                  title={t("No installed models match the current filter.")}
                >
                  <button
                    type="button"
                    onClick={() => setQuery("")}
                    className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-xs"
                  >
                    {t("Clear search")}
                  </button>
                </EmptyState>
              ) : (
                <EmptyState
                  icon={PackageOpen}
                  title={t("Nothing installed here yet")}
                  description={t("Download a model, or drop a model file into models/autodetect.")}
                >
                  <button
                    type="button"
                    onClick={() => setSubTab("download")}
                    className="rf-btn-primary min-h-10 cursor-pointer px-4 text-sm"
                  >
                    {t("Find a model")}
                  </button>
                </EmptyState>
              )
            ) : (
              <ListState
                loading={loading}
                error={browseError}
                needsOnline={subTab === "download" && downloadSource !== "Catalogue"}
                onRetry={refreshCurrent}
              />
            )
          ) : subTab === "installed" ? (
            <InstalledModels
              models={shownModels}
              media={media}
              cards={cardView}
              selected={selectedModel}
              onSelect={setSelectedModel}
            />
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
            <ChatDiscover query={query} refreshTick={refreshTick} />
          ) : downloadSource === "Catalogue" ? (
            <ChatCatalogue items={catalogue} />
          ) : (
            currentPopular && (
              <PopularModels
                payload={currentPopular}
                media={media}
                includePaid={includePaid}
                partsByBase={partsByBase}
                artworkTick={artworkTick}
                busy={loading}
              />
            )
          )}
        </div>

        {selectedModel && subTab === "installed" && (
          <ModelDetails
            key={`${selectedModel.kind}-${selectedModel.name}`}
            model={selectedModel}
            media={media}
            installed={installed}
            refreshTick={detailsTick}
            onClose={() => setSelectedModel(null)}
            onFindLoras={(family) => {
              setPopularBase(family);
              setPopularCategory("LoRAs");
              setPopularSort("");
              setDownloadSource("Civitai");
              setSelectedModel(null);
              setSubTab("download");
            }}
            onChanged={loadInstalled}
          />
        )}
      </div>

      {sortPlan && (
        <ModelDialog
          wide
          title={t("Sort into media folders")}
          onClose={() => setSortPlan(null)}
          footer={
            <>
              <button
                type="button"
                onClick={() => setSortPlan(null)}
                className="rf-btn-secondary min-h-9 cursor-pointer px-3 text-xs"
              >
                {t("Cancel")}
              </button>
              {sortPlan.moves.length > 0 && (
                <button
                  type="button"
                  disabled={sorting}
                  onClick={runSort}
                  className="rf-btn-primary min-h-9 cursor-pointer px-3 text-xs"
                >
                  {sorting ? t("Moving...") : t("Move {n} files", { n: sortPlan.moves.length })}
                </button>
              )}
            </>
          }
        >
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
                    <Badge key={m}>
                      {mediaLabel(m)}: {n}
                    </Badge>
                  ))}
                <Badge>{formatSize(sortPlan.total_bytes)}</Badge>
              </div>
              <div className="min-h-32 flex-1 divide-y divide-[var(--rf-border)] overflow-y-auto rounded-lg border border-[var(--rf-border)] text-xs">
                {sortPlan.moves.map((m) => (
                  <div key={m.source} className="flex gap-2 px-3 py-1.5">
                    <span className="w-14 shrink-0 text-[var(--rf-text-dim)]">
                      {mediaLabel(m.media)}
                    </span>
                    <span className="truncate" title={`${m.source} → ${m.target}`}>
                      {m.target.split(/[\\/]models[\\/]/).pop()}
                    </span>
                  </div>
                ))}
              </div>
              {sortPlan.kept.length > 0 && (
                <p className="rf-hint">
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
        </ModelDialog>
      )}

      {urlDialogOpen && <UrlDownloadDialog media={media} onClose={() => setUrlDialogOpen(false)} />}
    </div>
  );
};
