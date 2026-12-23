import React, { useEffect, useEffectEvent, useLayoutEffect, useRef, useState } from "react";
import { MidiPlayer } from "@/components/media/MidiPlayer";
import { ConvertSave } from "@/components/media/ConvertSave";
import { HandoffActions } from "@/components/media/HandoffActions";
import {
  Search,
  RefreshCw,
  PenTool,
  RotateCcw,
  Trash2,
  FolderOpen,
  ChevronLeft,
  ChevronRight,
  Play,
  Pause,
  X,
  Download,
  Copy,
  Music,
  FileMusic,
  Box,
  Maximize,
  Maximize2,
  Minimize,
  Minimize2,
} from "lucide-react";
import { apiFetch, isTauri, mediaUrl } from "@/api/client";
import { useResultActions } from "@/hooks/useResultActions";
import type { GalleryItem } from "@/api/types";
import { AudioPreview } from "@/components/media/AudioPreview";
import { Model3DPreview } from "@/components/media/Model3DPreview";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { SettingsList } from "@/components/gallery/SettingsList";
import { toolResult } from "@/lib/editorTools";
import { modelName } from "@/lib/modelName";
import { latestOnly } from "@/lib/latest";
import { selectionOnPage, type GallerySelection } from "@/lib/gallerySelection";
import { useGalleryStore } from "@/stores/useGalleryStore";
import { model3dPoster } from "@/lib/model3dPoster";

// What an empty Library says for each media filter.
const EMPTY_BY_KIND: Record<string, string> = {
  image: "No images yet.",
  video: "No videos yet.",
  audio: "No sounds yet.",
  "3d": "No 3D models yet.",
};

export const GalleryPage: React.FC = () => {
  const { t } = useI18n();
  const openInEditor = useAppStore((s) => s.openInEditor);
  const replayInCreate = useAppStore((s) => s.replayInCreate);
  const recentJobsCount = useAppStore((s) => s.recentJobs.length);
  const pushToast = useAppStore((s) => s.pushToast);
  const actions = useResultActions();

  const [items, setItems] = useState<GalleryItem[]>([]);
  const [total, setTotal] = useState(0);
  // Search, filters, page, scroll and selection outlive a visit to another page.
  const [saved] = useState(() => useGalleryStore.getState());
  const setView = useGalleryStore((s) => s.setView);
  const [page, setPage] = useState(saved.page);
  const [pages, setPages] = useState(1);
  const [query, setQuery] = useState(saved.query);
  const [sort, setSort] = useState(saved.sort);
  const [folder, setFolder] = useState(saved.folder);
  const [kind, setKind] = useState(saved.kind);
  const [outputsRoot, setOutputsRoot] = useState("");
  const [folders, setFolders] = useState<Array<{ label: string; path: string }>>([]);
  const [loading, setLoading] = useState(false);

  const [selection, setSelection] = useState<GallerySelection>(
    saved.selected ? { item: saved.selected, focused: false } : null,
  );
  const selected = selection?.item ?? null;
  const focused = selection?.focused ?? false;
  // The metadata answer and the file it belongs to: a slow answer for an earlier
  // selection never shows under a newer one.
  const [loadedMeta, setLoadedMeta] = useState<{
    path: string;
    meta: Record<string, unknown> | null;
    missing?: boolean;
  } | null>(null);
  const [listRequests] = useState(latestOnly);
  const lastList = useRef({ page, q: query, folder, sort, kind });
  const gridRef = useRef<HTMLDivElement>(null);
  const wasFocused = useRef(false);
  const scrollTop = useRef(saved.scrollTop);
  const restoreScroll = useRef(saved.scrollTop > 0);
  const [slideshowOpen, setSlideshowOpen] = useState(false);
  const [slideshowIdx, setSlideshowIdx] = useState(0);
  const [slideshowPaused, setSlideshowPaused] = useState(false);
  const [slideshowIntervalMs, setSlideshowIntervalMs] = useState(5000);

  const loadFolders = async () => {
    try {
      const res = await apiFetch<{ folders: Array<{ label: string; path: string }> }>(
        "/api/v1/gallery/folders",
      );
      setFolders(res.folders ?? []);
    } catch {
      // ignore
    }
  };

  const loadGallery = async (
    targetPage = page,
    opts?: { q?: string; folder?: string; sort?: string; kind?: string },
  ) => {
    const kindVal = opts?.kind !== undefined ? opts.kind : kind;
    const qVal = opts?.q !== undefined ? opts.q : query;
    const folderVal = opts?.folder !== undefined ? opts.folder : folder;
    const sortVal = opts?.sort !== undefined ? opts.sort : sort;
    const request = listRequests.start();
    lastList.current = {
      page: targetPage,
      q: qVal,
      folder: folderVal,
      sort: sortVal,
      kind: kindVal,
    };
    setLoading(true);
    try {
      const res = await apiFetch<{
        items: GalleryItem[];
        total: number;
        page: number;
        pages: number;
        outputs_root?: string;
      }>(
        `/api/v1/gallery?q=${encodeURIComponent(qVal)}&folder=${encodeURIComponent(folderVal)}&sort=${encodeURIComponent(sortVal)}&kind=${encodeURIComponent(kindVal)}&page=${targetPage}&page_size=48`,
      );
      if (!listRequests.isCurrent(request)) return; // a newer search or page won
      lastList.current.page = res.page;
      setItems(res.items);
      setSelection((current) => selectionOnPage(current, res.items));
      if (!res.items.length) setSlideshowOpen(false);
      setSlideshowIdx((i) => (i < res.items.length ? i : 0));
      setTotal(res.total);
      setPage(res.page);
      setPages(res.pages);
      if (res.outputs_root) setOutputsRoot(res.outputs_root);
    } catch (err) {
      if (!listRequests.isCurrent(request)) return;
      pushToast("error", err instanceof Error ? err.message : "Failed to load Gallery.");
    } finally {
      if (listRequests.isCurrent(request)) setLoading(false);
    }
  };

  // Loaders read the current filters, so the Effects call them as Effect Events.
  const loadOnOpen = useEffectEvent(() => {
    loadFolders();
    loadGallery(page);
  });
  // A rescan, deletion or finished job can overlap a page or filter change.
  const reloadCurrentPage = () => loadGallery(lastList.current.page, lastList.current);
  const onJobFinished = useEffectEvent(reloadCurrentPage);

  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- loadGallery raises its loading flag before fetching
    loadOnOpen();
  }, []);

  // Searching runs a moment after typing stops, as on the Models page; Enter
  // still searches at once.
  const searchFirstPage = useEffectEvent(() => {
    loadGallery(1);
  });
  useEffect(() => {
    // Enter and filter changes also submit the query. Clearing it immediately
    // afterwards must still fetch the unfiltered page.
    if (lastList.current.q === query) return;
    const timer = window.setTimeout(() => {
      if (lastList.current.q !== query) searchFirstPage();
    }, 350);
    return () => window.clearTimeout(timer);
  }, [query]);

  // New finished jobs refresh the page being viewed.
  useEffect(() => {
    if (recentJobsCount > 0) {
      // oxlint-disable-next-line react/set-state-in-effect -- loadGallery raises its loading flag before fetching
      onJobFinished();
    }
  }, [recentJobsCount]);

  const selectedPath = selected?.path;
  const metaForSelection = selectedPath && loadedMeta?.path === selectedPath ? loadedMeta : null;
  const detailMeta = metaForSelection?.meta ?? null;
  const metaLoading = Boolean(selectedPath) && !metaForSelection;
  useEffect(() => {
    if (!selectedPath) return;
    let live = true; // false once another file is selected
    apiFetch<{ metadata: Record<string, unknown> }>(
      `/api/v1/gallery/item?path=${encodeURIComponent(selectedPath)}`,
    )
      .then((res) => {
        if (live) setLoadedMeta({ path: selectedPath, meta: res.metadata });
      })
      .catch((err: unknown) => {
        const status = (err as { status?: number })?.status;
        if (live) setLoadedMeta({ path: selectedPath, meta: null, missing: status === 404 });
      });
    return () => {
      live = false;
    };
  }, [selectedPath]);

  // Remember where the Gallery was left.
  useEffect(() => {
    setView({ query, folder, kind, sort, page, selected });
  }, [query, folder, kind, sort, page, selected, setView]);
  useEffect(
    () => () => {
      setView({ scrollTop: scrollTop.current });
    },
    [setView],
  );
  useLayoutEffect(() => {
    if (!restoreScroll.current || items.length === 0 || !gridRef.current) return;
    restoreScroll.current = false;
    gridRef.current.scrollTop = scrollTop.current;
  }, [items]);

  useLayoutEffect(() => {
    if (wasFocused.current && !focused && selectedPath) {
      const card = gridRef.current?.querySelector<HTMLButtonElement>('button[aria-pressed="true"]');
      card?.focus({ preventScroll: true });
      card?.scrollIntoView({ block: "nearest" });
    }
    wasFocused.current = focused;
  }, [focused, selectedPath]);

  useEffect(() => {
    if (!slideshowOpen || slideshowPaused || items.length === 0) return;
    const timer = window.setInterval(() => {
      setSlideshowIdx((i) => (i + 1) % items.length);
    }, slideshowIntervalMs);
    return () => window.clearInterval(timer);
  }, [slideshowOpen, slideshowPaused, slideshowIntervalMs, items.length]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented) return;
      if (
        e.target instanceof Element &&
        e.target.closest("input, textarea, select, [contenteditable], [role=listbox]")
      )
        return;
      if (
        e.key !== "Escape" &&
        e.target instanceof Element &&
        e.target.closest("video, audio, [role=slider], [role=combobox]")
      )
        return;
      if (slideshowOpen && items.length > 0) {
        if (e.key === "ArrowRight") setSlideshowIdx((i) => (i + 1) % items.length);
        else if (e.key === "ArrowLeft")
          setSlideshowIdx((i) => (i - 1 + items.length) % items.length);
        else if (e.key === " ") {
          e.preventDefault();
          setSlideshowPaused((p) => !p);
        } else if (e.key === "Escape") setSlideshowOpen(false);
      } else if (selected) {
        const idx = items.findIndex((i) => i.path === selected.path);
        if (e.key === "ArrowRight" && idx >= 0 && idx + 1 < items.length) {
          setSelection({ item: items[idx + 1], focused });
        } else if (e.key === "ArrowLeft" && idx > 0) {
          setSelection({ item: items[idx - 1], focused });
        } else if (e.key === "Escape" && !document.fullscreenElement) {
          setSelection(focused ? { item: selected, focused: false } : null);
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [slideshowOpen, selected, items, focused]);

  const handleRefresh = async () => {
    setLoading(true);
    try {
      const res = await apiFetch<{ status: string }>("/api/v1/gallery/refresh", { method: "POST" });
      if (res.status) pushToast("info", res.status);
      await loadFolders();
      await reloadCurrentPage();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Refresh failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleReplay = async (item: GalleryItem) => {
    try {
      const res = await apiFetch<{ setup: Record<string, unknown> }>("/api/v1/generation/replay", {
        method: "POST",
        body: JSON.stringify({ path: item.path }),
      });
      // A complete job: its options replace the draft's, even when it saved none.
      replayInCreate({ ...res.setup, from_result: true });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "No replayable setup found.");
    }
  };

  const handleDelete = async (item: GalleryItem) => {
    if (!window.confirm(`Delete ${item.filename}?`)) return;
    try {
      await apiFetch(`/api/v1/gallery/item?path=${encodeURIComponent(item.path)}`, {
        method: "DELETE",
      });
      setSelection((current) => (current?.item.path === item.path ? null : current));
      await reloadCurrentPage();
      pushToast("success", t("Deleted {name}", { name: item.filename }));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Delete failed.");
    }
  };

  return (
    <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
      {/* Header Toolbar */}
      <div className="rf-elevated border-b px-4 py-3 flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div className="min-w-0">
          <h1 className="text-base font-semibold">
            {t("Gallery")} ({total})
          </h1>
          <p className="text-xs text-[var(--rf-text-muted)] truncate">
            {outputsRoot
              ? `${t("Outputs")}: ${outputsRoot}`
              : t("Browse your results and reuse their settings.")}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="relative">
            <Search className="w-3.5 h-3.5 absolute left-2.5 top-2.5 text-[var(--rf-text-dim)]" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && loadGallery(1)}
              placeholder={t("Search prompts, models...")}
              className="rf-input pl-8 pr-3 py-1.5 text-xs w-56"
            />
          </div>
          <RfSelect
            size="sm"
            value={folder}
            onChange={(nextFolder) => {
              setFolder(nextFolder);
              loadGallery(1, { folder: nextFolder });
            }}
            options={[
              { value: "", label: t("All folders") },
              ...folders.map((f) => ({ value: f.path, label: f.label })),
            ]}
            className="min-w-[8.75rem]"
          />
          <div
            role="tablist"
            aria-label={t("Media")}
            className="flex gap-1 bg-[var(--rf-bg-input)] p-1 rounded-lg border border-[var(--rf-border)]"
          >
            {(
              [
                ["", "All"],
                ["image", "Images"],
                ["video", "Videos"],
                ["3d", "3D"],
                ["audio", "Music & audio"],
              ] as const
            ).map(([value, label]) => (
              <button
                key={value || "all"}
                type="button"
                role="tab"
                aria-selected={kind === value}
                onClick={() => {
                  setKind(value);
                  loadGallery(1, { kind: value });
                }}
                className={`px-2.5 py-1 rounded text-xs font-medium cursor-pointer ${
                  kind === value
                    ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]"
                    : "text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
                }`}
              >
                {t(label)}
              </button>
            ))}
          </div>
          <RfSelect
            size="sm"
            value={sort}
            onChange={(nextSort) => {
              setSort(nextSort);
              loadGallery(1, { sort: nextSort });
            }}
            options={[
              { value: "newest", label: t("Newest") },
              { value: "oldest", label: t("Oldest") },
              { value: "name", label: t("Filename") },
            ]}
            className="min-w-[6.875rem]"
          />
          <button
            onClick={handleRefresh}
            disabled={loading}
            className="rf-btn-secondary min-h-8 px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            <span>{t("Refresh")}</span>
          </button>
          {items.length > 0 && (
            <button
              onClick={() => {
                setSlideshowIdx(0);
                setSlideshowOpen(true);
              }}
              className="rf-btn-secondary min-h-8 px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              <span>{t("Slideshow")}</span>
            </button>
          )}
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <div
          ref={gridRef}
          onScroll={(e) => {
            scrollTop.current = e.currentTarget.scrollTop;
          }}
          className={`flex-1 p-4 ${focused && selected ? "min-h-0 overflow-hidden" : "overflow-y-auto"}`}
        >
          {focused && selected ? (
            <GalleryStage
              item={selected}
              items={items}
              onSelect={(item) => setSelection({ item, focused: true })}
              onClose={() => setSelection({ item: selected, focused: false })}
            />
          ) : items.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-sm text-[var(--rf-text-dim)] gap-2">
              <div>
                {loading
                  ? t("Scanning library...")
                  : query.trim()
                    ? t("Nothing matches this search.")
                    : t(EMPTY_BY_KIND[kind] || "Nothing in the library yet.")}
              </div>
              {!loading && query.trim() ? (
                // An empty search is undone by clearing it, not by rescanning disk.
                <button
                  type="button"
                  onClick={() => setQuery("")}
                  className="rf-btn-secondary px-3 py-1.5 text-xs cursor-pointer"
                >
                  {t("Clear search")}
                </button>
              ) : (
                !loading && (
                  <button
                    onClick={handleRefresh}
                    className="rf-btn-secondary px-3 py-1.5 text-xs cursor-pointer"
                  >
                    {t("Rescan outputs folder")}
                  </button>
                )
              )}
            </div>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(9.5rem,1fr))] gap-3">
              {items.map((item) => (
                <button
                  key={item.path}
                  onClick={() => setSelection({ item, focused: false })}
                  onDoubleClick={() => setSelection({ item, focused: true })}
                  title={item.prompt || item.filename}
                  aria-label={item.prompt ? `${item.filename}: ${item.prompt}` : item.filename}
                  aria-pressed={selected?.path === item.path}
                  className={`group rf-panel rounded-xl overflow-hidden text-left transition-all cursor-pointer ${
                    selected?.path === item.path
                      ? "ring-2 ring-[var(--rf-accent)]"
                      : "hover:border-[var(--rf-border-strong)]"
                  }`}
                >
                  <div className="aspect-square bg-[var(--rf-bg-input)] overflow-hidden relative flex items-center justify-center">
                    {item.kind === "video" && (
                      <span className="absolute bottom-1.5 left-1.5 z-10 flex items-center gap-1 rounded-md bg-black/60 px-1.5 py-0.5 text-[0.625rem] text-white">
                        <Play className="w-3 h-3" />
                        {item.duration ? `${item.duration.toFixed(1)} s` : t("Video")}
                      </span>
                    )}
                    {item.kind === "audio" ? (
                      <div className="flex flex-col items-center justify-center gap-1.5 text-[var(--rf-text-muted)] p-3">
                        <Music className="w-8 h-8 text-[var(--rf-accent)]" />
                        <span className="text-[0.625rem] font-medium">
                          {item.duration ? `${item.duration.toFixed(1)} s` : t("Audio")}
                        </span>
                        {item.prompt && <PromptQuote text={item.prompt} />}
                      </div>
                    ) : item.kind === "midi" ? (
                      <div className="flex flex-col items-center justify-center gap-1.5 text-[var(--rf-text-muted)] p-3">
                        <FileMusic className="w-8 h-8 text-[var(--rf-accent)]" />
                        <span className="text-[0.625rem] font-medium">
                          {item.duration ? `MIDI · ${item.duration.toFixed(1)} s` : "MIDI"}
                        </span>
                        {item.prompt && <PromptQuote text={item.prompt} />}
                      </div>
                    ) : item.kind === "3d" ? (
                      <Model3DCard item={item} />
                    ) : (
                      <img
                        src={mediaUrl(item.thumbnail_url || item.image_url)}
                        alt={item.filename}
                        loading="lazy"
                        onError={(e) => {
                          const fallback = mediaUrl(item.image_url);
                          if (e.currentTarget.src !== fallback) {
                            e.currentTarget.src = fallback;
                          }
                        }}
                        className="w-full h-full object-cover group-hover:scale-[1.03] transition-transform duration-200"
                      />
                    )}
                  </div>
                  <div className="p-2">
                    <div className="text-[0.6875rem] font-medium truncate">{item.filename}</div>
                    <div className="text-[0.625rem] text-[var(--rf-text-dim)] truncate">
                      {(toolResult(String(item.model ?? "")) &&
                        t(toolResult(String(item.model)))) ||
                        modelName(item.model) ||
                        `${item.width || "?"}×${item.height || "?"}`}
                    </div>
                  </div>
                </button>
              ))}
            </div>
          )}

          {!focused && pages > 1 && (
            <div className="flex items-center justify-center gap-3 mt-5 text-xs">
              <button
                disabled={page <= 1}
                onClick={() => loadGallery(page - 1)}
                className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
              >
                <ChevronLeft className="w-4 h-4" />
                <span>{t("Previous")}</span>
              </button>
              <span className="text-[var(--rf-text-muted)]">
                {page} / {pages}
              </span>
              <button
                disabled={page >= pages}
                onClick={() => loadGallery(page + 1)}
                className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
              >
                <span>{t("Next")}</span>
                <ChevronRight className="w-4 h-4" />
              </button>
            </div>
          )}
        </div>

        {/* Metadata Drawer */}
        {selected && (
          <aside className="rf-elevated w-80 lg:w-96 border-l p-4 overflow-y-auto shrink-0 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-xs font-semibold truncate">{selected.filename}</h2>
              <button
                type="button"
                onClick={() => setSelection({ item: selected, focused: !focused })}
                className="ml-auto p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
                aria-label={focused ? t("Back to the grid") : t("Open large (double-click)")}
                title={focused ? t("Back to the grid") : t("Open large (double-click)")}
              >
                {focused ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
              </button>
              <button
                onClick={() => setSelection(null)}
                aria-label={t("Close")}
                title={t("Close")}
                className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            {focused ? null : selected.kind === "video" ? (
              <video
                key={selected.path}
                src={mediaUrl(selected.image_url)}
                poster={selected.thumbnail_url ? mediaUrl(selected.thumbnail_url) : undefined}
                controls
                loop
                playsInline
                className="w-full max-h-64 object-contain rounded-lg bg-[var(--rf-bg-input)]"
              />
            ) : selected.kind === "audio" ? (
              <AudioPreview
                key={selected.path}
                url={selected.image_url}
                filename={selected.filename}
                bare
              />
            ) : selected.kind === "midi" ? (
              <MidiPlayer url={selected.image_url} filename={selected.filename} />
            ) : selected.kind === "3d" ? (
              <Model3DPreview
                key={selected.path}
                path={selected.path}
                url={selected.image_url}
                filename={selected.filename}
              />
            ) : (
              <img
                src={mediaUrl(selected.image_url)}
                alt={selected.filename}
                className="w-full max-h-64 object-contain rounded-lg bg-[var(--rf-bg-input)]"
              />
            )}
            <div className="grid grid-cols-2 gap-2 text-xs">
              {/* A MIDI file is a result to download or open in a DAW; nothing in
                  Create or the Editor takes MIDI as an input. */}
              {/* A tool's result was not made from a prompt: nothing to set up again. */}
              {selected.kind !== "midi" && !toolResult(String(selected.model ?? "")) && (
                <button
                  onClick={() => handleReplay(selected)}
                  className="rf-btn-primary py-2 px-2.5 flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>{t("Reuse setup")}</span>
                </button>
              )}
              {selected.kind !== "midi" && (
                <button
                  onClick={() => openInEditor(selected.path)}
                  className="rf-btn-secondary py-2 px-2.5 flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <PenTool className="w-3.5 h-3.5" />
                  <span>{t("Open in Editor")}</span>
                </button>
              )}
              <HandoffActions
                file={{ path: selected.path, url: selected.image_url, filename: selected.filename }}
                kind={selected.kind || "image"}
                buttonClassName="rf-btn-secondary py-2 px-2.5 flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-50"
              />
              <button
                type="button"
                onClick={() =>
                  void actions.save({
                    path: selected.path,
                    url: selected.image_url,
                    filename: selected.filename,
                  })
                }
                className={`rf-btn-secondary py-1.5 px-2.5 flex items-center justify-center gap-1.5 cursor-pointer ${
                  actions.canReveal ? "" : "col-span-2"
                }`}
              >
                <Download className="w-3.5 h-3.5" />
                <span>{t("Save a copy")}</span>
              </button>
              {actions.canReveal && (
                <button
                  type="button"
                  onClick={() =>
                    void actions.reveal({
                      path: selected.path,
                      url: selected.image_url,
                      filename: selected.filename,
                    })
                  }
                  className="rf-btn-secondary py-1.5 px-2.5 flex items-center justify-center gap-1.5 cursor-pointer"
                >
                  <FolderOpen className="w-3.5 h-3.5" />
                  <span>{t("Show in folder")}</span>
                </button>
              )}
              {(selected.kind === "video" || selected.kind === "audio") && (
                <ConvertSave
                  file={{
                    path: selected.path,
                    url: selected.image_url,
                    filename: selected.filename,
                  }}
                  actions={actions}
                  className="col-span-2 w-full"
                />
              )}
              <button
                onClick={() => handleDelete(selected)}
                className="col-span-2 rf-btn-secondary py-1.5 px-2.5 text-[var(--rf-danger)] flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>{t("Delete")}</span>
              </button>
            </div>

            {metaLoading && (
              <div
                className="rf-panel rounded-xl p-3 text-xs text-[var(--rf-text-dim)]"
                role="status"
              >
                {t("Reading settings...")}
              </div>
            )}
            {metaForSelection?.missing && (
              <div className="rf-panel rounded-xl p-3 text-xs space-y-2" role="status">
                <div>{t("This file is no longer in the library.")}</div>
                <button
                  onClick={() => {
                    setSelection(null);
                    void loadGallery(page);
                  }}
                  className="rf-btn-secondary px-2.5 py-1 cursor-pointer"
                >
                  {t("Close and refresh")}
                </button>
              </div>
            )}
            {detailMeta && (
              <div className="rf-panel rounded-xl p-3 text-xs space-y-2">
                {Boolean(detailMeta.Prompt) && (
                  <div>
                    <div className="flex items-center justify-between mb-0.5">
                      <span className="text-[0.6875rem] font-semibold text-[var(--rf-text-muted)]">
                        {t("Prompt")}
                      </span>
                      <button
                        onClick={() =>
                          void actions.copy(String(detailMeta.Prompt), "Copied prompt")
                        }
                        className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline inline-flex items-center gap-1 cursor-pointer"
                      >
                        <Copy className="w-3 h-3" />
                        <span>{t("Copy")}</span>
                      </button>
                    </div>
                    <div className="text-[0.6875rem] break-words whitespace-pre-wrap">
                      {String(detailMeta.Prompt)}
                    </div>
                  </div>
                )}
                {Boolean(detailMeta["Negative Prompt"]) && (
                  <div>
                    <div className="text-[0.6875rem] font-semibold text-[var(--rf-text-muted)]">
                      {t("Negative prompt")}
                    </div>
                    <div className="text-[0.6875rem] break-words whitespace-pre-wrap">
                      {String(detailMeta["Negative Prompt"])}
                    </div>
                  </div>
                )}
                <SettingsList meta={detailMeta} />
              </div>
            )}
          </aside>
        )}
      </div>

      {/* Slideshow Modal */}
      {slideshowOpen && items[slideshowIdx] && (
        <div
          onClick={() => setSlideshowOpen(false)}
          className="fixed inset-0 z-50 bg-black flex items-center justify-center p-4 cursor-pointer"
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="absolute top-4 right-4 flex items-center gap-2 bg-[var(--rf-bg-panel)]/90 border border-[var(--rf-border)] rounded-xl px-2.5 py-1.5 cursor-default"
          >
            <button
              type="button"
              onClick={() => setSlideshowPaused((p) => !p)}
              className="rf-btn-secondary px-2.5 py-1 text-xs flex items-center gap-1 cursor-pointer"
            >
              {slideshowPaused ? (
                <Play className="w-3.5 h-3.5" />
              ) : (
                <Pause className="w-3.5 h-3.5" />
              )}
              <span>{slideshowPaused ? t("Resume") : t("Pause")}</span>
            </button>
            <RfSelect
              size="sm"
              value={String(slideshowIntervalMs)}
              onChange={(val) => setSlideshowIntervalMs(Number(val) || 5000)}
              options={[
                { value: "3000", label: "3s" },
                { value: "5000", label: "5s" },
                { value: "10000", label: "10s" },
              ]}
              className="min-w-[4.25rem]"
            />
            <button
              type="button"
              onClick={() => setSlideshowOpen(false)}
              className="p-1 text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          {items[slideshowIdx].kind === "video" ? (
            <video
              key={items[slideshowIdx].path}
              src={mediaUrl(items[slideshowIdx].image_url)}
              autoPlay
              muted
              loop
              playsInline
              className="max-h-full max-w-full object-contain"
            />
          ) : items[slideshowIdx].kind === "audio" ? (
            <div onClick={(e) => e.stopPropagation()} className="w-full max-w-2xl cursor-default">
              <AudioPreview
                key={items[slideshowIdx].path}
                url={items[slideshowIdx].image_url}
                filename={items[slideshowIdx].filename}
                autoPlay
              />
            </div>
          ) : items[slideshowIdx].kind === "midi" ? (
            <div onClick={(e) => e.stopPropagation()} className="w-full max-w-md cursor-default">
              <MidiPlayer
                url={items[slideshowIdx].image_url}
                filename={items[slideshowIdx].filename}
              />
            </div>
          ) : items[slideshowIdx].kind === "3d" ? (
            <div onClick={(e) => e.stopPropagation()} className="w-full max-w-2xl cursor-default">
              <Model3DPreview
                key={items[slideshowIdx].path}
                path={items[slideshowIdx].path}
                url={items[slideshowIdx].image_url}
                filename={items[slideshowIdx].filename}
              />
            </div>
          ) : (
            <img
              src={mediaUrl(items[slideshowIdx].image_url)}
              alt={items[slideshowIdx].filename}
              className="max-h-full max-w-full object-contain"
            />
          )}
          <div className="absolute bottom-4 left-1/2 -translate-x-1/2 bg-black/70 text-white text-xs px-3 py-1 rounded-full">
            {slideshowIdx + 1} / {items.length} · Arrow keys / Space to{" "}
            {slideshowPaused ? "resume" : "pause"} / Click to exit
          </div>
        </div>
      )}
    </div>
  );
};

/** A sound's or model's prompt on its card: what it is, since they all share an icon. */
function PromptQuote({ text }: { text: string }) {
  return (
    <span className="text-[0.6875rem] leading-snug text-[var(--rf-text-muted)] text-center line-clamp-3 px-1 [overflow-wrap:anywhere]">
      “{text}”
    </span>
  );
}

/** A 3D result's card: its picture, rendered once by the 3D viewer when missing. */
function Model3DCard({ item }: { item: GalleryItem }) {
  const [poster, setPoster] = useState<string | null>(null);
  const [state, setState] = useState<"saved" | "making" | "none">("saved");
  const ext = item.filename.split(".").pop() || "3D";
  if (state === "saved" && item.thumbnail_url) {
    return (
      <span className="relative w-full h-full">
        <img
          src={mediaUrl(item.thumbnail_url)}
          alt={item.filename}
          loading="lazy"
          onError={() => {
            setState("making");
            void model3dPoster(item.path, item.image_url, item.filename).then((image) => {
              setPoster(image);
              setState(image ? "making" : "none");
            });
          }}
          className="w-full h-full object-cover"
        />
        <Model3DBadge ext={ext} />
      </span>
    );
  }
  if (poster) {
    return (
      <span className="relative w-full h-full">
        <img src={poster} alt={item.filename} className="w-full h-full object-cover" />
        <Model3DBadge ext={ext} />
      </span>
    );
  }
  return (
    <div className="flex flex-col items-center justify-center gap-1.5 text-[var(--rf-text-muted)] p-3">
      <Box
        className={`w-8 h-8 text-[var(--rf-accent)] ${state === "making" ? "animate-pulse" : ""}`}
      />
      <span className="text-[0.625rem] font-medium uppercase">{ext}</span>
      {item.prompt && <PromptQuote text={item.prompt} />}
    </div>
  );
}

function Model3DBadge({ ext }: { ext: string }) {
  return (
    <span className="absolute top-1.5 right-1.5 flex items-center gap-1 px-1.5 py-0.5 rounded bg-black/70 text-[0.5625rem] text-white uppercase">
      <Box className="w-3 h-3" />
      {ext}
    </span>
  );
}

/** The large viewer: the selected result fills the page, with full screen, and the
 * other results in a strip below to switch between them. */
function GalleryStage({
  item,
  items,
  onSelect,
  onClose,
}: {
  item: GalleryItem;
  items: GalleryItem[];
  onSelect: (item: GalleryItem) => void;
  onClose: () => void;
}) {
  const { t } = useI18n();
  const stageRef = useRef<HTMLDivElement | null>(null);
  const stripRef = useRef<HTMLDivElement | null>(null);
  const [fullscreen, setFullscreen] = useState(false);
  const index = items.findIndex((i) => i.path === item.path);

  useEffect(() => {
    const onChange = () => {
      const active = document.fullscreenElement === stageRef.current;
      setFullscreen(active);
      if (!active) void setWindowFullscreen(false);
    };
    document.addEventListener("fullscreenchange", onChange);
    return () => document.removeEventListener("fullscreenchange", onChange);
  }, []);

  // Keep the selected thumbnail in view in the strip.
  useEffect(() => {
    stripRef.current
      ?.querySelector(`[data-path="${CSS.escape(item.path)}"]`)
      ?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [item.path]);

  const toggleFullscreen = async () => {
    if (document.fullscreenElement) {
      await document.exitFullscreen();
      return;
    }
    // The desktop window fills the screen too, not only the page inside it.
    await setWindowFullscreen(true);
    await stageRef.current?.requestFullscreen().catch(() => setWindowFullscreen(false));
  };

  return (
    <div className="h-full flex flex-col gap-3">
      <div className="flex items-center gap-2 text-xs">
        <span className="font-semibold truncate">{item.filename}</span>
        <span className="text-[var(--rf-text-dim)] shrink-0">
          {index + 1} / {items.length}
        </span>
        <div className="ml-auto flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            disabled={index <= 0}
            onClick={() => onSelect(items[index - 1])}
            className="rf-btn-secondary p-1.5 disabled:opacity-40 cursor-pointer"
            aria-label={t("Previous")}
            title={t("Previous")}
          >
            <ChevronLeft className="w-4 h-4" />
          </button>
          <button
            type="button"
            disabled={index < 0 || index >= items.length - 1}
            onClick={() => onSelect(items[index + 1])}
            className="rf-btn-secondary p-1.5 disabled:opacity-40 cursor-pointer"
            aria-label={t("Next")}
            title={t("Next")}
          >
            <ChevronRight className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => void toggleFullscreen()}
            aria-label={t("Full screen")}
            title={t("Full screen")}
            className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1.5 cursor-pointer"
          >
            <Maximize className="w-3.5 h-3.5" />
            <span className="hidden xl:inline">{t("Full screen")}</span>
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label={t("Back to the grid")}
            title={t("Back to the grid")}
            className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1.5 cursor-pointer"
          >
            <Minimize2 className="w-3.5 h-3.5" />
            <span className="hidden xl:inline">{t("Back to the grid")}</span>
          </button>
        </div>
      </div>
      <div
        ref={stageRef}
        className={`relative flex-1 min-h-0 rounded-xl overflow-hidden flex items-center justify-center ${
          fullscreen ? "bg-black p-0" : "bg-[var(--rf-bg-input)]"
        }`}
      >
        {item.kind === "video" ? (
          <video
            key={item.path}
            src={mediaUrl(item.image_url)}
            controls
            autoPlay
            loop
            playsInline
            className="w-full h-full object-contain"
          />
        ) : item.kind === "audio" ? (
          <div className="w-full max-w-4xl p-6">
            <AudioPreview key={item.path} url={item.image_url} filename={item.filename} bare />
          </div>
        ) : item.kind === "midi" ? (
          <div className="w-full max-w-xl p-6">
            <MidiPlayer url={item.image_url} filename={item.filename} />
          </div>
        ) : item.kind === "3d" ? (
          <div className="w-full h-full">
            <Model3DPreview
              key={item.path}
              path={item.path}
              url={item.image_url}
              filename={item.filename}
              fill
            />
          </div>
        ) : (
          <img
            src={mediaUrl(item.image_url)}
            alt={item.filename}
            className="w-full h-full object-contain"
          />
        )}
        {fullscreen && (
          <button
            type="button"
            onClick={() => void document.exitFullscreen()}
            className="absolute top-3 right-3 rf-btn-secondary px-2.5 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
          >
            <Minimize className="w-3.5 h-3.5" />
            {t("Exit full screen")}
          </button>
        )}
      </div>
      <div ref={stripRef} className="flex gap-2 overflow-x-auto pb-1 shrink-0">
        {items.map((other) => (
          <button
            key={other.path}
            data-path={other.path}
            type="button"
            onClick={() => onSelect(other)}
            title={other.filename}
            aria-pressed={other.path === item.path}
            className={`shrink-0 w-20 h-20 rounded-lg overflow-hidden bg-[var(--rf-bg-input)] flex items-center justify-center cursor-pointer ${
              other.path === item.path
                ? "ring-2 ring-[var(--rf-accent)]"
                : "opacity-80 hover:opacity-100"
            }`}
          >
            {other.kind === "3d" ? (
              <Model3DCard item={other} />
            ) : other.kind === "audio" || other.kind === "midi" ? (
              <FileMusic className="w-6 h-6 text-[var(--rf-accent)]" />
            ) : (
              <img
                src={mediaUrl(other.thumbnail_url || other.image_url)}
                alt={other.filename}
                loading="lazy"
                className="w-full h-full object-cover"
              />
            )}
          </button>
        ))}
      </div>
    </div>
  );
}

/** In the desktop app, the window itself goes full screen with the page. */
async function setWindowFullscreen(on: boolean) {
  if (!isTauri()) return;
  try {
    const { getCurrentWindow } = await import("@tauri-apps/api/window");
    await getCurrentWindow().setFullscreen(on);
  } catch {
    // Without the permission the page still fills the window.
  }
}
