import React, { useEffect, useState } from "react";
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
  X,
} from "lucide-react";
import { apiFetch, getApiBaseUrl, mediaUrl, revealInFolder } from "@/api/client";
import type { GalleryItem } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

export const GalleryPage: React.FC = () => {
  const { t } = useI18n();
  const openInEditor = useAppStore((s) => s.openInEditor);
  const replayInCreate = useAppStore((s) => s.replayInCreate);
  const pushToast = useAppStore((s) => s.pushToast);

  const [items, setItems] = useState<GalleryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [pages, setPages] = useState(1);
  const [query, setQuery] = useState("");
  const [sort, setSort] = useState("newest");
  const [folder, setFolder] = useState("");
  const [folders, setFolders] = useState<Array<{ label: string; path: string }>>([]);
  const [loading, setLoading] = useState(false);

  const [selected, setSelected] = useState<GalleryItem | null>(null);
  const [detailMeta, setDetailMeta] = useState<Record<string, unknown> | null>(null);
  const [slideshowOpen, setSlideshowOpen] = useState(false);
  const [slideshowIdx, setSlideshowIdx] = useState(0);

  const loadFolders = async () => {
    try {
      const res = await apiFetch<{ folders: Array<{ label: string; path: string }> }>(
        "/api/v1/gallery/folders"
      );
      setFolders(res.folders);
    } catch {
      // ignore
    }
  };

  const loadGallery = async (targetPage = page) => {
    setLoading(true);
    try {
      const res = await apiFetch<{
        items: GalleryItem[];
        total: number;
        page: number;
        pages: number;
      }>(
        `/api/v1/gallery?q=${encodeURIComponent(query)}&folder=${encodeURIComponent(folder)}&sort=${encodeURIComponent(sort)}&page=${targetPage}&page_size=48`
      );
      setItems(res.items);
      setTotal(res.total);
      setPage(res.page);
      setPages(res.pages);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Failed to load Gallery.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadFolders();
    loadGallery(1);
  }, []);

  useEffect(() => {
    if (!selected) {
      setDetailMeta(null);
      return;
    }
    apiFetch<{ metadata: Record<string, unknown> }>(
      `/api/v1/gallery/item?path=${encodeURIComponent(selected.path)}`
    )
      .then((res) => setDetailMeta(res.metadata))
      .catch(() => setDetailMeta(null));
  }, [selected?.path]);

  useEffect(() => {
    if (!slideshowOpen || items.length === 0) return;
    const timer = window.setInterval(() => {
      setSlideshowIdx((i) => (i + 1) % items.length);
    }, 5000);
    return () => window.clearInterval(timer);
  }, [slideshowOpen, items.length]);

  const handleRefresh = async () => {
    setLoading(true);
    try {
      const res = await apiFetch<{ status: string }>("/api/v1/gallery/refresh", { method: "POST" });
      if (res.status) pushToast("info", res.status);
      await loadGallery(1);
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
      replayInCreate(res.setup);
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
      if (selected?.path === item.path) setSelected(null);
      await loadGallery(page);
      pushToast("success", `Deleted ${item.filename}`);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Delete failed.");
    }
  };

  return (
    <div className="flex-1 min-h-0 flex flex-col overflow-hidden">
      {/* Header Toolbar */}
      <div className="rf-elevated border-b px-4 py-3 flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div>
          <h1 className="text-base font-semibold">{t("Gallery")}</h1>
          <p className="text-xs text-[var(--rf-text-muted)]">
            {t("Browse your images and reuse their settings.")} ({total})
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
          <select
            value={folder}
            onChange={(e) => {
              setFolder(e.target.value);
              window.setTimeout(() => loadGallery(1), 0);
            }}
            className="rf-input px-2.5 py-1.5 text-xs"
          >
            <option value="">{t("All folders")}</option>
            {folders.map((f) => (
              <option key={f.path} value={f.path}>
                {f.label}
              </option>
            ))}
          </select>
          <select
            value={sort}
            onChange={(e) => {
              setSort(e.target.value);
              window.setTimeout(() => loadGallery(1), 0);
            }}
            className="rf-input px-2.5 py-1.5 text-xs"
          >
            <option value="newest">{t("Newest")}</option>
            <option value="oldest">{t("Oldest")}</option>
            <option value="name">{t("Filename")}</option>
          </select>
          <button
            onClick={handleRefresh}
            disabled={loading}
            className="rf-btn-secondary px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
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
              className="rf-btn-secondary px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
            >
              <Play className="w-3.5 h-3.5" />
              <span>{t("Slideshow")}</span>
            </button>
          )}
        </div>
      </div>

      {/* Main Content */}
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <div className="flex-1 overflow-y-auto p-4">
          {items.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-sm text-[var(--rf-text-dim)]">
              {loading ? t("Scanning library...") : t("No images found")}
            </div>
          ) : (
            <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-6 gap-3">
              {items.map((item) => (
                <button
                  key={item.path}
                  onClick={() => setSelected(item)}
                  className={`group rf-panel rounded-xl overflow-hidden text-left transition-all cursor-pointer ${
                    selected?.path === item.path
                      ? "ring-2 ring-[var(--rf-accent)]"
                      : "hover:border-[var(--rf-border-strong)]"
                  }`}
                >
                  <div className="aspect-square bg-[var(--rf-bg-input)] overflow-hidden">
                    <img
                      src={mediaUrl(item.thumbnail_url || item.image_url)}
                      alt={item.filename}
                      loading="lazy"
                      className="w-full h-full object-cover group-hover:scale-[1.03] transition-transform duration-200"
                    />
                  </div>
                  <div className="p-2">
                    <div className="text-[11px] font-medium truncate">{item.filename}</div>
                    <div className="text-[10px] text-[var(--rf-text-dim)] truncate">
                      {item.model || `${item.width || "?"}×${item.height || "?"}`}
                    </div>
                  </div>
                </button>
              ))}
            </div>
          )}

          {pages > 1 && (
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
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold truncate">{selected.filename}</h2>
              <button
                onClick={() => setSelected(null)}
                className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <img
              src={mediaUrl(selected.image_url)}
              alt={selected.filename}
              className="w-full max-h-64 object-contain rounded-lg bg-[var(--rf-bg-input)]"
            />
            <div className="grid grid-cols-2 gap-2 text-xs">
              <button
                onClick={() => handleReplay(selected)}
                className="rf-btn-primary py-2 px-2.5 flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>{t("Reuse setup")}</span>
              </button>
              <button
                onClick={() => openInEditor(selected.path)}
                className="rf-btn-secondary py-2 px-2.5 flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <PenTool className="w-3.5 h-3.5" />
                <span>{t("Open in Editor")}</span>
              </button>
              <button
                onClick={() => revealInFolder(selected.path)}
                className="rf-btn-secondary py-1.5 px-2.5 flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <FolderOpen className="w-3.5 h-3.5" />
                <span>{t("Reveal")}</span>
              </button>
              <button
                onClick={() => handleDelete(selected)}
                className="rf-btn-secondary py-1.5 px-2.5 text-[var(--rf-danger)] flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>{t("Delete")}</span>
              </button>
            </div>

            {detailMeta && (
              <div className="rf-panel rounded-xl p-3 text-xs space-y-2">
                {Boolean(detailMeta.Prompt) && (
                  <div>
                    <div className="text-[11px] font-semibold text-[var(--rf-text-muted)]">Prompt</div>
                    <div className="text-[11px] break-words whitespace-pre-wrap">
                      {String(detailMeta.Prompt)}
                    </div>
                  </div>
                )}
                {Boolean(detailMeta["Negative Prompt"]) && (
                  <div>
                    <div className="text-[11px] font-semibold text-[var(--rf-text-muted)]">
                      Negative Prompt
                    </div>
                    <div className="text-[11px] break-words whitespace-pre-wrap">
                      {String(detailMeta["Negative Prompt"])}
                    </div>
                  </div>
                )}
                <pre className="text-[10px] text-[var(--rf-text-dim)] whitespace-pre-wrap break-all">
                  {JSON.stringify(detailMeta.Settings || detailMeta, null, 2)}
                </pre>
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
          <img
            src={mediaUrl(items[slideshowIdx].image_url)}
            alt={items[slideshowIdx].filename}
            className="max-h-full max-w-full object-contain"
          />
          <div className="absolute bottom-4 left-1/2 -translate-x-1/2 bg-black/70 text-white text-xs px-3 py-1 rounded-full">
            {slideshowIdx + 1} / {items.length} · Click anywhere to exit
          </div>
        </div>
      )}
    </div>
  );
};
