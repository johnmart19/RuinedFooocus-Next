import React, { useEffect, useEffectEvent, useLayoutEffect, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  CircleAlert,
  CircleCheck,
  Images,
  Loader2,
  Play,
  RefreshCw,
  Search,
  SearchX,
} from "lucide-react";
import { apiFetch } from "@/api/client";
import type { AppTab, GalleryItem } from "@/api/types";
import { GalleryDetails } from "@/components/gallery/GalleryDetails";
import { GalleryStage } from "@/components/gallery/GalleryStage";
import { GalleryTile } from "@/components/gallery/GalleryTile";
import { byDay } from "@/components/gallery/itemText";
import { SelectionBar } from "@/components/gallery/SelectionBar";
import { Slideshow } from "@/components/gallery/Slideshow";
import { RfSelect } from "@/components/RfSelect";
import { EmptyState } from "@/components/ui/EmptyState";
import { PageHeader } from "@/components/ui/PageHeader";
import { useI18n } from "@/i18n/useI18n";
import { onSegmentedKeyDown } from "@/lib/segmented";
import { ask, confirmAction, useQuestion } from "@/lib/ask";
import {
  pick,
  picksOnPage,
  selectionOnPage,
  type GallerySelection,
  type Picks,
} from "@/lib/gallerySelection";
import { latestOnly } from "@/lib/latest";
import { failedName } from "@/lib/resultActions";
import { useResultActions } from "@/hooks/useResultActions";
import { useAppStore } from "@/stores/useAppStore";
import { useGalleryStore } from "@/stores/useGalleryStore";

const KINDS = [
  ["", "All"],
  ["image", "Images"],
  ["video", "Videos"],
  ["3d", "3D"],
  ["audio", "Music & audio"],
] as const;

// What an empty Library says for each media filter.
const EMPTY_BY_KIND: Record<string, string> = {
  image: "No images yet.",
  video: "No videos yet.",
  audio: "No sounds yet.",
  "3d": "No 3D models yet.",
};

/** Where each kind is made, and what the button that leads there says. */
const MAKE: Record<string, { tab: AppTab; label: string }> = {
  image: { tab: "images", label: "Make an image from a prompt" },
  video: { tab: "video", label: "Make a video" },
  audio: { tab: "audio", label: "Make music, sound or speech" },
  "3d": { tab: "3d", label: "Make a 3D model" },
};

export const GalleryPage: React.FC = () => {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const replayInCreate = useAppStore((s) => s.replayInCreate);
  const finishedJobs = useAppStore((s) => s.finishedJobs);
  const shownJobs = useRef(finishedJobs);
  const pushToast = useAppStore((s) => s.pushToast);
  const setTab = useAppStore((s) => s.setTab);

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
  const [loadError, setLoadError] = useState("");

  const [selection, setSelection] = useState<GallerySelection>(
    saved.selected ? { item: saved.selected, focused: false } : null,
  );
  const selected = selection?.item ?? null;
  const focused = selection?.focused ?? false;
  // Several files for one action; null while none are being selected.
  const [picks, setPicks] = useState<Picks | null>(null);
  const [picksBusy, setPicksBusy] = useState(false);
  const pickAnchor = useRef<string | null>(null);
  const selectButton = useRef<HTMLButtonElement>(null);
  const picksBar = useRef<HTMLDivElement>(null);
  const actions = useResultActions();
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
      setLoadError("");
      setSelection((current) => selectionOnPage(current, res.items));
      setPicks((current) => picksOnPage(current, res.items));
      if (!res.items.length) setSlideshowOpen(false);
      setSlideshowIdx((i) => (i < res.items.length ? i : 0));
      setTotal(res.total);
      setPage(res.page);
      setPages(res.pages);
      if (res.outputs_root) setOutputsRoot(res.outputs_root);
    } catch (err) {
      if (!listRequests.isCurrent(request)) return;
      const message = err instanceof Error ? err.message : t("Failed to load Gallery.");
      setLoadError(message);
      pushToast("error", message);
    } finally {
      if (listRequests.isCurrent(request)) setLoading(false);
    }
  };

  // Loaders read the current filters, so the Effects call them as Effect Events.
  const loadOnOpen = useEffectEvent(() => {
    shownJobs.current = finishedJobs; // Read now: no second time for those done meanwhile.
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
    if (shownJobs.current !== finishedJobs) {
      shownJobs.current = finishedJobs;
      // oxlint-disable-next-line react/set-state-in-effect -- loadGallery raises its loading flag before fetching
      onJobFinished();
    }
  }, [finishedJobs]);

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

  const startPicking = () => {
    setSelection(null);
    pickAnchor.current = null;
    setPicks(new Set());
  };
  const stopPicking = () => {
    // The bar goes away with the focus in it.
    if (picksBar.current?.contains(document.activeElement)) selectButton.current?.focus();
    setPicks(null);
  };
  const onPickKey = useEffectEvent((e: KeyboardEvent) => {
    if (!picks || picksBusy || useQuestion.getState().open) return;
    if (e.key === "Escape") {
      e.preventDefault();
      stopPicking();
    } else if (e.key.toLowerCase() === "a" && (e.ctrlKey || e.metaKey) && !e.altKey) {
      e.preventDefault();
      setPicks(new Set(items.map((item) => item.path)));
    }
  });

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
        } else if (e.key === "Escape") {
          e.preventDefault();
          setSlideshowOpen(false);
        }
      } else if (selected) {
        const idx = items.findIndex((i) => i.path === selected.path);
        if (e.key === "ArrowRight" && idx >= 0 && idx + 1 < items.length) {
          setSelection({ item: items[idx + 1], focused });
        } else if (e.key === "ArrowLeft" && idx > 0) {
          setSelection({ item: items[idx - 1], focused });
        } else if (e.key === "Escape" && !document.fullscreenElement) {
          e.preventDefault();
          setSelection(focused ? { item: selected, focused: false } : null);
        }
      } else onPickKey(e);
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
      pushToast("error", err instanceof Error ? err.message : t("Refresh failed."));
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
      pushToast("error", err instanceof Error ? err.message : t("No replayable setup found."));
    }
  };

  // For good only where the question said so: a drive without a Recycle Bin.
  const deleteItem = (item: GalleryItem) =>
    apiFetch(
      `/api/v1/gallery/item?path=${encodeURIComponent(item.path)}&permanent=${!item.recycles}`,
      { method: "DELETE" },
    );
  const handleDelete = async (item: GalleryItem) => {
    const question = item.recycles
      ? t("{name} goes to the Recycle Bin, where you can restore it.", { name: item.filename })
      : t("Delete {name}? This cannot be undone.", { name: item.filename });
    if (!(await confirmAction(t("Delete file"), question, t("Delete")))) return;
    try {
      await deleteItem(item);
      setSelection((current) => (current?.item.path === item.path ? null : current));
      await reloadCurrentPage();
      pushToast("success", t("Deleted {name}", { name: item.filename }));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Delete failed."));
    }
  };

  const picked = items.filter((item) => picks?.has(item.path));
  const savePicked = async () => {
    setPicksBusy(true);
    const files = picked.map(({ path, image_url: url, filename }) => ({ path, url, filename }));
    await (files.length === 1 ? actions.save(files[0]) : actions.saveMany(files));
    setPicksBusy(false);
  };
  const deletePicked = async () => {
    const files = picked;
    const answer = await ask({
      title: t("Delete the selected files?"),
      items: files.map((item) => ({ name: item.filename })),
      text: files.every((item) => item.recycles)
        ? t("Files: {count}. They go to the Recycle Bin, where you can restore them.", {
            count: files.length,
          })
        : t("Files: {count}. This cannot be undone.", { count: files.length }),
      actions: [{ value: "yes", label: t("Delete"), tone: "danger" }],
    });
    if (answer !== "yes") return;
    setPicksBusy(true);
    const failed: Array<{ name: string; reason: string }> = [];
    for (const item of files) {
      try {
        await deleteItem(item);
      } catch (err) {
        failed.push({
          name: item.filename,
          reason: err instanceof Error ? err.message : t("Delete failed."),
        });
      }
    }
    await reloadCurrentPage();
    setPicksBusy(false);
    const deleted = files.length - failed.length;
    if (deleted) pushToast("success", t("Deleted files: {count}", { count: deleted }));
    if (failed.length) {
      const { reason } = failed[0];
      pushToast(
        "error",
        t("Could not delete {name}: {reason}", { name: failedName(failed), reason }),
      );
    } else {
      setPicks(null);
    }
    // The Delete button was off meanwhile and lost the focus.
    selectButton.current?.focus();
  };

  // A new page starts at its top.
  const openPage = async (target: number) => {
    await loadGallery(target);
    gridRef.current?.scrollTo({ top: 0 });
  };
  const showEverything = () => {
    setQuery("");
    setKind("");
    setFolder("");
    void loadGallery(1, { q: "", kind: "", folder: "" });
  };

  // By name, neighbours were not made on the same day.
  const make = MAKE[kind] ?? MAKE.image;
  const groups = sort === "name" ? [{ label: "", items }] : byDay(items, locale);

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
      <PageHeader
        title={t("Gallery")}
        count={total}
        actions={
          <>
            {(items.length > 0 || picks) && (
              <button
                ref={selectButton}
                type="button"
                // Not disabled: it takes the focus back once the files are deleted.
                aria-disabled={picksBusy}
                onClick={picksBusy ? undefined : picks ? stopPicking : startPicking}
                className="rf-btn-ghost flex min-h-8 cursor-pointer items-center gap-1.5 px-3 text-xs"
              >
                <CircleCheck className="h-3.5 w-3.5" />
                <span>{picks ? t("Done") : t("Select")}</span>
              </button>
            )}
            {items.length > 0 && !picks && (
              <button
                type="button"
                onClick={() => {
                  setSlideshowIdx(0);
                  setSlideshowPaused(false);
                  setSlideshowOpen(true);
                }}
                className="rf-btn-secondary flex min-h-8 cursor-pointer items-center gap-1.5 px-3 text-xs"
              >
                <Play className="h-3.5 w-3.5" />
                <span>{t("Slideshow")}</span>
              </button>
            )}
            <button
              type="button"
              onClick={handleRefresh}
              disabled={loading}
              aria-label={t("Refresh")}
              title={t("Refresh")}
              className="rf-btn-ghost grid h-8 w-8 cursor-pointer place-items-center"
            >
              <RefreshCw className={`h-4 w-4 ${loading ? "animate-spin" : ""}`} />
            </button>
          </>
        }
      >
        <div
          role="tablist"
          aria-label={t("Media")}
          onKeyDown={onSegmentedKeyDown}
          className="rf-segmented"
        >
          {KINDS.map(([value, label]) => (
            <button
              key={value || "all"}
              type="button"
              role="tab"
              aria-selected={kind === value}
              tabIndex={kind === value ? 0 : -1}
              data-active={kind === value}
              onClick={() => {
                setKind(value);
                loadGallery(1, { kind: value });
              }}
              className="rf-segmented-btn"
            >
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
            onKeyDown={(e) => e.key === "Enter" && loadGallery(1)}
            aria-label={t("Search prompts, models...")}
            placeholder={t("Search prompts, models...")}
            className="rf-input min-h-8 w-full py-1.5 pr-2 pl-8 text-xs"
          />
        </div>
        <div className="ml-auto flex flex-wrap items-center gap-2">
          {/* One folder is no choice. */}
          {(folders.length > 1 || folder) && (
            <RfSelect
              size="sm"
              ariaLabel={t("Folders")}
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
          )}
          <RfSelect
            size="sm"
            ariaLabel={t("Sort by")}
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
        </div>
      </PageHeader>

      {picks && (
        <SelectionBar
          box={picksBar}
          count={picked.length}
          busy={picksBusy}
          onSave={() => void savePicked()}
          onDelete={() => void deletePicked()}
          onClear={() => {
            setPicks(new Set());
            pickAnchor.current = null;
            // This button is off now, and a button that is off takes no keys.
            selectButton.current?.focus();
          }}
        />
      )}

      <div className="relative flex min-h-0 flex-1 overflow-hidden">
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
            loading ? (
              <p
                role="status"
                className="flex items-center justify-center gap-2 py-16 text-sm text-[var(--rf-text-muted)]"
              >
                <Loader2 className="h-4 w-4 animate-spin" />
                {t("Scanning library...")}
              </p>
            ) : loadError ? (
              <EmptyState
                icon={CircleAlert}
                title={t("Failed to load Gallery.")}
                description={loadError}
              >
                <button
                  type="button"
                  onClick={() => void reloadCurrentPage()}
                  className="rf-btn-primary min-h-10 cursor-pointer px-4 text-sm"
                >
                  {t("Try again")}
                </button>
              </EmptyState>
            ) : query.trim() ? (
              // An empty search is undone by clearing it, not by rescanning disk.
              <EmptyState icon={SearchX} title={t("Nothing matches this search.")}>
                <button
                  type="button"
                  onClick={() => setQuery("")}
                  className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-xs"
                >
                  {t("Clear search")}
                </button>
                {(kind || folder) && (
                  <button
                    type="button"
                    onClick={showEverything}
                    className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-xs"
                  >
                    {t("Show everything")}
                  </button>
                )}
              </EmptyState>
            ) : (
              <EmptyState
                icon={Images}
                title={t(EMPTY_BY_KIND[kind] || "Nothing in the library yet.")}
                description={t("What you make is kept here, with the settings it was made with.")}
              >
                <button
                  type="button"
                  onClick={() => setTab(make.tab)}
                  className="rf-btn-primary min-h-8 cursor-pointer px-3 text-xs"
                >
                  {t(make.label)}
                </button>
                {(kind || folder) && (
                  <button
                    type="button"
                    onClick={showEverything}
                    className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-xs"
                  >
                    {t("Show everything")}
                  </button>
                )}
                <button
                  type="button"
                  onClick={handleRefresh}
                  className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-xs"
                >
                  {t("Rescan outputs folder")}
                </button>
              </EmptyState>
            )
          ) : (
            <div className="space-y-6">
              {groups.map((group, index) => (
                <section key={`${group.label}-${index}`} className="space-y-2.5">
                  {group.label && <h2 className="rf-heading">{group.label}</h2>}
                  <div className="grid grid-cols-[repeat(auto-fill,minmax(10rem,1fr))] gap-3">
                    {group.items.map((item) => (
                      <GalleryTile
                        key={item.path}
                        item={item}
                        selected={selected?.path === item.path}
                        picked={picks?.has(item.path)}
                        onSelect={(range) => {
                          if (!picks) return setSelection({ item, focused: false });
                          if (picksBusy) return;
                          setPicks(
                            pick(picks, items, item.path, range ? pickAnchor.current : null),
                          );
                          pickAnchor.current = item.path;
                        }}
                        onOpen={() => setSelection({ item, focused: true })}
                      />
                    ))}
                  </div>
                </section>
              ))}
            </div>
          )}

          {!focused && items.length > 0 && (
            <footer className="mt-6 space-y-3">
              {pages > 1 && (
                <nav
                  aria-label={t("Pages")}
                  className="flex items-center justify-center gap-3 text-xs"
                >
                  <button
                    type="button"
                    disabled={page <= 1}
                    onClick={() => void openPage(page - 1)}
                    className="rf-btn-secondary flex min-h-8 cursor-pointer items-center gap-1 px-2.5"
                  >
                    <ChevronLeft className="h-4 w-4" />
                    <span>{t("Previous")}</span>
                  </button>
                  <span className="text-[var(--rf-text-muted)] tabular-nums">
                    {page} / {pages}
                  </span>
                  <button
                    type="button"
                    disabled={page >= pages}
                    onClick={() => void openPage(page + 1)}
                    className="rf-btn-secondary flex min-h-8 cursor-pointer items-center gap-1 px-2.5"
                  >
                    <span>{t("Next")}</span>
                    <ChevronRight className="h-4 w-4" />
                  </button>
                </nav>
              )}
              {outputsRoot && (
                <p className="rf-hint text-center [overflow-wrap:anywhere]">
                  {t("Output folder")}: {outputsRoot}
                </p>
              )}
            </footer>
          )}
        </div>

        {selected && (
          <GalleryDetails
            item={selected}
            meta={detailMeta}
            loading={metaLoading}
            missing={Boolean(metaForSelection?.missing)}
            focused={focused}
            onToggleFocus={() => setSelection({ item: selected, focused: !focused })}
            onClose={() => setSelection(null)}
            onReplay={() => void handleReplay(selected)}
            onDelete={() => void handleDelete(selected)}
            onGone={() => {
              setSelection(null);
              void loadGallery(page);
            }}
          />
        )}
      </div>

      {slideshowOpen && items[slideshowIdx] && (
        <Slideshow
          items={items}
          index={slideshowIdx}
          paused={slideshowPaused}
          intervalMs={slideshowIntervalMs}
          onStep={(by) => setSlideshowIdx((i) => (i + by + items.length) % items.length)}
          onPause={() => setSlideshowPaused((p) => !p)}
          onInterval={setSlideshowIntervalMs}
          onClose={() => setSlideshowOpen(false)}
        />
      )}
    </div>
  );
};
