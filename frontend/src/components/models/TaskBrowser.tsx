import { useEffect, useEffectEvent, useRef, useState } from "react";
import { Cpu, Music2, Pause, Download, ExternalLink, HardDrive, Play, X } from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { formatSize } from "@/lib/formatSize";
import { ModelPlaceholder } from "@/components/models/ModelPlaceholder";

interface TaskFile {
  name: string;
  folder: string;
  bytes: number | null;
  installed: boolean;
}

interface TaskItem {
  template: string;
  title: string;
  description: string;
  family: string;
  tasks: string[];
  page: string | null;
  files: TaskFile[];
  missing_bytes: number | null;
  installed: boolean;
  vram_bytes: number | null;
  options: Array<{ name: string; label: string; kind: string }>;
  thumbnail_url: string | null;
  audio_preview_url?: string | null;
  model: string | null;
  can_create?: boolean;
  /** Changes a given picture or video, so it runs on Edit or Process only. */
  edit_only?: boolean;
  editor_kind?: string | null;
  /** What the workflow makes: "image" or "video". */
  kind?: string;
}

const EDITOR_NAMES: Record<string, string> = {
  image: "Edit & Inpaint",
  video: "Process & Edit",
  audio: "Process & Clone",
  "3d": "Process & Texture",
};

interface TasksPayload {
  tasks: Array<{ name: string; count: number }>;
  items: TaskItem[];
  gpu_vram_bytes: number | null;
}

function gib(bytes: number | null | undefined) {
  if (bytes === null || bytes === undefined) return "…";
  return formatSize(bytes);
}

/** ComfyUI's templates of one media by task, with files, sizes, VRAM, options, download and use. */
export function TaskBrowser({
  query,
  media,
  refreshTick = 0,
  family = "",
  onClearFamily,
}: {
  query: string;
  media?: string;
  refreshTick?: number;
  /** Only this model family (a "Find a compatible model" link). */
  family?: string;
  onClearFamily?: () => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const replayInCreate = useAppStore((s) => s.replayInCreate);
  const artworkTick = useAppStore((s) => s.artworkTick);
  const downloads = useAppStore((s) => s.downloads);
  const [task, setTask] = useState("");
  const [data, setData] = useState<TasksPayload | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [selected, setSelected] = useState<string | null>(null);
  const [playingAudio, setPlayingAudio] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const detailsRef = useRef<HTMLElement>(null);
  const completed = Object.values(downloads).filter((d) => d.status === "completed").length;

  useEffect(() => {
    return () => {
      audioRef.current?.pause();
    };
  }, []);

  const toggleAudioPreview = (url: string) => {
    const resolved = mediaUrl(url);
    if (playingAudio === url) {
      audioRef.current?.pause();
      setPlayingAudio(null);
      return;
    }
    if (!audioRef.current) {
      audioRef.current = new Audio();
      audioRef.current.addEventListener("ended", () => setPlayingAudio(null));
    }
    audioRef.current.src = resolved;
    void audioRef.current.play().catch(() => setPlayingAudio(null));
    setPlayingAudio(url);
  };

  const load = useEffectEvent(async (signal: AbortSignal) => {
    setLoadError(null);
    try {
      const params = new URLSearchParams({ task, q: query, media: media || "" });
      const next = await apiFetch<TasksPayload>(`/api/v1/models/tasks?${params.toString()}`, {
        signal,
      });
      if (!signal.aborted) setData(next);
    } catch (error) {
      if (!signal.aborted) setLoadError(error instanceof Error ? error.message : t("Failed"));
    }
  });
  useEffect(() => {
    const request = new AbortController();
    const timer = window.setTimeout(() => void load(request.signal), query ? 300 : 0);
    return () => {
      window.clearTimeout(timer);
      request.abort();
    };
  }, [task, query, artworkTick, completed, refreshTick, retry]);

  const gpu = data?.gpu_vram_bytes ?? null;
  const rows = (data?.items || []).filter(
    (row) => !family || row.family.toLowerCase() === family.toLowerCase(),
  );
  const item = rows.find((row) => row.template === selected) || null;

  useEffect(() => {
    if (selected && !window.matchMedia("(min-width: 64rem)").matches) {
      detailsRef.current?.scrollIntoView({ block: "start" });
    }
  }, [selected]);

  const download = async (row: TaskItem) => {
    try {
      const res = await apiFetch<{ started?: string[] }>("/api/v1/models/tasks/download", {
        method: "POST",
        body: JSON.stringify({ template: row.template }),
      });
      pushToast(
        "info",
        t("Queued {count} download(s) for {name}", {
          count: res.started?.length ?? 0,
          name: t(row.title),
        }),
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Download failed to start."));
    }
  };

  const fits = (row: TaskItem) =>
    gpu === null || row.vram_bytes === null ? null : row.vram_bytes <= gpu * 0.95;

  return (
    <div className="flex min-w-0 flex-col-reverse lg:flex-row lg:items-start gap-4">
      <div className="min-w-0 flex-1 space-y-3">
        {family && (
          <div className="flex items-center gap-2 text-xs">
            <span className="px-2 py-1 rounded bg-[var(--rf-accent-soft)] text-[var(--rf-accent-text)]">
              {t("For {model}", { model: family })}
            </span>
            {onClearFamily && (
              <button
                type="button"
                onClick={onClearFamily}
                className="rf-btn-secondary px-2 py-1 cursor-pointer"
              >
                {t("For any model")}
              </button>
            )}
          </div>
        )}
        {(data?.tasks?.length ?? 0) > 1 && (
          <div className="flex flex-wrap gap-1.5">
            {[{ name: "", count: null }, ...(data?.tasks || [])].map((entry) => (
              <button
                key={entry.name}
                onClick={() => {
                  setTask(entry.name);
                  setSelected(null);
                }}
                className={`px-2.5 py-1 rounded text-xs cursor-pointer ${
                  task === entry.name
                    ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent-text)] font-semibold"
                    : "rf-btn-secondary"
                }`}
              >
                {entry.name ? t(entry.name) : t("All")}{" "}
                {entry.count != null && <span className="opacity-60">{entry.count}</span>}
              </button>
            ))}
          </div>
        )}

        {loadError ? (
          <div role="alert" className="rf-panel rounded-lg p-4 text-sm space-y-2">
            <p>{loadError}</p>
            <button
              type="button"
              className="rf-btn-secondary px-3 py-1.5"
              onClick={() => setRetry((n) => n + 1)}
            >
              {t("Retry")}
            </button>
          </div>
        ) : data === null ? (
          <p role="status" className="p-3 text-sm text-[var(--rf-text-muted)]">
            {t("Loading...")}
          </p>
        ) : rows.length === 0 ? (
          <p role="status" className="p-3 text-sm text-[var(--rf-text-muted)]">
            {t("No results")}
          </p>
        ) : null}

        <div className="grid grid-cols-[repeat(auto-fill,minmax(min(100%,10rem),1fr))] gap-3">
          {(loadError ? [] : rows).map((row) => {
            const ok = fits(row);
            return (
              // A panel that opens the details; its own button downloads, like Civitai's cards.
              <div
                key={row.template}
                role="button"
                tabIndex={0}
                onClick={() => setSelected(row.template)}
                onKeyDown={(event) => {
                  if (
                    event.target === event.currentTarget &&
                    (event.key === "Enter" || event.key === " ")
                  ) {
                    event.preventDefault();
                    setSelected(row.template);
                  }
                }}
                className={`rf-panel rounded-xl overflow-hidden flex flex-col text-left cursor-pointer border-2 ${
                  selected === row.template ? "border-[var(--rf-accent)]" : "border-transparent"
                }`}
              >
                <div className="w-full aspect-[4/3] bg-[var(--rf-bg-input)] overflow-hidden relative">
                  {row.audio_preview_url && !row.thumbnail_url ? (
                    <div className="absolute inset-0 flex flex-col items-center justify-center gap-2 text-[var(--rf-text-muted)]">
                      <Music2
                        aria-hidden
                        className="size-8 text-[var(--rf-accent-text)] opacity-80"
                      />
                      <span
                        role="button"
                        tabIndex={0}
                        onClick={(event) => {
                          event.stopPropagation();
                          toggleAudioPreview(row.audio_preview_url!);
                        }}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" || event.key === " ") {
                            event.preventDefault();
                            event.stopPropagation();
                            toggleAudioPreview(row.audio_preview_url!);
                          }
                        }}
                        className="rf-btn-secondary px-2.5 py-1 text-xs inline-flex items-center gap-1 cursor-pointer"
                      >
                        {playingAudio === row.audio_preview_url ? (
                          <Pause className="w-3 h-3" />
                        ) : (
                          <Play className="w-3 h-3" />
                        )}
                        {playingAudio === row.audio_preview_url
                          ? t("Pause sample")
                          : t("Play sample")}
                      </span>
                    </div>
                  ) : (
                    <ModelPlaceholder media={media ?? "images"} />
                  )}
                  {row.thumbnail_url && (
                    <img
                      src={mediaUrl(row.thumbnail_url)}
                      alt=""
                      loading="lazy"
                      onError={(event) => {
                        event.currentTarget.hidden = true;
                      }}
                      className="absolute inset-0 w-full h-full object-cover"
                    />
                  )}
                  {row.family && row.family.toLowerCase() !== "none" && (
                    <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-xs text-white uppercase">
                      {row.family}
                    </span>
                  )}
                </div>
                <div className="p-2.5 space-y-1 text-xs">
                  <div className="text-xs font-medium line-clamp-2">{t(row.title)}</div>
                  <div className="flex items-center justify-between text-[var(--rf-text-dim)]">
                    {/* Download size, or the size on disk once installed. */}
                    <span className="flex items-center gap-1">
                      <HardDrive className="w-3 h-3" />
                      {gib(
                        row.installed
                          ? row.files.reduce((sum, file) => sum + (file.bytes ?? 0), 0) || null
                          : row.missing_bytes,
                      )}
                    </span>
                    <span
                      className={`flex items-center gap-1 ${
                        ok === false ? "text-[var(--rf-warning,#f59e0b)]" : ""
                      }`}
                      title={t("Estimated VRAM")}
                    >
                      <Cpu className="w-3 h-3" />
                      {gib(row.vram_bytes)}
                    </span>
                  </div>
                  <button
                    type="button"
                    disabled={row.installed}
                    onClick={(event) => {
                      event.stopPropagation();
                      void download(row);
                    }}
                    className={`mt-1.5 w-full py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer ${
                      row.installed ? "rf-btn-secondary opacity-60" : "rf-btn-primary"
                    }`}
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>{row.installed ? t("Installed") : t("Download")}</span>
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {item && (
        <aside
          ref={detailsRef}
          className="rf-elevated rounded-xl border border-[var(--rf-border)] p-4 min-w-0 w-full lg:w-[21rem] lg:sticky lg:top-0 lg:max-h-[calc(100dvh-13rem)] overflow-y-auto space-y-3 text-xs"
        >
          <div className="flex items-start justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold">{t(item.title)}</h3>
              <div className="text-[var(--rf-text-muted)]">
                {[
                  item.family,
                  item.can_create && !item.edit_only ? t("Generate") : "",
                  item.editor_kind ? t(EDITOR_NAMES[item.editor_kind] ?? "Editor") : "",
                  !item.can_create && !item.editor_kind ? t("ComfyUI only") : "",
                ]
                  .filter(Boolean)
                  .join(" · ")}
              </div>
            </div>
            <button
              onClick={() => setSelected(null)}
              title={t("Close")}
              className="p-1 rounded rf-btn-secondary cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          {item.thumbnail_url && (
            <img src={mediaUrl(item.thumbnail_url)} alt="" className="w-full rounded-lg" />
          )}
          {item.audio_preview_url && (
            <audio
              controls
              preload="none"
              src={mediaUrl(item.audio_preview_url)}
              className="w-full h-9"
            />
          )}
          <p className="text-[var(--rf-text-muted)] whitespace-pre-wrap">{item.description}</p>
          <div className="flex flex-wrap gap-1">
            {item.tasks.map((name) => (
              <span key={name} className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)]">
                {t(name)}
              </span>
            ))}
          </div>

          <div className="rf-panel rounded-lg p-2.5 space-y-1">
            <div className="font-semibold">{t("Estimated VRAM")}</div>
            <div>
              {gib(item.vram_bytes)}
              {gpu !== null && ` / ${gib(gpu)}`}
              {fits(item) === true && ` · ${t("Fits in VRAM")}`}
              {fits(item) === false && ` · ${t("Uses system RAM, slower")}`}
            </div>
          </div>

          <div className="rf-panel rounded-lg p-2.5 space-y-1">
            <div className="font-semibold">{t("Files")}</div>
            {item.files.map((file) => (
              <div key={file.name} className="flex items-center justify-between gap-2">
                <span className="truncate" title={`${file.folder}/${file.name}`}>
                  {file.installed ? "✓ " : ""}
                  {file.name}
                </span>
                <span className="text-[var(--rf-text-dim)] shrink-0">{gib(file.bytes)}</span>
              </div>
            ))}
          </div>

          {item.options.length > 0 && (
            <details className="rf-panel rounded-lg p-2.5 space-y-1">
              <summary className="font-semibold cursor-pointer">
                {t("Model options")} ({item.options.length})
              </summary>
              <ul className="list-disc pl-4 text-[var(--rf-text-muted)]">
                {item.options.map((option) => (
                  <li key={option.name}>{option.label}</li>
                ))}
              </ul>
            </details>
          )}

          <div className="flex gap-2 sticky bottom-0 py-2 bg-[var(--rf-bg-elevated)]">
            {!item.installed && (
              <button
                onClick={() => void download(item)}
                className="rf-btn-primary flex-1 py-2 flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                {t("Download")} ({gib(item.missing_bytes)})
              </button>
            )}
            {item.installed && item.model && item.can_create && (
              <button
                onClick={() =>
                  replayInCreate({
                    base_model_name: item.model,
                    comfy_template: item.template,
                    from_browser: true,
                  })
                }
                className="rf-btn-primary flex-1 py-2 flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Play className="w-3.5 h-3.5" />
                {t("Use this model")}
              </button>
            )}
            {item.page && (
              <a
                href={item.page}
                target="_blank"
                rel="noreferrer"
                className="rf-btn-secondary px-3 py-2 flex items-center gap-1 cursor-pointer"
              >
                <ExternalLink className="w-3.5 h-3.5" />
                {t("Info")}
              </a>
            )}
          </div>
        </aside>
      )}
    </div>
  );
}
