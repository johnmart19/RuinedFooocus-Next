import { useEffect, useEffectEvent, useState } from "react";
import { CheckCircle2, Cpu, Download, ExternalLink, HardDrive, Play, X } from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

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
  model: string | null;
  /** What the workflow makes: "image" or "video". */
  kind?: string;
}

/** Create runs text-to-image, video, audio and 3D workflows it can fill inputs for. */
const CREATE_TASKS = [
  "Text to Image",
  "Text to Video",
  "Image to Video",
  "Video to Video",
  "Video Edit",
  "Lip Sync",
  "Frame Interpolation",
  "Text to Music",
  "Text to Speech",
  "Text to Audio",
  "Audio",
  "Image to 3D",
  "3D",
];
function opensInCreate(item: TaskItem) {
  return item.tasks.some((task) => CREATE_TASKS.includes(task));
}

interface TasksPayload {
  tasks: Array<{ name: string; count: number }>;
  items: TaskItem[];
  gpu_vram_bytes: number | null;
}

function gib(bytes: number | null | undefined) {
  if (bytes === null || bytes === undefined) return "…";
  return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
}

/** ComfyUI's templates of one media by task, with files, sizes, VRAM, options, download and use. */
export function TaskBrowser({ query, media }: { query: string; media?: string }) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const replayInCreate = useAppStore((s) => s.replayInCreate);
  const artworkTick = useAppStore((s) => s.artworkTick);
  const downloads = useAppStore((s) => s.downloads);
  // Each media opens on its own first task (most templates first), once the list arrives.
  const [task, setTask] = useState(media && media !== "images" ? "" : "Text to Image");
  const [data, setData] = useState<TasksPayload | null>(null);
  const [selected, setSelected] = useState<string | null>(null);
  const completed = Object.values(downloads).filter((d) => d.status === "completed").length;

  const load = useEffectEvent(async () => {
    try {
      const params = new URLSearchParams({ task, q: query, media: media || "" });
      const next = await apiFetch<TasksPayload>(`/api/v1/models/tasks?${params.toString()}`);
      setData(next);
      if (!task && next.tasks.length) setTask(next.tasks[0].name);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  });
  // Reload for a new task or search, when sizes arrive, and after a download.
  useEffect(() => {
    const timer = window.setTimeout(() => void load(), query ? 300 : 0);
    return () => window.clearTimeout(timer);
  }, [task, query, artworkTick, completed]);

  const gpu = data?.gpu_vram_bytes ?? null;
  const item = data?.items.find((row) => row.template === selected) || null;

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
          name: row.title,
        }),
      );
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Download failed to start."));
    }
  };

  const fits = (row: TaskItem) =>
    gpu === null || row.vram_bytes === null ? null : row.vram_bytes <= gpu * 0.95;

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap gap-1.5">
        {(data?.tasks || []).map((entry) => (
          <button
            key={entry.name}
            onClick={() => {
              setTask(entry.name);
              setSelected(null);
            }}
            className={`px-2.5 py-1 rounded text-xs cursor-pointer ${
              task === entry.name
                ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-semibold"
                : "rf-btn-secondary"
            }`}
          >
            {t(entry.name)} <span className="opacity-60">{entry.count}</span>
          </button>
        ))}
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 xl:grid-cols-5 gap-3">
        {(data?.items || []).map((row) => {
          const ok = fits(row);
          return (
            <button
              key={row.template}
              onClick={() => setSelected(row.template)}
              className={`rf-panel rounded-xl overflow-hidden flex flex-col text-left cursor-pointer border-2 ${
                selected === row.template ? "border-[var(--rf-accent)]" : "border-transparent"
              }`}
            >
              <div className="aspect-[4/3] bg-[var(--rf-bg-input)] overflow-hidden relative">
                {row.thumbnail_url && (
                  <img
                    src={mediaUrl(row.thumbnail_url)}
                    alt=""
                    loading="lazy"
                    className="w-full h-full object-cover"
                  />
                )}
                {row.family && (
                  <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-[0.625rem] text-white uppercase">
                    {row.family}
                  </span>
                )}
              </div>
              <div className="p-2.5 space-y-1 text-[0.6875rem]">
                <div className="text-xs font-medium line-clamp-2">{row.title}</div>
                <div className="flex items-center justify-between text-[var(--rf-text-dim)]">
                  <span className="flex items-center gap-1">
                    {row.installed ? (
                      <>
                        <CheckCircle2 className="w-3 h-3 text-[var(--rf-success,#22c55e)]" />
                        {t("Installed")}
                      </>
                    ) : (
                      <>
                        <HardDrive className="w-3 h-3" />
                        {gib(row.missing_bytes)}
                      </>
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
              </div>
            </button>
          );
        })}
      </div>

      {item && (
        <div className="fixed inset-y-0 right-0 w-full sm:w-[26.25rem] z-40 rf-elevated border-l border-[var(--rf-border)] p-4 overflow-y-auto space-y-3 text-xs shadow-2xl">
          <div className="flex items-start justify-between gap-2">
            <div>
              <h3 className="text-sm font-semibold">{item.title}</h3>
              <div className="text-[var(--rf-text-muted)]">{item.family}</div>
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
            <div className="rf-panel rounded-lg p-2.5 space-y-1">
              <div className="font-semibold">{t("Model options")}</div>
              <ul className="list-disc pl-4 text-[var(--rf-text-muted)]">
                {item.options.map((option) => (
                  <li key={option.name}>{option.label}</li>
                ))}
              </ul>
            </div>
          )}

          <div className="flex gap-2">
            {!item.installed && (
              <button
                onClick={() => void download(item)}
                className="rf-btn-primary flex-1 py-2 flex items-center justify-center gap-1.5 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                {t("Download")} ({gib(item.missing_bytes)})
              </button>
            )}
            {item.installed && item.model && opensInCreate(item) && (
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
        </div>
      )}
    </div>
  );
}
