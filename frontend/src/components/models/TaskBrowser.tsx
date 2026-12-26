import { useEffect, useEffectEvent, useRef, useState } from "react";
import { Check, ExternalLink, Pause, Play, X } from "lucide-react";
import { apiFetch, mediaUrl } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { familyLabel } from "@/lib/familyLabel";
import { formatSize } from "@/lib/formatSize";
import { taskName } from "@/lib/taskNames";
import { DetailsPanel, DetailsPart } from "@/components/models/DetailsPanel";
import { DownloadButton } from "@/components/models/DownloadButton";
import { FilterChips } from "@/components/models/FilterChips";
import { ListState } from "@/components/models/ListState";
import { FitBadge, MODEL_GRID, ModelCard } from "@/components/models/ModelCard";
import { useNeeds } from "@/components/models/useNeeds";
import { Badge } from "@/components/ui/Badge";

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
  /** The model to start with, where the card holds it. */
  suggested?: boolean;
  /** What a 3D model gives and needs, in plain words. */
  about?: string[];
  /** The same model in smaller files, asked for by its purpose. */
  small?: { purpose: string; missing_bytes: number; vram_bytes: number | null } | null;
}

/** A model as it is offered: ``purpose`` is set for its smaller files. */
type Row = TaskItem & { purpose: string };

const EDITOR_NAMES: Record<string, string> = {
  image: "Edit & Inpaint",
  video: "Edit",
  audio: "Edit",
  "3d": "Edit",
};

interface TasksPayload {
  tasks: Array<{ name: string; count: number }>;
  items: TaskItem[];
  gpu_vram_bytes: number | null;
}

const sizeText = (bytes: number | null | undefined) => formatSize(bytes) || "…";

/** What a template's files take on disk. */
const diskBytes = (row: TaskItem) =>
  row.files.reduce((sum, file) => sum + (file.bytes ?? 0), 0) || null;

/** ComfyUI names no family for its plain tools. */
const familyOf = (row: TaskItem) => (row.family.toLowerCase() === "none" ? "" : row.family);

/** ComfyUI's templates of one media by task, with files, sizes, VRAM, options, download and use. */
export function TaskBrowser({
  query,
  media,
  refreshTick = 0,
  family = "",
  open = "",
  onClearFamily,
}: {
  query: string;
  media?: string;
  refreshTick?: number;
  /** Only this model family (a "Find a compatible model" link). */
  family?: string;
  /** The workflow whose details to show at once ("Get this model" in the Editor). */
  open?: string;
  onClearFamily?: () => void;
}) {
  const { t } = useI18n();
  const needs = useNeeds();
  const pushToast = useAppStore((s) => s.pushToast);
  const replayInCreate = useAppStore((s) => s.replayInCreate);
  const artworkTick = useAppStore((s) => s.artworkTick);
  const [task, setTask] = useState("");
  const [fittingOnly, setFittingOnly] = useState(false);
  const [newOnly, setNewOnly] = useState(false);
  const [data, setData] = useState<TasksPayload | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [selected, setSelected] = useState<string | null>(open || null);
  const [playingAudio, setPlayingAudio] = useState<string | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const completed = useAppStore(
    (s) => Object.values(s.downloads).filter((d) => d.status === "completed").length,
  );

  useEffect(() => {
    return () => {
      audioRef.current?.pause();
      setPlayingAudio(null); // Shown again, the button offers Play.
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
  const holds = (bytes: number | null) =>
    gpu === null || bytes === null ? null : bytes <= gpu * 0.95;
  const listed = (data?.items || [])
    .filter((row) => !family || row.family.toLowerCase() === family.toLowerCase())
    // A card that does not hold the full files is offered the smaller ones.
    .map((row) =>
      !row.installed && row.small && holds(row.vram_bytes) === false
        ? { ...row, ...row.small, installed: row.small.missing_bytes === 0 }
        : { ...row, purpose: "" },
    );
  const rows = listed.filter(
    (row) => (!fittingOnly || holds(row.vram_bytes) === true) && (!newOnly || !row.installed),
  );
  const item = rows.find((row) => row.template === selected) || null;

  const download = async (row: Row) => {
    const { purpose, template } = row;
    try {
      const res = await apiFetch<{ started?: string[] }>(
        `/api/v1/models/${purpose ? "starters" : "tasks"}/download`,
        {
          method: "POST",
          body: JSON.stringify(purpose ? { purpose, small: true } : { template }),
        },
      );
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

  const use = (row: TaskItem) =>
    replayInCreate({
      base_model_name: row.model,
      comfy_template: row.template,
      from_browser: true,
    });
  // The workflow names the full files: a smaller version is picked on the page itself.
  const canUse = (row: Row) =>
    Boolean(row.installed && !row.purpose && row.model && row.can_create);
  const aboutOf = (row: Row) =>
    row.about?.length ? row.about.map((text) => t(text)).join(" ") : row.description;
  const missingFiles = (row: Row) =>
    row.files.filter((file) => !file.installed).map((file) => file.name);

  return (
    <div className="flex min-w-0 flex-col-reverse gap-4 lg:flex-row lg:items-start">
      <div className="min-w-0 flex-1 space-y-4">
        {family && (
          <div className="flex items-center gap-2 text-xs">
            <Badge tone="accent">{t("For {model}", { model: familyLabel(family) })}</Badge>
            {onClearFamily && (
              <button
                type="button"
                onClick={onClearFamily}
                className="rf-btn-secondary flex min-h-8 cursor-pointer items-center gap-1 px-2.5"
              >
                <X className="h-3.5 w-3.5" />
                {t("For any model")}
              </button>
            )}
          </div>
        )}
        {(data?.tasks?.length ?? 0) > 1 && (
          <FilterChips
            label={t("Task")}
            value={task}
            limit={9}
            onChange={(name) => {
              setTask(name);
              setSelected(null);
            }}
            chips={[
              { value: "", label: t("All") },
              ...(data?.tasks || []).map((entry) => ({
                value: entry.name,
                label: t(taskName(entry.name)),
                count: entry.count,
              })),
            ]}
          />
        )}

        {listed.length > 0 && (
          <div className="flex flex-wrap items-center gap-x-4 text-xs">
            {gpu !== null && (
              <label className={CHECK}>
                <input
                  type="checkbox"
                  checked={fittingOnly}
                  onChange={(event) => setFittingOnly(event.target.checked)}
                />
                <span>{t("Fits on the GPU")}</span>
              </label>
            )}
            <label className={CHECK}>
              <input
                type="checkbox"
                checked={newOnly}
                onChange={(event) => setNewOnly(event.target.checked)}
              />
              <span>{t("Not installed")}</span>
            </label>
          </div>
        )}

        {loadError || rows.length === 0 ? (
          <ListState
            loading={data === null && !loadError}
            error={loadError}
            onRetry={() => setRetry((n) => n + 1)}
          >
            {listed.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setFittingOnly(false);
                  setNewOnly(false);
                }}
                className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-xs"
              >
                {t("Show everything")}
              </button>
            )}
          </ListState>
        ) : (
          <div className={MODEL_GRID}>
            {rows.map((row) => (
              <ModelCard
                key={row.template}
                media={media ?? "images"}
                preview={row.thumbnail_url}
                label={familyOf(row)}
                title={t(row.title)}
                description={aboutOf(row)}
                // The download, or the size on disk once installed.
                facts={needs(row.installed ? diskBytes(row) : row.missing_bytes, row.vram_bytes)}
                badges={
                  <>
                    {row.installed && (
                      <Badge tone="success">
                        <Check aria-hidden className="h-3 w-3" />
                        {t("Installed")}
                      </Badge>
                    )}
                    {row.suggested && !row.installed && holds(row.vram_bytes) && (
                      <Badge tone="accent">{t("Suggested")}</Badge>
                    )}
                    {row.purpose && <Badge>{t("Small")}</Badge>}
                    <FitBadge fits={holds(row.vram_bytes)} />
                  </>
                }
                selected={selected === row.template}
                onOpen={() => setSelected(row.template)}
                overlay={
                  row.audio_preview_url &&
                  !row.thumbnail_url && (
                    <button
                      type="button"
                      onClick={() => toggleAudioPreview(row.audio_preview_url!)}
                      className="rf-btn-secondary flex min-h-8 cursor-pointer items-center gap-1.5 px-2.5 text-xs"
                    >
                      {playingAudio === row.audio_preview_url ? (
                        <Pause className="h-3.5 w-3.5" />
                      ) : (
                        <Play className="h-3.5 w-3.5" />
                      )}
                      {playingAudio === row.audio_preview_url
                        ? t("Pause sample")
                        : t("Play sample")}
                    </button>
                  )
                }
              >
                {canUse(row) ? (
                  <button type="button" onClick={() => use(row)} className={CARD_BUTTON}>
                    <Play className="h-3.5 w-3.5" />
                    <span>{t("Use this model")}</span>
                  </button>
                ) : (
                  !row.installed && (
                    <DownloadButton
                      files={missingFiles(row)}
                      onDownload={() => void download(row)}
                    />
                  )
                )}
              </ModelCard>
            ))}
          </div>
        )}
      </div>

      {item && (
        <DetailsPanel
          id={item.template}
          title={t(item.title)}
          subtitle={[
            familyOf(item),
            item.can_create && !item.edit_only ? t("Generate") : "",
            item.editor_kind ? t(EDITOR_NAMES[item.editor_kind] ?? "Editor") : "",
            !item.can_create && !item.editor_kind ? t("ComfyUI only") : "",
          ]
            .filter(Boolean)
            .join(" · ")}
          onClose={() => setSelected(null)}
          footer={
            (!item.installed || canUse(item) || item.page) && (
              <>
                {!item.installed && (
                  <DownloadButton
                    main
                    files={missingFiles(item)}
                    onDownload={() => void download(item)}
                  >
                    {t("Download")} ({sizeText(item.missing_bytes)})
                  </DownloadButton>
                )}
                {canUse(item) && (
                  <button
                    type="button"
                    onClick={() => use(item)}
                    className="rf-btn-primary flex min-h-10 flex-1 cursor-pointer items-center justify-center gap-1.5 text-sm"
                  >
                    <Play className="h-4 w-4" />
                    {t("Use this model")}
                  </button>
                )}
                {item.page && (
                  <a
                    href={item.page}
                    target="_blank"
                    rel="noreferrer"
                    className="rf-btn-secondary flex min-h-10 cursor-pointer items-center gap-1.5 px-3"
                  >
                    <ExternalLink className="h-3.5 w-3.5" />
                    {t("Info")}
                  </a>
                )}
              </>
            )
          }
        >
          {item.thumbnail_url && (
            <img
              key={item.thumbnail_url}
              src={mediaUrl(item.thumbnail_url)}
              alt=""
              onError={(event) => {
                event.currentTarget.hidden = true;
              }}
              className="w-full rounded-lg"
            />
          )}
          {item.audio_preview_url && (
            <audio
              controls
              preload="none"
              src={mediaUrl(item.audio_preview_url)}
              className="h-9 w-full"
            />
          )}
          <p className="text-sm whitespace-pre-wrap text-[var(--rf-text-muted)]">{aboutOf(item)}</p>
          <div className="flex flex-wrap gap-1">
            {item.tasks.map((name) => (
              <Badge key={name}>{t(taskName(name))}</Badge>
            ))}
          </div>

          <DetailsPart title={t("Estimated VRAM")}>
            <div className="flex flex-wrap items-center gap-2 tabular-nums">
              <span>
                {sizeText(item.vram_bytes)}
                {gpu !== null && ` / ${sizeText(gpu)}`}
              </span>
              <FitBadge fits={holds(item.vram_bytes)} />
            </div>
          </DetailsPart>

          <DetailsPart title={t("Files")}>
            {item.purpose && (
              <p className="rf-hint">
                {t(
                  "Smaller files stand in for the largest ones, so that it fits your graphics card.",
                )}
              </p>
            )}
            <ul className="space-y-1">
              {item.files.map((file) => (
                <li key={file.name} className="flex items-start justify-between gap-2">
                  <span
                    className="min-w-0 [overflow-wrap:anywhere]"
                    title={`${file.folder}/${file.name}`}
                  >
                    {file.installed && (
                      <Check
                        aria-label={t("Installed")}
                        className="mr-1 inline h-3.5 w-3.5 text-[var(--rf-success)]"
                      />
                    )}
                    {file.name}
                  </span>
                  <span className="shrink-0 text-[var(--rf-text-dim)] tabular-nums">
                    {sizeText(file.bytes)}
                  </span>
                </li>
              ))}
            </ul>
          </DetailsPart>

          {item.options.length > 0 && (
            <details>
              <summary className="rf-label cursor-pointer">
                {t("Model options")} ({item.options.length})
              </summary>
              <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-[var(--rf-text-muted)]">
                {item.options.map((option) => (
                  <li key={option.name}>{option.label}</li>
                ))}
              </ul>
            </details>
          )}
        </DetailsPanel>
      )}
    </div>
  );
}

const CHECK = "flex min-h-8 cursor-pointer items-center gap-1.5 select-none";
const CARD_BUTTON =
  "rf-btn-secondary flex min-h-8 w-full cursor-pointer items-center justify-center gap-1.5 px-2 text-xs";
