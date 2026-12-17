import { useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { sourceRoleFor } from "@/lib/mediaSourceRole";
import { TimedResult, type TimedDetails } from "@/components/media/TimedResult";
import { OptionGroups } from "@/components/templates/OptionGroups";
import { PlayWhileGenerating, StreamingStatus } from "@/components/media/StreamPlayback";
import {
  Copy,
  Download,
  FileMusic,
  FolderOpen,
  Loader2,
  Play,
  RefreshCw,
  Sparkles,
  Square,
  Upload,
  Wand2,
  X,
} from "lucide-react";

import { apiFetch, mediaUrl, uploadMedia } from "@/api/client";
import { backendWs } from "@/api/ws";
import type { GalleryItem } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { AudioPreview } from "@/components/media/AudioPreview";
import { Model3DPreview } from "@/components/media/Model3DPreview";
import { TemplateOptionField } from "@/components/templates/TemplateOptionField";
import { OptionList } from "@/components/templates/OptionList";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import { JobProgressBar } from "@/components/ui/JobProgressBar";
import { useI18n } from "@/i18n/useI18n";
import {
  acceptsMediaSource,
  buildMediaWorkflowPayload,
  editorReader,
  validateMediaWorkflow,
  type MediaWorkflowSummary,
} from "@/lib/requestBuilder";
import { optionId, shownOptions } from "@/lib/workspaceCapabilities";
import { useAppStore } from "@/stores/useAppStore";
import { cancelJob } from "@/lib/stopJob";
import { useResultActions } from "@/hooks/useResultActions";
import { ScultaRuntimePanel } from "@/components/settings/ScultaRuntimePanel";
import { cancelSculta, isScultaTemplate, runSculta } from "@/lib/sculta";
import { SEEK_MEDIA, seekFor, seekMedia } from "@/lib/seekMedia";

/** The last workflow list per kind: shown at once when the Editor opens again,
 * then refreshed (what is installed may have changed). */
const WORKFLOW_CACHE = new Map<string, MediaWorkflowSummary[]>();

export type MediaKind = "video" | "audio" | "3d";

export interface MediaSource {
  path: string;
  url: string;
  filename: string;
  kind: MediaKind;
}

interface JobResult {
  path: string;
  filename: string;
  url: string;
  kind?: string;
}

interface JobRecord {
  job_id: string;
  status: string;
  progress: number | null;
  status_text: string;
  images: JobResult[];
  text?: string | null;
  /** Timed words, segments and speaker turns (audio.cpp analysis). */
  details?: TimedDetails | null;
  error: string | null;
  /** Sculta's mesh tools run outside the generation queue. */
  engine?: "sculta";
}

const ACCEPT_BY_KIND: Record<MediaKind, string> = {
  video: "video/*",
  audio: "audio/*,video/*",
  "3d": ".glb,.gltf,.obj,.ply,.stl,.fbx,.3mf,.spz,.splat,.ksplat,.sog",
};

/** The Editor's source player: transcript timestamps seek it. */
const SOURCE_CHANNEL = "editor-source";

/** A video that a transcript row can seek. */
function SeekableVideo({ url, seekChannel }: { url: string; seekChannel?: string }) {
  const ref = useRef<HTMLVideoElement>(null);
  useEffect(() => {
    if (!seekChannel) return;
    const onSeek = (event: Event) => {
      const seconds = seekFor(event, seekChannel);
      if (seconds === null || !ref.current) return;
      ref.current.currentTime = seconds;
      void ref.current.play().catch(() => {});
    };
    window.addEventListener(SEEK_MEDIA, onSeek);
    return () => window.removeEventListener(SEEK_MEDIA, onSeek);
  }, [seekChannel]);
  return (
    <video
      ref={ref}
      src={mediaUrl(url)}
      controls
      loop
      playsInline
      className="max-h-[55vh] w-full object-contain rounded-lg bg-[var(--rf-bg-input)]"
    />
  );
}

/** Shows a video, audio clip or 3D model. */
export function MediaView({
  item,
  seekChannel,
  fill = false,
}: {
  item: { url: string; filename: string; kind?: string };
  fill?: boolean;
  /** Let a transcript's timestamps move this player. */
  seekChannel?: string;
}) {
  if (item.kind === "midi") {
    return (
      <div className="rf-input rounded-lg p-3 flex items-center gap-2 text-xs text-[var(--rf-text-muted)]">
        <FileMusic className="w-4 h-4 shrink-0" />
        <span className="truncate flex-1">{item.filename}</span>
        <a
          href={mediaUrl(item.url)}
          download={item.filename}
          title="MIDI"
          className="rf-btn-secondary p-1.5 rounded shrink-0"
        >
          <Download className="w-3.5 h-3.5" />
        </a>
      </div>
    );
  }
  if (item.kind === "audio")
    return <AudioPreview url={item.url} filename={item.filename} seekChannel={seekChannel} />;
  if (item.kind === "3d")
    return <Model3DPreview url={item.url} filename={item.filename} fill={fill} />;
  if (item.kind === "video") {
    return <SeekableVideo url={item.url} seekChannel={seekChannel} />;
  }
  return (
    <img
      src={mediaUrl(item.url)}
      alt={item.filename}
      className="max-h-[55vh] w-full object-contain rounded-lg"
    />
  );
}

/** Processes a video, audio clip, or 3D model using backend-defined workflows. */
export function MediaEditor({
  kind,
  source,
  onSource,
  engineFilter,
}: {
  kind?: MediaKind;
  source: MediaSource | null;
  onSource: (next: MediaSource | null) => void;
  engineFilter?: "comfyui" | "audiocpp";
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const actions = useResultActions();
  const effectiveKind: MediaKind = source?.kind || kind || "video";

  const [allWorkflows, setAllWorkflows] = useState<MediaWorkflowSummary[] | null>(
    () => WORKFLOW_CACHE.get(effectiveKind) ?? null,
  );
  const [template, setTemplate] = useState("");
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [image, setImage] = useState<{ path: string; url: string; filename?: string } | null>(null);
  const [voiceRef, setVoiceRef] = useState<{
    path: string;
    url: string;
    filename: string;
  } | null>(null);
  const [job, setJob] = useState<JobRecord | null>(null);
  // The workflow the shown job ran, so its result keeps its own title after the
  // selection changes.
  const [jobRow, setJobRow] = useState<MediaWorkflowSummary | null>(null);
  const [streamAudio, setStreamAudio] = useState(true);

  const [galleryOpen, setGalleryOpen] = useState(false);
  const [galleryLoading, setGalleryLoading] = useState(false);
  const [galleryItems, setGalleryItems] = useState<GalleryItem[]>([]);

  // Bumped to read the list again (after Sculta is installed).
  const [reloads, setReloads] = useState(0);
  const load = useEffectEvent(async (loadKind: MediaKind) => {
    try {
      const res = await apiFetch<{ workflows: MediaWorkflowSummary[] }>(
        `/api/v1/editor/media-workflows?kind=${loadKind}`,
      );
      // A reply without a list is an empty list, not an endless "Loading".
      const list = res.workflows ?? [];
      WORKFLOW_CACHE.set(loadKind, list);
      setAllWorkflows(list);
    } catch {
      setAllWorkflows(WORKFLOW_CACHE.get(loadKind) ?? []);
    }
  });

  useEffect(() => {
    // The new kind's last list (or Loading) at once, never the previous kind's.
    // oxlint-disable-next-line react/set-state-in-effect -- shows the cached list for the new kind
    setAllWorkflows(WORKFLOW_CACHE.get(effectiveKind) ?? null);
    void load(effectiveKind);
  }, [effectiveKind, reloads]);

  const workflows = useMemo(() => {
    if (!allWorkflows) return null;
    return allWorkflows.filter((w) => {
      if (!acceptsMediaSource(w, source?.path ?? "")) return false;
      if (!engineFilter) return true;
      const isAcp = w.template.startsWith("audiocpp:");
      return engineFilter === "audiocpp" ? isAcp : !isAcp;
    });
  }, [allWorkflows, engineFilter, source?.path]);

  const activeTemplate = useMemo(() => {
    if (!workflows || workflows.length === 0) return "";
    return workflows.some((w) => w.template === template) ? template : workflows[0].template;
  }, [workflows, template]);

  const running = job !== null && (job.status === "queued" || job.status === "running");
  const poll = useEffectEvent(async (id: string) => {
    try {
      const next = await apiFetch<JobRecord>(`/api/v1/generation/jobs/${id}`);
      setJob(next);
      // A failure is shown in the result panel (and once by the app's job toast).
    } catch {
      /* next interval retries */
    }
  });
  const jobId = job?.job_id;
  const liveJob = useAppStore((s) => (jobId ? s.jobs[Number(jobId)] : undefined));
  const liveProgress = backendWs.connected && liveJob?.status === "running" ? liveJob : job;
  // A Sculta run answers its own request; only queued jobs are polled.
  const queued = running && job?.engine !== "sculta";
  useEffect(() => {
    if (!queued || !jobId) return;
    const timer = window.setInterval(() => void poll(jobId), 1000);
    return () => window.clearInterval(timer);
  }, [queued, jobId]);

  const row = workflows?.find((item) => item.template === activeTemplate) || null;
  const needsImage = Boolean(row && row.images > 0);

  // A workflow that also takes a picture (UltraTex texturing a 3D model) starts with
  // the picture the source was made from, when its settings name one.
  const [madeFrom, setMadeFrom] = useState<{ source: string; path: string } | null>(null);
  useEffect(() => {
    if (!source?.path || madeFrom?.source === source.path) return;
    let alive = true;
    void apiFetch<{ raw_metadata?: Record<string, unknown> }>(
      `/api/v1/gallery/item?path=${encodeURIComponent(source.path)}`,
    )
      .then((item) => {
        let settings: unknown = item.raw_metadata?.parameters ?? item.raw_metadata;
        if (typeof settings === "string") {
          try {
            settings = JSON.parse(settings);
          } catch {
            settings = null;
          }
        }
        const picture = (settings as Record<string, unknown> | null)?.media_image;
        if (alive) {
          setMadeFrom({ source: source.path, path: typeof picture === "string" ? picture : "" });
        }
      })
      .catch(() => alive && setMadeFrom({ source: source.path, path: "" }));
    return () => {
      alive = false;
    };
  }, [source?.path, madeFrom?.source]);
  // Offered until cleared, per source and workflow; a picture of your own wins.
  const suggestKey = `${source?.path || ""}|${activeTemplate}`;
  const [declined, setDeclined] = useState("");
  const suggested =
    needsImage && madeFrom?.path && madeFrom.source === source?.path && declined !== suggestKey
      ? {
          path: madeFrom.path,
          url: madeFrom.path,
          filename: madeFrom.path.split(/[\\/]/).pop() || madeFrom.path,
        }
      : null;
  const extraImage = image ?? suggested;
  // What the source is for in this task: the voice to clone, the recording to
  // transcribe, or simply the media to edit.
  const sourceRole = sourceRoleFor(row?.tasks ?? []);
  const optionGroup = activeTemplate.startsWith("audiocpp:") ? "audiocpp" : activeTemplate;
  const idOf = (option: MediaWorkflowSummary["options"][number]) => optionId(option, optionGroup);
  const optionValue = (option: MediaWorkflowSummary["options"][number]) => {
    const value = values[idOf(option)];
    return value === undefined ? option.default : value;
  };
  // Clearing a control (undefined) removes its value so the engine default applies.
  const setOption = (option: MediaWorkflowSummary["options"][number], next: unknown) =>
    setValues((cur) => {
      const out = { ...cur };
      if (next === undefined) delete out[idOf(option)];
      else out[idOf(option)] = next;
      return out;
    });

  const openLatest = async () => {
    try {
      const res = await apiFetch<{ items: GalleryItem[] }>(
        `/api/v1/gallery?page_size=1&kind=${effectiveKind}`,
      );
      const item = res.items?.[0];
      if (!item) {
        pushToast("info", t("No matching files found in Gallery."));
        return;
      }
      onSource({
        path: item.path,
        url: item.image_url || item.path,
        filename: item.filename,
        kind: effectiveKind,
      });
    } catch {
      pushToast("info", t("No matching files found in Gallery."));
    }
  };

  const openGallery = async () => {
    setGalleryOpen(true);
    setGalleryLoading(true);
    try {
      const res = await apiFetch<{ items: GalleryItem[] }>(
        `/api/v1/gallery?page_size=48&kind=${effectiveKind}`,
      );
      setGalleryItems(res.items || []);
    } catch {
      setGalleryItems([]);
    } finally {
      setGalleryLoading(false);
    }
  };

  const validationError = validateMediaWorkflow(row, {
    sourceKind: effectiveKind,
    sourcePath: source?.path || "",
    prompt,
    negative,
    imagePath: extraImage?.path,
    voiceRefPath: voiceRef?.path,
    values,
  });

  const runMeshTool = async (tool: MediaWorkflowSummary, from: MediaSource) => {
    const runId = crypto.randomUUID();
    const options = Object.fromEntries(
      tool.options.map((option) => {
        const value = values[idOf(option)];
        return [option.name, value === undefined ? option.default : value];
      }),
    );
    const started: JobRecord = {
      job_id: runId,
      status: "running",
      progress: 0,
      status_text: t("Running {title}...", { title: tool.title }),
      images: [],
      error: null,
      engine: "sculta",
    };
    setJob(started);
    setJobRow(tool);
    try {
      const done = await runSculta(
        tool.template.slice("sculta:".length),
        from.path,
        options,
        runId,
      );
      setJob({
        ...started,
        status: "completed",
        progress: 1,
        images: done.images,
        text: done.text,
      });
      if (done.images.length > 0) pushToast("success", t("Saved to the Gallery."));
    } catch (err) {
      setJob({
        ...started,
        status: "failed",
        error: err instanceof Error ? err.message : t("Failed"),
      });
    }
  };

  const run = async () => {
    if (!row || validationError || !source) return;
    if (isScultaTemplate(row.template)) {
      await runMeshTool(row, source);
      return;
    }
    try {
      const payload = buildMediaWorkflowPayload(row, {
        sourceKind: source.kind,
        sourcePath: source.path,
        prompt,
        negative,
        imagePath: extraImage?.path,
        voiceRefPath: voiceRef?.path,
        values,
        streamAudio,
      });
      const record = await apiFetch<JobRecord>("/api/v1/generation/jobs", {
        method: "POST",
        body: JSON.stringify({ ...payload, origin: "editor" }),
      });
      setJob(record);
      setJobRow(row);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const results = job?.status === "completed" ? job.images || [] : [];
  const transcript = job?.status === "completed" ? (job.text || "").trim() : "";
  // Controls that apply now (an adapter's strength shows once an adapter is chosen).
  const read = row ? editorReader(row, values, optionGroup) : () => undefined;
  const shown = row ? shownOptions(row.options, read) : [];
  const primaryOpts = shown.filter((o) => !o.advanced);
  const advancedOpts = shown.filter((o) => o.advanced);
  // Leave room for progress and results as soon as a job is submitted.
  const expandMesh = source?.kind === "3d" && !job;

  const workflowLabel = (item: MediaWorkflowSummary) => {
    const tag = item.tasks[0];
    return tag ? `${item.title} (${t(tag)})` : item.title;
  };

  return (
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row gap-3 overflow-y-auto lg:overflow-hidden">
      <div
        className={`min-w-0 space-y-3 pr-1 shrink-0 lg:shrink lg:flex-1 lg:min-h-0 lg:overflow-y-auto ${expandMesh ? "lg:flex lg:flex-col" : ""}`}
      >
        {/* Source Bar */}
        <div className="rf-panel rounded-xl px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2 min-w-0">
            <span className="font-semibold text-[var(--rf-text-muted)] shrink-0">
              {t("Source")}:
            </span>
            <span className="truncate text-[var(--rf-text)]" title={source?.filename}>
              {source ? source.filename : t("No file selected")}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-1.5 max-w-full">
            <button
              type="button"
              onClick={() => void openLatest()}
              className="rf-btn-secondary px-2.5 py-1 flex items-center gap-1 cursor-pointer"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {t("Latest generated")}
            </button>
            <button
              type="button"
              onClick={() => void openGallery()}
              className="rf-btn-secondary px-2.5 py-1 flex items-center gap-1 cursor-pointer"
            >
              <FolderOpen className="w-3.5 h-3.5" />
              {t("Choose from Gallery")}
            </button>
            <label className="rf-btn-secondary px-2.5 py-1 flex items-center gap-1 cursor-pointer">
              <Upload className="w-3.5 h-3.5" />
              {t("Upload")}
              <input
                type="file"
                accept={ACCEPT_BY_KIND[effectiveKind]}
                className="hidden"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  e.target.value = "";
                  if (!file) return;
                  try {
                    const up = await uploadMedia(file);
                    onSource({
                      path: up.path,
                      url: mediaUrl(up.url),
                      filename: up.filename || file.name,
                      kind: effectiveKind,
                    });
                  } catch (err) {
                    pushToast("error", err instanceof Error ? err.message : t("Upload failed"));
                  }
                }}
              />
            </label>
            {source && (
              <button
                type="button"
                onClick={() => onSource(null)}
                className="rf-btn-secondary px-2 py-1 cursor-pointer"
                title={t("Clear")}
              >
                <X className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        </div>

        {/* Source Preview or Dropzone */}
        <section
          className={`rf-panel rounded-xl p-3 space-y-2 ${expandMesh ? "h-[min(52vh,28rem)] min-h-[16rem] lg:h-auto lg:flex-1" : ""}`}
        >
          {source ? (
            <MediaView item={source} seekChannel={SOURCE_CHANNEL} fill={expandMesh} />
          ) : (
            <div className="py-4 max-w-md mx-auto space-y-1.5">
              <MediaDropZone
                kind={effectiveKind}
                label={t(sourceRole.label)}
                accept={ACCEPT_BY_KIND[effectiveKind]}
                value={null}
                onChooseFromGallery={() => void openGallery()}
                onChange={(next) => {
                  if (!next) return;
                  onSource({
                    path: next.path,
                    url: next.url,
                    filename: next.filename || next.path.split(/[\\/]/).pop() || next.path,
                    kind: effectiveKind,
                  });
                }}
              />
              {sourceRole.hint && (
                <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">{t(sourceRole.hint)}</p>
              )}
            </div>
          )}
        </section>

        {running && liveProgress && (
          <section className="rf-panel rounded-xl p-3 space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium truncate" role="status">
                {liveProgress.status_text || t("Running...")}
              </span>
              <span className="text-[var(--rf-accent)] font-mono">
                {liveProgress.progress != null && `${Math.round(liveProgress.progress * 100)}%`}
              </span>
            </div>
            <JobProgressBar progress={liveProgress.progress} label={t("Generation progress")} />
          </section>
        )}
        <StreamingStatus jobId={job ? Number(job.job_id) : null} />

        {job?.status === "failed" && job.error && (
          <section className="rf-panel rounded-xl p-3 text-xs border border-[var(--rf-danger)] space-y-1">
            <div className="font-semibold text-[var(--rf-danger)]">{t("Failed")}</div>
            <div className="text-[var(--rf-text-muted)] whitespace-pre-wrap break-words">
              {job.error}
            </div>
          </section>
        )}

        {transcript && (
          <section className="rf-panel rounded-xl p-3 space-y-2">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-[var(--rf-text-muted)]">
                {jobRow && isScultaTemplate(jobRow.template)
                  ? `${t("Result")} · ${jobRow.title}`
                  : jobRow?.tasks[0] === "Speech Recognition" ||
                      !jobRow?.template.startsWith("audiocpp:")
                    ? t("Recognized text")
                    : `${t("Result")} · ${t(jobRow.tasks[0] || "")}`}
              </span>
              <button
                type="button"
                onClick={() => void actions.copy(transcript)}
                className="rf-btn-secondary px-2 py-1 flex items-center gap-1 cursor-pointer"
              >
                <Copy className="w-3 h-3" />
                {t("Copy")}
              </button>
            </div>
            <TimedResult
              text={transcript}
              details={job?.details}
              onSeek={(seconds) => seekMedia(SOURCE_CHANNEL, seconds)}
            />
          </section>
        )}

        {results.map((item) => (
          <section key={item.path} className="rf-panel rounded-xl p-3 space-y-2">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-[var(--rf-text-muted)] truncate">
                {t("Result")} · {item.filename}
              </span>
              <div className="flex gap-1.5">
                {(item.kind === "video" ||
                  item.kind === "audio" ||
                  // STEP is for CAD programs: no workflow opens it.
                  (item.kind === "3d" && !/\.(step|stp)$/i.test(item.filename))) && (
                  <button
                    type="button"
                    onClick={() =>
                      onSource({
                        path: item.path,
                        url: item.url,
                        filename: item.filename,
                        kind: item.kind as MediaKind,
                      })
                    }
                    className="rf-btn-secondary px-2 py-1 flex items-center gap-1 cursor-pointer"
                  >
                    <RefreshCw className="w-3 h-3" />
                    {t("Edit this result")}
                  </button>
                )}
                <a
                  href={mediaUrl(item.url)}
                  download={item.filename}
                  className="rf-btn-secondary px-2 py-1 flex items-center gap-1"
                >
                  <Download className="w-3 h-3" />
                  {t("Download")}
                </a>
              </div>
            </div>
            <MediaView item={item} />
          </section>
        ))}
      </div>

      {/* Right Workflow Inspector */}
      <aside className="rf-elevated rounded-xl p-3.5 lg:w-[24.5rem] shrink-0 lg:overflow-y-auto space-y-3 border border-[var(--rf-border)]">
        <div className="space-y-1.5">
          <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
            {t("Workflow")}
          </label>
          {workflows === null ? (
            <p className="text-xs text-[var(--rf-text-muted)] flex items-center gap-1.5">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              {t("Loading...")}
            </p>
          ) : workflows.length === 0 ? (
            <p className="text-xs text-[var(--rf-text-muted)]">
              {engineFilter === "audiocpp"
                ? t("No Audio.cpp editing or analysis models installed yet.")
                : t("ComfyUI has no workflows for this kind of file yet.")}
            </p>
          ) : (
            <RfSelect
              size="sm"
              value={activeTemplate}
              searchable
              onChange={(next) => {
                setTemplate(next);
                setValues({});
                setImage(null);
                setVoiceRef(null);
              }}
              options={workflows.map((item) => ({
                value: item.template,
                label: workflowLabel(item),
              }))}
              className="w-full"
            />
          )}
          {effectiveKind === "3d" && allWorkflows?.some((w) => w.source_extensions?.length) && (
            <p className="text-xs text-[var(--rf-text-muted)]">
              {t("Format")}:{" "}
              {Array.from(
                new Set(
                  row?.source_extensions ?? allWorkflows.flatMap((w) => w.source_extensions ?? []),
                ),
              )
                .map((ext) => ext.slice(1).toUpperCase())
                .join(", ")}
            </p>
          )}
          {row?.description && (
            <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">{row.description}</p>
          )}
          {row && row.tasks.length > 0 && (
            <div className="flex flex-wrap gap-1 text-[0.625rem]">
              {row.tasks.map((task) => (
                <span key={task} className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)]">
                  {t(task)}
                </span>
              ))}
            </div>
          )}
          {row && !row.installed && isScultaTemplate(row.template) && (
            <ScultaRuntimePanel compact onInstalled={() => setReloads((n) => n + 1)} />
          )}
          {row && !row.installed && !isScultaTemplate(row.template) && row.missing.length > 0 && (
            <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">
              {t("Downloads on the first run:")} {row.missing.join(", ")}
            </p>
          )}
        </div>

        {row?.prompt && (
          <div className="space-y-1.5">
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder={
                row.prompt_role === "transcript"
                  ? t("Transcript to align with the audio")
                  : row.template.endsWith("@clone")
                    ? t("Text to speak in this voice")
                    : t("Describe the change")
              }
              className="rf-input w-full px-2.5 py-1.5 text-xs resize-y"
            />
            {row.negative && (
              <textarea
                rows={1}
                value={negative}
                onChange={(e) => setNegative(e.target.value)}
                placeholder={t("Negative prompt (optional)")}
                className="rf-input w-full px-2.5 py-1.5 text-xs resize-y"
              />
            )}
          </div>
        )}

        {row?.voice_ref && (
          <MediaDropZone
            kind="audio"
            label={t("Reference voice")}
            accept="audio/*"
            required
            value={voiceRef}
            onChange={(next) =>
              setVoiceRef(
                next
                  ? {
                      path: next.path,
                      url: next.url,
                      filename: next.filename || next.path.split(/[\\/]/).pop() || next.path,
                    }
                  : null,
              )
            }
          />
        )}

        {row && row.images > 0 && (
          <MediaDropZone
            kind="image"
            label={t("This workflow also takes an image")}
            accept="image/*"
            required
            value={extraImage}
            onChange={(next) => {
              setImage(next);
              if (!next) setDeclined(suggestKey);
            }}
          />
        )}

        {row?.streams && <PlayWhileGenerating checked={streamAudio} onChange={setStreamAudio} />}

        {row && primaryOpts.length > 0 && (
          <div className="space-y-2.5">
            <OptionList
              options={primaryOpts}
              idOf={idOf}
              value={(option) => values[idOf(option)]}
              onChange={setOption}
            />
          </div>
        )}

        {row && advancedOpts.length > 0 && (
          <CollapsibleSection
            title={t("Advanced options")}
            badgeCount={advancedOpts.filter((o) => values[idOf(o)] !== undefined).length}
            onReset={() =>
              setValues((cur) => {
                const next = { ...cur };
                for (const opt of advancedOpts) delete next[idOf(opt)];
                return next;
              })
            }
          >
            <OptionGroups
              options={advancedOpts}
              render={(option) => (
                <TemplateOptionField
                  key={idOf(option)}
                  option={option}
                  value={optionValue(option)}
                  onChange={(next) => setOption(option, next)}
                />
              )}
            />
          </CollapsibleSection>
        )}

        <div className="space-y-1.5 pt-1">
          {row && validationError && !running && (
            <p className="text-[0.6875rem] text-[var(--rf-text-muted)]">{t(validationError)}</p>
          )}
          {running ? (
            <button
              type="button"
              onClick={() => {
                // The job's own polling shows how it ended (it may finish first).
                if (!jobId) return;
                if (job?.engine === "sculta") void cancelSculta(jobId).catch(() => undefined);
                else void cancelJob(jobId).catch(() => undefined);
              }}
              className="w-full py-2 rounded-lg bg-[var(--rf-danger)] text-[#141414] font-semibold text-sm flex items-center justify-center gap-2 cursor-pointer"
            >
              <Square className="w-4 h-4 fill-current" />
              {t("Stop")}
            </button>
          ) : (
            <button
              type="button"
              disabled={
                Boolean(validationError) ||
                Boolean(row && !row.installed && isScultaTemplate(row.template))
              }
              onClick={() => void run()}
              className="w-full rf-btn-primary py-2 text-sm flex items-center justify-center gap-2 cursor-pointer disabled:opacity-50"
            >
              {row?.prompt ? <Wand2 className="w-4 h-4" /> : <Play className="w-4 h-4" />}
              {t("Run")}
            </button>
          )}
        </div>
      </aside>

      {galleryOpen && (
        <div
          className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4"
          onClick={() => setGalleryOpen(false)}
        >
          <div
            className="rf-elevated rounded-2xl max-w-3xl w-full max-h-[80vh] flex flex-col border border-[var(--rf-border)] overflow-hidden"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="px-4 py-3 border-b border-[var(--rf-border)] flex items-center justify-between text-xs font-semibold">
              <span>{t("Choose from Gallery")}</span>
              <button
                type="button"
                onClick={() => setGalleryOpen(false)}
                className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
            <div className="p-4 overflow-y-auto flex-1">
              {galleryLoading ? (
                <div className="py-12 flex justify-center text-[var(--rf-text-muted)]">
                  <Loader2 className="w-5 h-5 animate-spin" />
                </div>
              ) : galleryItems.length === 0 ? (
                <div className="py-12 text-center text-xs text-[var(--rf-text-dim)]">
                  {t("No matching files found in Gallery.")}
                </div>
              ) : (
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2.5">
                  {galleryItems.map((item) => (
                    <button
                      key={item.path}
                      type="button"
                      onClick={() => {
                        onSource({
                          path: item.path,
                          url: item.image_url || item.path,
                          filename: item.filename,
                          kind: effectiveKind,
                        });
                        setGalleryOpen(false);
                      }}
                      className="rf-panel rounded-lg p-2 text-left hover:border-[var(--rf-accent)] transition-colors space-y-1.5 cursor-pointer"
                    >
                      {item.thumbnail_url ? (
                        <img
                          src={mediaUrl(item.thumbnail_url)}
                          alt={item.filename}
                          className="w-full aspect-square object-cover rounded"
                        />
                      ) : (
                        <div className="w-full aspect-square rounded bg-[var(--rf-bg-input)] flex items-center justify-center text-xs text-[var(--rf-text-dim)] uppercase">
                          {effectiveKind}
                        </div>
                      )}
                      <div className="text-[0.6875rem] truncate">{item.filename}</div>
                    </button>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
