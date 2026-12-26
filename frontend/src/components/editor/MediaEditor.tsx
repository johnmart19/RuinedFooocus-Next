import { errorWords } from "@/lib/errorWords";
import { useEffect, useEffectEvent, useMemo, useRef, useState } from "react";
import { firstMediaWorkflow, sourceRoleFor } from "@/lib/mediaSourceRole";
import { formatSize } from "@/lib/formatSize";
import { downloadLabel } from "@/lib/toolDownloads";
import { goalOf, goalsOf, mediaGoals, modelName } from "@/lib/mediaGoals";
import { MediaGoals } from "@/components/editor/MediaGoals";
import { TimedResult, type TimedDetails } from "@/components/media/TimedResult";
import { subtitleCues, subtitleFile, subtitleName } from "@/lib/subtitles";
import { OptionGroups } from "@/components/templates/OptionGroups";
import { PlayWhileGenerating, StreamingStatus } from "@/components/media/StreamPlayback";
import {
  Box,
  Captions,
  Copy,
  Download,
  FolderOpen,
  Loader2,
  Music,
  Play,
  RefreshCw,
  Sparkles,
  Square,
  Upload,
  Video,
  X,
} from "lucide-react";
import { create } from "zustand";

import { apiFetch, mediaUrl, uploadMedia } from "@/api/client";
import { backendWs } from "@/api/ws";
import { RfSelect } from "@/components/RfSelect";
import { AudioPreview } from "@/components/media/AudioPreview";
import { ConvertSave } from "@/components/media/ConvertSave";
import { HandoffActions } from "@/components/media/HandoffActions";
import { Model3DPreview } from "@/components/media/Model3DPreview";
import { TemplateOptionField } from "@/components/templates/TemplateOptionField";
import { OptionList } from "@/components/templates/OptionList";
import { ToolField, UploadButton } from "@/components/editor/ToolField";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { EmptyState } from "@/components/ui/EmptyState";
import { IconButton } from "@/components/ui/IconButton";
import { MediaDropZone } from "@/components/ui/MediaDropZone";
import { GalleryPickerDialog } from "@/components/ui/GalleryPicker";
import { JobProgressBar } from "@/components/ui/JobProgressBar";
import { splitExpert } from "@/components/workspace/expertOptions";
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
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";
import { cancelJob } from "@/lib/stopJob";
import { useFileDrop } from "@/hooks/useFileDrop";
import { MidiPlayer } from "@/components/media/MidiPlayer";
import { DownloadLink } from "@/components/media/DownloadLink";
import { useResultActions } from "@/hooks/useResultActions";
import { ScultaRuntimePanel } from "@/components/settings/ScultaRuntimePanel";
import { cancelSculta, isScultaTemplate, runSculta } from "@/lib/sculta";
import { SEEK_MEDIA, seekFor, seekMedia } from "@/lib/seekMedia";
import { latestGalleryItem, textureWorkflow } from "@/lib/handoff";

/** The last workflow list per kind: shown at once when the Editor opens again,
 * then refreshed (what is installed may have changed). */
const WORKFLOW_CACHE = new Map<string, MediaWorkflowSummary[]>();

export type MediaKind = "video" | "audio" | "3d";

export interface MediaSource {
  path: string;
  url: string;
  filename: string;
  kind: MediaKind;
  /** What a handoff opened it for: "texture" selects a texturing workflow. */
  intent?: "texture";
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

const KIND_ICONS = { video: Video, audio: Music, "3d": Box } as const;
const KIND_TITLES: Record<MediaKind, string> = {
  video: "Choose a video",
  audio: "Choose an audio file",
  "3d": "Choose a 3D model",
};
const QUIET = "rf-btn-ghost flex h-8 cursor-pointer items-center gap-1.5 px-2.5 text-xs";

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
function MediaView({
  item,
  seekChannel,
  fill = false,
}: {
  item: { url: string; filename: string; kind?: string; path?: string };
  fill?: boolean;
  /** Let a transcript's timestamps move this player. */
  seekChannel?: string;
}) {
  if (item.kind === "midi") return <MidiPlayer url={item.url} filename={item.filename} />;
  if (item.kind === "audio")
    return <AudioPreview url={item.url} filename={item.filename} seekChannel={seekChannel} />;
  if (item.kind === "3d")
    return <Model3DPreview path={item.path} url={item.url} filename={item.filename} fill={fill} />;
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

/** The last run of each place this editor is shown in. */
interface MediaJob {
  job: JobRecord | null;
  row: MediaWorkflowSummary | null;
}
const NO_JOB: MediaJob = { job: null, row: null };
const useMediaJobs = create<Record<string, MediaJob>>(() => ({}));

/** Processes a video, audio clip, or 3D model using backend-defined workflows. */
export function MediaEditor({
  kind,
  source,
  onSource,
}: {
  kind?: MediaKind;
  source: MediaSource | null;
  onSource: (next: MediaSource | null) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const actions = useResultActions();
  const effectiveKind: MediaKind = source?.kind || kind || "video";

  const [allWorkflows, setAllWorkflows] = useState<MediaWorkflowSummary[] | null>(
    () => WORKFLOW_CACHE.get(effectiveKind) ?? null,
  );
  // The goal chosen first, and the model for it; until then, one that is ready to use.
  const [goal, setGoal] = useState("");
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
  // Kept outside the page: a run goes on while another tab, or Create, is shown. The row is
  // the workflow it ran, so its result keeps its own title after the selection changes.
  const place = kind ?? "editor";
  const { job, row: jobRow } = useMediaJobs((s) => s[place]) ?? NO_JOB;
  const setJob = (next: JobRecord) =>
    useMediaJobs.setState((s) => ({ [place]: { ...(s[place] ?? NO_JOB), job: next } }));
  const setJobRow = (next: MediaWorkflowSummary) =>
    useMediaJobs.setState((s) => ({ [place]: { ...(s[place] ?? NO_JOB), row: next } }));
  const [streamAudio, setStreamAudio] = useState(true);

  const [galleryOpen, setGalleryOpen] = useState(false);

  // Bumped to read the list again (after Sculta is installed).
  const [reloads, setReloads] = useState(0);
  // A finished download can make a model of this list ready.
  const downloaded = useAppStore(
    (s) => Object.values(s.downloads).filter((item) => item.status === "completed").length,
  );
  const openModels = useAppStore((s) => s.openModels);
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
  }, [effectiveKind, reloads, downloaded]);

  const workflows = useMemo(() => {
    if (!allWorkflows) return null;
    return allWorkflows.filter((w) => acceptsMediaSource(w, source?.path ?? ""));
  }, [allWorkflows, source?.path]);
  const goals = useMemo(
    () => mediaGoals(workflows ?? [], effectiveKind),
    [workflows, effectiveKind],
  );

  const { activeGoal, matching, activeTemplate } = useMemo(() => {
    const rows = workflows ?? [];
    // "Texture" on a mesh opens here with a texturing workflow, until another is picked.
    const wanted = source?.intent === "texture" ? textureWorkflow(rows) : undefined;
    const first = wanted ?? firstMediaWorkflow(rows, effectiveKind);
    const chosen = goals.some((item) => item.id === goal) ? goal : "";
    // Nothing works yet: none is chosen for the user.
    const shown =
      chosen || (first && (first.installed || wanted) ? goalOf(first, effectiveKind) : "");
    // Installed ones come first: the server sorts them so.
    const fitting = rows.filter((item) => goalsOf(item, effectiveKind).includes(shown));
    const picked =
      fitting.find((item) => item.template === template) ??
      (fitting.includes(first!) ? first : fitting[0]);
    return { activeGoal: shown, matching: fitting, activeTemplate: picked?.template ?? "" };
  }, [workflows, goals, goal, template, source?.intent, effectiveKind]);
  const choose = (nextGoal: string, nextTemplate: string) => {
    setGoal(nextGoal);
    setTemplate(nextTemplate);
    setValues({});
    // Another model for the same work gets the same files.
    if (nextGoal !== activeGoal) {
      setImage(null);
      setVoiceRef(null);
    }
  };
  // "Use this model" on the Models page.
  const wantedAudio = useWorkspaceStore((s) => s.wantedAudio);
  const takeWanted = useEffectEvent(() => {
    const row = workflows?.find((item) => item.template.startsWith(wantedAudio));
    if (!row) return;
    choose(goalOf(row, effectiveKind), row.template);
    useWorkspaceStore.getState().setWantedAudio("");
  });
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- takes over a choice made on another page
    if (wantedAudio && effectiveKind === "audio") takeWanted();
  }, [wantedAudio, effectiveKind, workflows]);

  const paused = job?.status === "paused";
  const running = job !== null && (paused || job.status === "queued" || job.status === "running");
  // Between the click on Run and the server's answer.
  const [submitting, setSubmitting] = useState(false);
  const poll = useEffectEvent(async (id: string) => {
    try {
      const next = await apiFetch<JobRecord>(`/api/v1/generation/jobs/${id}`);
      // A late answer about the run before must not take the place of a new one.
      if (useMediaJobs.getState()[place]?.job?.job_id === id) setJob(next);
      // A failure is shown in the result panel (and once by the app's job toast).
    } catch (err) {
      // A restarted server knows no earlier job: without an end, Run would never come back.
      // Anything else is tried again at the next interval.
      if (job?.job_id === id && (err as { status?: number })?.status === 404)
        setJob({ ...job, status: "failed", error: t("This job is no longer available.") });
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
  // Not installed: its settings wait, and the button leads to its place under Models.
  const missing = !row || (!row.installed && !isScultaTemplate(row.template));
  const getModel = () => {
    if (!row) return openModels("audio", true, "AudioCpp");
    // Where the Models page lists it: by what it makes, a 3D body from a video under 3D.
    const makes = row.makes && row.makes !== "text" ? row.makes : effectiveKind;
    openModels(row.tasks.includes("3D") ? "3d" : makes, true, "Tasks", { template: row.template });
  };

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
    const item = await latestGalleryItem(effectiveKind);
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
  };

  const openGallery = () => setGalleryOpen(true);

  const uploadSource = async (file: File) => {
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
  };
  const drop = useFileDrop({
    accept: ACCEPT_BY_KIND[effectiveKind],
    onFile: (file) => void uploadSource(file),
    onRefuse: (file) =>
      pushToast(
        "error",
        t("{name} cannot be used here: {label} takes {accept}.", {
          name: file.name,
          label: t(sourceRole.label),
          accept: ACCEPT_BY_KIND[effectiveKind],
        }),
      ),
  });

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
    if (!row || validationError || !source || submitting) return;
    if (isScultaTemplate(row.template)) {
      await runMeshTool(row, source);
      return;
    }
    setSubmitting(true);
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
    } finally {
      setSubmitting(false);
    }
  };

  const results = job?.status === "completed" ? job.images || [] : [];
  // Text from a 3D tool is a note about its result, in the app's own words.
  const meshTool = /^(mesh|sculta):/.test(jobRow?.template ?? "");
  const said = job?.status === "completed" ? (job.text || "").trim() : "";
  const transcript = meshTool && said ? t(said) : said;
  const transcribed = jobRow?.tasks[0] === "Speech Recognition";
  const cues = transcript && transcribed ? subtitleCues(job?.details) : [];
  const timesOption = jobRow?.options.find((option) => option.name === "return_timestamps");
  // Controls that apply now (an adapter's strength shows once an adapter is chosen).
  const read = row ? editorReader(row, values, optionGroup) : () => undefined;
  const shown = row ? shownOptions(row.options, read) : [];
  const { common: primaryOpts, expert } = splitExpert(shown.filter((o) => !o.advanced));
  const advancedOpts = [...expert, ...shown.filter((o) => o.advanced)];
  // Leave room for progress and results as soon as a job is submitted.
  const expandMesh = source?.kind === "3d" && !job;

  return (
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row gap-3 overflow-y-auto lg:overflow-hidden">
      <div
        className={`min-w-0 space-y-3 pr-1 shrink-0 lg:shrink lg:flex-1 lg:min-h-0 lg:overflow-y-auto ${expandMesh ? "lg:flex lg:flex-col" : ""}`}
      >
        {source ? (
          <>
            <div className="rf-panel rounded-xl px-2 py-1.5 flex flex-wrap items-center gap-1 text-xs">
              <span className="min-w-32 flex-1 truncate px-1.5 font-medium" title={source.filename}>
                {source.filename}
              </span>
              <UploadButton
                accept={ACCEPT_BY_KIND[effectiveKind]}
                onFile={(file) => void uploadSource(file)}
                className={QUIET}
              >
                <Upload className="w-3.5 h-3.5" />
                {t("Upload")}
              </UploadButton>
              <button
                type="button"
                onClick={openGallery}
                title={t("Choose from Gallery")}
                className={QUIET}
              >
                <FolderOpen className="w-3.5 h-3.5" />
                {t("Gallery")}
              </button>
              <button
                type="button"
                title={t("Latest generated")}
                onClick={() => void openLatest()}
                className={QUIET}
              >
                <Sparkles className="w-3.5 h-3.5" />
                {t("Latest")}
              </button>
              <IconButton icon={X} label={t("Clear")} onClick={() => onSource(null)} />
            </div>
            <section
              // The audio and 3D players bring their own frame.
              className={`${source.kind === "video" ? "rf-panel rounded-xl p-3" : ""} ${expandMesh ? "h-[min(52vh,28rem)] min-h-[16rem] lg:h-auto lg:flex-1" : ""}`}
            >
              <MediaView item={source} seekChannel={SOURCE_CHANNEL} fill={expandMesh} />
            </section>
          </>
        ) : (
          <section
            {...drop.handlers}
            className={`rf-panel flex min-h-80 items-center justify-center rounded-xl transition-shadow lg:min-h-full ${
              drop.dragging ? "ring-2 ring-inset ring-[var(--rf-accent)]" : ""
            }`}
          >
            <EmptyState
              icon={KIND_ICONS[effectiveKind]}
              title={t(
                sourceRole.label === "Select or drop source media"
                  ? KIND_TITLES[effectiveKind]
                  : sourceRole.label,
              )}
              description={
                <>
                  {t("Upload one, take one from the Gallery, or drop a file here.")}
                  {sourceRole.hint && (
                    <span className="rf-hint mt-2 block">{t(sourceRole.hint)}</span>
                  )}
                </>
              }
            >
              <UploadButton
                accept={ACCEPT_BY_KIND[effectiveKind]}
                onFile={(file) => void uploadSource(file)}
                className="rf-btn-primary flex h-10 cursor-pointer items-center gap-2 px-4 text-sm"
              >
                <Upload className="w-4 h-4" />
                {t("Upload")}
              </UploadButton>
              <button
                type="button"
                onClick={openGallery}
                className="rf-btn-secondary flex h-10 cursor-pointer items-center gap-2 px-4 text-sm"
              >
                <FolderOpen className="w-4 h-4" />
                {t("Choose from Gallery")}
              </button>
              <button
                type="button"
                onClick={() => void openLatest()}
                className="rf-btn-secondary flex h-10 cursor-pointer items-center gap-2 px-4 text-sm"
              >
                <Sparkles className="w-4 h-4" />
                {t("Latest generated")}
              </button>
            </EmptyState>
          </section>
        )}

        {running && liveProgress && (
          <section className="rf-panel rounded-xl p-3 space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium truncate" role="status">
                {paused ? t("Paused") : liveProgress.status_text || t("Running...")}
              </span>
              <span className="tabular-nums text-[var(--rf-text-muted)]">
                {liveProgress.progress != null && `${Math.round(liveProgress.progress * 100)}%`}
              </span>
            </div>
            <JobProgressBar progress={liveProgress.progress} label={t("Generation progress")} />
          </section>
        )}
        <StreamingStatus jobId={job ? Number(job.job_id) : null} />

        {job?.status === "failed" && job.error && (
          <section
            role="alert"
            className="rf-panel rounded-xl p-3 text-xs border-[var(--rf-danger)] space-y-1"
          >
            <div className="font-semibold text-[var(--rf-danger)]">{t("Failed")}</div>
            <div className="text-[var(--rf-text-muted)] whitespace-pre-wrap break-words">
              {errorWords(t, job.error)}
            </div>
          </section>
        )}

        {transcript && (
          <section className="rf-panel rounded-xl p-3 space-y-2">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="rf-heading">
                {jobRow && meshTool
                  ? `${t("Result")} · ${t(jobRow.title)}`
                  : jobRow?.tasks[0] === "Speech Recognition" ||
                      !jobRow?.template.startsWith("audiocpp:")
                    ? t("Recognized text")
                    : `${t("Result")} · ${t(jobRow.tasks[0] || "")}`}
              </span>
              <span className="flex flex-wrap items-center justify-end gap-1">
                {cues.length > 0 &&
                  (["srt", "vtt"] as const).map((format) => (
                    <button
                      key={format}
                      type="button"
                      onClick={() =>
                        void actions.saveBytes(
                          new TextEncoder().encode(subtitleFile(cues, format)),
                          subtitleName(source?.path, format),
                        )
                      }
                      className={QUIET}
                    >
                      <Captions className="w-3.5 h-3.5" />
                      {t("Subtitles")} ({format.toUpperCase()})
                    </button>
                  ))}
                <button
                  type="button"
                  onClick={() => void actions.copy(transcript)}
                  className={QUIET}
                >
                  <Copy className="w-3.5 h-3.5" />
                  {t("Copy")}
                </button>
              </span>
            </div>
            {transcribed && cues.length === 0 && timesOption && (
              <p className="rf-hint">
                {t("For subtitles, turn on “{name}” and run it again.", {
                  name: t(timesOption.label),
                })}
              </p>
            )}
            <TimedResult
              text={transcript}
              details={job?.details}
              onSeek={(seconds) => seekMedia(SOURCE_CHANNEL, seconds)}
            />
          </section>
        )}

        {results.map((item) => (
          <section key={item.path} className="rf-panel rounded-xl p-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <span className="rf-heading min-w-0 truncate" title={item.filename}>
                {t("Result")} · {item.filename}
              </span>
              <div className="flex flex-wrap items-center gap-1">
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
                    className={QUIET}
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    {t("Edit this result")}
                  </button>
                )}
                <HandoffActions
                  file={item}
                  kind={item.kind}
                  buttonClassName={QUIET}
                  iconClassName="w-3.5 h-3.5"
                />
                <DownloadLink
                  url={item.url}
                  filename={item.filename}
                  path={item.path}
                  className={QUIET}
                >
                  <Download className="w-3.5 h-3.5" />
                  {t("Download")}
                </DownloadLink>
                {(item.kind === "video" || item.kind === "audio") && (
                  <ConvertSave file={item} actions={actions} />
                )}
              </div>
            </div>
            <MediaView item={item} />
          </section>
        ))}
      </div>

      {/* Right Workflow Inspector */}
      <aside className="rf-elevated rounded-xl p-4 lg:pb-0 lg:w-[24.5rem] shrink-0 lg:overflow-y-auto space-y-4">
        <div className="space-y-2">
          <h2 className="rf-heading">{t("What do you want to do?")}</h2>
          {workflows === null ? (
            <p className="text-xs text-[var(--rf-text-muted)] flex items-center gap-1.5">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              {t("Loading...")}
            </p>
          ) : goals.length === 0 ? (
            <p className="text-xs text-[var(--rf-text-muted)]">
              {t("ComfyUI has no workflows for this kind of file yet.")}
            </p>
          ) : (
            <MediaGoals goals={goals} chosen={activeGoal} onPick={(id) => choose(id, "")} />
          )}
          {effectiveKind === "3d" && allWorkflows?.some((w) => w.source_extensions?.length) && (
            <p className="rf-hint">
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
        </div>

        {goals.length > 0 && (
          <div className="space-y-1.5">
            {/* A 3D tool needs no model: its button already says what it does. */}
            {row && !/^(mesh|sculta):/.test(row.template) && (
              <>
                <h2 className="rf-heading">{t("Model")}</h2>
                {matching.length > 1 ? (
                  <RfSelect
                    ariaLabel={t("Model")}
                    value={activeTemplate}
                    onChange={(next) => choose(activeGoal, next)}
                    options={matching.map((item) => ({
                      value: item.template,
                      label:
                        item.installed || !item.download_bytes
                          ? modelName(t(item.title))
                          : downloadLabel(
                              { label: modelName(t(item.title)), bytes: item.download_bytes },
                              t,
                            ),
                      group: item.installed ? "Installed" : "Not installed",
                    }))}
                    className="w-full"
                  />
                ) : (
                  <p className="text-[0.8125rem]">{modelName(t(row.title))}</p>
                )}
              </>
            )}
            {row?.description && (
              <p className="rf-hint line-clamp-2" title={t(row.description)}>
                {t(row.description)}
              </p>
            )}
            {row && missing && (
              <p className="rf-hint">
                {row.download_bytes
                  ? t("This needs a model that is not on this PC yet. Download: {size}.", {
                      size: formatSize(row.download_bytes),
                    })
                  : t("Not installed yet. The Models page shows its size and what it needs.")}
              </p>
            )}
            {row && !row.installed && isScultaTemplate(row.template) && (
              <ScultaRuntimePanel compact onInstalled={() => setReloads((n) => n + 1)} />
            )}
          </div>
        )}

        {!missing && row.prompt && (
          <>
            <ToolField
              label={
                row.prompt_role === "transcript"
                  ? t("Spoken text")
                  : row.template.endsWith("@clone")
                    ? t("Text")
                    : t("Prompt")
              }
              stacked
            >
              <textarea
                rows={3}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder={
                  row.prompt_hint
                    ? t(row.prompt_hint)
                    : row.prompt_role === "transcript"
                      ? t("Transcript to align with the audio")
                      : row.template.endsWith("@clone")
                        ? t("Text to speak in this voice")
                        : row.tasks.includes("Element Segmentation")
                          ? t("What to find")
                          : t("Describe the change")
                }
                className="rf-input block w-full px-3 py-2 text-xs resize-y"
              />
            </ToolField>
            {row.negative && (
              <ToolField label={t("Negative prompt")} stacked>
                <textarea
                  rows={1}
                  value={negative}
                  onChange={(e) => setNegative(e.target.value)}
                  placeholder={t("What should not be in it (optional)")}
                  className="rf-input block w-full px-3 py-2 text-xs resize-y"
                />
              </ToolField>
            )}
          </>
        )}

        {!missing && row.voice_ref && (
          <MediaDropZone
            kind="audio"
            label={t("Reference voice")}
            accept="audio/*"
            pickFromGallery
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

        {!missing && row.images > 0 && (
          <MediaDropZone
            kind="image"
            label={t("This workflow also takes an image")}
            accept="image/*"
            pickFromGallery
            required
            value={extraImage}
            onChange={(next) => {
              setImage(next);
              if (!next) setDeclined(suggestKey);
            }}
          />
        )}

        {!missing && row.streams && (
          <PlayWhileGenerating checked={streamAudio} onChange={setStreamAudio} />
        )}

        {!missing && primaryOpts.length > 0 && (
          <div className="space-y-2.5">
            <OptionList
              options={primaryOpts}
              idOf={idOf}
              value={(option) => values[idOf(option)]}
              onChange={setOption}
            />
          </div>
        )}

        {!missing && advancedOpts.length > 0 && (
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

        {/* Always in reach, however long the settings are. */}
        <div className="-mx-4 space-y-2 border-t border-[var(--rf-border)] bg-[var(--rf-bg-elevated)] px-4 py-3 lg:sticky lg:bottom-0 lg:z-10">
          {!missing && validationError && !running && (
            <p className="rf-hint">{t(validationError)}</p>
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
              className="rf-btn-danger h-10 w-full font-semibold text-sm flex items-center justify-center gap-2 cursor-pointer"
            >
              <Square className="w-4 h-4 fill-current" />
              {t("Stop")}
            </button>
          ) : missing && goals.length > 0 ? (
            <button
              type="button"
              onClick={getModel}
              className="rf-btn-primary h-10 w-full text-sm flex items-center justify-center gap-2 cursor-pointer"
            >
              <Download className="w-4 h-4" />
              {row ? t("Get this model") : t("Find a model")}
            </button>
          ) : (
            <button
              type="button"
              disabled={
                submitting ||
                Boolean(validationError) ||
                Boolean(row && !row.installed && isScultaTemplate(row.template))
              }
              onClick={() => void run()}
              className="rf-btn-primary h-10 w-full text-sm flex items-center justify-center gap-2 cursor-pointer"
            >
              <Play className="h-4 w-4 fill-current" />
              {t("Run")}
            </button>
          )}
        </div>
      </aside>

      {galleryOpen && (
        <GalleryPickerDialog
          kind={effectiveKind}
          onClose={() => setGalleryOpen(false)}
          onPick={(item) => {
            onSource({
              path: item.path,
              url: item.image_url || item.path,
              filename: item.filename,
              kind: effectiveKind,
            });
            setGalleryOpen(false);
          }}
        />
      )}
    </div>
  );
}
