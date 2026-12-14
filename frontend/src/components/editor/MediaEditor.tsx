import { useEffect, useEffectEvent, useState } from "react";
import { Copy, Download, ImagePlus, Mic, Play, RefreshCw, Square, Wand2 } from "lucide-react";

import { apiFetch, mediaUrl, uploadMedia } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { AudioPreview } from "@/components/media/AudioPreview";
import { Model3DPreview } from "@/components/media/Model3DPreview";
import {
  TemplateOptionField,
  type TemplateOptionLike,
} from "@/components/templates/TemplateOptionField";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

export type MediaKind = "video" | "audio" | "3d";

export interface MediaSource {
  path: string;
  url: string;
  filename: string;
  kind: MediaKind;
}

interface MediaWorkflow {
  template: string;
  title: string;
  description: string;
  tasks: string[];
  makes: "image" | MediaKind | "text";
  images: number;
  prompt: boolean;
  negative: boolean;
  voice_ref?: boolean;
  installed: boolean;
  missing: string[];
  options: Array<TemplateOptionLike & { advanced?: boolean }>;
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
  progress: number;
  status_text: string;
  images: JobResult[];
  text?: string | null;
  error: string | null;
}

// The job field that carries the source file, per source kind.
const SOURCE_FIELD: Record<MediaKind, string> = {
  video: "media_video",
  audio: "media_audio",
  "3d": "media_model",
};

/** Shows a video, audio clip or 3D model. */
export function MediaView({ item }: { item: { url: string; filename: string; kind?: string } }) {
  if (item.kind === "audio") return <AudioPreview url={item.url} filename={item.filename} />;
  if (item.kind === "3d") return <Model3DPreview url={item.url} filename={item.filename} />;
  if (item.kind === "video") {
    return (
      <video
        src={mediaUrl(item.url)}
        controls
        loop
        playsInline
        className="max-h-[60vh] w-full object-contain rounded-lg bg-[var(--rf-bg-input)]"
      />
    );
  }
  return (
    <img
      src={mediaUrl(item.url)}
      alt={item.filename}
      className="max-h-[60vh] w-full object-contain rounded-lg"
    />
  );
}

/** Edits a video, audio clip or 3D model with the ComfyUI workflows that take one. */
export function MediaEditor({
  source,
  onSource,
}: {
  source: MediaSource;
  onSource: (next: MediaSource) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [workflows, setWorkflows] = useState<MediaWorkflow[] | null>(null);
  const [template, setTemplate] = useState("");
  const [values, setValues] = useState<Record<string, unknown>>({});
  const [prompt, setPrompt] = useState("");
  const [negative, setNegative] = useState("");
  const [image, setImage] = useState<{ path: string; url: string } | null>(null);
  const [voiceRef, setVoiceRef] = useState<{
    path: string;
    url: string;
    filename: string;
  } | null>(null);
  const [job, setJob] = useState<JobRecord | null>(null);

  const load = useEffectEvent(async (kind: MediaKind) => {
    try {
      const res = await apiFetch<{ workflows: MediaWorkflow[] }>(
        `/api/v1/editor/media-workflows?kind=${kind}`,
      );
      setWorkflows(res.workflows);
      if (!res.workflows.some((row) => row.template === template)) {
        setTemplate(res.workflows[0]?.template || "");
        setValues({});
      }
    } catch {
      setWorkflows([]);
    }
  });
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- the loader fetches before it sets state
    void load(source.kind);
  }, [source.kind]);

  const running = job !== null && (job.status === "queued" || job.status === "running");
  const poll = useEffectEvent(async (id: string) => {
    try {
      const next = await apiFetch<JobRecord>(`/api/v1/generation/jobs/${id}`);
      setJob(next);
      if (next.status === "failed") pushToast("error", next.error || t("Failed"));
    } catch {
      /* the next tick retries */
    }
  });
  const jobId = job?.job_id;
  useEffect(() => {
    if (!running || !jobId) return;
    const timer = window.setInterval(() => void poll(jobId), 1000);
    return () => window.clearInterval(timer);
  }, [running, jobId]);

  const row = workflows?.find((item) => item.template === template) || null;
  const value = (option: MediaWorkflow["options"][number]) =>
    option.name in values ? values[option.name] : option.default;

  const run = async () => {
    if (!row) return;
    const isAudioCpp = row.template.startsWith("audiocpp:");
    try {
      const record = await apiFetch<JobRecord>("/api/v1/generation/jobs", {
        method: "POST",
        body: JSON.stringify({
          prompt: row.prompt ? prompt : "",
          negative_prompt: row.negative ? negative : "",
          checkpoint: isAudioCpp ? row.template : undefined,
          comfy_template: isAudioCpp ? "" : row.template,
          comfy_as_is: !isAudioCpp,
          comfy_template_options: { [isAudioCpp ? "audiocpp" : row.template]: values },
          [SOURCE_FIELD[source.kind]]: source.path,
          media_image: row.images > 0 ? image?.path : undefined,
          media_voice: row.voice_ref ? voiceRef?.path : undefined,
          image_number: 1,
        }),
      });
      setJob(record);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const results = job?.status === "completed" ? job.images : [];
  const transcript = job?.status === "completed" && job.text ? job.text : "";
  const label = (item: MediaWorkflow) =>
    `${item.title}${item.installed ? "" : ` (${t("downloads its files on the first run")})`}`;

  return (
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row gap-3 overflow-hidden">
      <div className="flex-1 min-w-0 min-h-0 overflow-y-auto space-y-3">
        <section className="rf-panel rounded-xl p-3 space-y-2">
          <div className="text-xs font-semibold text-[var(--rf-text-muted)]">{t("Source")}</div>
          <MediaView item={source} />
        </section>
        {running && job && (
          <section className="rf-panel rounded-xl p-3 space-y-1.5 text-xs">
            <div className="flex justify-between">
              <span className="truncate">{job.status_text || t("Generating...")}</span>
              <span className="font-mono text-[var(--rf-accent)]">
                {Math.round((job.progress || 0) * 100)}%
              </span>
            </div>
            <div className="w-full h-2 rounded-full bg-[var(--rf-bg-input)] overflow-hidden">
              <div
                className="h-full bg-[var(--rf-accent)] transition-all"
                style={{ width: `${Math.round((job.progress || 0.03) * 100)}%` }}
              />
            </div>
          </section>
        )}
        {transcript && (
          <section className="rf-panel rounded-xl p-3 space-y-2">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-[var(--rf-text-muted)]">
                {t("Recognized text")}
              </span>
              <button
                onClick={() => {
                  navigator.clipboard.writeText(transcript);
                  pushToast("info", t("Copied"));
                }}
                className="rf-btn-secondary px-2 py-1 flex items-center gap-1 cursor-pointer"
              >
                <Copy className="w-3 h-3" />
                {t("Copy")}
              </button>
            </div>
            <pre className="rf-input p-2.5 text-xs whitespace-pre-wrap break-words font-sans">
              {transcript}
            </pre>
          </section>
        )}
        {results.map((item) => (
          <section key={item.path} className="rf-panel rounded-xl p-3 space-y-2">
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="font-semibold text-[var(--rf-text-muted)] truncate">
                {t("Result")} · {item.filename}
              </span>
              <div className="flex gap-1.5">
                {(item.kind === "video" || item.kind === "audio" || item.kind === "3d") && (
                  <button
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

      <aside className="rf-panel rounded-xl p-3 lg:w-[24rem] shrink-0 overflow-y-auto space-y-3">
        <div className="space-y-1.5">
          <label className="text-xs font-semibold text-[var(--rf-text-muted)]">
            {t("Workflow")}
          </label>
          {workflows === null ? (
            <p className="text-xs text-[var(--rf-text-muted)]">{t("Loading...")}</p>
          ) : workflows.length === 0 ? (
            <p className="text-xs text-[var(--rf-text-muted)]">
              {t("ComfyUI has no workflows for this kind of file yet.")}
            </p>
          ) : (
            <RfSelect
              size="sm"
              value={template}
              searchable
              onChange={(next) => {
                setTemplate(next);
                setValues({});
                setVoiceRef(null);
              }}
              options={workflows.map((item) => ({ value: item.template, label: label(item) }))}
              className="w-full"
            />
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
          {row && !row.installed && (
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
              placeholder={t("Describe the change")}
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
          <div className="space-y-1">
            <div className="text-[0.6875rem] text-[var(--rf-text-muted)]">
              {t("Reference voice")}
            </div>
            <label className="flex items-center gap-2 text-xs cursor-pointer rf-input px-2 py-1.5">
              <Mic className="w-4 h-4 shrink-0" />
              <span className="truncate">
                {voiceRef ? voiceRef.filename : t("Choose a voice recording")}
              </span>
              <input
                type="file"
                accept="audio/*"
                className="hidden"
                onChange={async (e) => {
                  const file = e.target.files?.[0];
                  if (!file) return;
                  try {
                    const up = await uploadMedia(file);
                    setVoiceRef({ path: up.path, url: up.url, filename: up.filename });
                  } catch (err) {
                    pushToast("error", err instanceof Error ? err.message : t("Upload failed"));
                  }
                }}
              />
            </label>
          </div>
        )}

        {row && row.images > 0 && (
          <label className="flex items-center gap-2 text-xs cursor-pointer rf-input px-2 py-1.5">
            {image ? (
              <img src={mediaUrl(image.url)} alt="" className="h-10 w-10 object-cover rounded" />
            ) : (
              <ImagePlus className="w-4 h-4" />
            )}
            <span>{image ? t("Change") : t("This workflow also takes an image")}</span>
            <input
              type="file"
              accept="image/*"
              className="hidden"
              onChange={async (e) => {
                const file = e.target.files?.[0];
                if (!file) return;
                const up = await uploadMedia(file);
                setImage({ path: up.path, url: up.url });
              }}
            />
          </label>
        )}

        {row && (
          <div className="space-y-2">
            {row.options
              .filter((option) => !option.advanced)
              .map((option) => (
                <TemplateOptionField
                  key={option.name}
                  option={option}
                  value={value(option)}
                  onChange={(next) => setValues((cur) => ({ ...cur, [option.name]: next }))}
                />
              ))}
            {row.options.some((option) => option.advanced) && (
              <details className="text-[0.6875rem]">
                <summary className="cursor-pointer text-[var(--rf-text-muted)]">
                  {t("Advanced")}
                </summary>
                <div className="space-y-2 pt-2">
                  {row.options
                    .filter((option) => option.advanced)
                    .map((option) => (
                      <TemplateOptionField
                        key={option.name}
                        option={option}
                        value={value(option)}
                        onChange={(next) => setValues((cur) => ({ ...cur, [option.name]: next }))}
                      />
                    ))}
                </div>
              </details>
            )}
          </div>
        )}

        {running ? (
          <button
            onClick={() => void apiFetch("/api/v1/generation/stop", { method: "POST" })}
            className="w-full py-2 rounded-lg bg-[var(--rf-danger)] text-[#141414] font-semibold text-sm flex items-center justify-center gap-2 cursor-pointer"
          >
            <Square className="w-4 h-4 fill-current" />
            {t("Stop")}
          </button>
        ) : (
          <button
            disabled={!row || (row.images > 0 && !image) || (Boolean(row.voice_ref) && !voiceRef)}
            onClick={() => void run()}
            className="w-full rf-btn-primary py-2 text-sm flex items-center justify-center gap-2 cursor-pointer disabled:opacity-50"
          >
            {row?.prompt ? <Wand2 className="w-4 h-4" /> : <Play className="w-4 h-4" />}
            {t("Run")}
          </button>
        )}
      </aside>
    </div>
  );
}
