import { familyLabel } from "@/lib/familyLabel";
import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Library,
  RefreshCw,
  RotateCcw,
  Search,
  Square,
} from "lucide-react";
import { apiFetch } from "@/api/client";
import { SettingGroup } from "@/components/settings/SettingRow";
import { Badge, type Tone } from "@/components/ui/Badge";
import { EmptyState } from "@/components/ui/EmptyState";
import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

interface MissingPart {
  name: string;
  folder?: string | null;
  bytes?: number | null;
  alternatives?: string[];
}

interface LibraryItem {
  path: string;
  name: string;
  label: string;
  edit_only?: boolean;
  kind: string;
  media?: string | null;
  family?: string | null;
  bytes?: number | null;
  status: string;
  reasons: string[];
  missing: MissingPart[];
  uses: string[];
  used_by: string[];
  compatible?: string[];
  duplicates?: string[];
  sha256?: string;
  source?: string | null;
  imported?: { from: string; time?: number; reconstructed?: boolean };
}

interface LibraryPayload {
  outdated?: boolean;
  scan: {
    running: boolean;
    done: number;
    total: number;
    current: string;
    started: number | null;
    finished: number | null;
    error: string | null;
    stopped?: boolean;
  };
  result: {
    scanned: number;
    items: LibraryItem[];
    summary: { files: number; bytes: number; counts: Record<string, number> };
    roots: Array<{ setting: string; path: string; state: string }>;
  } | null;
  quarantine: Array<{
    batch: string;
    bytes: number;
    files: Array<{ from: string; to: string; bytes: number }>;
  }>;
}

interface CleanupPreview {
  /** The files this preview was made for (set by the page). */
  paths?: string[];
  rows: Array<{
    path: string;
    name: string;
    bytes: number;
    blocked: string[];
    parts_left_unused: string[];
  }>;
  reclaimable_bytes: number;
}

// The statuses in the order they are shown, with their label and tone.
const STATUSES: Array<[string, string, Tone]> = [
  ["ready", "Ready", "neutral"],
  ["shared", "Shared", "neutral"],
  ["missing_parts", "Missing parts", "warning"],
  ["needs_base", "Needs a base model", "warning"],
  ["duplicate", "Duplicate", "warning"],
  ["review", "Needs review", "danger"],
  ["unsupported", "Unsupported", "neutral"],
  ["downloading", "Still downloading", "neutral"],
  ["not_model", "Not a model", "neutral"],
];
const BUTTON = "h-8 cursor-pointer px-3 text-[13px]";
const KIND_LABELS: Record<string, string> = {
  checkpoints: "Model",
  loras: "LoRA",
  embeddings: "Embedding",
  hypernetworks: "Hypernetwork",
  vae: "VAE",
  text_encoders: "Text encoder",
  upscalers: "Upscaler",
  controlnets: "ControlNet",
  model_patches: "Model patch",
  clip_vision: "CLIP vision",
  chat: "Chat model",
  drafter: "Drafter",
  projector: "Vision projector",
  audio_cpp: "Audio.cpp model",
  background_removal: "Background removal",
  audio_encoders: "Audio encoder",
  frame_interpolation: "Frame interpolation",
  latent_upscalers: "Latent upscaler",
  detection: "Detection model",
  geometry_estimation: "Geometry estimation",
  autodetect: "In Autodetect",
};

const Count = ({ value }: { value: number }) => (
  <span className="ml-1 text-xs font-normal tabular-nums text-[var(--rf-text-dim)]">{value}</span>
);

const statusOf = (key: string) => STATUSES.find(([id]) => id === key);

// Backend reasons with a value inside: matched here, translated as templates.
const REASON_TEMPLATES: Array<[RegExp, string]> = [
  [/^Not used: RF loads the copy in (?<folder>.+)$/, "Not used: RF loads the copy in {folder}"],
  [/^No installed (?<family>.+) model runs it$/, "No installed {family} model runs it"],
  [/^Used by (?<names>.+)$/, "Used by {names}"],
  [/^Its model is missing parts: (?<names>.+)$/, "Its model is missing parts: {names}"],
  [
    /^Made for (?<family>.+), a model type RF has no workflow for$/,
    "Made for {family}, a model type RF has no workflow for",
  ],
  [/^Could not read the file: (?<error>.+)$/, "Could not read the file: {error}"],
  [/^Could not move it: (?<error>.+)$/, "Could not move it: {error}"],
  [
    /^a GGUF file of architecture (?<architecture>\S+) RF can't place$/,
    "a GGUF file of architecture {architecture} RF can't place",
  ],
  [/^its header can't be read \((?<error>.+)\)$/, "its header can't be read ({error})"],
];

/** A backend reason in the UI language, as a sentence. */
const reasonText = (
  t: (text: string, vars?: Record<string, string | number>) => string,
  reason: string,
) => {
  let text = t(reason);
  for (const [pattern, template] of REASON_TEMPLATES) {
    const match = pattern.exec(reason);
    if (match?.groups) {
      text = t(template, match.groups);
      break;
    }
  }
  return text.charAt(0).toUpperCase() + text.slice(1);
};

/** Settings > Model Library: every local model file, what runs it, what it needs,
 * where it came from, and a previewed, reversible cleanup. */
export const ModelLibrary: React.FC = () => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const openModels = useAppStore((s) => s.openModels);
  const [data, setData] = useState<LibraryPayload | null>(null);
  const [filter, setFilter] = useState("all");
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState<Record<string, boolean>>({});
  const [selected, setSelected] = useState<Record<string, boolean>>({});
  const [preview, setPreview] = useState<CleanupPreview | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      setData(await apiFetch<LibraryPayload>("/api/v1/models/library"));
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Could not read the library."));
    }
  }, [pushToast, t]);

  useEffect(() => {
    let live = true;
    apiFetch<LibraryPayload>("/api/v1/models/library")
      .then(async (payload) => {
        if (!live) return;
        setData(payload);
        // Files changed since the last scan: look again, showing the old list meanwhile.
        if (!payload.outdated) return;
        const { scan } = await apiFetch<{ scan: LibraryPayload["scan"] }>(
          "/api/v1/models/library/scan",
          { method: "POST" },
        );
        if (live) setData({ ...payload, scan });
      })
      .catch(() => {});
    return () => {
      live = false;
    };
  }, []);

  // While a scan runs, follow its progress; the page stays usable meanwhile.
  const running = Boolean(data?.scan.running);
  useEffect(() => {
    if (!running) return;
    const timer = window.setInterval(() => void load(), 1000);
    return () => window.clearInterval(timer);
  }, [running, load]);

  const scan = async () => {
    await apiFetch("/api/v1/models/library/scan", { method: "POST" });
    void load();
  };
  const stopScan = async () => {
    await apiFetch("/api/v1/models/library/scan/cancel", { method: "POST" });
    void load();
  };

  const items = useMemo(() => data?.result?.items ?? [], [data]);
  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return items.filter(
      (item) =>
        (filter === "all" || item.status === filter) &&
        (!q ||
          item.name.toLowerCase().includes(q) ||
          (item.family || "").toLowerCase().includes(q) ||
          item.path.toLowerCase().includes(q)),
    );
  }, [items, filter, query]);
  const hasActions = shown.some((item) =>
    ["missing_parts", "needs_base", "unsupported", "not_model"].includes(item.status),
  );
  const chosen = Object.keys(selected).filter((path) => selected[path]);
  // One click selects what a cleanup usually takes: files RF cannot use.
  const removable = items.filter((item) => ["unsupported", "not_model"].includes(item.status));
  const selectPaths = (paths: string[]) =>
    setSelected((prev) => ({ ...prev, ...Object.fromEntries(paths.map((path) => [path, true])) }));

  const downloadMissing = async (item: LibraryItem) => {
    // A model's parts can be large (MiniMax H3: about 46 GB): ask first above 10 GB.
    const total = item.missing.reduce((sum, part) => sum + (part.bytes || 0), 0);
    if (
      total > 10 * 1024 ** 3 &&
      !window.confirm(
        t("Download {size} of missing parts for {name}?", {
          size: formatSize(total),
          name: item.name,
        }),
      )
    ) {
      return;
    }
    try {
      const result = await apiFetch<{ started: string[] }>(
        `/api/v1/models/checkpoints/${encodeURIComponent(item.name)}/components/download`,
        { method: "POST" },
      );
      pushToast(
        "info",
        result.started.length
          ? t("Queued missing component downloads.")
          : t("Nothing to download: choose an installed alternative in Components."),
      );
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Download failed to start."));
    }
  };

  // Remove: one confirm, then the files move to the quarantine (Restore puts them
  // back). The detailed list shows only when something can't move or leaves parts.
  const remove = async (paths: string[]) => {
    setBusy(true);
    try {
      const check = await apiFetch<CleanupPreview>("/api/v1/models/library/cleanup/preview", {
        method: "POST",
        body: JSON.stringify({ paths }),
      });
      const needsLook = check.rows.some(
        (row) => row.blocked.length > 0 || row.parts_left_unused.length > 0,
      );
      if (needsLook) {
        setPreview({ ...check, paths });
        return;
      }
      if (
        !window.confirm(
          t("Move {count} file(s), {size}, to the quarantine? Restore puts them back.", {
            count: paths.length,
            size: formatSize(check.reclaimable_bytes),
          }),
        )
      ) {
        return;
      }
    } finally {
      setBusy(false);
    }
    await moveToQuarantine(paths);
  };

  const moveToQuarantine = async (paths: string[]) => {
    setBusy(true);
    try {
      const result = await apiFetch<{ moved: unknown[] }>("/api/v1/models/library/cleanup", {
        method: "POST",
        body: JSON.stringify({ paths }),
      });
      pushToast(
        "success",
        result.moved.length === 1
          ? t("Moved 1 file to the quarantine.")
          : t("Moved {count} files to the quarantine.", { count: result.moved.length }),
      );
      setPreview(null);
      setSelected({});
      await scan();
    } catch (error) {
      pushToast("error", error instanceof Error ? error.message : t("Could not move the files."));
    } finally {
      setBusy(false);
    }
  };

  const restore = async (batch: string) => {
    const result = await apiFetch<{ restored: unknown[]; kept: unknown[] }>(
      "/api/v1/models/library/restore",
      { method: "POST", body: JSON.stringify({ batch }) },
    );
    pushToast(
      result.kept.length ? "info" : "success",
      result.restored.length === 1
        ? t("Restored 1 file.")
        : t("Restored {count} files.", { count: result.restored.length }),
    );
    await scan();
  };

  const summary = data?.result?.summary;
  const scanState = data?.scan;
  return (
    <div className="space-y-4 text-[13px]">
      {!data?.result && !running && data && (
        <EmptyState
          icon={Library}
          title={t("Model Library")}
          description={t(
            "Scan once to see your models. A scan only reads files; it never moves them.",
          )}
        >
          <button
            type="button"
            onClick={() => void scan()}
            className="rf-btn-primary flex h-10 cursor-pointer items-center gap-2 px-4 text-sm"
          >
            <RefreshCw className="h-4 w-4" />
            {t("Scan now")}
          </button>
        </EmptyState>
      )}
      {!data && (
        <p className="rf-hint" role="status">
          {t("Loading...")}
        </p>
      )}
      {(data?.result || running) && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-[var(--rf-text-muted)]">
              {data?.result &&
                t("{count} files · {size} · scanned {time}", {
                  count: summary?.files ?? 0,
                  size: formatSize(summary?.bytes ?? 0),
                  time: new Date(data.result.scanned * 1000).toLocaleString(),
                })}
            </p>
            {running ? (
              <button
                type="button"
                onClick={() => void stopScan()}
                className={`rf-btn-secondary flex items-center gap-1.5 ${BUTTON}`}
              >
                <Square className="h-3.5 w-3.5" />
                {t("Stop scan")}
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void scan()}
                className={`rf-btn-secondary flex items-center gap-1.5 ${BUTTON}`}
              >
                <RefreshCw className="h-3.5 w-3.5" />
                {t("Scan again")}
              </button>
            )}
          </div>
          {running && scanState && (
            <div className="space-y-1" role="status">
              <div className="h-1.5 overflow-hidden rounded-full bg-[var(--rf-bg-input)]">
                <div
                  className="h-full bg-[var(--rf-accent)] transition-all"
                  style={{
                    width: `${scanState.total ? (scanState.done / scanState.total) * 100 : 3}%`,
                  }}
                />
              </div>
              <div className="rf-hint truncate">
                {scanState.total
                  ? t("Reading {done} of {total}: {name}", {
                      done: scanState.done,
                      total: scanState.total,
                      name: scanState.current,
                    })
                  : t("Finding model files...")}
              </div>
            </div>
          )}
          {!running && scanState?.stopped && (
            <p className="rf-hint">{t("Scan stopped. The list shows the last finished scan.")}</p>
          )}
          {summary && (
            <div className="rf-segmented" role="group" aria-label={t("Status")}>
              <button
                type="button"
                aria-pressed={filter === "all"}
                data-active={filter === "all"}
                onClick={() => setFilter("all")}
                className="rf-segmented-btn"
              >
                {t("All")} <Count value={summary.files} />
              </button>
              {STATUSES.filter(([id]) => summary.counts[id]).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  aria-pressed={filter === id}
                  data-active={filter === id}
                  onClick={() => setFilter(id)}
                  className="rf-segmented-btn"
                >
                  {t(label)} <Count value={summary.counts[id]} />
                </button>
              ))}
            </div>
          )}
        </div>
      )}
      {scanState?.error && <p className="text-[var(--rf-danger)]">{scanState.error}</p>}

      {data?.result && (
        <div className="rf-panel space-y-2 rounded-xl px-4 py-3">
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative min-w-[12rem] flex-1">
              <Search className="absolute left-2.5 top-2 h-4 w-4 text-[var(--rf-text-dim)]" />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder={t("Search by name, family or folder...")}
                aria-label={t("Search the library")}
                className="rf-input h-8 w-full pl-8 pr-2 text-[13px]"
              />
            </div>
            {removable.length > 0 && (
              <button
                type="button"
                onClick={() => selectPaths(removable.map((item) => item.path))}
                title={t("Select every file marked Unsupported or Not a model")}
                className={`rf-btn-ghost ${BUTTON}`}
              >
                {t("Select unsupported ({count})", { count: removable.length })}
              </button>
            )}
            <button
              type="button"
              disabled={!shown.length}
              onClick={() => selectPaths(shown.map((item) => item.path))}
              className={`rf-btn-ghost ${BUTTON}`}
            >
              {t("Select shown ({count})", { count: shown.length })}
            </button>
            {chosen.length > 0 && (
              <button
                type="button"
                onClick={() => setSelected({})}
                className={`rf-btn-ghost ${BUTTON}`}
              >
                {t("Clear selection")}
              </button>
            )}
            <button
              type="button"
              disabled={!chosen.length || busy}
              onClick={() => void remove(chosen)}
              title={chosen.length ? undefined : t("Select files to remove")}
              className={`${chosen.length ? "rf-btn-danger" : "rf-btn-secondary"} ${BUTTON}`}
            >
              {t("Remove selected ({count})", { count: chosen.length })}
            </button>
          </div>
          <ul className="divide-y divide-[var(--rf-border)]">
            {shown.map((item) => {
              const status = statusOf(item.status);
              const expanded = Boolean(open[item.path]);
              return (
                <li key={item.path} className="py-1.5">
                  <div className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      aria-label={t("Select {name}", { name: item.name })}
                      checked={Boolean(selected[item.path])}
                      onChange={(event) =>
                        setSelected((s) => ({ ...s, [item.path]: event.target.checked }))
                      }
                    />
                    <button
                      type="button"
                      aria-expanded={expanded}
                      onClick={() => setOpen((s) => ({ ...s, [item.path]: !expanded }))}
                      className="flex-1 min-w-0 min-h-6 flex items-center gap-2 text-left cursor-pointer"
                    >
                      {expanded ? (
                        <ChevronDown className="w-3.5 h-3.5 shrink-0" />
                      ) : (
                        <ChevronRight className="w-3.5 h-3.5 shrink-0" />
                      )}
                      <span className="truncate font-medium" title={item.path}>
                        {item.label}
                      </span>
                      <span className="shrink-0 text-[var(--rf-text-dim)]">
                        {t(KIND_LABELS[item.kind] || item.kind)}
                        {item.family ? ` · ${familyLabel(item.family)}` : ""}
                        {item.edit_only ? ` · ${t("Edit")}` : ""}
                      </span>
                      <span className="ml-auto shrink-0 tabular-nums text-[var(--rf-text-muted)]">
                        {item.bytes != null ? formatSize(item.bytes) : ""}
                      </span>
                      {/* Only a file that needs attention stands out. */}
                      <span className="flex shrink-0 justify-end sm:w-32">
                        {["ready", "shared"].includes(item.status) ? (
                          <span className="rf-hint">{t(status?.[1] ?? item.status)}</span>
                        ) : (
                          <Badge tone={status?.[2]}>{t(status?.[1] ?? item.status)}</Badge>
                        )}
                      </span>
                    </button>
                    {/* The one thing to do about this file, on its row. */}
                    <span className={`flex shrink-0 justify-end ${hasActions ? "lg:w-44" : ""}`}>
                      {item.status === "missing_parts" ? (
                        <button
                          type="button"
                          onClick={() => void downloadMissing(item)}
                          className="rf-btn-secondary min-h-7 cursor-pointer px-2.5 text-xs"
                        >
                          {t("Download missing parts")}
                        </button>
                      ) : item.status === "needs_base" ? (
                        <button
                          type="button"
                          onClick={() =>
                            openModels("images", true, "Tasks", {
                              base: item.family || undefined,
                            })
                          }
                          className="rf-btn-secondary min-h-7 cursor-pointer px-2.5 text-xs"
                        >
                          {t("Find a model for it")}
                        </button>
                      ) : item.status === "unsupported" || item.status === "not_model" ? (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => void remove([item.path])}
                          className="rf-btn-secondary min-h-7 cursor-pointer px-2.5 text-xs"
                        >
                          {t("Remove")}
                        </button>
                      ) : null}
                    </span>
                  </div>
                  {expanded && (
                    <dl className="mt-1.5 ml-8 grid grid-cols-[9rem_1fr] gap-x-3 gap-y-1 text-xs">
                      <dt className="text-[var(--rf-text-dim)]">{t("Location")}</dt>
                      <dd className="break-all">{item.path}</dd>
                      {item.imported && (
                        <>
                          <dt className="text-[var(--rf-text-dim)]">{t("Imported from")}</dt>
                          <dd className="break-all">
                            {item.imported.from}
                            {/* Imports from before the journal existed have no exact time. */}
                            {item.imported.time && !item.imported.reconstructed
                              ? ` · ${new Date(item.imported.time * 1000).toLocaleString()}`
                              : ""}
                          </dd>
                        </>
                      )}
                      {item.source && (
                        <>
                          <dt className="text-[var(--rf-text-dim)]">{t("Downloaded from")}</dt>
                          <dd>{item.source}</dd>
                        </>
                      )}
                      {item.sha256 && (
                        <>
                          <dt className="text-[var(--rf-text-dim)]">SHA-256</dt>
                          <dd className="font-mono break-all">{item.sha256}</dd>
                        </>
                      )}
                      {item.used_by.length > 0 && (
                        <>
                          <dt className="text-[var(--rf-text-dim)]">{t("Used by")}</dt>
                          <dd>{item.used_by.join(", ")}</dd>
                        </>
                      )}
                      {item.uses.length > 0 && (
                        <>
                          <dt className="text-[var(--rf-text-dim)]">{t("Uses")}</dt>
                          <dd>{item.uses.join(", ")}</dd>
                        </>
                      )}
                      {(item.compatible?.length ?? 0) > 0 && (
                        <>
                          <dt className="text-[var(--rf-text-dim)]">{t("Runs on")}</dt>
                          <dd>{item.compatible?.join(", ")}</dd>
                        </>
                      )}
                      {item.missing.length > 0 && (
                        <>
                          <dt className="text-[var(--rf-text-dim)]">{t("Missing parts")}</dt>
                          <dd className="space-y-1">
                            {item.missing.map((part) => (
                              <div key={part.name}>
                                {part.name}
                                {part.bytes ? ` · ${formatSize(part.bytes)}` : ""}
                                {(part.alternatives?.length ?? 0) > 0 && (
                                  <div className="text-[var(--rf-text-dim)]">
                                    {t(
                                      "Compatible file already installed: {names}. Choose it in Components to skip this download.",
                                      {
                                        names: part.alternatives?.join(", ") ?? "",
                                      },
                                    )}
                                  </div>
                                )}
                              </div>
                            ))}
                            <button
                              type="button"
                              onClick={() => void downloadMissing(item)}
                              className="text-[var(--rf-accent-text)] hover:underline cursor-pointer"
                            >
                              {item.missing.some((part) => part.bytes)
                                ? t("Download missing parts ({size})", {
                                    size: formatSize(
                                      item.missing.reduce(
                                        (sum, part) => sum + (part.bytes || 0),
                                        0,
                                      ),
                                    ),
                                  })
                                : t("Download missing parts")}
                            </button>
                          </dd>
                        </>
                      )}
                      {(item.duplicates?.length ?? 0) > 0 && (
                        <>
                          <dt className="text-[var(--rf-text-dim)]">{t("Same file as")}</dt>
                          <dd className="break-all">{item.duplicates?.join(", ")}</dd>
                        </>
                      )}
                      {item.reasons.length > 0 && (
                        <>
                          <dt className="text-[var(--rf-text-dim)]">{t("Why")}</dt>
                          <dd>{item.reasons.map((reason) => reasonText(t, reason)).join(" ")}</dd>
                        </>
                      )}
                      {item.status === "needs_base" && (
                        <>
                          <dt />
                          <dd>
                            {/* Hugging Face's models (Tasks) and Civitai's fine-tunes,
                                each listing only this family. */}
                            {(["Tasks", "Civitai"] as const).map((source) => (
                              <button
                                key={source}
                                type="button"
                                onClick={() =>
                                  openModels("images", true, source, {
                                    category: source === "Civitai" ? "Image models" : undefined,
                                    base: item.family || undefined,
                                  })
                                }
                                className="mr-3 text-[var(--rf-accent-text)] hover:underline cursor-pointer"
                              >
                                {source === "Tasks"
                                  ? t("Find a compatible model (Hugging Face)")
                                  : t("Find a compatible model (Civitai)")}
                              </button>
                            ))}
                          </dd>
                        </>
                      )}
                    </dl>
                  )}
                </li>
              );
            })}
            {shown.length === 0 && (
              <li className="py-4 text-center text-[var(--rf-text-dim)]">{t("No files match.")}</li>
            )}
          </ul>
        </div>
      )}

      {preview && (
        <div
          className="rf-panel rounded-xl p-4 space-y-2"
          role="region"
          aria-label={t("Cleanup preview")}
        >
          <h2 className="rf-heading">{t("Cleanup preview")}</h2>
          <p className="text-[var(--rf-text-muted)]">
            {t(
              "Files move to a quarantine folder, not to the recycle bin: Restore puts them back. Space is freed only when you empty the quarantine yourself.",
            )}
          </p>
          <ul className="space-y-1">
            {preview.rows.map((row) => (
              <li key={row.path} className="flex flex-wrap gap-x-2">
                <span className="font-medium break-all">{row.name}</span>
                <span className="tabular-nums text-[var(--rf-text-dim)]">
                  {formatSize(row.bytes)}
                </span>
                {row.blocked.length > 0 ? (
                  <span className="text-[var(--rf-danger)]">
                    {row.blocked.map((reason) => reasonText(t, reason)).join(" ")}
                  </span>
                ) : (
                  <span className="text-[var(--rf-success)]">{t("Will move")}</span>
                )}
                {row.parts_left_unused.length > 0 && (
                  <span className="text-[var(--rf-text-dim)] w-full">
                    {t("Its parts stay and become unused: {names}", {
                      names: row.parts_left_unused.join(", "),
                    })}
                  </span>
                )}
              </li>
            ))}
          </ul>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busy || preview.reclaimable_bytes === 0}
              onClick={() => void moveToQuarantine(preview.paths ?? chosen)}
              className={`rf-btn-primary ${BUTTON}`}
            >
              {preview.reclaimable_bytes
                ? t("Move {size} to the quarantine", {
                    size: formatSize(preview.reclaimable_bytes),
                  })
                : t("Nothing here can be moved")}
            </button>
            <button
              type="button"
              onClick={() => setPreview(null)}
              className={`rf-btn-secondary ${BUTTON}`}
            >
              {t("Cancel")}
            </button>
          </div>
        </div>
      )}

      {(data?.quarantine?.length ?? 0) > 0 && (
        <SettingGroup title={t("Quarantine")}>
          {data?.quarantine.map((batch) => (
            <div key={batch.batch} className="flex min-h-11 flex-wrap items-center gap-3 py-1.5">
              <span className="flex-1">
                {batch.batch}
                <span className="rf-hint ml-2">
                  {batch.files.length === 1
                    ? t("1 file · {size}", { size: formatSize(batch.bytes) })
                    : t("{count} files · {size}", {
                        count: batch.files.length,
                        size: formatSize(batch.bytes),
                      })}
                </span>
              </span>
              <button
                type="button"
                onClick={() => void restore(batch.batch)}
                className={`rf-btn-secondary flex items-center gap-1.5 ${BUTTON}`}
              >
                <RotateCcw className="h-3.5 w-3.5" />
                {t("Restore")}
              </button>
            </div>
          ))}
        </SettingGroup>
      )}

      {(data?.result?.roots ?? []).some((root) => root.state === "missing_drive") && (
        <SettingGroup title={t("Folders on a drive that is not connected")}>
          {data?.result?.roots
            .filter((root) => root.state === "missing_drive")
            .map((root) => (
              <div key={root.path} className="break-all py-2 text-[var(--rf-text-muted)]">
                {root.path}
              </div>
            ))}
        </SettingGroup>
      )}
    </div>
  );
};
