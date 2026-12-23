import { familyLabel } from "@/lib/familyLabel";
import React, { useCallback, useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronRight, RefreshCw, RotateCcw, Search, Square } from "lucide-react";
import { apiFetch } from "@/api/client";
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

// The statuses in the order they are shown, with their label and colour.
const STATUSES: Array<[string, string, string]> = [
  ["ready", "Ready", "text-emerald-400"],
  ["shared", "Shared", "text-sky-400"],
  ["missing_parts", "Missing parts", "text-amber-400"],
  ["needs_base", "Needs a base model", "text-amber-400"],
  ["duplicate", "Duplicate", "text-amber-400"],
  ["review", "Needs review", "text-[var(--rf-danger)]"],
  ["unsupported", "Unsupported", "text-[var(--rf-text-dim)]"],
  ["downloading", "Still downloading", "text-[var(--rf-text-dim)]"],
  ["not_model", "Not a model", "text-[var(--rf-text-dim)]"],
];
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
    <div className="space-y-4 text-xs">
      <div className="rf-panel rounded-xl p-5 space-y-3">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div className="space-y-1 min-w-0">
            <h2 className="text-sm font-semibold">{t("Model Library")}</h2>
            <p className="text-[var(--rf-text-muted)]">
              {t(
                "Every model file on this PC: where it is, what runs it, what it still needs, and what can be removed.",
              )}
            </p>
            {data?.result && (
              <p className="text-[var(--rf-text-dim)]">
                {t("{count} files · {size} · scanned {time}", {
                  count: summary?.files ?? 0,
                  size: formatSize(summary?.bytes ?? 0),
                  time: new Date(data.result.scanned * 1000).toLocaleString(),
                })}
              </p>
            )}
          </div>
          {running ? (
            <button
              type="button"
              onClick={stopScan}
              className="rf-btn-secondary px-3 py-1.5 flex items-center gap-1.5"
            >
              <Square className="w-3.5 h-3.5" />
              {t("Stop scan")}
            </button>
          ) : (
            <button
              type="button"
              onClick={scan}
              className="rf-btn-primary px-3 py-1.5 flex items-center gap-1.5"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              {data?.result ? t("Scan again") : t("Scan now")}
            </button>
          )}
        </div>
        {running && scanState && (
          <div className="space-y-1" role="status">
            <div className="h-1.5 rounded-full bg-[var(--rf-bg-input)] overflow-hidden">
              <div
                className="h-full bg-[var(--rf-accent)] transition-all"
                style={{
                  width: `${scanState.total ? (scanState.done / scanState.total) * 100 : 3}%`,
                }}
              />
            </div>
            <div className="text-[var(--rf-text-dim)] truncate">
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
        {scanState?.error && <div className="text-[var(--rf-danger)]">{scanState.error}</div>}
        {!running && scanState?.stopped && (
          <div className="text-[var(--rf-text-dim)]">
            {t("Scan stopped. The list shows the last finished scan.")}
          </div>
        )}
        {!data?.result && !running && (
          <p className="text-[var(--rf-text-dim)]">
            {t("Scan once to see your models. A scan only reads files; it never moves them.")}
          </p>
        )}
        {summary && (
          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              onClick={() => setFilter("all")}
              className={`px-2 py-1 rounded border ${filter === "all" ? "border-[var(--rf-accent)]" : "border-[var(--rf-border)]"}`}
            >
              {t("All")} · {summary.files}
            </button>
            {STATUSES.filter(([id]) => summary.counts[id]).map(([id, label, colour]) => (
              <button
                key={id}
                type="button"
                onClick={() => setFilter(id)}
                className={`px-2 py-1 rounded border ${filter === id ? "border-[var(--rf-accent)]" : "border-[var(--rf-border)]"}`}
              >
                <span className={colour}>{t(label)}</span> · {summary.counts[id]}
              </button>
            ))}
          </div>
        )}
      </div>

      {data?.result && (
        <div className="rf-panel rounded-xl p-3 space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative flex-1 min-w-[12rem]">
              <Search className="w-3.5 h-3.5 absolute left-2 top-1/2 -translate-y-1/2 text-[var(--rf-text-dim)]" />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder={t("Search by name, family or folder...")}
                aria-label={t("Search the library")}
                className="rf-input w-full pl-7 pr-2 py-1"
              />
            </div>
            {removable.length > 0 && (
              <button
                type="button"
                onClick={() => selectPaths(removable.map((item) => item.path))}
                title={t("Select every file marked Unsupported or Not a model")}
                className="rf-btn-secondary px-3 py-1"
              >
                {t("Select unsupported ({count})", { count: removable.length })}
              </button>
            )}
            <button
              type="button"
              disabled={!shown.length}
              onClick={() => selectPaths(shown.map((item) => item.path))}
              className="rf-btn-secondary px-3 py-1 disabled:opacity-50"
            >
              {t("Select shown ({count})", { count: shown.length })}
            </button>
            {chosen.length > 0 && (
              <button
                type="button"
                onClick={() => setSelected({})}
                className="rf-btn-secondary px-3 py-1"
              >
                {t("Clear selection")}
              </button>
            )}
            <button
              type="button"
              disabled={!chosen.length || busy}
              onClick={() => void remove(chosen)}
              title={chosen.length ? undefined : t("Select files to remove")}
              className="rf-btn-secondary px-3 py-1 disabled:opacity-50"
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
                      className="flex-1 min-w-0 flex items-center gap-2 text-left cursor-pointer"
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
                      <span className="ml-auto shrink-0 font-mono text-[var(--rf-text-dim)]">
                        {item.bytes != null ? formatSize(item.bytes) : ""}
                      </span>
                      <span className={`shrink-0 w-32 text-right ${status?.[2] ?? ""}`}>
                        {t(status?.[1] ?? item.status)}
                      </span>
                    </button>
                    {/* The one thing to do about this file, on its row. */}
                    <span className="shrink-0 w-44 flex justify-end">
                      {item.status === "missing_parts" ? (
                        <button
                          type="button"
                          onClick={() => void downloadMissing(item)}
                          className="rf-btn-secondary px-2 py-0.5"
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
                          className="rf-btn-secondary px-2 py-0.5"
                        >
                          {t("Find a model for it")}
                        </button>
                      ) : item.status === "unsupported" || item.status === "not_model" ? (
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => void remove([item.path])}
                          className="rf-btn-secondary px-2 py-0.5 disabled:opacity-50"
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
          <h3 className="font-semibold">{t("Cleanup preview")}</h3>
          <p className="text-[var(--rf-text-muted)]">
            {t(
              "Files move to a quarantine folder, not to the recycle bin: Restore puts them back. Space is freed only when you empty the quarantine yourself.",
            )}
          </p>
          <ul className="space-y-1">
            {preview.rows.map((row) => (
              <li key={row.path} className="flex flex-wrap gap-x-2">
                <span className="font-medium break-all">{row.name}</span>
                <span className="font-mono text-[var(--rf-text-dim)]">{formatSize(row.bytes)}</span>
                {row.blocked.length > 0 ? (
                  <span className="text-[var(--rf-danger)]">
                    {row.blocked.map((reason) => reasonText(t, reason)).join(" ")}
                  </span>
                ) : (
                  <span className="text-emerald-400">{t("Will move")}</span>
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
              className="rf-btn-primary px-3 py-1.5 disabled:opacity-50"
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
              className="rf-btn-secondary px-3 py-1.5"
            >
              {t("Cancel")}
            </button>
          </div>
        </div>
      )}

      {(data?.quarantine?.length ?? 0) > 0 && (
        <div className="rf-panel rounded-xl p-4 space-y-2">
          <h3 className="font-semibold">{t("Quarantine")}</h3>
          {data?.quarantine.map((batch) => (
            <div key={batch.batch} className="flex flex-wrap items-center gap-2">
              <span className="font-mono">{batch.batch}</span>
              <span className="text-[var(--rf-text-dim)]">
                {batch.files.length === 1
                  ? t("1 file · {size}", { size: formatSize(batch.bytes) })
                  : t("{count} files · {size}", {
                      count: batch.files.length,
                      size: formatSize(batch.bytes),
                    })}
              </span>
              <button
                type="button"
                onClick={() => void restore(batch.batch)}
                className="text-[var(--rf-accent-text)] hover:underline flex items-center gap-1 cursor-pointer"
              >
                <RotateCcw className="w-3 h-3" />
                {t("Restore")}
              </button>
            </div>
          ))}
        </div>
      )}

      {(data?.result?.roots ?? []).some((root) => root.state === "missing_drive") && (
        <div className="rf-panel rounded-xl p-4 space-y-1">
          <h3 className="font-semibold">{t("Folders on a drive that is not connected")}</h3>
          {data?.result?.roots
            .filter((root) => root.state === "missing_drive")
            .map((root) => (
              <div key={root.path} className="break-all text-[var(--rf-text-muted)]">
                {root.path}
              </div>
            ))}
        </div>
      )}
    </div>
  );
};
