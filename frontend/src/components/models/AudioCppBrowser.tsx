import { useEffect, useEffectEvent, useRef, useState } from "react";
import { Check, Cpu, Download, HardDrive, Loader2, RefreshCw, Trash2, X } from "lucide-react";

import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

interface AudioCppPackage {
  id: string;
  name: string;
  precision: string;
  total_bytes?: number | null;
  missing_bytes?: number | null;
  weight_bytes?: number | null;
  vram_bytes?: number | null;
  default: boolean;
  installed: boolean;
  gated: boolean;
  /** What the package does in RF and where: Create or the Editor's audio tools. */
  uses: { task: string; label: string; place: "create" | "editor" }[];
  /** A part the family's models load (VAE, text model, vocoder), not a model. */
  component: boolean;
  /** Whether its files exist on Hugging Face, once checked (null: not checked). */
  available?: boolean | null;
  /** The server's download state for this package. */
  download?: {
    phase: string;
    done?: number;
    total?: number;
    bytes?: number;
    size?: number;
    file?: string;
    error?: string;
  };
}

function formatBytes(bytes: number) {
  if (bytes >= 2 ** 30) return `${(bytes / 2 ** 30).toFixed(1)} GB`;
  if (bytes >= 2 ** 20) return `${(bytes / 2 ** 20).toFixed(0)} MB`;
  return `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

/** "file 2/3 · 1.2 GB of 3.4 GB" for a running download. */
function downloadText(download: NonNullable<AudioCppPackage["download"]>) {
  const parts: string[] = [];
  if (download.total)
    parts.push(`${Math.min((download.done ?? 0) + 1, download.total)}/${download.total}`);
  if (download.size)
    parts.push(`${formatBytes(download.bytes ?? 0)} / ${formatBytes(download.size)}`);
  return parts.join(" · ");
}

interface AudioCppFamily {
  family: string;
  name: string;
  description: string;
  category: string;
  tasks: string[];
  languages: string[];
  status: string;
  /** Backends audio.cpp lists for the family; empty when it lists none. */
  backends: string[];
  adapters: boolean;
  /** Why RF does not run the family yet, or null. */
  limitation: string | null;
  packages: AudioCppPackage[];
}

const STATUS_LABELS: Record<string, string> = {
  experimental: "Experimental",
  community: "Community",
  testing: "Testing",
  wip: "Work in progress",
};

interface AudioCppState {
  runtime: { tag: string; backend: string; directory: string } | null;
  /** The newest release (checked every few hours online), or null. */
  latest?: string | null;
  install: { phase: string; message: string; done: number; total: number; error: string | null };
  backend: string;
  running: boolean;
  gpu_vram_bytes?: number | null;
  families: AudioCppFamily[];
}

// audio.cpp spec categories, in the order shown; Create runs text to speech.
const CATEGORIES = [
  "tts",
  "audio_generation",
  "voice_conversion",
  "audio_tools",
  "asr",
  "speech_analysis",
];

/** audio.cpp's runtime and its models, read from audio.cpp's own model specs. */
export function AudioCppBrowser({
  query,
  refreshTick = 0,
}: {
  query: string;
  refreshTick?: number;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [state, setState] = useState<AudioCppState | null>(null);
  const [busy, setBusy] = useState<Record<string, boolean>>({});

  const refresh = async () => {
    try {
      setState(await apiFetch<AudioCppState>("/api/v1/audio-cpp"));
      setLoadError(null);
    } catch (error) {
      setLoadError(error instanceof Error ? error.message : t("Failed"));
    }
  };
  const load = useEffectEvent(refresh);
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- the loader fetches before it sets state
    void load();
  }, [refreshTick]);

  const packages = state?.families.flatMap((family) => family.packages) || [];
  const downloading = packages.filter((pkg) => pkg.download?.phase === "downloading");
  const installing = ["checking", "downloading", "unpacking"].includes(state?.install.phase || "");
  // Downloads run on the server: the page follows them while any runs, including
  // after leaving the page and coming back.
  const anyBusy = installing || downloading.length > 0 || Object.values(busy).some(Boolean);
  useEffect(() => {
    if (!anyBusy) return;
    const timer = window.setInterval(() => void load(), 1500);
    return () => window.clearInterval(timer);
  }, [anyBusy]);

  // Report each download's end once, when it stops running.
  const seen = useRef<Record<string, string>>({});
  const report = useEffectEvent((pkgs: AudioCppPackage[]) => {
    let installed = false;
    for (const pkg of pkgs) {
      const phase = pkg.download?.phase || "idle";
      const before = seen.current[pkg.id];
      seen.current[pkg.id] = phase;
      if (before !== "downloading" || phase === "downloading") continue;
      if (phase === "ready") installed = true;
      else if (phase === "failed")
        pushToast("error", `${pkg.name}: ${pkg.download?.error || t("Failed")}`);
      else if (phase === "cancelled") pushToast("info", t("Download cancelled."));
    }
    if (installed) {
      pushToast("success", t("Installed. It is listed under Create or the Editor."));
      void refreshBootstrap();
    }
  });
  useEffect(() => {
    if (state) report(state.families.flatMap((family) => family.packages));
  }, [state]);

  const installRuntime = async () => {
    try {
      await apiFetch("/api/v1/audio-cpp/runtime/install", { method: "POST" });
      void refresh();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const installPackage = async (id: string) => {
    setBusy((cur) => ({ ...cur, [id]: true }));
    try {
      await apiFetch(`/api/v1/audio-cpp/packages/${encodeURIComponent(id)}/install`, {
        method: "POST",
      });
      seen.current[id] = "downloading";
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setBusy((cur) => ({ ...cur, [id]: false }));
      void refresh();
    }
  };

  const checkAvailability = async (id: string) => {
    setBusy((cur) => ({ ...cur, [id]: true }));
    try {
      await apiFetch(`/api/v1/audio-cpp/packages/${encodeURIComponent(id)}/availability`);
      await refresh();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setBusy((cur) => ({ ...cur, [id]: false }));
    }
  };

  const cancelPackage = async (id: string) => {
    try {
      await apiFetch(`/api/v1/audio-cpp/packages/${encodeURIComponent(id)}/cancel`, {
        method: "POST",
      });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      void refresh();
    }
  };

  const removePackage = async (id: string) => {
    try {
      await apiFetch(`/api/v1/audio-cpp/packages/${encodeURIComponent(id)}`, { method: "DELETE" });
      void refreshBootstrap();
      void refresh();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  if (loadError && !state) {
    return (
      <div role="alert" className="rf-panel rounded-lg p-4 text-sm space-y-2">
        <p>{loadError}</p>
        <button
          type="button"
          className="rf-btn-secondary px-3 py-1.5"
          onClick={() => void refresh()}
        >
          {t("Retry")}
        </button>
      </div>
    );
  }
  if (!state) {
    return <div className="text-xs text-[var(--rf-text-muted)]">{t("Loading...")}</div>;
  }

  const needle = query.trim().toLowerCase();
  const families = state.families.filter(
    (family) =>
      !needle ||
      family.name.toLowerCase().includes(needle) ||
      family.description.toLowerCase().includes(needle) ||
      family.packages.some(
        (pkg) => pkg.name.toLowerCase().includes(needle) || pkg.id.toLowerCase().includes(needle),
      ),
  );
  const categoryLabel = (category: string) =>
    ({
      tts: t("Text to speech"),
      audio_generation: t("Music and sound"),
      voice_conversion: t("Voice conversion"),
      audio_tools: t("Audio tools"),
      asr: t("Speech recognition"),
      speech_analysis: t("Speech analysis"),
    })[category] || category;

  return (
    <div className="space-y-4">
      {loadError && (
        <div
          role="alert"
          className="rf-panel rounded-lg p-3 text-sm flex flex-wrap gap-2 items-center"
        >
          <p className="flex-1">{loadError}</p>
          <button
            type="button"
            className="rf-btn-secondary px-3 py-1.5"
            onClick={() => void refresh()}
          >
            {t("Retry")}
          </button>
        </div>
      )}
      {state.runtime && families.length === 0 && (
        <p role="status" className="text-sm text-[var(--rf-text-muted)]">
          {t("No results")}
        </p>
      )}
      <section className="rf-panel rounded-xl p-4 space-y-2 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-sm font-semibold">audio.cpp</div>
            <div className="text-[var(--rf-text-muted)]">
              {state.runtime
                ? t("Installed: {tag} ({backend})", {
                    tag: state.runtime.tag,
                    backend: state.runtime.backend,
                  }) +
                  (state.latest
                    ? " · " +
                      (state.latest === state.runtime.tag
                        ? t("Up to date")
                        : t("Update available: {tag}", { tag: state.latest }))
                    : "")
                : t("Runs audio models ComfyUI does not: text to speech and more.")}
            </div>
          </div>
          <button
            disabled={installing}
            onClick={() => void installRuntime()}
            className="rf-btn-primary px-3 py-1.5 flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
          >
            {installing ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : state.runtime ? (
              <RefreshCw className="w-3.5 h-3.5" />
            ) : (
              <Download className="w-3.5 h-3.5" />
            )}
            {state.runtime ? t("Update audio.cpp") : t("Install audio.cpp")}
          </button>
        </div>
        <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
          {t("Each package shows download size and estimated VRAM (weights plus runtime buffers).")}
          {state.gpu_vram_bytes != null && (
            <>
              {" · "}
              {t("Detected GPU VRAM: {vram}", { vram: formatBytes(state.gpu_vram_bytes) })}
            </>
          )}
        </p>
        {(installing || state.install.phase === "failed") && (
          <div
            className={
              state.install.phase === "failed"
                ? "text-[var(--rf-danger)]"
                : "text-[var(--rf-text-muted)]"
            }
          >
            {state.install.message}
            {state.install.total > 0 &&
              installing &&
              ` · ${Math.round((100 * state.install.done) / state.install.total)}%`}
          </div>
        )}
      </section>

      {CATEGORIES.map((category) => {
        const rows = families.filter((family) => family.category === category);
        if (rows.length === 0) return null;
        return (
          <section key={category} className="space-y-2">
            <h3 className="text-xs font-semibold text-[var(--rf-text-muted)]">
              {categoryLabel(category)}
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2.5">
              {rows.map((family) => (
                <div key={family.family} className="rf-panel rounded-xl p-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold">{family.name}</span>
                    <span className="flex gap-1 shrink-0 text-[0.625rem]">
                      {family.adapters && (
                        <span className="rounded px-1.5 py-0.5 bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)]">
                          {t("Adapters")}
                        </span>
                      )}
                      {family.status && family.status !== "supported" && (
                        <span className="rounded px-1.5 py-0.5 bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)]">
                          {t(STATUS_LABELS[family.status] || family.status)}
                        </span>
                      )}
                    </span>
                  </div>
                  <div className="text-[var(--rf-text-muted)] line-clamp-3">
                    {family.description}
                  </div>
                  {family.limitation && (
                    <div className="text-[0.6875rem] text-[var(--rf-danger)]">
                      {t(family.limitation)}
                    </div>
                  )}
                  {family.backends.length > 0 &&
                    state.runtime &&
                    !family.backends.includes(state.runtime.backend) && (
                      <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {t("audio.cpp lists it for {backends}; it may not run on {backend}.", {
                          backends: family.backends.join(", "),
                          backend: state.runtime.backend,
                        })}
                      </div>
                    )}
                  <div className="space-y-1.5">
                    {family.packages.map((pkg) => {
                      const sizeBytes = pkg.installed ? pkg.total_bytes : pkg.missing_bytes;
                      const gpuBytes = state.gpu_vram_bytes ?? null;
                      const fitsVram =
                        gpuBytes !== null && pkg.vram_bytes != null
                          ? pkg.vram_bytes <= gpuBytes * 0.95
                          : null;
                      return (
                        <div key={pkg.id} className="flex items-center justify-between gap-2">
                          <span className="min-w-0" title={pkg.id}>
                            <span className="flex flex-wrap items-center gap-1">
                              <span className="truncate font-medium">{pkg.name}</span>
                              {pkg.precision && (
                                <span className="px-1 py-0.5 rounded bg-[var(--rf-bg-input)] text-[0.625rem] uppercase text-[var(--rf-text-muted)]">
                                  {pkg.precision}
                                </span>
                              )}
                              {pkg.gated && (
                                <span className="text-[0.625rem] text-[var(--rf-text-dim)]">
                                  · {t("needs a Hugging Face token")}
                                </span>
                              )}
                            </span>
                            <span className="flex flex-wrap items-center gap-2 text-[0.6875rem] text-[var(--rf-text-muted)]">
                              <span className="inline-flex items-center gap-1">
                                <HardDrive className="w-3 h-3 shrink-0" />
                                {sizeBytes == null
                                  ? t("Size unavailable")
                                  : sizeBytes === 0
                                    ? "0 MB"
                                    : formatBytes(sizeBytes)}
                              </span>
                              {!pkg.component && pkg.vram_bytes != null && (
                                <span
                                  className={`inline-flex items-center gap-1 ${
                                    fitsVram === false ? "text-[var(--rf-warning,#f59e0b)]" : ""
                                  }`}
                                  title={
                                    fitsVram === false
                                      ? t("Uses system RAM, slower")
                                      : t("Estimated VRAM")
                                  }
                                >
                                  <Cpu className="w-3 h-3 shrink-0" />~{formatBytes(pkg.vram_bytes)}
                                </span>
                              )}
                            </span>
                            {pkg.component && (
                              <span className="block truncate text-[0.625rem] text-[var(--rf-text-dim)]">
                                {t(
                                  "A part this family's models load; download it together with a model.",
                                )}
                              </span>
                            )}
                            {pkg.uses.length > 0 &&
                              (() => {
                                const uses = pkg.uses
                                  .map(
                                    (use) =>
                                      `${t(use.label)} (${use.place === "create" ? t("Create") : t("Editor")})`,
                                  )
                                  .join(" · ");
                                // Narrow windows cut the line; the full list is in the tooltip.
                                return (
                                  <span
                                    className="block truncate text-[0.625rem] text-[var(--rf-text-dim)]"
                                    title={uses}
                                  >
                                    {uses}
                                  </span>
                                );
                              })()}
                          </span>
                          {pkg.installed ? (
                            <span className="flex items-center gap-1.5 shrink-0">
                              <Check className="w-3.5 h-3.5 text-[var(--rf-success,#4ade80)]" />
                              <button
                                onClick={() => void removePackage(pkg.id)}
                                title={t("Remove")}
                                className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            </span>
                          ) : pkg.download?.phase === "downloading" ? (
                            <span className="flex items-center gap-1.5 shrink-0">
                              <span className="flex items-center gap-1 text-[0.625rem] text-[var(--rf-text-muted)] tabular-nums">
                                <Loader2 className="w-3 h-3 animate-spin" />
                                {downloadText(pkg.download) || t("Downloading...")}
                              </span>
                              <button
                                onClick={() => void cancelPackage(pkg.id)}
                                title={t("Cancel download")}
                                aria-label={t("Cancel download")}
                                className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
                              >
                                <X className="w-3.5 h-3.5" />
                              </button>
                            </span>
                          ) : pkg.available === false ? (
                            <span className="flex items-center gap-1.5 shrink-0">
                              <span
                                className="text-[0.625rem] text-[var(--rf-text-dim)]"
                                title={pkg.download?.error || undefined}
                              >
                                {t("Not on Hugging Face")}
                              </span>
                              <button
                                type="button"
                                className="rf-btn-secondary px-1.5 py-0.5 disabled:opacity-50"
                                onClick={() => void checkAvailability(pkg.id)}
                                disabled={busy[pkg.id]}
                              >
                                {t("Refresh")}
                              </button>
                            </span>
                          ) : (
                            <button
                              disabled={busy[pkg.id]}
                              onClick={() => void installPackage(pkg.id)}
                              title={
                                pkg.download?.phase === "failed" ? pkg.download.error : undefined
                              }
                              className="rf-btn-secondary px-2 py-0.5 flex items-center gap-1 shrink-0 cursor-pointer disabled:opacity-50"
                            >
                              {busy[pkg.id] ? (
                                <Loader2 className="w-3 h-3 animate-spin" />
                              ) : (
                                <Download className="w-3 h-3" />
                              )}
                              {pkg.download?.phase === "failed" ||
                              pkg.download?.phase === "cancelled"
                                ? t("Retry")
                                : t("Download")}
                            </button>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
              ))}
            </div>
          </section>
        );
      })}
    </div>
  );
}
