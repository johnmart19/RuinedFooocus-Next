import { useEffect, useEffectEvent, useState } from "react";
import { Check, Download, Loader2, RefreshCw, Trash2 } from "lucide-react";

import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

interface AudioCppPackage {
  id: string;
  name: string;
  precision: string;
  default: boolean;
  installed: boolean;
  gated: boolean;
  /** What the package does in RF and where: Create or the Editor's audio tools. */
  uses: { task: string; label: string; place: "create" | "editor" }[];
  /** A part the family's models load (VAE, text model, vocoder), not a model. */
  component: boolean;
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
  install: { phase: string; message: string; done: number; total: number; error: string | null };
  backend: string;
  running: boolean;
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
export function AudioCppBrowser({ query }: { query: string }) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const [state, setState] = useState<AudioCppState | null>(null);
  const [busy, setBusy] = useState<Record<string, boolean>>({});
  const [progress, setProgress] = useState<Record<string, string>>({});

  const refresh = async () => {
    try {
      setState(await apiFetch<AudioCppState>("/api/v1/audio-cpp"));
    } catch {
      setState(null);
    }
  };
  const load = useEffectEvent(refresh);
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- the loader fetches before it sets state
    void load();
  }, []);

  const installing = ["checking", "downloading", "unpacking"].includes(state?.install.phase || "");
  const anyBusy = installing || Object.values(busy).some(Boolean);
  useEffect(() => {
    if (!anyBusy) return;
    const timer = window.setInterval(() => void load(), 1500);
    return () => window.clearInterval(timer);
  }, [anyBusy]);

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
      // Poll until done; stop when the download stops progressing (the backend
      // restarted, or the transfer stalled) instead of waiting forever.
      let lastDone = -1;
      let stalledSince = Date.now();
      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        const status = await apiFetch<{
          phase: string;
          error?: string;
          installed: boolean;
          done?: number;
          total?: number;
        }>(`/api/v1/audio-cpp/packages/${encodeURIComponent(id)}`);
        if (status.phase === "failed") throw new Error(status.error || t("Failed"));
        if (status.installed && status.phase !== "downloading") break;
        if (status.phase !== "downloading") throw new Error(t("The download stopped."));
        if ((status.done ?? 0) !== lastDone) {
          lastDone = status.done ?? 0;
          stalledSince = Date.now();
          setProgress((cur) => ({ ...cur, [id]: `${status.done ?? 0}/${status.total ?? "?"}` }));
        } else if (Date.now() - stalledSince > 30 * 60 * 1000) {
          throw new Error(t("The download stopped."));
        }
      }
      pushToast("success", t("Installed. It is listed under Create or the Editor."));
      void refreshBootstrap();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setBusy((cur) => ({ ...cur, [id]: false }));
      setProgress((cur) => ({ ...cur, [id]: "" }));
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

  if (!state) {
    return <div className="text-xs text-[var(--rf-text-muted)]">{t("Loading...")}</div>;
  }

  const needle = query.trim().toLowerCase();
  const families = state.families.filter(
    (family) =>
      !needle ||
      family.name.toLowerCase().includes(needle) ||
      family.description.toLowerCase().includes(needle),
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
      <section className="rf-panel rounded-xl p-4 space-y-2 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <div className="text-sm font-semibold">audio.cpp</div>
            <div className="text-[var(--rf-text-muted)]">
              {state.runtime
                ? t("Installed: {tag} ({backend})", {
                    tag: state.runtime.tag,
                    backend: state.runtime.backend,
                  })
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
                  <div className="space-y-1">
                    {family.packages.map((pkg) => (
                      <div key={pkg.id} className="flex items-center justify-between gap-2">
                        <span className="min-w-0" title={pkg.id}>
                          <span className="block truncate">
                            {pkg.name}
                            {pkg.gated ? ` · ${t("needs a Hugging Face token")}` : ""}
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
                        ) : (
                          <button
                            disabled={busy[pkg.id]}
                            onClick={() => void installPackage(pkg.id)}
                            className="rf-btn-secondary px-2 py-0.5 flex items-center gap-1 shrink-0 cursor-pointer disabled:opacity-50"
                          >
                            {busy[pkg.id] ? (
                              <Loader2 className="w-3 h-3 animate-spin" />
                            ) : (
                              <Download className="w-3 h-3" />
                            )}
                            {busy[pkg.id] && progress[pkg.id] ? progress[pkg.id] : t("Download")}
                          </button>
                        )}
                      </div>
                    ))}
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
