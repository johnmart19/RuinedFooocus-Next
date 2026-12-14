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
}

interface AudioCppFamily {
  family: string;
  name: string;
  description: string;
  category: string;
  tasks: string[];
  languages: string[];
  packages: AudioCppPackage[];
}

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
      for (;;) {
        await new Promise((resolve) => setTimeout(resolve, 1500));
        const status = await apiFetch<{ phase: string; error?: string; installed: boolean }>(
          `/api/v1/audio-cpp/packages/${encodeURIComponent(id)}`,
        );
        if (status.phase === "failed") throw new Error(status.error || t("Failed"));
        if (status.installed && status.phase !== "downloading") break;
      }
      pushToast("success", t("Installed. It is listed under Create or the Editor."));
      void refreshBootstrap();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setBusy((cur) => ({ ...cur, [id]: false }));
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
              {category === "speech_analysis" && (
                <span className="font-normal"> · {t("download only")}</span>
              )}
            </h3>
            <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2.5">
              {rows.map((family) => (
                <div key={family.family} className="rf-panel rounded-xl p-3 space-y-2 text-xs">
                  <div className="font-semibold">{family.name}</div>
                  <div className="text-[var(--rf-text-muted)] line-clamp-3">
                    {family.description}
                  </div>
                  <div className="space-y-1">
                    {family.packages.map((pkg) => (
                      <div key={pkg.id} className="flex items-center justify-between gap-2">
                        <span className="truncate" title={pkg.id}>
                          {pkg.name}
                          {pkg.gated ? ` · ${t("needs a Hugging Face token")}` : ""}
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
                            {t("Download")}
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
