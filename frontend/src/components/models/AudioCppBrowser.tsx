import { useEffect, useEffectEvent, useRef, useState } from "react";
import { Check, Download, Loader2, RefreshCw, Trash2, X } from "lucide-react";

import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { formatSize } from "@/lib/formatSize";
import { RfSelect } from "@/components/RfSelect";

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
  /** The parts it needs; its download brings them along. */
  parts: {
    id: string;
    name: string;
    installed: boolean;
    downloading: boolean;
    missing_bytes?: number | null;
  }[];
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

const formatBytes = formatSize;

// Quantization and file-format words: what differs between variants of one model.
const QUANT_WORDS =
  /\b(?:GGUF|HF|Safetensors|Native|Orig(?:inal)?(?:-Dtype)?|Experts|Backbone|I?Q\d+(?:_[A-Z0-9]+)*|F16|F32|FP16|FP8|BF16|bfloat16|float16|float32)\b/gi;

/** A package's model name without its quantization: "Cohere Transcribe GGUF Q8_0" -> "Cohere Transcribe". */
function packageBase(name: string) {
  return name
    .replace(/\(([^)]*)\)/g, (whole, inner: string) =>
      /Q\d|mmproj|experimental|F16|BF16/i.test(inner) ? "" : whole,
    )
    .replace(QUANT_WORDS, "")
    .replace(/\(\s*\)/g, "")
    .replace(/\s*\/\s*(?=\/|$)/g, "")
    .replace(/\s{2,}/g, " ")
    .replace(/[\s/·,-]+$/, "")
    .trim();
}

const PRECISION_LABELS: Record<string, string> = { ORIG: "Original", NATIVE: "Original" };

/** The quantization a variant is: its precision, or what its name adds to the model
 *  name when another variant of the model shares that precision. */
function variantName(pkg: AudioCppPackage, group: AudioCppPackage[] = []) {
  const precision = (pkg.precision || "").toUpperCase();
  const shared = group.filter((other) => (other.precision || "").toUpperCase() === precision);
  const extra = pkg.name
    .replace(packageBase(pkg.name), "")
    .replace(/\b(?:GGUF|HF|Safetensors)\b/gi, "")
    .replace(/\s{2,}/g, " ")
    .trim();
  if (shared.length > 1 && extra) return extra;
  return PRECISION_LABELS[precision] || precision || extra || pkg.name;
}

/** What a version's weights are, in plain words; null when unknown. Describes the
 *  version itself, not its place among the others (a Q3 is not always the smallest). */
function qualityNote(precision: string): string | null {
  const value = precision.toLowerCase();
  if (/^(f32|fp32|float32|f16|fp16|float16|bf16|bfloat16|orig|native)/.test(value))
    return "Full precision: the reference quality";
  if (/^q8/.test(value)) return "8-bit: close to full precision";
  if (/^q[56]/.test(value)) return "5- or 6-bit: small quality loss";
  if (/^i?q4/.test(value)) return "4-bit: some quality loss";
  if (/^i?q3/.test(value)) return "3-bit: clear quality loss";
  if (/^i?q[12]/.test(value)) return "2-bit or less: large quality loss";
  return null;
}

type SupportTab = "supported" | "experimental" | "unsupported";
const SUPPORT_TABS: [SupportTab, string][] = [
  ["supported", "Supported"],
  ["experimental", "Experimental"],
  ["unsupported", "Not supported"],
];
const TAB_HINTS: Record<SupportTab, string> = {
  supported: "Verified on this kind of GPU: every function the app offers works.",
  experimental: "Runs, with limits noted on each model.",
  unsupported: "Cannot run on this computer; each model says why.",
};
// Where a family runs here, fastest first: a native GPU build, then Vulkan, then CPU.
const BACKEND_GROUPS: [string, string[]][] = [
  ["GPU (CUDA / ROCm)", ["cuda", "rocm", "hip", "metal"]],
  ["GPU (Vulkan)", ["vulkan"]],
  ["CPU", ["cpu"]],
];

// Models a family shows before "Show more"; installed and downloading ones always show.
const FIRST_MODELS = 3;

/** The models (and parts) of a family, each with its quantizations together. */
function groupPackages(packages: AudioCppPackage[]) {
  const groups = new Map<string, AudioCppPackage[]>();
  for (const pkg of packages) {
    const key = `${pkg.component ? "part:" : ""}${packageBase(pkg.name).toLowerCase()}`;
    groups.set(key, [...(groups.get(key) || []), pkg]);
  }
  return [...groups.values()];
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
  /** The package audio.cpp suggests for the family, or null. */
  recommended: string | null;
  /** RF's verification: all functions work, some do, or it cannot run here. */
  support: SupportTab;
  /** Why (unsupported), what is limited (experimental), or a usage note. */
  support_note: string;
  /** The backend it runs on here: the installed build's, or cpu. */
  runs_on: string;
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
  // The quantization chosen in each model's menu, by its first package id.
  const [picked, setPicked] = useState<Record<string, string>>({});
  // Families showing all their models.
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [tab, setTab] = useState<SupportTab>("supported");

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

  const usesText = (uses: AudioCppPackage["uses"]) =>
    uses
      .map((use) => `${t(use.label)} (${use.place === "create" ? t("Create") : t("Editor")})`)
      .join(" · ");

  // What a package needs besides itself, and its warnings; its uses only where they
  // differ from the family's.
  const packageNotes = (pkg: AudioCppPackage, familyUses: string) => {
    const gpuBytes = state?.gpu_vram_bytes ?? null;
    const fitsVram =
      gpuBytes !== null && pkg.vram_bytes != null ? pkg.vram_bytes <= gpuBytes * 0.95 : null;
    const uses = usesText(pkg.uses);
    return (
      <>
        {uses && uses !== familyUses && (
          <span className="block text-[0.625rem] text-[var(--rf-text-dim)]">{uses}</span>
        )}
        {pkg.parts.length > 0 && (
          <span className="block truncate text-[0.625rem] text-[var(--rf-text-dim)]">
            {t("Includes: {parts}", { parts: pkg.parts.map((part) => part.name).join(", ") })}
          </span>
        )}
        {pkg.gated && (
          <span className="block text-[0.625rem] text-[var(--rf-text-dim)]">
            {t("needs a Hugging Face token")}
          </span>
        )}
        {fitsVram === false && (
          <span className="block text-[0.625rem] text-[var(--rf-warning,#f59e0b)]">
            {t("Uses system RAM, slower")}
          </span>
        )}
      </>
    );
  };

  // A package's download controls: Download, progress and Cancel, or installed and Remove.
  const packageControls = (pkg: AudioCppPackage) => {
    // Ready only with its parts; a part still downloading counts as its download.
    const ready = pkg.installed && pkg.parts.every((part) => part.installed);
    const partsDownloading = pkg.parts.some((part) => part.downloading);
    return ready ? (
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
    ) : pkg.download?.phase === "downloading" || partsDownloading ? (
      <span className="flex items-center gap-1.5 shrink-0">
        <span className="flex items-center gap-1 text-[0.625rem] text-[var(--rf-text-muted)] tabular-nums">
          <Loader2 className="w-3 h-3 animate-spin" />
          {(pkg.download && downloadText(pkg.download)) || t("Downloading...")}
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
        title={pkg.download?.phase === "failed" ? pkg.download.error : undefined}
        className="rf-btn-secondary px-2 py-0.5 flex items-center gap-1 shrink-0 cursor-pointer disabled:opacity-50"
      >
        {busy[pkg.id] ? (
          <Loader2 className="w-3 h-3 animate-spin" />
        ) : (
          <Download className="w-3 h-3" />
        )}
        {pkg.download?.phase === "failed" || pkg.download?.phase === "cancelled"
          ? t("Retry")
          : pkg.installed
            ? t("Download parts")
            : t("Download")}
      </button>
    );
  };

  // One model: its name and download controls on one line; a menu of its
  // quantizations only when it has several (each with its size); then the chosen
  // one's VRAM and size, and its notes.
  const variantGroup = (
    group: AudioCppPackage[],
    familyUses: string,
    suggested: boolean,
    blocked = false,
  ) => {
    const key = group[0].id;
    const gpu = state?.gpu_vram_bytes ?? null;
    const fitting = gpu
      ? group.filter((pkg) => pkg.vram_bytes != null && pkg.vram_bytes <= gpu * 0.95)
      : [];
    // The suggestion: the largest that fits this GPU; without a known GPU, Q8_0
    // (near full quality at half the size), else audio.cpp's default, else the smallest.
    const bySize = [...group].sort((a, b) => (a.vram_bytes ?? 0) - (b.vram_bytes ?? 0));
    const recommended =
      fitting.sort((a, b) => (b.vram_bytes ?? 0) - (a.vram_bytes ?? 0))[0] ||
      (gpu === null ? group.find((pkg) => /^q8/i.test(pkg.precision)) : undefined) ||
      group.find((pkg) => pkg.default) ||
      bySize[0];
    const chosen =
      group.find((pkg) => pkg.id === picked[key]) ||
      group.find((pkg) => pkg.installed) ||
      group.find((pkg) => pkg.download?.phase === "downloading") ||
      recommended;
    // What a download takes on disk: the package and the parts it still needs.
    const size = (pkg: AudioCppPackage) => {
      const own = pkg.installed ? pkg.total_bytes : pkg.missing_bytes;
      if (own == null) return null;
      return (
        own +
        pkg.parts.reduce((sum, part) => sum + (part.installed ? 0 : (part.missing_bytes ?? 0)), 0)
      );
    };
    const sizeOf = (pkg: AudioCppPackage) => {
      const bytes = size(pkg);
      return bytes != null ? formatSize(bytes) : null;
    };
    const label = (pkg: AudioCppPackage) =>
      [
        variantName(pkg, group),
        sizeOf(pkg),
        pkg.installed ? t("installed") : null,
        gpu !== null && pkg.id === recommended.id ? t("best fit for your GPU") : null,
      ]
        .filter(Boolean)
        .join(" · ");
    const details = [
      group.length === 1 ? variantName(chosen, group) : null,
      chosen.vram_bytes == null
        ? null
        : gpu !== null
          ? t("~{vram} VRAM of {total}", {
              vram: formatSize(chosen.vram_bytes),
              total: formatSize(gpu),
            })
          : `~${formatSize(chosen.vram_bytes)} VRAM`,
      sizeOf(chosen),
    ].filter(Boolean);
    const name = packageBase(group[0].name) || group[0].name;
    return (
      <div key={key} className="rounded-lg border border-[var(--rf-border)] p-2 space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="min-w-0">
            <span className="flex items-center gap-1.5 min-w-0">
              <span className="font-medium truncate" title={name}>
                {name}
              </span>
              {suggested && (
                <span
                  className="shrink-0 rounded px-1.5 py-0.5 text-[0.625rem] bg-[var(--rf-accent-soft,rgba(234,88,12,0.15))] text-[var(--rf-accent)]"
                  title={t("The model audio.cpp suggests for this family")}
                >
                  {t("Suggested")}
                </span>
              )}
            </span>
            <span className="block text-[0.6875rem] text-[var(--rf-text-muted)] tabular-nums">
              {details.join(" · ")}
            </span>
          </span>
          {/* A model that cannot run here offers no download; one installed can be removed. */}
          <span className="shrink-0">
            {blocked && !chosen.installed ? null : packageControls(chosen)}
          </span>
        </div>
        {group.length > 1 && (
          <RfSelect
            size="sm"
            value={chosen.id}
            onChange={(id) => setPicked((prev) => ({ ...prev, [key]: id }))}
            options={group.map((pkg) => ({ value: pkg.id, label: label(pkg) }))}
            className="w-full"
            ariaLabel={t("Quantization")}
          />
        )}
        {qualityNote(chosen.precision) && (
          <div className="text-[0.625rem] text-[var(--rf-text-dim)]">
            {t(qualityNote(chosen.precision) ?? "")}
          </div>
        )}
        <div className="space-y-0.5" title={chosen.id}>
          {packageNotes(chosen, familyUses)}
        </div>
      </div>
    );
  };

  const familyCard = (family: AudioCppFamily) => (
    <div key={family.family} className="rf-panel rounded-xl p-3 space-y-2 text-xs">
      <div className="flex items-center justify-between gap-2">
        <span className="font-semibold">{family.name}</span>
        <span className="flex gap-1 shrink-0 text-[0.625rem]">
          {family.adapters && (
            <span className="rounded px-1.5 py-0.5 bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)]">
              {t("Adapters")}
            </span>
          )}
          {family.status && family.status !== "supported" && family.support !== "unsupported" && (
            <span
              className="rounded px-1.5 py-0.5 bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)]"
              title={t("How audio.cpp itself rates this model")}
            >
              {t("audio.cpp: {status}", {
                status: t(STATUS_LABELS[family.status] || family.status),
              })}
            </span>
          )}
        </span>
      </div>
      <div className="text-[var(--rf-text-muted)] line-clamp-3">{family.description}</div>
      {family.support_note && (
        <div
          className={`text-[0.6875rem] ${
            family.support === "unsupported"
              ? "text-[var(--rf-danger)]"
              : family.support === "experimental"
                ? "text-[var(--rf-warning,#f59e0b)]"
                : "text-[var(--rf-text-dim)]"
          }`}
        >
          {t(family.support_note)}
        </div>
      )}
      {family.limitation && family.limitation !== family.support_note && (
        <div className="text-[0.6875rem] text-[var(--rf-danger)]">{t(family.limitation)}</div>
      )}
      {family.backends.length > 0 &&
        state.runtime &&
        !family.backends.includes(family.runs_on) &&
        // audio.cpp's ROCm build is its HIP port of the CUDA one.
        !(family.runs_on === "hip" && family.backends.includes("cuda")) &&
        // audio.cpp's list of tested backends; RF's verification on this kind of
        // GPU (the Supported tab) outranks it.
        family.support !== "supported" && (
          <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
            {t(
              "audio.cpp builds this model for {backends} only. Your audio.cpp uses {backend}, so it may fail to load.",
              {
                backends: family.backends.join(", ").toUpperCase(),
                backend: family.runs_on.toUpperCase(),
              },
            )}
          </div>
        )}
      {(() => {
        // audio.cpp's suggested model first, so the first choice is the usual one.
        const isSuggested = (group: AudioCppPackage[]) =>
          group.some((pkg) => pkg.id === family.recommended);
        const groups = groupPackages(family.packages.filter((pkg) => !pkg.component)).sort(
          (a, b) => Number(isSuggested(b)) - Number(isSuggested(a)),
        );
        // The family's uses once; a model repeats them only where they differ.
        const familyUses = usesText(
          groups
            .flat()
            .flatMap((pkg) => pkg.uses)
            .filter(
              (use, index, all) =>
                all.findIndex((other) => other.label === use.label && other.place === use.place) ===
                index,
            ),
        );
        const common = groups.every((group) =>
          group.every((pkg) => usesText(pkg.uses) === familyUses),
        );
        const busyGroup = (group: AudioCppPackage[]) =>
          group.some(
            (pkg) =>
              pkg.installed ||
              pkg.download?.phase === "downloading" ||
              pkg.parts.some((part) => part.downloading),
          );
        const open = expanded[family.family] || groups.length <= FIRST_MODELS + 1;
        const shown = open
          ? groups
          : groups.filter((group, index) => index < FIRST_MODELS || busyGroup(group));
        const hidden = groups.length - shown.length;
        return (
          <>
            {common && familyUses && (
              <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">{familyUses}</div>
            )}
            <div className="space-y-1.5">
              {shown.map((group) =>
                variantGroup(
                  group,
                  common ? familyUses : "",
                  groups.length > 1 && isSuggested(group),
                  family.support === "unsupported",
                ),
              )}
            </div>
            {(hidden > 0 || (open && groups.length > FIRST_MODELS + 1)) && (
              <button
                type="button"
                className="text-[0.6875rem] text-[var(--rf-accent)] hover:underline cursor-pointer"
                onClick={() => setExpanded((prev) => ({ ...prev, [family.family]: !open }))}
              >
                {hidden > 0 ? t("Show {count} more", { count: hidden }) : t("Show fewer")}
              </button>
            )}
          </>
        );
      })()}
    </div>
  );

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
            className={`${
              // Up to date: a quiet button, since nothing needs doing.
              state.runtime && (!state.latest || state.latest === state.runtime.tag)
                ? "rf-btn-secondary"
                : "rf-btn-primary"
            } px-3 py-1.5 flex items-center gap-1.5 cursor-pointer disabled:opacity-50`}
          >
            {installing ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : state.runtime ? (
              <RefreshCw className="w-3.5 h-3.5" />
            ) : (
              <Download className="w-3.5 h-3.5" />
            )}
            {!state.runtime
              ? t("Install audio.cpp")
              : !state.latest || state.latest === state.runtime.tag
                ? t("Reinstall")
                : t("Update audio.cpp")}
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

      <div role="tablist" aria-label={t("audio.cpp support")} className="flex flex-wrap gap-1.5">
        {SUPPORT_TABS.map(([key, label]) => (
          <button
            key={key}
            type="button"
            role="tab"
            aria-selected={tab === key}
            onClick={() => setTab(key)}
            className={`px-3 py-1.5 rounded-lg text-xs cursor-pointer ${
              tab === key
                ? "bg-[var(--rf-accent)] text-white"
                : "bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)]"
            }`}
          >
            {t(label)} ({families.filter((family) => family.support === key).length})
          </button>
        ))}
      </div>
      <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t(TAB_HINTS[tab])}</p>
      {BACKEND_GROUPS.map(([label, backends]) => {
        const inGroup = families.filter(
          (family) => family.support === tab && backends.includes(family.runs_on),
        );
        if (inGroup.length === 0) return null;
        return (
          <section key={label} className="space-y-3">
            <h2 className="text-sm font-semibold">{t(label)}</h2>
            {CATEGORIES.map((category) => {
              const rows = inGroup.filter((family) => family.category === category);
              if (rows.length === 0) return null;
              return (
                <section key={category} className="space-y-2">
                  <h3 className="text-xs font-semibold text-[var(--rf-text-muted)]">
                    {categoryLabel(category)}
                  </h3>
                  <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-2.5">
                    {rows.map((family) => familyCard(family))}
                  </div>
                </section>
              );
            })}
          </section>
        );
      })}
    </div>
  );
}
