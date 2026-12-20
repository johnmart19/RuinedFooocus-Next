import { useEffect, useEffectEvent, useRef, useState } from "react";
import {
  Check,
  Cpu,
  Download,
  HardDrive,
  Loader2,
  RefreshCw,
  Trash2,
  TriangleAlert,
  X,
} from "lucide-react";

import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { formatSize } from "@/lib/formatSize";
import { RfSelect } from "@/components/RfSelect";
import { ModelPlaceholder } from "@/components/models/ModelPlaceholder";
import { JobProgressBar } from "@/components/ui/JobProgressBar";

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
const SUPPORT_LABELS: Record<SupportTab, string> = {
  supported: "Supported",
  experimental: "Experimental",
  unsupported: "Not supported",
};
const SUPPORT_HINTS: Record<SupportTab, string> = {
  supported: "Verified on this kind of GPU: every function the app offers works.",
  experimental: "Runs, with limits noted on each model.",
  unsupported: "Cannot run on this computer; each model says why.",
};
// Where a family runs here, fastest first: a native GPU build, then Vulkan, then CPU.
const BACKEND_ORDER: [string[], string][] = [
  [["cuda", "rocm", "hip", "metal"], "GPU"],
  [["vulkan"], "Vulkan"],
  [["cpu"], "CPU"],
];
const BACKEND_NAMES: Record<string, string> = {
  cuda: "CUDA",
  rocm: "ROCm",
  hip: "ROCm",
  metal: "Metal",
  vulkan: "Vulkan",
  cpu: "CPU",
};
const backendRank = (backend: string) => {
  const index = BACKEND_ORDER.findIndex(([names]) => names.includes(backend));
  return index < 0 ? BACKEND_ORDER.length : index;
};

/** The models of a family, each with its quantizations together; parts are left out. */
function groupPackages(packages: AudioCppPackage[]) {
  const groups = new Map<string, AudioCppPackage[]>();
  for (const pkg of packages) {
    if (pkg.component) continue;
    const key = packageBase(pkg.name).toLowerCase();
    groups.set(key, [...(groups.get(key) || []), pkg]);
  }
  return [...groups.values()];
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
  "talking_video",
  "voice_conversion",
  "audio_tools",
  "asr",
  "speech_analysis",
];

/** What a family is shown as: audio.cpp's category, except that its talking-portrait
 *  models (filed under audio generation) are their own kind, and its "community"
 *  models go by what they do. */
function kindOf(family: AudioCppFamily) {
  if (family.packages.some((pkg) => pkg.uses.some((use) => use.task === "talking")))
    return "talking_video";
  if (CATEGORIES.includes(family.category)) return family.category;
  if (family.tasks.some((task) => ["tts", "clone", "design"].includes(task))) return "tts";
  if (family.tasks.some((task) => ["music", "sfx"].includes(task))) return "audio_generation";
  return "audio_tools";
}

/** A package with all its parts on disk. */
const isReady = (pkg: AudioCppPackage) =>
  pkg.installed && pkg.parts.every((part) => part.installed);
/** A package whose download (or a part's) is running. */
const isDownloading = (pkg: AudioCppPackage) =>
  pkg.download?.phase === "downloading" || pkg.parts.some((part) => part.downloading);

/** What a download takes on disk: the package and the parts it still needs. */
function downloadBytes(pkg: AudioCppPackage) {
  const own = pkg.installed ? pkg.total_bytes : pkg.missing_bytes;
  if (own == null) return null;
  return (
    own + pkg.parts.reduce((sum, part) => sum + (part.installed ? 0 : (part.missing_bytes ?? 0)), 0)
  );
}

/** audio.cpp's runtime and its models, read from audio.cpp's own model specs, shown as
 *  cards with a details panel like the other download pages. */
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
  // The version chosen for each model, by the model's first package id.
  const [picked, setPicked] = useState<Record<string, string>>({});
  // The model chosen in each family, by family id.
  const [pickedModel, setPickedModel] = useState<Record<string, string>>({});
  const [support, setSupport] = useState<SupportTab>("supported");
  const [category, setCategory] = useState("");
  const [installedOnly, setInstalledOnly] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const detailsRef = useRef<HTMLElement>(null);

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
  const downloading = packages.filter(isDownloading);
  const installing = ["checking", "downloading", "unpacking"].includes(state?.install.phase || "");
  // Downloads run on the server: the page follows them while any runs, including
  // after leaving the page and coming back.
  const anyBusy = installing || downloading.length > 0 || Object.values(busy).some(Boolean);
  useEffect(() => {
    if (!anyBusy) return;
    const timer = window.setInterval(() => void load(), 1500);
    return () => window.clearInterval(timer);
  }, [anyBusy]);

  useEffect(() => {
    if (selected && !window.matchMedia("(min-width: 64rem)").matches) {
      detailsRef.current?.scrollIntoView({ block: "start" });
    }
  }, [selected]);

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
    return (
      <p role="status" className="p-3 text-sm text-[var(--rf-text-muted)]">
        {t("Loading...")}
      </p>
    );
  }

  const gpu = state.gpu_vram_bytes ?? null;
  const fitsGpu = (pkg: AudioCppPackage) =>
    gpu === null || pkg.vram_bytes == null ? null : pkg.vram_bytes <= gpu * 0.95;

  const categoryLabel = (name: string) =>
    ({
      tts: t("Text to speech"),
      audio_generation: t("Music and sound"),
      talking_video: t("Talking video"),
      voice_conversion: t("Voice conversion"),
      audio_tools: t("Audio tools"),
      asr: t("Speech recognition"),
      speech_analysis: t("Speech analysis"),
    })[name] || name;
  const backendName = (backend: string) => BACKEND_NAMES[backend] || backend.toUpperCase();

  // A family's models, audio.cpp's suggested one first.
  const familyModels = (family: AudioCppFamily) =>
    groupPackages(family.packages).sort(
      (a, b) =>
        Number(b.some((pkg) => pkg.id === family.recommended)) -
        Number(a.some((pkg) => pkg.id === family.recommended)),
    );
  // The version a model suggests: the largest that fits this GPU; without a known GPU,
  // Q8_0 (near full quality at half the size), else audio.cpp's default, else the smallest.
  const recommendedVersion = (group: AudioCppPackage[]) => {
    const fitting = group
      .filter((pkg) => fitsGpu(pkg) === true)
      .sort((a, b) => (b.vram_bytes ?? 0) - (a.vram_bytes ?? 0));
    const smallest = [...group].sort((a, b) => (a.vram_bytes ?? 0) - (b.vram_bytes ?? 0))[0];
    return (
      fitting[0] ||
      (gpu === null ? group.find((pkg) => /^q8/i.test(pkg.precision)) : undefined) ||
      group.find((pkg) => pkg.default) ||
      smallest
    );
  };
  // What a model shows: the version picked, else the installed or downloading one, else the suggestion.
  const chosenVersion = (group: AudioCppPackage[]) =>
    group.find((pkg) => pkg.id === picked[group[0].id]) ||
    group.find(isReady) ||
    group.find(isDownloading) ||
    group.find((pkg) => pkg.installed) ||
    recommendedVersion(group);
  // What a family shows: the model picked, else one installed or downloading, else the suggested.
  const chosenModel = (family: AudioCppFamily) => {
    const groups = familyModels(family);
    return (
      groups.find((group) => group[0].id === pickedModel[family.family]) ||
      groups.find((group) => group.some((pkg) => pkg.installed || isDownloading(pkg))) ||
      groups[0]
    );
  };
  const familyInstalled = (family: AudioCppFamily) =>
    family.packages.some((pkg) => !pkg.component && pkg.installed);

  const needle = query.trim().toLowerCase();
  const matching = state.families.filter(
    (family) =>
      (!needle ||
        family.name.toLowerCase().includes(needle) ||
        family.description.toLowerCase().includes(needle) ||
        family.packages.some(
          (pkg) => pkg.name.toLowerCase().includes(needle) || pkg.id.toLowerCase().includes(needle),
        )) &&
      (!installedOnly || familyInstalled(family)),
  );
  const inSupport = matching.filter((family) => family.support === support);
  const categories = CATEGORIES.map((name) => ({
    name,
    count: inSupport.filter((family) => kindOf(family) === name).length,
  })).filter((entry) => entry.count > 0);
  // Native GPU builds first, then Vulkan, then CPU; then by kind and name.
  const families = inSupport
    .filter((family) => !category || kindOf(family) === category)
    .sort(
      (a, b) =>
        backendRank(a.runs_on) - backendRank(b.runs_on) ||
        CATEGORIES.indexOf(kindOf(a)) - CATEGORIES.indexOf(kindOf(b)) ||
        a.name.localeCompare(b.name),
    );
  const family = state.families.find((entry) => entry.family === selected) || null;

  const usesOf = (pkgs: AudioCppPackage[]) =>
    pkgs
      .flatMap((pkg) => pkg.uses)
      .filter(
        (use, index, all) =>
          all.findIndex((other) => other.label === use.label && other.place === use.place) ===
          index,
      );

  const progressOf = (pkg: AudioCppPackage) =>
    pkg.download?.size ? Math.min(1, (pkg.download.bytes ?? 0) / pkg.download.size) : null;

  /** A version's main action, full width: Download, progress with Cancel, or Installed. */
  const versionAction = (pkg: AudioCppPackage, blocked: boolean, large = false) => {
    const pad = large ? "py-2" : "py-1.5";
    if (isDownloading(pkg)) {
      const progress = progressOf(pkg);
      return (
        <div className="space-y-1">
          <JobProgressBar progress={progress} label={t("Downloading...")} />
          <div className="flex items-center justify-between gap-2 text-[0.6875rem] text-[var(--rf-text-muted)] tabular-nums">
            <span className="truncate">
              {pkg.download?.size
                ? `${formatSize(pkg.download.bytes ?? 0)} / ${formatSize(pkg.download.size)}` +
                  (progress !== null ? ` · ${Math.round(progress * 100)}%` : "")
                : t("Downloading...")}
            </span>
            <button
              type="button"
              onClick={(event) => {
                event.stopPropagation();
                void cancelPackage(pkg.id);
              }}
              title={t("Cancel download")}
              aria-label={t("Cancel download")}
              className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer shrink-0"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      );
    }
    if (isReady(pkg)) {
      return (
        <button
          type="button"
          disabled
          className={`w-full ${pad} text-xs flex items-center justify-center gap-1.5 rf-btn-secondary opacity-60`}
        >
          <Check className="w-3.5 h-3.5" />
          <span>{t("Installed")}</span>
        </button>
      );
    }
    if (blocked) {
      return (
        <button
          type="button"
          disabled
          className={`w-full ${pad} text-xs flex items-center justify-center gap-1.5 rf-btn-secondary opacity-60`}
        >
          <span>{t("Cannot run here")}</span>
        </button>
      );
    }
    if (pkg.available === false) {
      return (
        <button
          type="button"
          disabled={busy[pkg.id]}
          title={pkg.download?.error || t("Not on Hugging Face")}
          onClick={(event) => {
            event.stopPropagation();
            void checkAvailability(pkg.id);
          }}
          className={`w-full ${pad} text-xs flex items-center justify-center gap-1.5 rf-btn-secondary cursor-pointer disabled:opacity-50`}
        >
          <RefreshCw className="w-3.5 h-3.5" />
          <span>{t("Not on Hugging Face")}</span>
        </button>
      );
    }
    const bytes = downloadBytes(pkg);
    const failed = pkg.download?.phase === "failed" || pkg.download?.phase === "cancelled";
    return (
      <button
        type="button"
        disabled={busy[pkg.id]}
        title={pkg.download?.phase === "failed" ? pkg.download.error : undefined}
        onClick={(event) => {
          event.stopPropagation();
          void installPackage(pkg.id);
        }}
        className={`w-full ${pad} text-xs flex items-center justify-center gap-1.5 rf-btn-primary cursor-pointer disabled:opacity-50`}
      >
        {busy[pkg.id] ? (
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
        ) : (
          <Download className="w-3.5 h-3.5" />
        )}
        <span>
          {failed ? t("Retry") : pkg.installed ? t("Download parts") : t("Download")}
          {large && bytes != null ? ` (${formatSize(bytes)})` : ""}
        </span>
      </button>
    );
  };

  const supportNoteClass = (tab: SupportTab) =>
    tab === "unsupported"
      ? "text-[var(--rf-danger)]"
      : tab === "experimental"
        ? "text-[var(--rf-warning,#f59e0b)]"
        : "text-[var(--rf-text-muted)]";

  const card = (entry: AudioCppFamily) => {
    const group = chosenModel(entry);
    const version = group ? chosenVersion(group) : null;
    const blocked = entry.support === "unsupported";
    const fits = version ? fitsGpu(version) : null;
    return (
      // A panel that opens the details; its own button downloads, like the other pages.
      <div
        key={entry.family}
        role="button"
        tabIndex={0}
        onClick={() => setSelected(entry.family)}
        onKeyDown={(event) => {
          if (
            event.target === event.currentTarget &&
            (event.key === "Enter" || event.key === " ")
          ) {
            event.preventDefault();
            setSelected(entry.family);
          }
        }}
        className={`rf-panel rounded-xl overflow-hidden flex flex-col text-left cursor-pointer border-2 ${
          selected === entry.family ? "border-[var(--rf-accent)]" : "border-transparent"
        }`}
      >
        <div className="w-full aspect-[4/3] bg-[var(--rf-bg-input)] overflow-hidden relative">
          <ModelPlaceholder media="audio" />
          <span className="absolute top-2 left-2 px-1.5 py-0.5 rounded bg-black/70 text-[0.625rem] text-white uppercase">
            {categoryLabel(kindOf(entry))}
          </span>
          <span
            className="absolute top-2 right-2 px-1.5 py-0.5 rounded bg-black/70 text-[0.625rem] text-white"
            title={t("Runs on")}
          >
            {backendName(entry.runs_on)}
          </span>
          {familyInstalled(entry) && (
            <span
              className="absolute bottom-2 left-2 p-1 rounded-full bg-black/70 text-[var(--rf-success,#4ade80)]"
              title={t("Installed")}
            >
              <Check className="w-3 h-3" />
            </span>
          )}
          {entry.support === "experimental" && (
            <span
              className="absolute bottom-2 right-2 p-1 rounded-full bg-black/70 text-[var(--rf-warning,#f59e0b)]"
              title={t(entry.support_note || "Experimental")}
            >
              <TriangleAlert className="w-3 h-3" />
            </span>
          )}
        </div>
        <div className="p-2.5 flex-1 flex flex-col justify-between gap-2 text-[0.6875rem]">
          <div className="space-y-1 min-w-0">
            <div className="text-xs font-medium line-clamp-2">{entry.name}</div>
            <p className="text-[var(--rf-text-dim)] line-clamp-2">{entry.description}</p>
            {version && (
              <div className="text-[var(--rf-text-muted)] truncate">
                {variantName(version, group)}
                {familyModels(entry).length > 1 || group.length > 1
                  ? ` · ${t("{count} versions", {
                      count: familyModels(entry).reduce((sum, item) => sum + item.length, 0),
                    })}`
                  : ""}
              </div>
            )}
            {version && (
              <div className="flex items-center justify-between gap-2 text-[var(--rf-text-dim)] tabular-nums">
                <span className="flex items-center gap-1" title={t("Download size")}>
                  <HardDrive className="w-3 h-3" />
                  {formatSize(downloadBytes(version)) || "…"}
                </span>
                <span
                  className={`flex items-center gap-1 ${
                    fits === false ? "text-[var(--rf-warning,#f59e0b)]" : ""
                  }`}
                  title={t("Estimated VRAM")}
                >
                  <Cpu className="w-3 h-3" />
                  {version.vram_bytes != null ? formatSize(version.vram_bytes) : "…"}
                </span>
              </div>
            )}
          </div>
          {version && versionAction(version, blocked)}
        </div>
      </div>
    );
  };

  const details = (entry: AudioCppFamily) => {
    const groups = familyModels(entry);
    const group = chosenModel(entry);
    const version = group ? chosenVersion(group) : null;
    const recommended = group ? recommendedVersion(group) : null;
    const blocked = entry.support === "unsupported";
    const uses = usesOf(version ? [version] : entry.packages);
    const fits = version ? fitsGpu(version) : null;
    const showBackendWarning =
      entry.backends.length > 0 &&
      state.runtime &&
      !entry.backends.includes(entry.runs_on) &&
      // audio.cpp's ROCm build is its HIP port of the CUDA one.
      !(entry.runs_on === "hip" && entry.backends.includes("cuda")) &&
      // RF's verification on this kind of GPU (Supported) outranks audio.cpp's list.
      entry.support !== "supported";
    return (
      <aside
        ref={detailsRef}
        className="rf-elevated rounded-xl border border-[var(--rf-border)] p-4 min-w-0 w-full lg:w-[21rem] lg:sticky lg:top-0 lg:max-h-[calc(100dvh-13rem)] overflow-y-auto space-y-3 text-xs"
      >
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0">
            <h3 className="text-sm font-semibold">{entry.name}</h3>
            <div className="text-[var(--rf-text-muted)]">
              {[
                categoryLabel(kindOf(entry)),
                t("Runs on {backend}", { backend: backendName(entry.runs_on) }),
                t(SUPPORT_LABELS[entry.support]),
              ].join(" · ")}
            </div>
          </div>
          <button
            type="button"
            onClick={() => setSelected(null)}
            title={t("Close")}
            aria-label={t("Close")}
            className="p-1 rounded rf-btn-secondary cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <p className="text-[var(--rf-text-muted)] whitespace-pre-wrap">{entry.description}</p>

        {(entry.support_note || entry.limitation || showBackendWarning) && (
          <div className="rf-panel rounded-lg p-2.5 space-y-1">
            {entry.support_note && (
              <div className={supportNoteClass(entry.support)}>{t(entry.support_note)}</div>
            )}
            {entry.limitation && entry.limitation !== entry.support_note && (
              <div className="text-[var(--rf-danger)]">{t(entry.limitation)}</div>
            )}
            {showBackendWarning && (
              <div className="text-[var(--rf-text-dim)]">
                {t(
                  "audio.cpp builds this model for {backends} only. Your audio.cpp uses {backend}, so it may fail to load.",
                  {
                    backends: entry.backends.map(backendName).join(", "),
                    backend: backendName(entry.runs_on),
                  },
                )}
              </div>
            )}
          </div>
        )}

        {(uses.length > 0 || entry.adapters || entry.status) && (
          <div className="flex flex-wrap gap-1">
            {uses.map((use) => (
              <span
                key={`${use.place}-${use.label}`}
                className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)]"
                title={use.place === "create" ? t("Create") : t("Editor")}
              >
                {t(use.label)}
                <span className="text-[var(--rf-text-dim)]">
                  {" · "}
                  {use.place === "create" ? t("Create") : t("Editor")}
                </span>
              </span>
            ))}
            {entry.adapters && (
              <span className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)]">{t("Adapters")}</span>
            )}
            {entry.status && entry.status !== "supported" && entry.support !== "unsupported" && (
              <span
                className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)] text-[var(--rf-text-muted)]"
                title={t("How audio.cpp itself rates this model")}
              >
                {t("audio.cpp: {status}", {
                  status: t(STATUS_LABELS[entry.status] || entry.status),
                })}
              </span>
            )}
          </div>
        )}

        {entry.languages.some((language) => language !== "auto") && (
          <div className="rf-panel rounded-lg p-2.5 space-y-1">
            <div className="font-semibold">{t("Languages")}</div>
            <div className="text-[var(--rf-text-muted)] [overflow-wrap:anywhere]">
              {entry.languages.join(", ")}
            </div>
          </div>
        )}

        {groups.length > 1 && group && (
          <div className="space-y-1">
            <div className="font-semibold">{t("Model")}</div>
            <RfSelect
              size="sm"
              value={group[0].id}
              onChange={(id) => setPickedModel((prev) => ({ ...prev, [entry.family]: id }))}
              options={groups.map((item) => ({
                value: item[0].id,
                label:
                  (packageBase(item[0].name) || item[0].name) +
                  (item.some((pkg) => pkg.id === entry.recommended) ? ` · ${t("Suggested")}` : "") +
                  (item.some((pkg) => pkg.installed) ? ` · ✓ ${t("Installed")}` : ""),
              }))}
              className="w-full"
              ariaLabel={t("Model")}
            />
          </div>
        )}

        {group && version && (
          <div className="rf-panel rounded-lg p-2.5 space-y-1.5">
            <div className="font-semibold">{t("Version")}</div>
            {/* Each version with its size and VRAM; the chosen one is downloaded. */}
            <div role="radiogroup" aria-label={t("Version")} className="space-y-1">
              {group.map((pkg) => {
                const pkgFits = fitsGpu(pkg);
                return (
                  <button
                    key={pkg.id}
                    type="button"
                    role="radio"
                    aria-checked={pkg.id === version.id}
                    onClick={() => setPicked((prev) => ({ ...prev, [group[0].id]: pkg.id }))}
                    title={pkg.id}
                    className={`w-full rounded-md px-2 py-1.5 text-left border cursor-pointer ${
                      pkg.id === version.id
                        ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)]"
                        : "border-[var(--rf-border)] hover:bg-[var(--rf-bg-hover)]"
                    }`}
                  >
                    <span className="flex items-center justify-between gap-2">
                      <span className="font-medium truncate">{variantName(pkg, group)}</span>
                      <span className="flex items-center gap-1 shrink-0 text-[0.625rem]">
                        {isReady(pkg) && (
                          <Check className="w-3 h-3 text-[var(--rf-success,#4ade80)]" />
                        )}
                        {group.length > 1 && gpu !== null && pkg.id === recommended?.id && (
                          <span className="rounded px-1 py-0.5 bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]">
                            {t("Best for your GPU")}
                          </span>
                        )}
                      </span>
                    </span>
                    <span className="flex items-center gap-3 text-[0.625rem] text-[var(--rf-text-dim)] tabular-nums">
                      <span className="flex items-center gap-1">
                        <HardDrive className="w-3 h-3" />
                        {formatSize(downloadBytes(pkg)) || "…"}
                      </span>
                      <span
                        className={`flex items-center gap-1 ${
                          pkgFits === false ? "text-[var(--rf-warning,#f59e0b)]" : ""
                        }`}
                      >
                        <Cpu className="w-3 h-3" />
                        {pkg.vram_bytes != null ? `~${formatSize(pkg.vram_bytes)}` : "…"}
                      </span>
                    </span>
                  </button>
                );
              })}
            </div>
            {qualityNote(version.precision) && (
              <div className="text-[var(--rf-text-dim)]">
                {t(qualityNote(version.precision) ?? "")}
              </div>
            )}
          </div>
        )}

        {version && (
          <div className="rf-panel rounded-lg p-2.5 space-y-1">
            <div className="font-semibold">{t("Estimated VRAM")}</div>
            <div>
              {version.vram_bytes != null ? `~${formatSize(version.vram_bytes)}` : "…"}
              {gpu !== null && ` / ${formatSize(gpu)}`}
              {fits === true && ` · ${t("Fits in VRAM")}`}
              {fits === false && ` · ${t("Uses system RAM, slower")}`}
            </div>
            {version.parts.length > 0 && (
              <div className="text-[var(--rf-text-dim)]">
                {t("Includes: {parts}", {
                  parts: version.parts.map((part) => part.name).join(", "),
                })}
              </div>
            )}
            {version.gated && (
              <div className="text-[var(--rf-text-dim)]">{t("needs a Hugging Face token")}</div>
            )}
          </div>
        )}

        {version && (
          <div className="flex gap-2 items-start sticky bottom-0 py-2 bg-[var(--rf-bg-elevated)]">
            <div className="flex-1 min-w-0">{versionAction(version, blocked, true)}</div>
            {version.installed && !isDownloading(version) && (
              <button
                type="button"
                onClick={() => void removePackage(version.id)}
                title={t("Remove")}
                aria-label={t("Remove")}
                className="rf-btn-secondary px-3 py-2 flex items-center gap-1 cursor-pointer"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            )}
          </div>
        )}
      </aside>
    );
  };

  const upToDate = Boolean(state.runtime && (!state.latest || state.latest === state.runtime.tag));
  const supportCount = (tab: SupportTab) =>
    matching.filter((entry) => entry.support === tab).length;

  return (
    <div className="space-y-3">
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

      {/* The runtime: one line with its version and the install or update button. */}
      <div className="rf-panel rounded-lg px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="min-w-0">
          <span className="font-semibold">audio.cpp</span>
          <span className="text-[var(--rf-text-muted)]">
            {" · "}
            {state.runtime
              ? [
                  state.runtime.tag,
                  backendName(state.runtime.backend),
                  state.latest
                    ? state.latest === state.runtime.tag
                      ? t("Up to date")
                      : t("Update available: {tag}", { tag: state.latest })
                    : null,
                  gpu !== null ? t("{vram} VRAM", { vram: formatSize(gpu) }) : null,
                ]
                  .filter(Boolean)
                  .join(" · ")
              : t("Runs audio models ComfyUI does not: text to speech and more.")}
          </span>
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
        </div>
        <button
          type="button"
          disabled={installing}
          onClick={() => void installRuntime()}
          className={`${
            upToDate ? "rf-btn-secondary" : "rf-btn-primary"
          } px-3 py-1 flex items-center gap-1.5 cursor-pointer disabled:opacity-50`}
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
            : upToDate
              ? t("Reinstall")
              : t("Update audio.cpp")}
        </button>
      </div>

      {/* Filters, as on the other pages: kind chips, then support and installed. */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex flex-wrap gap-1.5" role="group" aria-label={t("Kind")}>
          {[{ name: "", count: inSupport.length }, ...categories].map((entry) => (
            <button
              key={entry.name}
              type="button"
              aria-pressed={category === entry.name}
              onClick={() => setCategory(entry.name)}
              className={`px-2.5 py-1 rounded-full cursor-pointer ${
                category === entry.name
                  ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] font-semibold"
                  : "rf-btn-secondary"
              }`}
            >
              {entry.name ? categoryLabel(entry.name) : t("All")}{" "}
              <span className="opacity-60">{entry.count}</span>
            </button>
          ))}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <RfSelect
            size="sm"
            value={support}
            onChange={(value) => {
              setSupport(value as SupportTab);
              setCategory("");
            }}
            options={(Object.keys(SUPPORT_LABELS) as SupportTab[]).map((tab) => ({
              value: tab,
              label: `${t(SUPPORT_LABELS[tab])} (${supportCount(tab)})`,
            }))}
            className="min-w-[10rem]"
            ariaLabel={t("audio.cpp support")}
          />
          <label className="flex items-center gap-1 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={installedOnly}
              onChange={(event) => setInstalledOnly(event.target.checked)}
            />
            <span>{t("Installed")}</span>
          </label>
        </div>
      </div>
      <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">{t(SUPPORT_HINTS[support])}</p>

      <div className="flex min-w-0 flex-col-reverse lg:flex-row lg:items-start gap-4">
        <div className="min-w-0 flex-1">
          {families.length === 0 ? (
            <p role="status" className="p-3 text-sm text-[var(--rf-text-muted)]">
              {t("No results")}
            </p>
          ) : (
            <div className="grid grid-cols-[repeat(auto-fill,minmax(min(100%,10rem),1fr))] gap-3">
              {families.map(card)}
            </div>
          )}
        </div>
        {family && details(family)}
      </div>
    </div>
  );
}
