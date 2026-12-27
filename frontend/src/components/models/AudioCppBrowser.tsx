import { errorWords } from "@/lib/errorWords";
import { useEffect, useEffectEvent, useRef, useState } from "react";
import {
  Activity,
  AudioLines,
  Captions,
  Check,
  Clapperboard,
  Download,
  Loader2,
  Mic,
  Music2,
  Play,
  RefreshCw,
  Trash2,
  Wrench,
  X,
} from "lucide-react";

import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { confirmAction } from "@/lib/ask";
import { hasWords } from "@/lib/hasWords";
import { useAppStore } from "@/stores/useAppStore";
import { formatSize } from "@/lib/formatSize";
import { openAudioCpp } from "@/lib/handoff";
import { GoOnlineButton } from "@/components/models/DownloadButton";
import { languageLabel } from "@/lib/languages";
import { RfSelect } from "@/components/RfSelect";
import { DetailsPanel, DetailsPart } from "@/components/models/DetailsPanel";
import { FilterChips } from "@/components/models/FilterChips";
import { ListState } from "@/components/models/ListState";
import { FitBadge, MODEL_GRID, ModelCard } from "@/components/models/ModelCard";
import { useNeeds } from "@/components/models/useNeeds";
import { Badge } from "@/components/ui/Badge";
import { IconButton } from "@/components/ui/IconButton";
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
// Models RF has not run on this kind of GPU, or that came with a newer audio.cpp.
const UNTESTED_HINT = "Expected to work; not tested on this kind of GPU.";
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
  /** RF ran it on this kind of GPU, with this audio.cpp build. */
  verified: boolean;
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

const KIND_ICONS: Record<string, typeof Music2> = {
  tts: AudioLines,
  audio_generation: Music2,
  talking_video: Clapperboard,
  voice_conversion: Mic,
  audio_tools: Wrench,
  asr: Captions,
  speech_analysis: Activity,
};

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
  const needs = useNeeds();
  const pushToast = useAppStore((s) => s.pushToast);
  const locale = useAppStore((s) => s.locale);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const offline = useAppStore((s) => s.bootstrap?.health?.offline);
  const [startingRuntime, setStartingRuntime] = useState(false);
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
  }, [refreshTick, offline]);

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
        pushToast("error", `${pkg.name}: ${errorWords(t, pkg.download?.error || "Failed")}`);
      else if (phase === "cancelled") pushToast("info", t("Download cancelled."));
    }
    if (installed) {
      pushToast("success", t("Installed and ready to use."));
      void refreshBootstrap();
    }
  });
  useEffect(() => {
    if (state) report(state.families.flatMap((family) => family.packages));
  }, [state]);

  const installRuntime = async () => {
    if (startingRuntime || installing || offline) return;
    setStartingRuntime(true);
    try {
      await apiFetch("/api/v1/audio-cpp/runtime/install", { method: "POST" });
      await refresh();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setStartingRuntime(false);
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

  const removePackage = async ({ id, name }: AudioCppPackage) => {
    const question = t("Remove {name} from this PC? You can download it again later.", { name });
    if (!(await confirmAction(t("Remove model"), question, t("Remove")))) return;
    try {
      await apiFetch(`/api/v1/audio-cpp/packages/${encodeURIComponent(id)}`, { method: "DELETE" });
      void refreshBootstrap();
      void refresh();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  if (!state)
    return <ListState loading={!loadError} error={loadError} onRetry={() => void refresh()} />;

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

  const matching = state.families.filter(
    (family) =>
      hasWords(
        query,
        family.name,
        family.description,
        t(family.description),
        ...family.packages.flatMap((pkg) => [pkg.name, pkg.id]),
      ) &&
      (!installedOnly || familyInstalled(family)),
  );
  const inSupport = matching.filter((family) => family.support === support);
  const categories = CATEGORIES.map((name) => ({
    name,
    count: inSupport.filter((family) => kindOf(family) === name).length,
  })).filter((entry) => entry.count > 0);
  // Native GPU builds first, then Vulkan, then CPU; then by kind and name.
  const shownCategory = categories.some((entry) => entry.name === category) ? category : "";
  const families = inSupport
    .filter((family) => !shownCategory || kindOf(family) === shownCategory)
    .sort(
      (a, b) =>
        backendRank(a.runs_on) - backendRank(b.runs_on) ||
        CATEGORIES.indexOf(kindOf(a)) - CATEGORIES.indexOf(kindOf(b)) ||
        a.name.localeCompare(b.name),
    );
  const family = families.find((entry) => entry.family === selected) || null;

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
    const button = `flex w-full items-center justify-center gap-1.5 px-2 ${
      large ? "min-h-10 text-sm" : "min-h-8 text-xs"
    }`;
    if (isDownloading(pkg)) {
      const progress = progressOf(pkg);
      return (
        <div className="space-y-1">
          <JobProgressBar progress={progress} label={t("Downloading...")} />
          <div className="flex items-center justify-between gap-2 text-xs text-[var(--rf-text-muted)] tabular-nums">
            <span className="truncate">
              {pkg.download?.size
                ? `${formatSize(pkg.download.bytes ?? 0)} / ${formatSize(pkg.download.size)}` +
                  (progress !== null ? ` · ${Math.round(progress * 100)}%` : "")
                : t("Downloading...")}
            </span>
            <IconButton
              icon={X}
              label={t("Cancel download")}
              onClick={() => void cancelPackage(pkg.id)}
            />
          </div>
        </div>
      );
    }
    if (isReady(pkg)) {
      return blocked || pkg.uses.length === 0 ? (
        <button type="button" disabled className={`${button} rf-btn-secondary`}>
          <Check className="w-3.5 h-3.5" />
          <span>{t("Installed")}</span>
        </button>
      ) : (
        <button
          type="button"
          onClick={() => openAudioCpp(pkg.id)}
          className={`${button} ${large ? "rf-btn-primary" : "rf-btn-secondary"} cursor-pointer`}
        >
          <Play className="w-3.5 h-3.5" />
          <span>{t("Use this model")}</span>
        </button>
      );
    }
    if (blocked) {
      return (
        <button type="button" disabled className={`${button} rf-btn-secondary`}>
          <span>{t("Cannot run here")}</span>
        </button>
      );
    }
    if (offline) return <GoOnlineButton className={button} />;
    if (pkg.available === false) {
      return (
        <button
          type="button"
          disabled={busy[pkg.id]}
          title={pkg.download?.error || t("Not on Hugging Face")}
          onClick={() => void checkAvailability(pkg.id)}
          className={`${button} rf-btn-secondary cursor-pointer`}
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
        onClick={() => void installPackage(pkg.id)}
        className={`${button} ${large ? "rf-btn-primary" : "rf-btn-secondary"} cursor-pointer`}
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
        ? "text-[var(--rf-warning)]"
        : "text-[var(--rf-text-muted)]";

  const card = (entry: AudioCppFamily) => {
    const group = chosenModel(entry);
    const version = group ? chosenVersion(group) : null;
    const versions = familyModels(entry).reduce((sum, item) => sum + item.length, 0);
    const Icon = KIND_ICONS[kindOf(entry)] ?? Music2;
    return (
      <ModelCard
        key={entry.family}
        media="audio"
        picture={false}
        label={
          <span className="flex items-center gap-1.5">
            <Icon aria-hidden className="h-3.5 w-3.5 shrink-0" />
            {categoryLabel(kindOf(entry))}
          </span>
        }
        title={entry.name}
        description={entry.description}
        facts={
          version && (
            <>
              <div>{needs(downloadBytes(version), version.vram_bytes)}</div>
              <div>
                {variantName(version, group)}
                {versions > 1 ? ` · ${t("{count} versions", { count: versions })}` : ""}
              </div>
            </>
          )
        }
        badges={
          <>
            {familyInstalled(entry) && (
              <Badge tone="success">
                <Check aria-hidden className="h-3 w-3" />
                {t("Installed")}
              </Badge>
            )}
            <FitBadge fits={version ? fitsGpu(version) : null} />
            {entry.runs_on === "cpu" && <Badge>{t("Runs on {backend}", { backend: "CPU" })}</Badge>}
            {entry.support === "supported" && !entry.verified && (
              <Badge title={t(UNTESTED_HINT)}>{t("Not tested here")}</Badge>
            )}
            {entry.support === "experimental" && (
              <Badge tone="warning" title={t(entry.support_note || "Experimental")}>
                {t("Experimental")}
              </Badge>
            )}
          </>
        }
        selected={selected === entry.family}
        onOpen={() => setSelected(entry.family)}
      >
        {version && versionAction(version, entry.support === "unsupported")}
      </ModelCard>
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
    const untested = entry.support === "supported" && !entry.verified;
    const showBackendWarning =
      entry.backends.length > 0 &&
      state.runtime &&
      !entry.backends.includes(entry.runs_on) &&
      // audio.cpp's ROCm build is its HIP port of the CUDA one.
      !(entry.runs_on === "hip" && entry.backends.includes("cuda")) &&
      // RF's verification on this kind of GPU (Supported) outranks audio.cpp's list.
      entry.support !== "supported";
    return (
      <DetailsPanel
        id={entry.family}
        title={entry.name}
        subtitle={[
          categoryLabel(kindOf(entry)),
          t("Runs on {backend}", { backend: backendName(entry.runs_on) }),
          t(SUPPORT_LABELS[entry.support]),
        ].join(" · ")}
        onClose={() => setSelected(null)}
        footer={
          version && (
            <>
              <div className="min-w-0 flex-1">{versionAction(version, blocked, true)}</div>
              {version.installed && !isDownloading(version) && (
                <IconButton
                  icon={Trash2}
                  label={t("Remove")}
                  variant="danger"
                  className="h-10! w-10!"
                  onClick={() => void removePackage(version)}
                />
              )}
            </>
          )
        }
      >
        <p className="text-sm whitespace-pre-wrap text-[var(--rf-text-muted)]">
          {entry.description}
        </p>

        {(entry.support_note || untested || entry.limitation || showBackendWarning) && (
          <div className="space-y-1">
            {entry.support_note && (
              <div className={supportNoteClass(entry.support)}>{t(entry.support_note)}</div>
            )}
            {untested && <div className="text-[var(--rf-text-muted)]">{t(UNTESTED_HINT)}</div>}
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
              <Badge key={`${use.place}-${use.label}`}>
                {t(use.label)} · {use.place === "create" ? t("Generate") : t("Edit")}
              </Badge>
            ))}
            {entry.adapters && <Badge>{t("Adapters")}</Badge>}
            {entry.status && entry.status !== "supported" && entry.support !== "unsupported" && (
              <Badge title={t("How audio.cpp itself rates this model")}>
                {t("audio.cpp: {status}", {
                  status: t(STATUS_LABELS[entry.status] || entry.status),
                })}
              </Badge>
            )}
          </div>
        )}

        {entry.languages.some((language) => language !== "auto") && (
          <DetailsPart title={t("Languages")}>
            <p className="text-[var(--rf-text-muted)] [overflow-wrap:anywhere]">
              {entry.languages.map((code) => languageLabel(code, locale)).join(", ")}
            </p>
          </DetailsPart>
        )}

        {groups.length > 1 && group && (
          <DetailsPart title={t("Model")}>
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
          </DetailsPart>
        )}

        {group && version && (
          <DetailsPart title={t("Version")}>
            {/* Each version with its size and VRAM; the chosen one is downloaded. */}
            <div role="radiogroup" aria-label={t("Version")} className="space-y-1">
              {group.map((pkg) => {
                return (
                  <button
                    key={pkg.id}
                    type="button"
                    role="radio"
                    aria-checked={pkg.id === version.id}
                    onClick={() => setPicked((prev) => ({ ...prev, [group[0].id]: pkg.id }))}
                    title={pkg.id}
                    className={`w-full cursor-pointer rounded-lg border px-2.5 py-1.5 text-left ${
                      pkg.id === version.id
                        ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)]"
                        : "border-[var(--rf-border)] hover:bg-[var(--rf-bg-hover)]"
                    }`}
                  >
                    <span className="flex items-center justify-between gap-2">
                      <span className="flex min-w-0 items-center gap-1 text-sm font-medium">
                        {isReady(pkg) && (
                          <Check
                            aria-label={t("Installed")}
                            className="h-3.5 w-3.5 shrink-0 text-[var(--rf-success)]"
                          />
                        )}
                        <span className="truncate">{variantName(pkg, group)}</span>
                      </span>
                      {group.length > 1 && gpu !== null && pkg.id === recommended?.id && (
                        <Badge tone="accent">{t("Best for your GPU")}</Badge>
                      )}
                    </span>
                    <span className="rf-hint block tabular-nums">
                      {needs(downloadBytes(pkg), pkg.vram_bytes) || "…"}
                    </span>
                  </button>
                );
              })}
            </div>
            {qualityNote(version.precision) && (
              <p className="rf-hint">{t(qualityNote(version.precision) ?? "")}</p>
            )}
          </DetailsPart>
        )}

        {version && (
          <DetailsPart title={t("Estimated VRAM")}>
            <div className="flex flex-wrap items-center gap-2 tabular-nums">
              <span>
                {version.vram_bytes != null ? `~${formatSize(version.vram_bytes)}` : "…"}
                {gpu !== null && ` / ${formatSize(gpu)}`}
              </span>
              <FitBadge fits={fits} />
            </div>
            {version.parts.length > 0 && (
              <p className="rf-hint">
                {t("Includes: {parts}", {
                  parts: version.parts.map((part) => part.name).join(", "),
                })}
              </p>
            )}
            {version.gated && <p className="rf-hint">{t("needs a Hugging Face token")}</p>}
          </DetailsPart>
        )}
      </DetailsPanel>
    );
  };

  const upToDate = Boolean(state.runtime && (!state.latest || state.latest === state.runtime.tag));
  const supportCount = (tab: SupportTab) =>
    matching.filter((entry) => entry.support === tab).length;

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
            className="rf-btn-secondary min-h-8 cursor-pointer px-3 text-xs"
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
        {offline && !installing && !startingRuntime ? (
          <GoOnlineButton className="min-h-8 px-3" />
        ) : (
          <button
            type="button"
            disabled={installing || startingRuntime}
            onClick={() => void installRuntime()}
            className={`${
              upToDate ? "rf-btn-secondary" : "rf-btn-primary"
            } flex min-h-8 cursor-pointer items-center gap-1.5 px-3`}
          >
            {installing || startingRuntime ? (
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
        )}
      </div>

      {state.families.length > 0 && (
        <>
          {/* Filters, as on the other pages: kind chips, then support and installed. */}
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <FilterChips
              label={t("Kind")}
              value={shownCategory}
              onChange={setCategory}
              chips={[{ name: "", count: inSupport.length }, ...categories].map((entry) => ({
                value: entry.name,
                label: entry.name ? categoryLabel(entry.name) : t("All"),
                count: entry.count,
              }))}
            />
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
              <label className="flex min-h-8 cursor-pointer items-center gap-1.5 px-1 select-none">
                <input
                  type="checkbox"
                  checked={installedOnly}
                  onChange={(event) => setInstalledOnly(event.target.checked)}
                />
                <span>{t("Installed")}</span>
              </label>
            </div>
          </div>
          <p className="rf-hint">
            {support === "supported" && !inSupport.some((entry) => entry.verified)
              ? t(UNTESTED_HINT)
              : t(SUPPORT_HINTS[support])}
          </p>

          <div className="flex min-w-0 flex-col-reverse lg:flex-row lg:items-start gap-4">
            <div className="min-w-0 flex-1">
              {families.length === 0 ? (
                <ListState loading={false} onRetry={() => void refresh()} />
              ) : (
                <div className={MODEL_GRID}>{families.map(card)}</div>
              )}
            </div>
            {family && details(family)}
          </div>
        </>
      )}
      {state.runtime && !state.families.length && !loadError && !installing && (
        <ListState
          loading={false}
          error="The list could not be loaded"
          onRetry={() => void refresh()}
        />
      )}
    </div>
  );
}
