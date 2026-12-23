import { ChatSpeedSettings } from "@/components/settings/ChatSpeedSettings";
import { ModelLibrary } from "@/components/settings/ModelLibrary";
import React, { useEffect, useEffectEvent, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  FolderOpen,
  Trash2,
  Power,
  Plug,
  Terminal,
  Plus,
  X,
  RefreshCw,
  Search,
} from "lucide-react";
import { FolderRows } from "@/components/settings/FolderRows";
import { apiFetch, invokeTauri, isTauri, pickFolder, setApiConnection } from "@/api/client";
import type { BackendInfo, ChatModelItem, ThemeId } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { downloadLabel } from "@/lib/toolDownloads";
import { formatSize } from "@/lib/formatSize";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { CivitaiKeyPanel } from "@/components/settings/CivitaiKeyPanel";
import { HuggingFaceTokenPanel } from "@/components/settings/HuggingFaceTokenPanel";
import { SecurityPanel } from "@/components/settings/SecurityPanel";
import { ScultaRuntimePanel } from "@/components/settings/ScultaRuntimePanel";

/** Display names for compute settings stored in lowercase (auto, cuda...). */
const COMPUTE_VALUE_LABELS: Record<string, string> = {
  auto: "Auto",
  cpu: "CPU",
  cuda: "CUDA",
  rocm: "ROCm",
  xpu: "XPU",
  openvino: "OpenVINO",
  none: "Off",
  taesd: "TAESD",
};
interface SupportMatrixRow {
  id: string;
  label: string;
  runtimeLabel: string;
  detail: string;
  status: "installed" | "available" | "unavailable";
  statusLabel: string;
  isMain: boolean;
  canSetMain: boolean;
  canInstall: boolean;
  installLabel?: string;
  requiresGpu?: boolean;
}

interface SupportMatrixGroup {
  id: string;
  title: string;
  summary: string;
  /** The default's name alone, so the line can be translated. */
  defaultName?: string;
  rows: SupportMatrixRow[];
}

interface SupportMatrixPayload {
  groups: SupportMatrixGroup[];
  cpuForced: boolean;
  hiddenUnsupportedCount: number;
}

interface SettingsPayload {
  active_profile: string;
  next_launch_profile?: string;
  profiles: string[];
  values: Record<string, unknown>;
  locales: Array<{ code: string; name: string }>;
  themes: Array<{ id: string; name: string }>;
  compute_choices: Record<string, string[]>;
  compute_fields?: Record<string, { label: string; description: string }>;
  xllamacpp_backends?: string[];
  rag_embedding_models?: string[];
  /** Whether each encoder is on disk, and what its first-use download takes. */
  rag_embedding_downloads?: Record<string, { installed: boolean; bytes: number | null }>;
  rag_embedding_devices?: string[];
  reasoning_choices?: {
    chat_mode?: string[];
    chat_effort?: string[];
    rewrite_mode?: string[];
    rewrite_effort?: string[];
  };
}

interface ChatDiagnosticsPayload {
  models: ChatModelItem[];
  selected?: string;
  selected_projector?: string;
  active_model?: string | null;
  load_state?: Record<string, unknown> | string | null;
  vision_projector?: string | null;
  runtime_snapshot?: Record<string, unknown> | null;
  moe_cache?: Record<string, unknown> | null;
  runtime_info?: string;
  xllamacpp_backend?: string;
}

interface CacheCategoryItem {
  id: string;
  label: string;
  bytes: number;
  files: number;
  protected: boolean;
  reason: string;
}

const SETTINGS_SEARCH_INDEX: Array<{
  label: string;
  section:
    "appearance" | "profiles" | "hardware" | "connections" | "security" | "library" | "maintenance";
  keywords: string;
}> = [
  {
    label: "Theme & Color Palette",
    section: "appearance",
    keywords: "theme dark light soft monochrome",
  },
  {
    label: "Language / Localization",
    section: "appearance",
    keywords: "language locale translation",
  },
  { label: "Text Scale", section: "appearance", keywords: "font size text scale zoom" },
  {
    label: "Settings Profiles & Next Launch",
    section: "profiles",
    keywords: "profile next launch create delete",
  },
  {
    label: "Model & Output Folders",
    section: "profiles",
    keywords: "paths models outputs checkpoints loras archive",
  },
  {
    label: "Detected GPUs & Supported on this PC",
    section: "hardware",
    keywords: "gpu rocm cuda xpu cpu vulkan hardware matrix",
  },
  { label: "Use CPU for everything", section: "hardware", keywords: "cpu everywhere force" },
  { label: "Sculta mesh tools", section: "hardware", keywords: "sculta 3d mesh step 3mf decimate" },
  {
    label: "ComfyUI Compute & VRAM",
    section: "hardware",
    keywords: "vram precision attention reserve headroom",
  },
  {
    label: "Local Chat Runtime (llama.cpp)",
    section: "hardware",
    keywords: "llama.cpp xllamacpp moe context batch gpu layers reasoning diagnostics refresh",
  },
  {
    label: "Show mature content",
    section: "appearance",
    keywords: "mature nsfw adult blur previews hidden",
  },
  {
    label: "Documents and RAG",
    section: "hardware",
    keywords: "rag documents embedding model device",
  },
  {
    label: "Native Component Updates",
    section: "hardware",
    keywords: "comfyui llama updates channel pinned stable latest",
  },
  {
    label: "Backend Connection & Startup Port",
    section: "connections",
    keywords: "url token port api offline startup console",
  },
  {
    label: "API & Security",
    section: "security",
    keywords: "api mcp lan network password login account guest block key security connections",
  },
  {
    label: "Model Library",
    section: "library",
    keywords:
      "models library files duplicates missing parts cleanup quarantine restore imported autodetect",
  },
  {
    label: "Cache Storage & PyTorch Reinstall",
    section: "maintenance",
    keywords: "cache clean storage reinstall torch unload models",
  },
];

// What each folder setting holds, in words; the setting's own name is its tooltip.
const FOLDER_LABELS: Record<string, string> = {
  path_checkpoints: "Checkpoints",
  path_diffusion_models: "Diffusion models",
  path_diffusers: "Diffusers models",
  path_diffusers_cache: "Diffusers cache",
  path_loras: "LoRAs",
  path_embeddings: "Embeddings",
  path_controlnet: "ControlNets",
  path_model_patches: "Model patches",
  path_gligen: "GLIGEN",
  path_hypernetworks: "Hypernetworks",
  path_geometry_estimation: "Geometry estimation",
  path_detection: "Detection models",
  path_background_removal: "Background removal",
  path_vae_approx: "Preview decoders (TAESD)",
  path_vae: "VAE",
  path_preview: "Previews",
  path_faceswap: "Face swap",
  path_upscalers: "Upscalers",
  path_latent_upscalers: "Latent upscalers",
  path_outputs: "Outputs",
  path_clip: "Text encoders",
  path_clip_vision: "CLIP vision",
  path_audio_encoders: "Audio encoders",
  path_style_models: "Style models",
  path_photomaker: "PhotoMaker",
  path_cache: "Cache",
  path_llm: "Chat models",
  path_audio_cpp: "audio.cpp models",
  path_vision: "Vision models",
  path_inbox: "Inbox",
  path_presets: "Presets",
};

export const SettingsPage: React.FC = () => {
  const { t } = useI18n();
  // "llama.cpp · Automatic (recommended)": each part in the user's language.
  const tParts = (text: string) =>
    text
      .split(" · ")
      .map((part) => t(part))
      .join(" · ");
  const theme = useAppStore((s) => s.theme);
  const setTheme = useAppStore((s) => s.setTheme);
  const fontScale = useAppStore((s) => s.fontScale);
  const showMature = useAppStore((s) => s.showMature);
  const setShowMature = useAppStore((s) => s.setShowMature);
  const setFontScale = useAppStore((s) => s.setFontScale);
  const locale = useAppStore((s) => s.locale);
  const changeLocale = useAppStore((s) => s.changeLocale);
  const backend = useAppStore((s) => s.backend);
  const setConsoleOpen = useAppStore((s) => s.setConsoleOpen);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const pushToast = useAppStore((s) => s.pushToast);

  const [section, setSection] = useState<
    "appearance" | "profiles" | "hardware" | "connections" | "security" | "library" | "maintenance"
  >("appearance");
  const [settingsData, setSettingsData] = useState<SettingsPayload | null>(null);
  const [pathsData, setPathsData] = useState<{
    app_root?: string;
    data_root?: string;
    paths?: Record<string, unknown>;
    resolved_paths?: Record<string, string>;
    editable_paths?: Record<string, string>;
    model_paths: Record<string, string>;
    archive_folders: string[];
  } | null>(null);
  const [hardwareData, setHardwareData] = useState<{
    adapters?: Array<{
      vendor?: string;
      vendor_label?: string;
      name?: string;
      pci_id?: string;
      location?: string;
      integrated?: boolean | null;
    }>;
    runtimes?: { torch?: string | null; kind?: string | null };
    image_backends?: Array<{
      id: string;
      label: string;
      vendor: string;
      supported: boolean;
      installed: boolean;
      selected: boolean;
    }>;
    llm_backends?: {
      choices?: string[];
      installed?: string[];
      selected?: string;
      xllamacpp_choices?: string[];
      xllamacpp_installed?: { version?: string; backend?: string | null } | null;
      xllamacpp_selected?: string;
    };
    torch_platform?: string;
    os_label?: string;
    cpu_everywhere?: boolean;
    native_update_channel?: string;
    native_sources?: {
      repos?: Array<{
        name: string;
        label: string;
        current?: string | null;
        rejected?: Array<[string, string]>;
      }>;
      last_result?: string;
    };
    reinstall_torch_pending?: boolean;
    support_matrix?: SupportMatrixPayload;
    [key: string]: unknown;
  } | null>(null);
  const [supportOpen, setSupportOpen] = useState(true);
  const [showUnavailable, setShowUnavailable] = useState(false);
  const [hwBusyId, setHwBusyId] = useState<string | null>(null);
  const [settingsSearch, setSettingsSearch] = useState("");
  const [cacheStats, setCacheStats] = useState<{
    roots: string[];
    categories: CacheCategoryItem[];
  } | null>(null);
  const [cacheBusy, setCacheBusy] = useState(false);
  const [chatDiag, setChatDiag] = useState<ChatDiagnosticsPayload | null>(null);
  const [chatDiagBusy, setChatDiagBusy] = useState(false);
  const [newProfileName, setNewProfileName] = useState("");
  const [newArchiveFolder, setNewArchiveFolder] = useState("");
  const [remoteUrl, setRemoteUrl] = useState(backend.url || "http://127.0.0.1:7860");
  const [remoteToken, setRemoteToken] = useState(backend.token || "");

  const loadHardware = async (includeUnavail = showUnavailable) => {
    const h = await apiFetch<NonNullable<typeof hardwareData>>(
      `/api/v1/hardware?include_unavailable=${includeUnavail}`,
    );
    setHardwareData(h);
    return h;
  };

  const loadChatDiagnostics = async () => {
    const diag = await apiFetch<ChatDiagnosticsPayload>("/api/v1/chat/models");
    setChatDiag(diag);
    return diag;
  };

  const refreshChatRuntime = async () => {
    setChatDiagBusy(true);
    try {
      await Promise.all([loadHardware(), loadChatDiagnostics()]);
      pushToast("success", t("Refreshed chat runtime and diagnostics."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not refresh chat runtime.");
    } finally {
      setChatDiagBusy(false);
    }
  };

  const loadCacheStats = async () => {
    setCacheBusy(true);
    try {
      const data = await apiFetch<{ roots: string[]; categories: CacheCategoryItem[] }>(
        "/api/v1/maintenance/cache-stats",
      );
      setCacheStats(data);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Could not inspect cache."));
    } finally {
      setCacheBusy(false);
    }
  };

  // Opening Maintenance shows the cache sizes at once, not after a Refresh press.
  const openSection = (next: typeof section) => {
    setSection(next);
    if (next === "maintenance" && !cacheStats && !cacheBusy) void loadCacheStats();
  };

  const loadAll = async (includeUnavail = showUnavailable) => {
    // Each part shows as soon as it arrives: the hardware probe takes seconds, and
    // waiting for it left Theme and Language empty ("Select...") meanwhile.
    const fail = (err: unknown) =>
      pushToast("error", err instanceof Error ? err.message : "Could not load settings.");
    await Promise.all([
      apiFetch<SettingsPayload>("/api/v1/settings").then(setSettingsData, fail),
      apiFetch<typeof pathsData>("/api/v1/settings/paths").then(setPathsData, fail),
      apiFetch<NonNullable<typeof hardwareData>>(
        `/api/v1/hardware?include_unavailable=${includeUnavail}`,
      ).then(setHardwareData, fail),
      apiFetch<ChatDiagnosticsPayload>("/api/v1/chat/models").then(setChatDiag, () => {}),
    ]);
  };

  // Load on mount, and again once signed in: a page opened behind the sign-in
  // screen got nothing the first time. The loader reads current state, so call it
  // through an Effect Event instead of making it a dependency.
  const loginRequired = useAppStore((s) => s.loginRequired);
  const loadOnMount = useEffectEvent(() => {
    loadAll();
  });
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- false positive: loadAll only sets state after its await
    if (!loginRequired) loadOnMount();
  }, [loginRequired]);

  const updateSettingValues = async (patch: Record<string, unknown>) => {
    try {
      const res = await apiFetch<{ values: Record<string, unknown> }>("/api/v1/settings", {
        method: "PUT",
        body: JSON.stringify({ values: patch }),
      });
      setSettingsData((prev) => (prev ? { ...prev, values: res.values } : prev));
      await refreshBootstrap();
      pushToast("success", t("Settings saved."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Failed to save settings.");
    }
  };

  const updateArchiveFolders = async (nextFolders: string[]) => {
    try {
      await apiFetch("/api/v1/settings/paths", {
        method: "PUT",
        body: JSON.stringify({ paths: { archive_folders: nextFolders } }),
      });
      setPathsData((prev) => (prev ? { ...prev, archive_folders: nextFolders } : prev));
      pushToast("success", t("Updated archive folders."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not update archive folders.");
    }
  };

  const handleHardwareSelect = async (targetId: string) => {
    setHwBusyId(targetId);
    try {
      const updated = await apiFetch<NonNullable<typeof hardwareData> & { message?: string }>(
        `/api/v1/hardware/select?include_unavailable=${showUnavailable}`,
        {
          method: "POST",
          body: JSON.stringify({ target_id: targetId }),
        },
      );
      setHardwareData(updated);
      const s = await apiFetch<SettingsPayload>("/api/v1/settings");
      setSettingsData(s);
      if (updated.message) {
        pushToast("success", updated.message);
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not select backend.");
    } finally {
      setHwBusyId(null);
    }
  };

  const handleHardwareInstall = async (targetId: string) => {
    setHwBusyId(targetId);
    try {
      const updated = await apiFetch<NonNullable<typeof hardwareData> & { message?: string }>(
        `/api/v1/hardware/install?include_unavailable=${showUnavailable}`,
        {
          method: "POST",
          body: JSON.stringify({ target_id: targetId }),
        },
      );
      setHardwareData(updated);
      const s = await apiFetch<SettingsPayload>("/api/v1/settings");
      setSettingsData(s);
      if (updated.message) {
        pushToast("info", updated.message);
      }
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Installation request failed.");
    } finally {
      setHwBusyId(null);
    }
  };

  const vals = settingsData?.values || {};

  return (
    <div className="flex-1 min-h-0 flex flex-col md:flex-row overflow-hidden">
      <aside className="bg-[var(--rf-bg-sidebar)] border-b md:border-b-0 md:border-r border-[var(--rf-border)] w-full md:w-56 p-3 flex md:flex-col gap-1 overflow-x-auto shrink-0">
        <div className="relative mb-1.5 hidden md:block">
          <Search className="w-3.5 h-3.5 text-[var(--rf-text-dim)] absolute left-2.5 top-2 pointer-events-none" />
          <input
            type="text"
            value={settingsSearch}
            onChange={(e) => setSettingsSearch(e.target.value)}
            placeholder={t("Search settings...")}
            className="rf-input w-full pl-8 pr-2.5 py-1 text-xs"
          />
          {settingsSearch.trim() && (
            <div className="mt-1 space-y-0.5 max-h-48 overflow-y-auto">
              {SETTINGS_SEARCH_INDEX.filter((item) => {
                const q = settingsSearch.trim().toLowerCase();
                return (
                  item.label.toLowerCase().includes(q) ||
                  t(item.label).toLowerCase().includes(q) ||
                  item.keywords.includes(q)
                );
              }).map((item) => (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => {
                    openSection(item.section);
                    setSettingsSearch("");
                  }}
                  className="w-full text-left px-2 py-1 rounded text-[0.6875rem] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] hover:bg-[var(--rf-bg-hover)] cursor-pointer truncate"
                >
                  {t(item.label)}
                </button>
              ))}
              <p className="hidden only:block px-2 py-1 text-[0.6875rem] text-[var(--rf-text-dim)]">
                {t("No matches")}
              </p>
            </div>
          )}
        </div>
        {(
          [
            ["appearance", "Appearance & Language"],
            ["profiles", "Profiles & Storage"],
            ["hardware", "Hardware & Runtime"],
            ["connections", "Connections & Keys"],
            ["security", "API & Security"],
            ["library", "Model Library"],
            ["maintenance", "Maintenance"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            onClick={() => openSection(id)}
            className={`px-3 py-2 rounded-lg text-xs font-medium text-left whitespace-nowrap cursor-pointer transition-colors ${
              section === id
                ? "bg-[var(--rf-bg-selected)] text-[var(--rf-text)]"
                : "text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] hover:bg-[var(--rf-bg-hover)]"
            }`}
          >
            {t(label)}
          </button>
        ))}
      </aside>

      {/* Wide screens use the width: a 64rem cap left half of a 1440p window empty. */}
      <div className="flex-1 overflow-y-auto p-5 2xl:px-8 space-y-5 max-w-[120rem]">
        {section === "appearance" && (
          <div className="rf-panel rounded-xl p-5 space-y-4">
            <h2 className="text-sm font-semibold">{t("Appearance & Language")}</h2>
            <div className="grid sm:grid-cols-2 gap-4 text-xs">
              <div>
                <label className="block text-[var(--rf-text-muted)] mb-1">{t("Theme")}</label>
                <RfSelect
                  size="sm"
                  value={theme}
                  onChange={(raw) => {
                    const next = raw as ThemeId;
                    setTheme(next);
                    updateSettingValues({ theme: next });
                  }}
                  options={(settingsData?.themes || []).map((th) => ({
                    value: th.id,
                    label: th.name,
                  }))}
                  className="w-full"
                />
              </div>
              <div>
                <label className="block text-[var(--rf-text-muted)] mb-1">{t("Language")}</label>
                <RfSelect
                  size="sm"
                  value={locale}
                  onChange={(val) => changeLocale(val)}
                  searchable
                  options={(settingsData?.locales || [{ code: "en", name: "English" }]).map(
                    (loc) => ({
                      value: loc.code,
                      label: loc.name,
                    }),
                  )}
                  className="w-full"
                />
              </div>
              <div>
                <label htmlFor="rf-text-scale" className="block text-[var(--rf-text-muted)] mb-1">
                  {t("Text scale")} ({Math.round(fontScale * 100)}%)
                </label>
                <input
                  id="rf-text-scale"
                  type="range"
                  min={0.85}
                  max={1.25}
                  step={0.05}
                  value={fontScale}
                  onChange={(e) => setFontScale(Number(e.target.value))}
                  className="w-full"
                />
              </div>
            </div>
            <label className="flex items-start gap-2 text-xs cursor-pointer">
              <input
                type="checkbox"
                checked={showMature}
                onChange={(e) => setShowMature(e.target.checked)}
                className="mt-0.5"
              />
              <span>
                {t("Show mature content")}
                <span className="block text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("Lists mature models and shows mature previews without blur.")}
                </span>
              </span>
            </label>
          </div>
        )}

        {section === "profiles" && (
          <div className="space-y-4">
            <div className="rf-panel rounded-xl p-5 space-y-3 text-xs">
              <h2 className="text-sm font-semibold">{t("Settings Profiles")}</h2>
              <div className="flex flex-wrap gap-2">
                {(settingsData?.profiles || []).map((p) => {
                  const isActive = settingsData?.active_profile === p;
                  const isNextLaunch = (settingsData?.next_launch_profile || "default") === p;
                  const canDelete = p !== "default" && !isActive;
                  return (
                    <div
                      key={p}
                      className={`inline-flex items-center rounded-lg border overflow-hidden ${
                        isActive
                          ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)] font-semibold"
                          : "rf-btn-secondary"
                      }`}
                    >
                      <button
                        onClick={async () => {
                          await apiFetch("/api/v1/settings/profiles", {
                            method: "POST",
                            body: JSON.stringify({ action: "switch", name: p }),
                          });
                          await loadAll();
                          await refreshBootstrap();
                        }}
                        className="px-3 py-1.5 cursor-pointer flex items-center gap-1.5"
                      >
                        <span>{p}</span>
                        {isNextLaunch && (
                          <span className="text-[0.625rem] px-1.5 py-0.2 rounded bg-emerald-500/20 text-emerald-400">
                            {t("Next")}
                          </span>
                        )}
                      </button>
                      {!isNextLaunch && (
                        <button
                          type="button"
                          onClick={async () => {
                            try {
                              const res = await apiFetch<{ next_launch_profile: string }>(
                                "/api/v1/settings/profiles",
                                {
                                  method: "POST",
                                  body: JSON.stringify({ action: "use_next_launch", name: p }),
                                },
                              );
                              setSettingsData((prev) =>
                                prev
                                  ? { ...prev, next_launch_profile: res.next_launch_profile }
                                  : prev,
                              );
                              pushToast(
                                "info",
                                t("Next launch profile: {name}", { name: res.next_launch_profile }),
                              );
                            } catch (err) {
                              pushToast(
                                "error",
                                err instanceof Error
                                  ? err.message
                                  : "Could not set next launch profile.",
                              );
                            }
                          }}
                          title={t("Use on next launch")}
                          className="px-2 py-1.5 text-[0.625rem] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] border-l border-[var(--rf-border)] cursor-pointer"
                        >
                          {t("Use next")}
                        </button>
                      )}
                      {canDelete && (
                        <button
                          onClick={async () => {
                            if (
                              !window.confirm(
                                t(
                                  "Delete the profile {name} with its settings, folder list and Chat memories? Models and pictures stay.",
                                  { name: p },
                                ),
                              )
                            )
                              return;
                            try {
                              await apiFetch("/api/v1/settings/profiles", {
                                method: "POST",
                                body: JSON.stringify({ action: "delete", name: p }),
                              });
                              await loadAll();
                              pushToast("info", t("Deleted profile: {name}", { name: p }));
                            } catch (err) {
                              pushToast(
                                "error",
                                err instanceof Error ? err.message : "Could not delete profile.",
                              );
                            }
                          }}
                          title={`Delete ${p}`}
                          className="pr-2 pl-1 py-1.5 text-[var(--rf-text-dim)] hover:text-[var(--rf-danger)] cursor-pointer"
                        >
                          <X className="w-3 h-3" />
                        </button>
                      )}
                    </div>
                  );
                })}
              </div>
              <div className="flex gap-2 pt-2">
                <input
                  type="text"
                  value={newProfileName}
                  onChange={(e) => setNewProfileName(e.target.value)}
                  placeholder={t("New profile name")}
                  className="rf-input px-3 py-1.5 flex-1"
                />
                <button
                  onClick={async () => {
                    if (!newProfileName.trim()) return;
                    await apiFetch("/api/v1/settings/profiles", {
                      method: "POST",
                      body: JSON.stringify({ action: "create", name: newProfileName.trim() }),
                    });
                    setNewProfileName("");
                    await loadAll();
                  }}
                  className="rf-btn-primary px-3 py-1.5 cursor-pointer"
                >
                  {t("Create")}
                </button>
              </div>
            </div>

            {pathsData && (
              <>
                <div className="rf-panel rounded-xl p-5 space-y-3 text-xs">
                  <div>
                    <h2 className="text-sm font-semibold">{t("Model & Output Folders")}</h2>
                    {(pathsData.app_root || pathsData.data_root) && (
                      <div className="text-[0.6875rem] text-[var(--rf-text-dim)] mt-1 space-y-0.5">
                        {pathsData.app_root && (
                          <div>{t("Project folder: {path}", { path: pathsData.app_root })}</div>
                        )}
                        {pathsData.data_root && (
                          <div>{t("Active data root: {path}", { path: pathsData.data_root })}</div>
                        )}
                      </div>
                    )}
                  </div>
                  <label className="flex items-start gap-3 py-1 cursor-pointer">
                    <input
                      type="checkbox"
                      className="mt-0.5"
                      checked={vals.models_auto_sort !== false}
                      onChange={(e) => updateSettingValues({ models_auto_sort: e.target.checked })}
                    />
                    <span>
                      <span className="block font-medium">
                        {t("Sort models into media folders automatically")}
                      </span>
                      <span className="block text-[0.6875rem] text-[var(--rf-text-dim)]">
                        {t(
                          "Files in the old flat folders or in folders you chose here move into Images, Video, Audio and 3D folders, inside the same folder. Turn this off if other programs use these folders.",
                        )}
                      </span>
                    </span>
                  </label>
                  {Object.entries(
                    pathsData.resolved_paths ||
                      pathsData.editable_paths ||
                      pathsData.model_paths ||
                      {},
                  ).map(([key, val]) => (
                    <FolderRows
                      key={key}
                      name={key}
                      label={t(FOLDER_LABELS[key] ?? key)}
                      shown={val}
                      saved={pathsData.paths?.[key]}
                      onSave={async (value) => {
                        await apiFetch("/api/v1/settings/paths", {
                          method: "PUT",
                          body: JSON.stringify({ paths: { [key]: value } }),
                        });
                        await loadAll();
                      }}
                    />
                  ))}
                </div>

                <div className="rf-panel rounded-xl p-5 space-y-3 text-xs">
                  <h2 className="text-sm font-semibold">{t("Archive Gallery Folders")}</h2>
                  <p className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Additional output directories scanned in Archive views.")}
                  </p>
                  <div className="space-y-1.5">
                    {(pathsData.archive_folders || []).map((folder) => (
                      <div key={folder} className="flex items-center gap-2">
                        <input
                          type="text"
                          value={folder}
                          readOnly
                          className="rf-input px-2.5 py-1.5 flex-1 text-[0.6875rem]"
                        />
                        <button
                          onClick={() =>
                            updateArchiveFolders(
                              pathsData.archive_folders.filter((item) => item !== folder),
                            )
                          }
                          className="rf-btn-secondary p-1.5 text-[var(--rf-danger)] cursor-pointer"
                          title={t("Remove folder")}
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    ))}
                  </div>
                  <div className="flex gap-2">
                    <input
                      type="text"
                      value={newArchiveFolder}
                      onChange={(e) => setNewArchiveFolder(e.target.value)}
                      placeholder="D:\\Pictures\\AI-Archive"
                      className="rf-input px-3 py-1.5 flex-1 text-xs"
                    />
                    <button
                      onClick={async () => {
                        const chosen = await pickFolder();
                        if (chosen && !pathsData.archive_folders.includes(chosen)) {
                          await updateArchiveFolders([...pathsData.archive_folders, chosen]);
                        }
                      }}
                      className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1 cursor-pointer"
                    >
                      <FolderOpen className="w-3.5 h-3.5" />
                      <span>{t("Browse")}</span>
                    </button>
                    <button
                      onClick={async () => {
                        const trimmed = newArchiveFolder.trim();
                        if (!trimmed || pathsData.archive_folders.includes(trimmed)) return;
                        setNewArchiveFolder("");
                        await updateArchiveFolders([...pathsData.archive_folders, trimmed]);
                      }}
                      className="rf-btn-primary px-3 py-1.5 flex items-center gap-1 cursor-pointer"
                    >
                      <Plus className="w-3.5 h-3.5" />
                      <span>{t("Add")}</span>
                    </button>
                  </div>
                </div>
              </>
            )}
            {settingsData && (
              <label className="block text-xs">
                <span className="block text-[var(--rf-text-muted)] mb-1">
                  {t("Metadata comment (text added to the metadata)")}
                </span>
                <textarea
                  rows={2}
                  defaultValue={String(settingsData.values.meta_comment ?? "")}
                  onBlur={(e) => {
                    if (e.target.value !== String(settingsData.values.meta_comment ?? ""))
                      updateSettingValues({ meta_comment: e.target.value });
                  }}
                  className="rf-input w-full px-2.5 py-1.5"
                />
              </label>
            )}
          </div>
        )}

        {section === "hardware" && settingsData && (
          <div className="space-y-4 text-xs">
            {/* Top summary & Use CPU for everything (matching original RuinedFooocus Hardware tab) */}
            <div className="rf-panel rounded-xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="space-y-0.5">
                  <h2 className="text-sm font-semibold">{t("Detected GPUs & Accelerators")}</h2>
                  {hardwareData?.os_label && (
                    <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {hardwareData.os_label}
                      {hardwareData.runtimes?.torch
                        ? ` · PyTorch ${hardwareData.runtimes.torch} (${hardwareData.torch_platform || hardwareData.runtimes.kind})`
                        : ""}
                    </div>
                  )}
                </div>
                <button
                  type="button"
                  onClick={() => loadHardware()}
                  className="rf-btn-secondary px-2.5 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
                >
                  <RefreshCw className="w-3.5 h-3.5" />
                  <span>{t("Refresh hardware")}</span>
                </button>
              </div>

              {hardwareData?.adapters && hardwareData.adapters.length > 0 ? (
                <div className="grid sm:grid-cols-2 gap-2">
                  {hardwareData.adapters.map((gpu, i) => (
                    <div
                      key={`${gpu.pci_id || i}-${i}`}
                      className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2 flex items-center justify-between gap-2"
                    >
                      <div className="min-w-0">
                        <div className="font-medium text-xs break-words" title={gpu.name}>
                          {gpu.name}
                        </div>
                        <div className="text-[0.625rem] text-[var(--rf-text-dim)]">
                          {gpu.vendor_label || gpu.vendor?.toUpperCase() || "GPU"}
                          {gpu.integrated ? ` · ${t("Integrated, shared memory")}` : ""}
                          {gpu.pci_id ? ` · ${gpu.pci_id}` : ""}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                  {t("No discrete GPU detected (running CPU mode).")}
                </div>
              )}

              <label className="flex items-start gap-2.5 pt-1 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={Boolean(vals.cpu_everywhere)}
                  onChange={async (e) => {
                    await updateSettingValues({ cpu_everywhere: e.target.checked });
                    await loadHardware();
                  }}
                  className="mt-0.5"
                />
                <div>
                  <div className="font-medium">{t("Use CPU for everything")}</div>
                  <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t(
                      "Runs image generation, Chat and background removal on the CPU. Your individual choices are kept.",
                    )}
                  </div>
                </div>
              </label>
            </div>

            {/* Supported on this PC matrix (matching original RuinedFooocus hardware_matrix) */}
            {hardwareData?.support_matrix && (
              <div className="rf-panel rounded-xl overflow-hidden">
                <button
                  type="button"
                  onClick={() => setSupportOpen((o) => !o)}
                  className="w-full px-4 py-3 flex items-center justify-between text-left bg-[var(--rf-bg-panel)] border-b border-[var(--rf-border)] cursor-pointer"
                >
                  <span className="text-sm font-semibold">{t("Supported on this PC")}</span>
                  {supportOpen ? (
                    <ChevronDown className="w-4 h-4 text-[var(--rf-text-muted)]" />
                  ) : (
                    <ChevronRight className="w-4 h-4 text-[var(--rf-text-muted)]" />
                  )}
                </button>

                {supportOpen && (
                  <div className="p-4 space-y-3">
                    <div className="rf-hw-matrix">
                      {hardwareData.support_matrix.cpuForced && (
                        <div className="rf-hw-banner">
                          {t(
                            "Use CPU for everything is enabled — individual GPU selections are paused.",
                          )}
                        </div>
                      )}
                      <div className="rf-hw-groups">
                        {hardwareData.support_matrix.groups.map((group) => (
                          <div key={group.id} className="rf-hw-group">
                            <div className="rf-hw-group-head">
                              <h3 className="rf-hw-group-title">{t(group.title)}</h3>
                              <span className="rf-hw-group-summary">
                                {group.defaultName
                                  ? t("Active default: {name}", { name: tParts(group.defaultName) })
                                  : group.summary}
                              </span>
                            </div>
                            <div className="rf-hw-rows">
                              {group.rows.map((row) => (
                                <div
                                  key={row.id}
                                  className="rf-hw-row"
                                  data-main={row.isMain ? "true" : "false"}
                                  data-status={row.status}
                                >
                                  <div className="rf-hw-info">
                                    <div className="rf-hw-title-line">
                                      <span className="rf-hw-name">{tParts(row.label)}</span>
                                      <span className="rf-hw-runtime-tag">{row.runtimeLabel}</span>
                                    </div>
                                    {row.detail && (
                                      <div className="rf-hw-detail">{t(row.detail)}</div>
                                    )}
                                  </div>
                                  <div className="rf-hw-right">
                                    <span
                                      className={`rf-hw-badge ${
                                        row.status === "installed"
                                          ? "rf-hw-badge-installed"
                                          : row.status === "available"
                                            ? "rf-hw-badge-available"
                                            : "rf-hw-badge-unavailable"
                                      }`}
                                    >
                                      {t(row.statusLabel)}
                                    </span>
                                    {row.canInstall && (
                                      <button
                                        type="button"
                                        disabled={hwBusyId !== null}
                                        onClick={() => handleHardwareInstall(row.id)}
                                        className="rf-hw-btn rf-hw-btn-primary"
                                      >
                                        {t(row.installLabel || "Install")}
                                      </button>
                                    )}
                                    {row.isMain ? (
                                      <span className="rf-hw-badge rf-hw-badge-main">
                                        {t("Main")}
                                      </span>
                                    ) : row.canSetMain ? (
                                      <button
                                        type="button"
                                        disabled={hwBusyId !== null}
                                        onClick={() => handleHardwareSelect(row.id)}
                                        className="rf-hw-btn rf-hw-btn-secondary"
                                      >
                                        {t("Set as main")}
                                      </button>
                                    ) : null}
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    <label className="flex items-center gap-2 pt-1 cursor-pointer text-[0.6875rem] text-[var(--rf-text-muted)]">
                      <input
                        type="checkbox"
                        checked={showUnavailable}
                        onChange={async (e) => {
                          const next = e.target.checked;
                          setShowUnavailable(next);
                          await loadHardware(next);
                        }}
                      />
                      <span>{t("Show unsupported options for other GPUs/OS")}</span>
                    </label>
                  </div>
                )}
              </div>
            )}

            <div className="rf-panel rounded-xl p-5 space-y-4">
              <h2 className="text-sm font-semibold">{t("ComfyUI Compute & Memory Settings")}</h2>
              <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
                {Object.entries(settingsData.compute_choices || {}).map(([key, choices]) => {
                  const field = settingsData.compute_fields?.[key];
                  return (
                    <div key={key}>
                      <label
                        className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]"
                        title={field ? t(field.description) : undefined}
                      >
                        {field ? t(field.label) : key}
                      </label>
                      <RfSelect
                        size="sm"
                        value={String(vals[key] ?? choices[0] ?? "Auto")}
                        onChange={(val) => updateSettingValues({ [key]: val })}
                        options={choices.map((value) => ({
                          value,
                          label: COMPUTE_VALUE_LABELS[value] ?? value,
                        }))}
                        className="w-full"
                      />
                      {field && (
                        <p className="mt-1 text-[0.625rem] text-[var(--rf-text-muted)]">
                          {t(field.description)}
                        </p>
                      )}
                    </div>
                  );
                })}
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                    {t("Reserved VRAM for other programs (GB, Auto)")}
                  </label>
                  <input
                    type="text"
                    value={String(vals.image_reserve_vram ?? "Auto")}
                    onBlur={(e) => updateSettingValues({ image_reserve_vram: e.target.value })}
                    onChange={(e) =>
                      setSettingsData((prev) =>
                        prev
                          ? {
                              ...prev,
                              values: { ...prev.values, image_reserve_vram: e.target.value },
                            }
                          : prev,
                      )
                    }
                    placeholder={t("Auto or 1.5 GB")}
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                    {t("VRAM headroom while loading (GB, Auto)")}
                  </label>
                  <input
                    type="text"
                    value={String(vals.image_vram_headroom ?? "Auto")}
                    onBlur={(e) => updateSettingValues({ image_vram_headroom: e.target.value })}
                    onChange={(e) =>
                      setSettingsData((prev) =>
                        prev
                          ? {
                              ...prev,
                              values: { ...prev.values, image_vram_headroom: e.target.value },
                            }
                          : prev,
                      )
                    }
                    placeholder={t("Auto")}
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                    {t("Free idle models after (minutes, 0 = never)")}
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={1440}
                    value={String(vals.unload_idle_minutes ?? 15)}
                    onBlur={(e) =>
                      updateSettingValues({ unload_idle_minutes: Number(e.target.value) || 0 })
                    }
                    onChange={(e) =>
                      setSettingsData((prev) =>
                        prev
                          ? {
                              ...prev,
                              values: { ...prev.values, unload_idle_minutes: e.target.value },
                            }
                          : prev,
                      )
                    }
                    title={t(
                      "RF also frees its models at once when it is idle and other programs, such as a game, need the GPU or RAM.",
                    )}
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
              </div>
              <div className="flex flex-wrap gap-4 pt-1">
                {(
                  [
                    [
                      "preload_image_model",
                      "Preload image model",
                      "Reads the start model into free RAM when RF starts, so the first picture begins sooner. Uses no graphics memory.",
                    ],
                    ["cpu_everywhere", "Force CPU everywhere", ""],
                  ] as const
                ).map(([key, label, hint]) => (
                  <label
                    key={key}
                    title={hint ? t(hint) : undefined}
                    className="flex items-center gap-2 cursor-pointer"
                  >
                    <input
                      type="checkbox"
                      checked={Boolean(vals[key])}
                      onChange={(e) => updateSettingValues({ [key]: e.target.checked })}
                    />
                    <span>{t(label)}</span>
                  </label>
                ))}
              </div>
            </div>

            <div className="rf-panel rounded-xl p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h2 className="text-sm font-semibold">{t("Local Chat Runtime (llama.cpp)")}</h2>
                <button
                  type="button"
                  onClick={refreshChatRuntime}
                  disabled={chatDiagBusy}
                  className="rf-btn-secondary px-3 py-1 text-xs flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${chatDiagBusy ? "animate-spin" : ""}`} />
                  <span>{t("Refresh chat runtime")}</span>
                </button>
              </div>
              <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                    {t("llama.cpp server backend")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={String(vals.llama_backend ?? "Auto")}
                    onChange={(val) => updateSettingValues({ llama_backend: val })}
                    options={(
                      hardwareData?.llm_backends?.choices || [
                        "Auto",
                        "Vulkan",
                        "ROCm",
                        "CUDA",
                        "SYCL",
                        "CPU",
                      ]
                    ).map((b) => ({
                      value: b,
                      label: hardwareData?.llm_backends?.installed?.includes(b)
                        ? `${b} (Installed)`
                        : b,
                    }))}
                    className="w-full"
                  />
                </div>
                {/* An optional package; without it this choice changes nothing. */}
                {hardwareData?.llm_backends?.xllamacpp_installed && (
                  <div>
                    <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                      {t("xllamacpp backend")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={String(vals.xllamacpp_backend ?? "Auto")}
                      onChange={(val) => updateSettingValues({ xllamacpp_backend: val })}
                      options={
                        hardwareData?.llm_backends?.xllamacpp_choices ||
                        settingsData.xllamacpp_backends || ["Auto", "CPU", "Vulkan"]
                      }
                      className="w-full"
                    />
                  </div>
                )}
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                    {t("GPU Layers (-1 = auto/all)")}
                  </label>
                  <input
                    type="number"
                    min={-1}
                    max={256}
                    value={Number(vals.llm_n_gpu_layers ?? -1)}
                    onChange={(e) =>
                      updateSettingValues({ llm_n_gpu_layers: Number(e.target.value) })
                    }
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                    {t("Batch size (llm_batch_size)")}
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={16384}
                    step={128}
                    value={Number(vals.llm_batch_size ?? 512)}
                    onChange={(e) =>
                      updateSettingValues({ llm_batch_size: Number(e.target.value) })
                    }
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                    {t("MoE CPU cache share (0-1)")}
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={1}
                    step={0.05}
                    value={Number(vals.llama_moe_cache_cpu_share ?? 0.5)}
                    onChange={(e) =>
                      updateSettingValues({ llama_moe_cache_cpu_share: Number(e.target.value) })
                    }
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
              </div>
              <div className="flex flex-wrap gap-4">
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(vals.llama_moe_cache_cpu_share_enabled)}
                    onChange={(e) =>
                      updateSettingValues({ llama_moe_cache_cpu_share_enabled: e.target.checked })
                    }
                  />
                  <span>{t("Enable MoE CPU cache sharing")}</span>
                </label>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={Boolean(vals.llm_use_model_defaults)}
                    onChange={(e) =>
                      updateSettingValues({ llm_use_model_defaults: e.target.checked })
                    }
                  />
                  <span>{t("Use GGUF model sampling defaults")}</span>
                </label>
              </div>

              <ChatSpeedSettings
                vals={vals}
                update={updateSettingValues}
                adapters={hardwareData?.adapters ?? []}
              />

              <div className="pt-2 border-t border-[var(--rf-border)] space-y-2.5">
                <div className="text-xs font-semibold text-[var(--rf-text-muted)]">
                  {t("Reasoning defaults")}
                </div>
                <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">
                  <div>
                    <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                      {t("Chat reasoning mode")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={String(vals.llm_chat_reasoning_mode ?? "Auto")}
                      onChange={(val) => updateSettingValues({ llm_chat_reasoning_mode: val })}
                      options={settingsData.reasoning_choices?.chat_mode || ["Auto", "Off", "On"]}
                      className="w-full"
                    />
                  </div>
                  <div>
                    <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                      {t("Chat reasoning effort")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={String(vals.llm_chat_reasoning_effort ?? "Auto")}
                      onChange={(val) => updateSettingValues({ llm_chat_reasoning_effort: val })}
                      options={
                        settingsData.reasoning_choices?.chat_effort || [
                          "Auto",
                          "Low",
                          "Medium",
                          "High",
                        ]
                      }
                      className="w-full"
                    />
                  </div>
                  <div>
                    <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                      {t("Prompt rewrite reasoning mode")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={String(vals.llm_rewrite_reasoning_mode ?? "Auto")}
                      onChange={(val) => updateSettingValues({ llm_rewrite_reasoning_mode: val })}
                      options={
                        settingsData.reasoning_choices?.rewrite_mode || ["Auto", "Off", "On"]
                      }
                      className="w-full"
                    />
                  </div>
                  <div>
                    <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                      {t("Prompt rewrite reasoning effort")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={String(vals.llm_rewrite_reasoning_effort ?? "Auto")}
                      onChange={(val) => updateSettingValues({ llm_rewrite_reasoning_effort: val })}
                      options={
                        settingsData.reasoning_choices?.rewrite_effort || [
                          "Auto",
                          "Low",
                          "Medium",
                          "High",
                        ]
                      }
                      className="w-full"
                    />
                  </div>
                </div>
              </div>

              <details className="pt-2 border-t border-[var(--rf-border)]">
                <summary className="text-xs font-semibold cursor-pointer text-[var(--rf-text-muted)] select-none">
                  {t("Chat model diagnostics")}
                </summary>
                {chatDiag ? (
                  <div className="mt-3 space-y-2.5 text-[0.6875rem]">
                    <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-2">
                      <div className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2">
                        <div className="text-[var(--rf-text-dim)]">{t("Active model")}</div>
                        <div className="font-mono break-all mt-0.5">
                          {chatDiag.active_model || t("None loaded")}
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2">
                        <div className="text-[var(--rf-text-dim)]">{t("Load state")}</div>
                        <div className="font-mono break-all mt-0.5">
                          {typeof chatDiag.load_state === "string"
                            ? chatDiag.load_state
                            : chatDiag.load_state
                              ? JSON.stringify(chatDiag.load_state)
                              : t("Idle")}
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2">
                        <div className="text-[var(--rf-text-dim)]">{t("Active projector")}</div>
                        <div className="font-mono break-all mt-0.5">
                          {chatDiag.vision_projector || t("None")}
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2">
                        <div className="text-[var(--rf-text-dim)]">{t("Selected model")}</div>
                        <div className="font-mono break-all mt-0.5">
                          {chatDiag.selected || t("None")}
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2">
                        <div className="text-[var(--rf-text-dim)]">{t("Selected projector")}</div>
                        <div className="font-mono break-all mt-0.5">
                          {chatDiag.selected_projector || t("Auto")}
                        </div>
                      </div>
                      <div className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2">
                        <div className="text-[var(--rf-text-dim)]">
                          {t("Installed local models")}
                        </div>
                        <div className="font-mono mt-0.5">{chatDiag.models.length}</div>
                      </div>
                    </div>
                    {chatDiag.runtime_info && (
                      <div className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2 whitespace-pre-wrap font-mono">
                        {/* The runtime summary marks names with **bold**. */}
                        {chatDiag.runtime_info
                          .split(/\*\*(.+?)\*\*/)
                          .map((part, index) =>
                            index % 2 ? <strong key={index}>{part}</strong> : part,
                          )}
                      </div>
                    )}
                    {chatDiag.moe_cache && Object.keys(chatDiag.moe_cache).length > 0 && (
                      <div className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2 overflow-x-auto">
                        <div className="text-[var(--rf-text-dim)] mb-1">{t("MoE cache state")}</div>
                        <pre className="font-mono whitespace-pre-wrap">
                          {JSON.stringify(chatDiag.moe_cache, null, 2)}
                        </pre>
                      </div>
                    )}
                    {chatDiag.runtime_snapshot &&
                      Object.keys(chatDiag.runtime_snapshot).length > 0 && (
                        <div className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2 overflow-x-auto">
                          <div className="text-[var(--rf-text-dim)] mb-1">
                            {t("Runtime snapshot")}
                          </div>
                          <pre className="font-mono whitespace-pre-wrap">
                            {JSON.stringify(chatDiag.runtime_snapshot, null, 2)}
                          </pre>
                        </div>
                      )}
                  </div>
                ) : (
                  <div className="mt-2 text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t("Diagnostics unavailable.")}
                  </div>
                )}
              </details>
            </div>

            <div className="rf-panel rounded-xl p-5 space-y-4">
              <div>
                <h2 className="text-sm font-semibold">{t("Documents and RAG")}</h2>
                <p className="text-[0.6875rem] text-[var(--rf-text-dim)] mt-0.5">
                  {t("Embedding model and device used to index attached chat documents.")}
                </p>
              </div>
              <div className="grid sm:grid-cols-2 gap-3">
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                    {t("Embedding model")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={String(
                      vals.rag_embedding_model ??
                        settingsData.rag_embedding_models?.[0] ??
                        "sentence-transformers/all-MiniLM-L6-v2",
                    )}
                    onChange={(val) => updateSettingValues({ rag_embedding_model: val })}
                    options={(
                      settingsData.rag_embedding_models || [
                        "sentence-transformers/all-MiniLM-L6-v2",
                      ]
                    ).map((id) => {
                      // Not on disk yet: it downloads the first time Chat searches documents.
                      const info = settingsData.rag_embedding_downloads?.[id];
                      return {
                        value: id,
                        label:
                          info && !info.installed
                            ? downloadLabel({ label: id, bytes: info.bytes, vram_bytes: null }, t)
                            : id,
                      };
                    })}
                    className="w-full"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                    {t("Embedding device")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={String(vals.rag_embedding_device ?? "Auto")}
                    onChange={(val) => updateSettingValues({ rag_embedding_device: val })}
                    options={settingsData.rag_embedding_devices || ["Auto", "CPU"]}
                    className="w-full"
                  />
                </div>
              </div>
            </div>

            <ScultaRuntimePanel />

            {hardwareData && (
              <div className="rf-panel rounded-xl p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <h2 className="text-sm font-semibold">{t("Native Component Updates")}</h2>
                    <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {t(
                        "ComfyUI, ComfyUI-GGUF, and llama.cpp release channel (applies next online start).",
                      )}
                    </div>
                  </div>
                  <div className="w-56">
                    <RfSelect
                      size="sm"
                      value={String(
                        vals.native_update_channel ??
                          hardwareData.native_update_channel ??
                          "stable",
                      )}
                      onChange={async (val) => {
                        await updateSettingValues({ native_update_channel: val });
                        await loadHardware();
                      }}
                      options={[
                        { value: "pinned", label: t("Tested versions") },
                        { value: "stable", label: t("Latest stable releases") },
                        { value: "latest", label: t("Latest from GitHub") },
                      ]}
                      className="w-full"
                    />
                  </div>
                </div>
                {(hardwareData.native_sources?.repos || []).length > 0 && (
                  <div className="grid sm:grid-cols-2 gap-2">
                    {hardwareData.native_sources!.repos!.map((repo) => (
                      <div
                        key={repo.name}
                        className="rounded-lg bg-[var(--rf-bg-input)] border border-[var(--rf-border)] px-3 py-2 flex items-center justify-between gap-2"
                      >
                        <span className="font-medium truncate">{repo.name}</span>
                        <span className="text-[0.6875rem] font-mono text-[var(--rf-text-muted)] shrink-0">
                          {repo.label} ({repo.current ? repo.current.slice(0, 10) : "not installed"}
                          )
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}

            {hardwareData && (
              <details className="rf-panel rounded-xl p-4">
                <summary className="text-xs font-semibold cursor-pointer text-[var(--rf-text-muted)]">
                  {t("Raw hardware diagnostics")}
                </summary>
                <pre className="mt-3 bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-3 text-[0.6875rem] overflow-x-auto">
                  {JSON.stringify(hardwareData, null, 2)}
                </pre>
              </details>
            )}
          </div>
        )}

        {section === "connections" && (
          <div className="space-y-4 text-xs">
            <CivitaiKeyPanel />
            <HuggingFaceTokenPanel />
            <div className="rf-panel rounded-xl p-5 space-y-4">
              <h2 className="text-sm font-semibold">{t("Backend Connection & API")}</h2>
              <div className="space-y-2">
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1">
                    {t("Backend URL")}
                  </label>
                  <input
                    type="url"
                    value={remoteUrl}
                    onChange={(e) => setRemoteUrl(e.target.value)}
                    className="rf-input w-full px-3 py-2"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1">
                    {t("Session / API Token")}
                  </label>
                  <input
                    type="password"
                    value={remoteToken}
                    onChange={(e) => setRemoteToken(e.target.value)}
                    className="rf-input w-full px-3 py-2"
                  />
                </div>
                <div className="flex gap-2 pt-1">
                  <button
                    onClick={async () => {
                      if (isTauri()) {
                        const updated = await invokeTauri<BackendInfo>("connect_remote_backend", {
                          url: remoteUrl,
                          token: remoteToken,
                        });
                        useAppStore.setState({ backend: updated });
                      }
                      setApiConnection(remoteUrl, remoteToken);
                      await refreshBootstrap();
                      pushToast("success", t("Connected to backend."));
                    }}
                    className="rf-btn-primary px-3 py-1.5 flex items-center gap-1.5 cursor-pointer"
                  >
                    <Plug className="w-3.5 h-3.5" />
                    <span>{t("Connect")}</span>
                  </button>
                  <button
                    onClick={() => setConsoleOpen(true)}
                    className="rf-btn-secondary px-3 py-1.5 flex items-center gap-1.5 cursor-pointer"
                  >
                    <Terminal className="w-3.5 h-3.5" />
                    <span>{t("Open Console Logs")}</span>
                  </button>
                </div>
              </div>
            </div>

            {settingsData && (
              <div className="rf-panel rounded-xl p-5 space-y-3">
                <h2 className="text-sm font-semibold">{t("Downloads")}</h2>
                <div className="grid sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                      {t("Downloads at once")}
                    </label>
                    <RfSelect
                      size="sm"
                      value={String(vals.download_parallel ?? 3)}
                      onChange={(value) =>
                        updateSettingValues({ download_parallel: Number(value) })
                      }
                      options={["1", "2", "3", "4", "5", "6", "7", "8"]}
                    />
                    <p className="mt-1 text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {t("More wait in the queue. Applies to the next download that starts.")}
                    </p>
                  </div>
                  <div>
                    <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                      {t("Speed limit (MB/s, all downloads together)")}
                    </label>
                    <input
                      type="number"
                      min={0}
                      step={1}
                      value={Number(vals.download_speed_limit_mbps ?? 0)}
                      onChange={(e) =>
                        updateSettingValues({
                          download_speed_limit_mbps: Math.max(0, Number(e.target.value) || 0),
                        })
                      }
                      className="rf-input w-full px-3 py-1.5"
                    />
                    <p className="mt-1 text-[0.6875rem] text-[var(--rf-text-dim)]">
                      {Number(vals.download_speed_limit_mbps ?? 0) > 0
                        ? t("Capped at {speed} MB/s; applies to running downloads at once.", {
                            speed: Number(vals.download_speed_limit_mbps),
                          })
                        : t("0: uncapped, as fast as the connection allows.")}
                    </p>
                  </div>
                </div>
              </div>
            )}

            {settingsData && (
              <div className="rf-panel rounded-xl p-5 space-y-3">
                <h2 className="text-sm font-semibold">{t("Startup & Server Defaults")}</h2>
                <div className="grid sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[var(--rf-text-muted)] mb-1 text-[0.6875rem]">
                      {t("Default server port")}
                    </label>
                    <input
                      type="number"
                      min={1}
                      max={65535}
                      value={Number(vals.startup_port ?? 7860)}
                      onChange={(e) =>
                        updateSettingValues({ startup_port: Number(e.target.value) })
                      }
                      className="rf-input w-full px-3 py-1.5"
                    />
                  </div>
                </div>
                <div className="flex flex-wrap gap-4 pt-1">
                  {(
                    [
                      ["startup_offline", "Start in offline mode"],
                      ["startup_source_updates", "Automatically update RuinedFooocus"],
                      ["startup_skip_dependency_install", "Skip startup dependency checks"],
                    ] as const
                  ).map(([key, label]) => (
                    <label key={key} className="flex items-center gap-2 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={Boolean(vals[key])}
                        onChange={(e) => updateSettingValues({ [key]: e.target.checked })}
                      />
                      <span>{t(label)}</span>
                    </label>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}

        {section === "security" && settingsData && (
          <SecurityPanel values={vals} updateSettingValues={updateSettingValues} />
        )}

        {section === "library" && <ModelLibrary />}

        {section === "maintenance" && (
          <div className="space-y-4 text-xs">
            <div className="rf-panel rounded-xl p-5 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold">{t("Cache Storage & Actions")}</h2>
                  <div className="text-[0.6875rem] text-[var(--rf-text-dim)]">
                    {t(
                      "Inspect derived cache sizes or clear temporary caches without touching models or outputs.",
                    )}
                  </div>
                </div>
                <button
                  type="button"
                  disabled={cacheBusy}
                  onClick={loadCacheStats}
                  className="rf-btn-secondary px-3 py-1.5 flex items-center gap-1.5 cursor-pointer"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${cacheBusy ? "animate-spin" : ""}`} />
                  <span>{t("Refresh cache sizes")}</span>
                </button>
              </div>

              {cacheStats && (
                <div className="rounded-lg border border-[var(--rf-border)] overflow-hidden">
                  <div className="divide-y divide-[var(--rf-border)]">
                    {/* Only what can be cleared: rows the app must keep (artwork, active
                        downloads, runtimes, uploads) had a "Retained" label and no action. */}
                    {cacheStats.categories
                      .filter((cat) => !cat.protected)
                      .map((cat) => (
                        <div
                          key={cat.id}
                          className="px-3 py-2.5 flex flex-wrap items-center justify-between gap-2 bg-[var(--rf-bg-sidebar)]"
                        >
                          <div className="min-w-0 flex-1">
                            <div className="font-medium">{t(cat.label)}</div>
                            <div className="text-[0.625rem] text-[var(--rf-text-dim)]">
                              {t(cat.reason)}
                            </div>
                          </div>
                          <div className="flex items-center gap-3 shrink-0">
                            <span className="font-mono text-[0.6875rem] text-[var(--rf-text-muted)]">
                              {t(cat.files === 1 ? "1 file · {size}" : "{count} files · {size}", {
                                count: cat.files,
                                size: cat.bytes ? formatSize(cat.bytes) : "0 B",
                              })}
                            </span>
                            {!cat.protected ? (
                              <button
                                type="button"
                                disabled={cacheBusy || cat.files === 0}
                                onClick={async () => {
                                  try {
                                    const result = await apiFetch<{
                                      removed: number;
                                      skipped: number;
                                      errors: string[];
                                    }>("/api/v1/maintenance/clean-cache", {
                                      method: "POST",
                                      body: JSON.stringify({ category: cat.id }),
                                    });
                                    await loadCacheStats();
                                    if (result.errors.length) pushToast("error", result.errors[0]);
                                    else if (result.skipped || !result.removed) {
                                      pushToast(
                                        "info",
                                        t("{removed} cleared, {skipped} kept", {
                                          removed: result.removed,
                                          skipped: result.skipped,
                                        }),
                                      );
                                    } else
                                      pushToast(
                                        "success",
                                        t("Cleared: {name}", { name: t(cat.label) }),
                                      );
                                  } catch (err) {
                                    pushToast(
                                      "error",
                                      err instanceof Error ? err.message : t("Failed"),
                                    );
                                  }
                                }}
                                className="rf-btn-secondary px-2.5 py-1 text-[0.6875rem] cursor-pointer"
                              >
                                {t("Clear")}
                              </button>
                            ) : null}
                          </div>
                        </div>
                      ))}
                  </div>
                  {cacheStats.categories.some((cat) => cat.protected && cat.bytes) && (
                    <p className="px-3 py-2 text-[0.625rem] text-[var(--rf-text-dim)] border-t border-[var(--rf-border)]">
                      {t(
                        "Not listed: {size} the app keeps in use (model artwork, active downloads, runtimes, uploads). Remove models in Model Library and stop downloads in Downloads.",
                        {
                          size: formatSize(
                            cacheStats.categories
                              .filter((cat) => cat.protected)
                              .reduce((sum, cat) => sum + (cat.bytes || 0), 0),
                          ),
                        },
                      )}
                    </p>
                  )}
                </div>
              )}

              <div className="flex flex-wrap gap-3 pt-1">
                <button
                  onClick={async () => {
                    await apiFetch("/api/v1/maintenance/clean-cache", { method: "POST" });
                    if (cacheStats) await loadCacheStats();
                    pushToast("success", t("Cleared temporary upload and thumbnail caches."));
                  }}
                  className="rf-btn-secondary px-4 py-2 flex items-center gap-2 cursor-pointer"
                >
                  <Trash2 className="w-4 h-4" />
                  <span>{t("Clean temporary caches")}</span>
                </button>
                <button
                  onClick={async () => {
                    // Refused (409) while a job runs or waits: the reason is shown.
                    try {
                      const res = await apiFetch<{ unloaded: string[] }>(
                        "/api/v1/maintenance/unload-models",
                        { method: "POST" },
                      );
                      pushToast(
                        "success",
                        res.unloaded?.length
                          ? t("Unloaded: {names}", { names: res.unloaded.join(", ") })
                          : t("No models were loaded."),
                      );
                    } catch (err) {
                      pushToast("error", err instanceof Error ? err.message : String(err));
                    }
                  }}
                  className="rf-btn-secondary px-4 py-2 flex items-center gap-2 cursor-pointer"
                >
                  <Power className="w-4 h-4" />
                  <span>{t("Unload all models")}</span>
                </button>
                <button
                  onClick={async () => {
                    const nextPending = !hardwareData?.reinstall_torch_pending;
                    const res = await apiFetch<{ pending: boolean }>(
                      "/api/v1/maintenance/reinstall-torch",
                      {
                        method: "POST",
                        body: JSON.stringify({ pending: nextPending }),
                      },
                    );
                    await loadHardware();
                    pushToast(
                      "info",
                      res.pending
                        ? t("PyTorch reinstall scheduled for next online launch.")
                        : t("Cancelled pending PyTorch reinstall."),
                    );
                  }}
                  className="rf-btn-secondary px-4 py-2 flex items-center gap-2 cursor-pointer"
                >
                  <RefreshCw className="w-4 h-4" />
                  <span>
                    {hardwareData?.reinstall_torch_pending
                      ? t("Cancel pending PyTorch reinstall")
                      : t("Reinstall PyTorch on next online launch")}
                  </span>
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
