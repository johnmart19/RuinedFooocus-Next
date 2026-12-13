import React, { useEffect, useState } from "react";
import { ChevronDown, ChevronRight, FolderOpen, Trash2, Power, Plug, Terminal, Plus, X, RefreshCw } from "lucide-react";
import { apiFetch, invokeTauri, isTauri, pickFolder, setApiConnection } from "@/api/client";
import type { BackendInfo, ThemeId } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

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
  rows: SupportMatrixRow[];
}

interface SupportMatrixPayload {
  groups: SupportMatrixGroup[];
  cpuForced: boolean;
  hiddenUnsupportedCount: number;
}

interface SettingsPayload {
  active_profile: string;
  profiles: string[];
  values: Record<string, unknown>;
  locales: Array<{ code: string; name: string }>;
  themes: Array<{ id: string; name: string }>;
  compute_choices: Record<string, string[]>;
  xllamacpp_backends?: string[];
}

export const SettingsPage: React.FC = () => {
  const { t } = useI18n();
  const theme = useAppStore((s) => s.theme);
  const setTheme = useAppStore((s) => s.setTheme);
  const fontScale = useAppStore((s) => s.fontScale);
  const setFontScale = useAppStore((s) => s.setFontScale);
  const locale = useAppStore((s) => s.locale);
  const changeLocale = useAppStore((s) => s.changeLocale);
  const backend = useAppStore((s) => s.backend);
  const setConsoleOpen = useAppStore((s) => s.setConsoleOpen);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const pushToast = useAppStore((s) => s.pushToast);

  const [section, setSection] = useState<
    "appearance" | "profiles" | "hardware" | "connections" | "maintenance"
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
    support_matrix?: SupportMatrixPayload;
    [key: string]: unknown;
  } | null>(null);
  const [supportOpen, setSupportOpen] = useState(true);
  const [showUnavailable, setShowUnavailable] = useState(true);
  const [hwBusyId, setHwBusyId] = useState<string | null>(null);
  const [newProfileName, setNewProfileName] = useState("");
  const [newArchiveFolder, setNewArchiveFolder] = useState("");
  const [remoteUrl, setRemoteUrl] = useState(backend.url || "http://127.0.0.1:7860");
  const [remoteToken, setRemoteToken] = useState(backend.token || "");

  const loadHardware = async (includeUnavail = showUnavailable) => {
    const h = await apiFetch<NonNullable<typeof hardwareData>>(
      `/api/v1/hardware?include_unavailable=${includeUnavail}`
    );
    setHardwareData(h);
    return h;
  };

  const loadAll = async (includeUnavail = showUnavailable) => {
    try {
      const [s, p, h] = await Promise.all([
        apiFetch<SettingsPayload>("/api/v1/settings"),
        apiFetch<typeof pathsData>("/api/v1/settings/paths"),
        apiFetch<NonNullable<typeof hardwareData>>(
          `/api/v1/hardware?include_unavailable=${includeUnavail}`
        ),
      ]);
      setSettingsData(s);
      setPathsData(p);
      setHardwareData(h);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not load settings.");
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  const updateSettingValues = async (patch: Record<string, unknown>) => {
    try {
      const res = await apiFetch<{ values: Record<string, unknown> }>("/api/v1/settings", {
        method: "PUT",
        body: JSON.stringify({ values: patch }),
      });
      setSettingsData((prev) => (prev ? { ...prev, values: res.values } : prev));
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
        }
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
        }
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
        {(
          [
            ["appearance", "Appearance & Language"],
            ["profiles", "Profiles & Storage"],
            ["hardware", "Hardware & Runtime"],
            ["connections", "Connections & API"],
            ["maintenance", "Maintenance"],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            onClick={() => setSection(id)}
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

      <div className="flex-1 overflow-y-auto p-5 max-w-4xl space-y-5">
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
                    })
                  )}
                  className="w-full"
                />
              </div>
              <div>
                <label className="block text-[var(--rf-text-muted)] mb-1">
                  {t("Text scale")} ({Math.round(fontScale * 100)}%)
                </label>
                <input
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
          </div>
        )}

        {section === "profiles" && (
          <div className="space-y-4">
            <div className="rf-panel rounded-xl p-5 space-y-3 text-xs">
              <h2 className="text-sm font-semibold">{t("Settings Profiles")}</h2>
              <div className="flex flex-wrap gap-2">
                {(settingsData?.profiles || []).map((p) => {
                  const isActive = settingsData?.active_profile === p;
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
                        className="px-3 py-1.5 cursor-pointer"
                      >
                        {p}
                      </button>
                      {canDelete && (
                        <button
                          onClick={async () => {
                            try {
                              await apiFetch("/api/v1/settings/profiles", {
                                method: "POST",
                                body: JSON.stringify({ action: "delete", name: p }),
                              });
                              await loadAll();
                              pushToast("info", `Deleted profile: ${p}`);
                            } catch (err) {
                              pushToast(
                                "error",
                                err instanceof Error ? err.message : "Could not delete profile."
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
                      <div className="text-[11px] text-[var(--rf-text-dim)] mt-1 space-y-0.5">
                        {pathsData.app_root && <div>Project folder: {pathsData.app_root}</div>}
                        {pathsData.data_root && <div>Active data root: {pathsData.data_root}</div>}
                      </div>
                    )}
                  </div>
                  {Object.entries(
                    pathsData.resolved_paths || pathsData.editable_paths || pathsData.model_paths
                  ).map(([key, val]) => (
                    <div key={key} className="flex items-center gap-2">
                      <span className="w-44 truncate text-[var(--rf-text-muted)]">{key}</span>
                      <input
                        type="text"
                        value={val}
                        readOnly
                        className="rf-input px-2.5 py-1.5 flex-1 text-[11px]"
                      />
                      <button
                        onClick={async () => {
                          const chosen = await pickFolder(val.split(",")[0]?.trim());
                          if (!chosen) return;
                          const orig = pathsData.paths?.[key];
                          const payloadVal = Array.isArray(orig) ? [chosen] : chosen;
                          await apiFetch("/api/v1/settings/paths", {
                            method: "PUT",
                            body: JSON.stringify({ paths: { [key]: payloadVal } }),
                          });
                          await loadAll();
                        }}
                        className="rf-btn-secondary p-1.5 cursor-pointer"
                      >
                        <FolderOpen className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))}
                </div>

                <div className="rf-panel rounded-xl p-5 space-y-3 text-xs">
                  <h2 className="text-sm font-semibold">{t("Archive Gallery Folders")}</h2>
                  <p className="text-[11px] text-[var(--rf-text-dim)]">
                    {t("Additional output directories scanned in Archive views.")}
                  </p>
                  <div className="space-y-1.5">
                    {(pathsData.archive_folders || []).map((folder) => (
                      <div key={folder} className="flex items-center gap-2">
                        <input
                          type="text"
                          value={folder}
                          readOnly
                          className="rf-input px-2.5 py-1.5 flex-1 text-[11px]"
                        />
                        <button
                          onClick={() =>
                            updateArchiveFolders(
                              pathsData.archive_folders.filter((item) => item !== folder)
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
                    <div className="text-[11px] text-[var(--rf-text-dim)]">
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
                        <div className="font-medium text-xs truncate">{gpu.name}</div>
                        <div className="text-[10px] text-[var(--rf-text-dim)]">
                          {gpu.vendor_label || gpu.vendor?.toUpperCase() || "GPU"}
                          {gpu.pci_id ? ` · ${gpu.pci_id}` : ""}
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="text-[11px] text-[var(--rf-text-dim)]">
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
                  <div className="text-[11px] text-[var(--rf-text-dim)]">
                    {t(
                      "Runs image generation, Chat and background removal on the CPU. Your individual choices are kept."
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
                          {t("Use CPU for everything is enabled — individual GPU selections are paused.")}
                        </div>
                      )}
                      <div className="rf-hw-groups">
                        {hardwareData.support_matrix.groups.map((group) => (
                          <div key={group.id} className="rf-hw-group">
                            <div className="rf-hw-group-head">
                              <h3 className="rf-hw-group-title">{t(group.title)}</h3>
                              <span className="rf-hw-group-summary">{group.summary}</span>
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
                                      <span className="rf-hw-name">{row.label}</span>
                                      <span className="rf-hw-runtime-tag">{row.runtimeLabel}</span>
                                    </div>
                                    {row.detail && (
                                      <div className="rf-hw-detail">{row.detail}</div>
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

                    <label className="flex items-center gap-2 pt-1 cursor-pointer text-[11px] text-[var(--rf-text-muted)]">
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
                {Object.entries(settingsData.compute_choices).map(([key, choices]) => (
                  <div key={key}>
                    <label className="block text-[var(--rf-text-muted)] mb-1 text-[11px]">{key}</label>
                    <RfSelect
                      size="sm"
                      value={String(vals[key] ?? choices[0] ?? "Auto")}
                      onChange={(val) => updateSettingValues({ [key]: val })}
                      options={choices}
                      className="w-full"
                    />
                  </div>
                ))}
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[11px]">
                    image_reserve_vram
                  </label>
                  <input
                    type="text"
                    value={String(vals.image_reserve_vram ?? "Auto")}
                    onBlur={(e) => updateSettingValues({ image_reserve_vram: e.target.value })}
                    onChange={(e) =>
                      setSettingsData((prev) =>
                        prev ? { ...prev, values: { ...prev.values, image_reserve_vram: e.target.value } } : prev
                      )
                    }
                    placeholder="Auto or 1.5 GB"
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[11px]">
                    image_vram_headroom
                  </label>
                  <input
                    type="text"
                    value={String(vals.image_vram_headroom ?? "Auto")}
                    onBlur={(e) => updateSettingValues({ image_vram_headroom: e.target.value })}
                    onChange={(e) =>
                      setSettingsData((prev) =>
                        prev ? { ...prev, values: { ...prev.values, image_vram_headroom: e.target.value } } : prev
                      )
                    }
                    placeholder="Auto"
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
              </div>
              <div className="flex flex-wrap gap-4 pt-1">
                {(
                  [
                    ["preload_image_model", "Preload image model"],
                    ["gguf_patch_on_device", "GGUF patch on device"],
                    ["cpu_everywhere", "Force CPU everywhere"],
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

            <div className="rf-panel rounded-xl p-5 space-y-4">
              <h2 className="text-sm font-semibold">{t("Local Chat Runtime (llama.cpp)")}</h2>
              <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[11px]">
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
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[11px]">
                    {t("xllamacpp backend")}
                  </label>
                  <RfSelect
                    size="sm"
                    value={String(vals.xllamacpp_backend ?? "Auto")}
                    onChange={(val) => updateSettingValues({ xllamacpp_backend: val })}
                    options={
                      hardwareData?.llm_backends?.xllamacpp_choices ||
                      settingsData.xllamacpp_backends ||
                      ["Auto", "CPU", "Vulkan"]
                    }
                    className="w-full"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[11px]">
                    {t("GPU Layers (-1 = auto/all)")}
                  </label>
                  <input
                    type="number"
                    min={-1}
                    max={256}
                    value={Number(vals.llm_n_gpu_layers ?? -1)}
                    onChange={(e) => updateSettingValues({ llm_n_gpu_layers: Number(e.target.value) })}
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[11px]">
                    {t("Context window (llm_n_ctx)")}
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={131072}
                    step={512}
                    value={Number(vals.llm_n_ctx ?? 8192)}
                    onChange={(e) => updateSettingValues({ llm_n_ctx: Number(e.target.value) })}
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[11px]">
                    {t("Batch size (llm_batch_size)")}
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={16384}
                    step={128}
                    value={Number(vals.llm_batch_size ?? 512)}
                    onChange={(e) => updateSettingValues({ llm_batch_size: Number(e.target.value) })}
                    className="rf-input w-full px-2.5 py-1.5 text-xs"
                  />
                </div>
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1 text-[11px]">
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
                    onChange={(e) => updateSettingValues({ llm_use_model_defaults: e.target.checked })}
                  />
                  <span>{t("Use GGUF model sampling defaults")}</span>
                </label>
              </div>
            </div>

            {hardwareData && (
              <details className="rf-panel rounded-xl p-4">
                <summary className="text-xs font-semibold cursor-pointer text-[var(--rf-text-muted)]">
                  {t("Raw hardware diagnostics")}
                </summary>
                <pre className="mt-3 bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-3 text-[11px] overflow-x-auto">
                  {JSON.stringify(hardwareData, null, 2)}
                </pre>
              </details>
            )}
          </div>
        )}

        {section === "connections" && (
          <div className="space-y-4 text-xs">
            <div className="rf-panel rounded-xl p-5 space-y-4">
              <h2 className="text-sm font-semibold">{t("Backend Connection & API")}</h2>
              <div className="space-y-2">
                <div>
                  <label className="block text-[var(--rf-text-muted)] mb-1">{t("Backend URL")}</label>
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
                <h2 className="text-sm font-semibold">{t("Startup & Server Defaults")}</h2>
                <div className="grid sm:grid-cols-2 gap-3">
                  <div>
                    <label className="block text-[var(--rf-text-muted)] mb-1 text-[11px]">
                      {t("Default Server Port (startup_port)")}
                    </label>
                    <input
                      type="number"
                      min={1}
                      max={65535}
                      value={Number(vals.startup_port ?? 7860)}
                      onChange={(e) => updateSettingValues({ startup_port: Number(e.target.value) })}
                      className="rf-input w-full px-3 py-1.5"
                    />
                  </div>
                </div>
                <div className="flex flex-wrap gap-4 pt-1">
                  {(
                    [
                      ["startup_api", "Enable OpenAI / Image API by default"],
                      ["startup_offline", "Start in offline mode"],
                      ["startup_source_updates", "Check model catalogue updates on launch"],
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

        {section === "maintenance" && (
          <div className="rf-panel rounded-xl p-5 space-y-3 text-xs">
            <h2 className="text-sm font-semibold">{t("Maintenance")}</h2>
            <div className="flex flex-wrap gap-3">
              <button
                onClick={async () => {
                  await apiFetch("/api/v1/maintenance/clean-cache", { method: "POST" });
                  pushToast("success", t("Cleared temporary upload and thumbnail caches."));
                }}
                className="rf-btn-secondary px-4 py-2 flex items-center gap-2 cursor-pointer"
              >
                <Trash2 className="w-4 h-4" />
                <span>{t("Clean cache")}</span>
              </button>
              <button
                onClick={async () => {
                  await apiFetch("/api/v1/maintenance/unload-models", { method: "POST" });
                  pushToast("success", t("Unloaded active ComfyUI and Chat models from memory."));
                }}
                className="rf-btn-secondary px-4 py-2 flex items-center gap-2 cursor-pointer"
              >
                <Power className="w-4 h-4" />
                <span>{t("Unload all models")}</span>
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
