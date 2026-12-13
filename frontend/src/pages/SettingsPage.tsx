import React, { useEffect, useState } from "react";
import { FolderOpen, Save, Trash2, Power, Plug, Terminal } from "lucide-react";
import { apiFetch, invokeTauri, isTauri, pickFolder, setApiConnection } from "@/api/client";
import type { BackendInfo, ThemeId } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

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
  const [settingsData, setSettingsData] = useState<{
    active_profile: string;
    profiles: string[];
    values: Record<string, unknown>;
    locales: Array<{ code: string; name: string }>;
    themes: Array<{ id: string; name: string }>;
    compute_choices: Record<string, string[]>;
  } | null>(null);
  const [pathsData, setPathsData] = useState<{
    model_paths: Record<string, string>;
    archive_folders: string[];
  } | null>(null);
  const [hardwareData, setHardwareData] = useState<Record<string, unknown> | null>(null);
  const [newProfileName, setNewProfileName] = useState("");
  const [remoteUrl, setRemoteUrl] = useState(backend.url || "http://127.0.0.1:7860");
  const [remoteToken, setRemoteToken] = useState(backend.token || "");

  const loadAll = async () => {
    try {
      const [s, p, h] = await Promise.all([
        apiFetch<typeof settingsData>("/api/v1/settings"),
        apiFetch<typeof pathsData>("/api/v1/settings/paths"),
        apiFetch<Record<string, unknown>>("/api/v1/hardware"),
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

  return (
    <div className="flex-1 min-h-0 flex flex-col md:flex-row overflow-hidden">
      <aside className="rf-elevated w-full md:w-56 border-b md:border-b-0 md:border-r p-3 flex md:flex-col gap-1 overflow-x-auto shrink-0">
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
            className={`px-3 py-2 rounded-lg text-xs font-medium text-left whitespace-nowrap cursor-pointer ${
              section === id
                ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)]"
                : "text-[var(--rf-text-muted)] hover:bg-[var(--rf-bg-hover)]"
            }`}
          >
            {t(label)}
          </button>
        ))}
      </aside>

      <div className="flex-1 overflow-y-auto p-5 max-w-3xl space-y-5">
        {section === "appearance" && (
          <div className="rf-panel rounded-xl p-5 space-y-4">
            <h2 className="text-sm font-semibold">{t("Appearance & Language")}</h2>
            <div className="grid sm:grid-cols-2 gap-4 text-xs">
              <div>
                <label className="block text-[var(--rf-text-muted)] mb-1">{t("Theme")}</label>
                <select
                  value={theme}
                  onChange={(e) => {
                    const next = e.target.value as ThemeId;
                    setTheme(next);
                    updateSettingValues({ theme: next });
                  }}
                  className="rf-input w-full px-3 py-2"
                >
                  {(settingsData?.themes || []).map((th) => (
                    <option key={th.id} value={th.id}>
                      {th.name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-[var(--rf-text-muted)] mb-1">{t("Language")}</label>
                <select
                  value={locale}
                  onChange={(e) => changeLocale(e.target.value)}
                  className="rf-input w-full px-3 py-2"
                >
                  {(settingsData?.locales || [{ code: "en", name: "English" }]).map((loc) => (
                    <option key={loc.code} value={loc.code}>
                      {loc.name}
                    </option>
                  ))}
                </select>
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
                {(settingsData?.profiles || []).map((p) => (
                  <button
                    key={p}
                    onClick={async () => {
                      await apiFetch("/api/v1/settings/profiles", {
                        method: "POST",
                        body: JSON.stringify({ action: "switch", name: p }),
                      });
                      await loadAll();
                      await refreshBootstrap();
                    }}
                    className={`px-3 py-1.5 rounded-lg border cursor-pointer ${
                      settingsData?.active_profile === p
                        ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)] font-semibold"
                        : "rf-btn-secondary"
                    }`}
                  >
                    {p}
                  </button>
                ))}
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
              <div className="rf-panel rounded-xl p-5 space-y-3 text-xs">
                <h2 className="text-sm font-semibold">{t("Model & Output Folders")}</h2>
                {Object.entries(pathsData.model_paths).map(([key, val]) => (
                  <div key={key} className="flex items-center gap-2">
                    <span className="w-40 truncate text-[var(--rf-text-muted)]">{key}</span>
                    <input
                      type="text"
                      value={val}
                      readOnly
                      className="rf-input px-2.5 py-1.5 flex-1 text-[11px]"
                    />
                    <button
                      onClick={async () => {
                        const chosen = await pickFolder(val);
                        if (!chosen) return;
                        await apiFetch("/api/v1/settings/paths", {
                          method: "PUT",
                          body: JSON.stringify({ paths: { [key]: chosen } }),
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
            )}
          </div>
        )}

        {section === "hardware" && settingsData && (
          <div className="rf-panel rounded-xl p-5 space-y-4 text-xs">
            <h2 className="text-sm font-semibold">{t("Hardware & Image Runtime")}</h2>
            <div className="grid sm:grid-cols-2 gap-3">
              {(["image_backend", "image_preview_method", "image_dynamic_vram", "image_attention"] as const).map(
                (key) => (
                  <div key={key}>
                    <label className="block text-[var(--rf-text-muted)] mb-1">{key}</label>
                    <select
                      value={String(settingsData.values[key] ?? "Auto")}
                      onChange={(e) => updateSettingValues({ [key]: e.target.value })}
                      className="rf-input w-full px-3 py-2"
                    >
                      {(settingsData.compute_choices[key] || ["Auto"]).map((c) => (
                        <option key={c} value={c}>
                          {c}
                        </option>
                      ))}
                    </select>
                  </div>
                )
              )}
            </div>
            {hardwareData && (
              <pre className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-3 text-[11px] overflow-x-auto">
                {JSON.stringify(hardwareData, null, 2)}
              </pre>
            )}
          </div>
        )}

        {section === "connections" && (
          <div className="rf-panel rounded-xl p-5 space-y-4 text-xs">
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
