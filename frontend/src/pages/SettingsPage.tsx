import React, { useEffect, useEffectEvent, useMemo, useState } from "react";
import {
  Check,
  Cpu,
  FolderCog,
  Library,
  Palette,
  Plug,
  RotateCw,
  Search,
  ShieldCheck,
  Wrench,
  X,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { apiFetch, isTauri } from "@/api/client";
import { AppearanceSettings } from "@/components/settings/AppearanceSettings";
import { COMPUTE_TEXT, RESTART_KEYS } from "@/components/settings/computeFields";
import { ConnectionSettings } from "@/components/settings/ConnectionSettings";
import { HardwareSettings } from "@/components/settings/HardwareSettings";
import {
  MaintenanceSettings,
  type CacheCategoryItem,
} from "@/components/settings/MaintenanceSettings";
import { ModelLibrary } from "@/components/settings/ModelLibrary";
import { ProfileSettings } from "@/components/settings/ProfileSettings";
import {
  searchSettings,
  type HardwareTab,
  type SearchItem,
  type Section,
} from "@/components/settings/searchIndex";
import { SecurityPanel } from "@/components/settings/SecurityPanel";
import type {
  ChatDiagnosticsPayload,
  HardwarePayload,
  PathsPayload,
  SettingsPayload,
} from "@/components/settings/types";
import { IconButton } from "@/components/ui/IconButton";
import { PageHeader } from "@/components/ui/PageHeader";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { queueWrite } from "@/lib/pendingWrites";
import { onSegmentedKeyDown } from "@/lib/segmented";
import { revealField } from "@/lib/revealField";
import { useAppStore } from "@/stores/useAppStore";

const SECTIONS: Array<{ id: Section; label: string; icon: LucideIcon }> = [
  { id: "appearance", label: "Appearance & Language", icon: Palette },
  { id: "profiles", label: "Profiles & Storage", icon: FolderCog },
  { id: "hardware", label: "Hardware & Runtime", icon: Cpu },
  { id: "connections", label: "Connections & Keys", icon: Plug },
  { id: "security", label: "API & Security", icon: ShieldCheck },
  { id: "library", label: "Model Library", icon: Library },
  { id: "maintenance", label: "Maintenance", icon: Wrench },
];
const HARDWARE_TABS: Array<{ id: HardwareTab; label: string }> = [
  { id: "processor", label: "Processor" },
  { id: "images", label: "Images" },
  { id: "chat", label: "Chat" },
  { id: "tools", label: "Updates and tools" },
];

/** What this backend run started with, as far as this window has seen: a saved value that
 * differs waits for a restart. Kept outside the page, which is left and opened again. */
let started: { run: string; values: Record<string, unknown> } | null = null;

export const SettingsPage: React.FC = () => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const serverRun = useAppStore((s) => s.bootstrap?.server_run ?? "");

  const [section, setSection] = useState<Section>("appearance");
  const [tab, setTab] = useState<HardwareTab>("processor");
  const [settings, setSettings] = useState<SettingsPayload | null>(null);
  const [paths, setPaths] = useState<PathsPayload | null>(null);
  const [hardware, setHardware] = useState<HardwarePayload | null>(null);
  const [diagnostics, setDiagnostics] = useState<ChatDiagnosticsPayload | null>(null);
  const [cache, setCache] = useState<CacheCategoryItem[] | null>(null);
  const [cacheBusy, setCacheBusy] = useState(false);
  const [query, setQuery] = useState("");
  const [baseline, setBaseline] = useState(started);

  const loadHardware = async (includeUnavailable = false) => {
    setHardware(
      await apiFetch<HardwarePayload>(`/api/v1/hardware?include_unavailable=${includeUnavailable}`),
    );
  };
  const loadDiagnostics = async () =>
    setDiagnostics(await apiFetch<ChatDiagnosticsPayload>("/api/v1/chat/models"));

  const loadCache = async () => {
    setCacheBusy(true);
    try {
      const data = await apiFetch<{ categories: CacheCategoryItem[] }>(
        "/api/v1/maintenance/cache-stats",
      );
      setCache(data.categories);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Could not inspect cache."));
    } finally {
      setCacheBusy(false);
    }
  };

  const loadAll = async () => {
    // Each part shows as soon as it arrives: the hardware probe takes seconds, and
    // waiting for it left Theme and Language empty ("Select...") meanwhile.
    const fail = (err: unknown) =>
      pushToast("error", err instanceof Error ? err.message : "Could not load settings.");
    await Promise.all([
      apiFetch<SettingsPayload>("/api/v1/settings").then((data) => {
        setSettings(data);
        const run = useAppStore.getState().bootstrap?.server_run ?? "";
        if (started?.run !== run) started = { run, values: data.values };
        setBaseline(started);
      }, fail),
      apiFetch<PathsPayload>("/api/v1/settings/paths").then(setPaths, fail),
      loadHardware().catch(fail),
      loadDiagnostics().catch(() => {}),
    ]);
  };

  // Load on mount, and again once signed in: a page opened behind the sign-in
  // screen got nothing the first time. The loader reads current state, so call it
  // through an Effect Event instead of making it a dependency.
  const loginRequired = useAppStore((s) => s.loginRequired);
  // A guest has no settings: the page is on its way out when it was the last one open.
  const mayLoad = useAppStore((s) => Boolean(s.bootstrap) && !s.bootstrap?.health?.guest);
  const loadOnMount = useEffectEvent(() => {
    void loadAll();
  });
  useEffect(() => {
    // oxlint-disable-next-line react/set-state-in-effect -- false positive: loadAll only sets state after its await
    if (!loginRequired && mayLoad) loadOnMount();
  }, [loginRequired, mayLoad]);

  const update = async (patch: Record<string, unknown>) => {
    try {
      // In order: the answer to an earlier change never replaces a later one.
      const res = await queueWrite(() =>
        apiFetch<{ values: Record<string, unknown> }>("/api/v1/settings", {
          method: "PUT",
          body: JSON.stringify({ values: patch }),
        }),
      );
      setSettings((prev) => (prev ? { ...prev, values: res.values } : prev));
      useAppStore.setState((s) =>
        s.bootstrap
          ? {
              bootstrap: {
                ...s.bootstrap,
                defaults: { ...s.bootstrap.defaults, ...res.values },
              },
            }
          : s,
      );
      pushToast("success", t("Settings saved."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Failed to save settings.");
    }
  };

  const setArchive = async (folders: string[]) => {
    try {
      await apiFetch("/api/v1/settings/paths", {
        method: "PUT",
        body: JSON.stringify({ paths: { archive_folders: folders } }),
      });
      setPaths((prev) => (prev ? { ...prev, archive_folders: folders } : prev));
      pushToast("success", t("Updated archive folders."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Could not update archive folders.");
    }
  };

  // Opening Maintenance shows the cache sizes at once, not after a Refresh press.
  const openSection = (next: Section) => {
    setSection(next);
    if (next === "maintenance" && !cache && !cacheBusy) void loadCache();
  };
  const openResult = (item: SearchItem) => {
    openSection(item.section);
    if (item.tab) setTab(item.tab);
    setQuery("");
    // Two frames: the section has to be on screen before its row can be shown.
    if (item.field)
      requestAnimationFrame(() => requestAnimationFrame(() => revealField(item.field!)));
  };

  // A setting this PC has no use for has no row to show.
  const compute = settings?.compute_choices;
  const results = useMemo(
    () =>
      searchSettings(query, t).filter(
        ({ field }) => !compute || !field || !(field in COMPUTE_TEXT) || field in compute,
      ),
    [query, t, compute],
  );
  const searching = Boolean(query.trim());

  const differs = (key: string) =>
    baseline?.run === serverRun &&
    settings !== null &&
    (settings.values[key] ?? null) !== (baseline.values[key] ?? null);
  const restartNeeded = RESTART_KEYS.some(differs);
  // Another PC's RF is restarted there: here the button would leave it for this PC's.
  const remote = useAppStore((s) => s.backend.is_remote);
  const restartHere = useAppStore((s) => s.restartHere);
  const restart = async () => {
    try {
      if (!(await restartHere())) return;
      pushToast("success", t("Restarting the backend..."));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const title = SECTIONS.find((item) => item.id === section)!.label;
  const about: Record<Section, string> = {
    appearance: t("How RuinedFooocus looks, and its language."),
    profiles: t("Sets of settings, and where models and results are kept."),
    hardware: t("What RuinedFooocus runs on, and how it uses memory."),
    connections: t("Keys for download sites, downloads and what happens at the start."),
    security: t("Who can open RuinedFooocus, and which programs can use it."),
    library: t(
      "Every model file on this PC: where it is, what runs it, what it still needs, and what can be removed.",
    ),
    maintenance: t("Free memory and disk space, and repair the installation."),
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col overflow-hidden md:flex-row">
      <aside className="flex max-h-[60%] w-full shrink-0 flex-col gap-1 overflow-y-auto border-b border-[var(--rf-border)] bg-[var(--rf-bg-sidebar)] p-3 md:max-h-none md:w-56 md:border-b-0 md:border-r">
        <div className="relative mb-1 shrink-0 md:mb-2">
          <Search className="pointer-events-none absolute left-2.5 top-2 h-4 w-4 text-[var(--rf-text-dim)]" />
          <input
            type="text"
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === "Escape") setQuery("");
              if (event.key === "Enter" && results.length) openResult(results[0]);
            }}
            placeholder={t("Search settings...")}
            aria-label={t("Search settings...")}
            className="rf-input h-8 w-full pl-8 pr-8 text-[0.8125rem]"
          />
          {query && (
            <IconButton
              icon={X}
              label={t("Clear")}
              onClick={() => setQuery("")}
              className="!absolute right-0 top-0"
            />
          )}
        </div>
        {searching ? (
          results.length ? (
            results.map((item) => (
              <button
                key={`${item.section}-${item.field ?? item.label}`}
                type="button"
                onClick={() => openResult(item)}
                className="w-full cursor-pointer rounded-lg px-3 py-1.5 text-left hover:bg-[var(--rf-bg-hover)]"
              >
                <span className="block text-[0.8125rem]">{t(item.label)}</span>
                <span className="rf-hint block">
                  {[
                    SECTIONS.find((entry) => entry.id === item.section)!.label,
                    HARDWARE_TABS.find((entry) => entry.id === item.tab)?.label,
                  ]
                    .flatMap((name) => (name ? [t(name)] : []))
                    .join(" → ")}
                </span>
              </button>
            ))
          ) : (
            <p className="rf-hint px-3 py-1">{t("No matches")}</p>
          )
        ) : (
          <>
            {/* A phone has no room for the list: the same choice as a menu. */}
            <div className="shrink-0 md:hidden">
              <RfSelect
                ariaLabel={t("Settings")}
                value={section}
                onChange={(id) => openSection(id as Section)}
                options={SECTIONS.map(({ id, label }) => ({ value: id, label }))}
                className="w-full"
              />
            </div>
            {SECTIONS.map(({ id, label, icon: Icon }) => (
              <button
                key={id}
                type="button"
                aria-current={section === id ? "page" : undefined}
                onClick={() => openSection(id)}
                className={`hidden min-h-9 cursor-pointer items-center gap-2.5 whitespace-nowrap rounded-lg px-3 py-1.5 text-left text-[0.8125rem] font-medium transition-colors md:flex md:whitespace-normal ${
                  section === id
                    ? "bg-[var(--rf-bg-selected)] text-[var(--rf-text)]"
                    : "text-[var(--rf-text-muted)] hover:bg-[var(--rf-bg-hover)] hover:text-[var(--rf-text)]"
                }`}
              >
                <Icon
                  className={`h-4 w-4 shrink-0 ${section === id ? "text-[var(--rf-accent-text)]" : ""}`}
                />
                {t(label)}
              </button>
            ))}
          </>
        )}
      </aside>

      <div className="flex min-h-0 min-w-0 flex-1 flex-col">
        <PageHeader
          title={t(title)}
          description={about[section]}
          actions={
            section !== "library" && section !== "maintenance" ? (
              <span className="rf-hint flex items-center gap-1.5 py-1">
                <Check className="h-3.5 w-3.5" />
                {t("Changes are saved at once")}
              </span>
            ) : undefined
          }
        >
          {section === "hardware" && (
            <div
              className="rf-segmented"
              role="tablist"
              aria-label={t("Hardware & Runtime")}
              onKeyDown={onSegmentedKeyDown}
            >
              {HARDWARE_TABS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={tab === item.id}
                  tabIndex={tab === item.id ? 0 : -1}
                  data-active={tab === item.id}
                  onClick={() => setTab(item.id)}
                  className="rf-segmented-btn"
                >
                  {t(item.label)}
                </button>
              ))}
            </div>
          )}
        </PageHeader>

        {/* A new section starts at its top. */}
        <div key={`${section}-${tab}`} className="min-h-0 flex-1 overflow-y-auto p-4">
          <div className={`space-y-4 ${section === "library" ? "" : "max-w-5xl"}`}>
            {section === "appearance" && <AppearanceSettings settings={settings} />}
            {section === "profiles" && (
              <ProfileSettings
                settings={settings}
                paths={paths}
                update={update}
                reload={loadAll}
                setNextLaunch={(name) =>
                  setSettings((prev) => (prev ? { ...prev, next_launch_profile: name } : prev))
                }
                setArchive={setArchive}
              />
            )}
            {section === "hardware" && settings && (
              <HardwareSettings
                tab={tab}
                settings={settings}
                hardware={hardware}
                diagnostics={diagnostics}
                imagePending={["image_backend", "image_device", "cpu_everywhere"].some(differs)}
                update={update}
                loadHardware={loadHardware}
                loadDiagnostics={loadDiagnostics}
                setHardware={setHardware}
                setSettings={setSettings}
              />
            )}
            {section === "connections" && (
              <ConnectionSettings settings={settings} update={update} />
            )}
            {section === "security" && settings && (
              <SecurityPanel
                values={settings.values}
                updateSettingValues={update}
                restart={restart}
              />
            )}
            {section === "library" && <ModelLibrary />}
            {section === "maintenance" && (
              <MaintenanceSettings
                categories={cache}
                busy={cacheBusy}
                reinstallPending={Boolean(hardware?.reinstall_torch_pending)}
                reloadCache={loadCache}
                reloadHardware={loadHardware}
              />
            )}
            {!settings && section !== "library" && section !== "maintenance" && (
              <p className="rf-hint" role="status">
                {t("Loading...")}
              </p>
            )}
          </div>
        </div>

        {restartNeeded && (
          <div
            role="status"
            className="flex flex-wrap items-center gap-3 border-t border-[var(--rf-border)] bg-[var(--rf-bg-panel)] px-4 py-2.5"
          >
            <RotateCw className="h-4 w-4 shrink-0 text-[var(--rf-warning)]" />
            <span className="min-w-0 flex-1 text-[0.8125rem]">
              {t("Saved. Some changes start to work after a restart.")}
            </span>
            {isTauri() && !remote ? (
              <button
                type="button"
                onClick={() => void restart()}
                className="rf-btn-secondary h-8 cursor-pointer px-3 text-[0.8125rem]"
              >
                {t("Restart backend")}
              </button>
            ) : (
              <span className="rf-hint">{t("Restart RuinedFooocus.")}</span>
            )}
          </div>
        )}
      </div>
    </div>
  );
};
