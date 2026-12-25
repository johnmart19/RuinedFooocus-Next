import React, { lazy, Suspense, useEffect, useRef, useState } from "react";
import {
  Image as ImageIcon,
  Video,
  Box,
  Music,
  Images,
  Boxes,
  MessageSquare,
  Monitor,
  Settings,
  Terminal,
  RefreshCw,
  Plug,
  X,
  AlertCircle,
  CheckCircle2,
  Info,
  Loader2,
  Lock,
  Wifi,
  WifiOff,
  FolderOpen,
  Wrench,
  Download,
  Pause,
  LogOut,
} from "lucide-react";
import { adoptAppToken, apiFetch, invokeTauri, isTauri } from "@/api/client";
import type { AppTab, BackendInfo, GenerationJob } from "@/api/types";
import { AskDialog } from "@/components/ui/AskDialog";
import { useI18n } from "@/i18n/useI18n";
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";
import { useAppStore } from "@/stores/useAppStore";
import { useImageDrop } from "@/hooks/useImageDrop";
import { errorWords } from "@/lib/errorWords";
import { jobPlaceOf } from "@/lib/jobPlace";
import { isActive } from "@/lib/jobs";
import { startupPhase } from "@/lib/startupPhase";
import { BackendConsole } from "@/components/BackendConsole";
import { MemoryMeter } from "@/components/MemoryMeter";
import { DownloadsPopover } from "@/components/DownloadsPopover";
import { JobsPopover } from "@/components/JobsPopover";
import { parseConsoleLogs } from "@/lib/consoleLogs";

type NavItem = {
  id: AppTab;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
};

const WORKSPACE_NAV_ITEMS: NavItem[] = [
  { id: "images", label: "Images", icon: ImageIcon },
  { id: "video", label: "Video", icon: Video },
  { id: "3d", label: "3D", icon: Box },
  { id: "audio", label: "Audio", icon: Music },
];

const TOOLS_NAV_ITEMS: NavItem[] = [
  { id: "gallery", label: "Gallery", icon: Images },
  { id: "models", label: "Models", icon: Boxes },
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "settings", label: "Settings", icon: Settings },
];

/** The sidebar's word for the job it follows. */
const JOB_WORDS: Record<string, string> = { queued: "Queued", paused: "Paused" };

const NAV_MIN = 168;

const NAV_MAX = 320;
const NAV_COLLAPSE = 120;

/** One page in the sidebar; on a phone only the open one shows its name. */
function NavItem({
  icon: Icon,
  label,
  active,
  onClick,
  working,
}: {
  icon: React.ComponentType<{ className?: string }>;
  label: string;
  active: boolean;
  onClick: () => void;
  /** Said by a pulsing dot while this page works in the background. */
  working?: string;
}) {
  // On a phone with large text the bar scrolls: the open page stays in sight.
  const button = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (active) button.current?.scrollIntoView({ block: "nearest", inline: "nearest" });
  }, [active]);
  return (
    <button
      ref={button}
      title={label}
      aria-label={label}
      aria-current={active ? "page" : undefined}
      onClick={onClick}
      className={`relative flex items-center justify-center nav-wide:justify-start gap-1.5 sm:gap-2.5 px-2 sm:px-2.5 nav-wide:px-3 py-2 rounded-lg text-sm font-medium transition-colors whitespace-nowrap cursor-pointer ${
        active
          ? "bg-[var(--rf-accent-soft)] text-[var(--rf-text)]"
          : "text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] hover:bg-[var(--rf-bg-hover)]"
      }`}
    >
      {active && (
        <span className="absolute inset-y-2 left-0 hidden w-[3px] rounded-full bg-[var(--rf-accent)] md:block" />
      )}
      <span className="relative shrink-0">
        <Icon className={`w-4 h-4 ${active ? "text-[var(--rf-accent-text)]" : ""}`} />
        {working && (
          <span
            className="absolute -top-1 -right-1 w-2 h-2 rounded-full bg-[var(--rf-accent)] animate-pulse"
            role="status"
            aria-label={working}
          />
        )}
      </span>
      <span className={`${active ? "" : "hidden"} md:hidden nav-wide:inline`}>{label}</span>
    </button>
  );
}

// The whole version history is read only by those who open it.
const ChangelogDialog = lazy(() =>
  import("@/components/ui/ChangelogDialog").then((file) => ({ default: file.ChangelogDialog })),
);

export const Shell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { t } = useI18n();
  const activeTab = useAppStore((s) => s.activeTab);
  const editorBusy = useAppStore((s) => s.editorBusy);
  const setTab = useAppStore((s) => s.setTab);
  const backend = useAppStore((s) => s.backend);
  const bootstrap = useAppStore((s) => s.bootstrap);
  const bootstrapping = useAppStore((s) => s.bootstrapping);
  const activeJob = useAppStore((s) => s.activeJob);
  const downloads = useAppStore((s) => s.downloads);
  const consoleOpen = useAppStore((s) => s.consoleOpen);
  // The sidebar: wide (labels) or icons only, and its width, chosen by dragging its
  // edge and remembered. Without a saved choice it follows the window like before.
  const [navWide, setNavWide] = useState(() => {
    const saved = localStorage.getItem("rf.nav.wide");
    return saved === null ? window.innerWidth >= 1280 : saved === "1";
  });
  const [navWidth, setNavWidth] = useState(() => {
    const saved = Number(localStorage.getItem("rf.nav.width"));
    return Number.isFinite(saved) && saved >= NAV_MIN ? saved : 224;
  });
  const setNav = (wide: boolean, width: number) => {
    setNavWide(wide);
    setNavWidth(width);
    localStorage.setItem("rf.nav.wide", wide ? "1" : "0");
    localStorage.setItem("rf.nav.width", String(width));
  };
  const startNavResize = (event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    const startX = event.clientX;
    const startWidth = navWide ? navWidth : 64;
    let wide = navWide;
    let width = navWidth;
    const move = (moveEvent: PointerEvent) => {
      const next = startWidth + moveEvent.clientX - startX;
      // Narrower than the labels fit: icons only.
      wide = next >= NAV_COLLAPSE;
      if (wide) width = Math.round(Math.min(NAV_MAX, Math.max(NAV_MIN, next)));
      setNavWide(wide);
      setNavWidth(width);
    };
    const stop = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", stop);
      setNav(wide, width);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", stop);
  };
  const setConsoleOpen = useAppStore((s) => s.setConsoleOpen);
  const clearBackendLogs = useAppStore((s) => s.clearBackendLogs);
  const loginRequired = useAppStore((s) => s.loginRequired);
  const appLocked = useAppStore((s) => s.appLocked);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const toggleOffline = useAppStore((s) => s.toggleOffline);
  const toasts = useAppStore((s) => s.toasts);
  const dismissToast = useAppStore((s) => s.dismissToast);
  const pushToast = useAppStore((s) => s.pushToast);
  const reportDropError = React.useCallback(
    (message: string) => pushToast("error", message),
    [pushToast],
  );
  useImageDrop(reportDropError);

  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [loginBusy, setLoginBusy] = useState(false);
  const [changelogOpen, setChangelogOpen] = useState(false);

  const [remoteModal, setRemoteModal] = useState(false);
  const [remoteUrl, setRemoteUrl] = useState("http://127.0.0.1:7860");
  const [remoteToken, setRemoteToken] = useState("");
  const [remoteAtStart, setRemoteAtStart] = useState(false);
  const connectRemote = useAppStore((s) => s.connectRemote);
  const retryRemote = useAppStore((s) => s.retryRemote);
  const restartHere = useAppStore((s) => s.restartHere);
  const openRemoteModal = () => {
    if (backend.is_remote && backend.url) setRemoteUrl(backend.url);
    setRemoteAtStart(Boolean(useAppStore.getState().startRemote));
    setRemoteModal(true);
  };
  const downloadsOpen = useAppStore((s) => s.downloadsOpen);
  const account = useAppStore((s) => s.account);
  const signOut = useAppStore((s) => s.signOut);
  const setDownloadsOpen = useAppStore((s) => s.setDownloadsOpen);

  const liveDownloads = Object.values(downloads).filter(
    (d) => d.status === "downloading" || d.status === "paused",
  );
  const activeDownloadCount = liveDownloads.length;
  const allDownloadsPaused =
    activeDownloadCount > 0 && liveDownloads.every((d) => d.status === "paused");
  const isGuest = Boolean(bootstrap?.health?.guest);
  // The browser may last have shown a page that guests don't have.
  useEffect(() => {
    if (!isGuest) return;
    if (activeTab !== "images") setTab("images");
    useWorkspaceStore.getState().setWorkspaceTask("images", "generate");
  }, [isGuest, activeTab, setTab]);
  // A click elsewhere closes the popovers; with the keyboard they stayed over the next page.
  const openTab = (tab: AppTab) => {
    setJobsOpen(false);
    setDownloadsOpen(false);
    setTab(tab);
  };
  const workspaceNav = isGuest
    ? WORKSPACE_NAV_ITEMS.filter((i) => i.id === "images")
    : WORKSPACE_NAV_ITEMS;
  const toolsNav = isGuest ? [] : TOOLS_NAV_ITEMS;
  const [jobsOpen, setJobsOpen] = useState(false);
  // The running job's own page: its workspace, engine and Generate or Process.
  const openJob = (job: GenerationJob) => {
    const place = jobPlaceOf(job, bootstrap);
    if (!place) return setTab("images");
    const workspaces = useWorkspaceStore.getState();
    if (place.audioEngine) workspaces.setAudioEngine(place.audioEngine);
    workspaces.setWorkspaceTask(place.workspace, place.task);
    setTab(place.workspace);
  };

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    setLoginBusy(true);
    try {
      if (appLocked && !loginRequired) {
        await apiFetch("/api/v1/auth/unlock", {
          method: "POST",
          body: JSON.stringify({ username, password }),
        });
        sessionStorage.setItem("rf-unlocked", "1");
        useAppStore.setState({ appLocked: false });
        setPassword("");
        return;
      }
      const { token = "" } = await apiFetch<{ token?: string }>("/api/v1/auth/login", {
        method: "POST",
        body: JSON.stringify({ username, password }),
      });
      // This tab still holds the last person's prompts, inputs and results: someone
      // else must not find them (nor be refused because of files that aren't theirs).
      if ((sessionStorage.getItem("rf-user") ?? "") !== username) {
        sessionStorage.clear();
        sessionStorage.setItem("rf-user", username);
        if (token) adoptAppToken(token, true);
        window.location.reload();
        return;
      }
      if (token) adoptAppToken(token, true);
      await refreshBootstrap();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Login failed");
    } finally {
      setLoginBusy(false);
    }
  };

  const handleConnectRemote = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await connectRemote(remoteUrl, remoteToken, remoteAtStart);
      setRemoteModal(false);
    } catch (err) {
      pushToast("error", t(err instanceof Error ? err.message : "Failed to connect."));
    }
  };

  const handleRestartBackend = async () => {
    if (!isTauri()) return;
    try {
      await restartHere();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Restart failed");
    }
  };

  // Reinstalls every package, then starts the backend (after a failed install).
  const handleRepairBackend = async () => {
    if (!isTauri()) return;
    try {
      const updated = await invokeTauri<BackendInfo>("repair_backend");
      useAppStore.setState({ backend: updated });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Repair failed");
    }
  };

  const handleChooseFolder = async () => {
    try {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const folder = await open({ directory: true, title: t("Choose RuinedFooocus folder") });
      if (typeof folder !== "string") return;
      const updated = await invokeTauri<BackendInfo>("set_app_root", { path: folder });
      useAppStore.setState({ backend: updated });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : String(err));
    }
  };

  // Also when it ends later: without it nothing on the page works.
  const showStartupOverlay = backend.status === "starting" || backend.status === "error";

  // The startup log stays on its newest line unless the user scrolled up to read.
  // The list is capped at 500 lines and progress lines change in place, so it
  // follows every new list, not the line count.
  const startupLogRef = useRef<HTMLDivElement>(null);
  const followStartupLog = useRef(true);
  const startupLogs = backend.logs;
  useEffect(() => {
    const box = startupLogRef.current;
    if (box && followStartupLog.current) box.scrollTop = box.scrollHeight;
  }, [startupLogs, showStartupOverlay]);

  return (
    <div className="flex h-screen w-screen overflow-hidden flex-col md:flex-row">
      {/* Navigation Rail */}
      <aside
        data-nav={navWide ? "wide" : "narrow"}
        style={{ "--nav-w": `${navWide ? navWidth : 64}px` } as React.CSSProperties}
        className="relative bg-[var(--rf-bg-sidebar)] flex md:flex-col items-center md:items-stretch justify-between border-b md:border-b-0 md:border-r border-[var(--rf-border)] md:w-[var(--nav-w)] shrink-0 px-2.5 nav-wide:px-3 py-2 md:py-4 gap-2 z-20"
      >
        {/* Drag to resize, or narrow it to icons; double-click switches. */}
        <div
          role="separator"
          aria-orientation="vertical"
          aria-label={t("Resize the sidebar")}
          title={t("Drag to resize; double-click to show or hide labels")}
          onPointerDown={startNavResize}
          onDoubleClick={() => setNav(!navWide, navWidth)}
          className="hidden md:block absolute top-0 -right-1 bottom-0 w-2 cursor-col-resize z-30 hover:bg-[var(--rf-accent)]/30"
        />
        <div className="hidden sm:flex items-center justify-center nav-wide:justify-start gap-2.5 nav-wide:px-1.5">
          <img
            src="/logo.png"
            alt="RuinedFooocus"
            className="w-8 h-8 rounded-md object-contain shrink-0"
          />
          <div className="hidden nav-wide:block leading-tight min-w-0">
            <div className="font-semibold text-sm tracking-tight truncate" title="RuinedFooocus">
              RuinedFooocus
            </div>
            {bootstrap?.health?.version ? (
              <button
                type="button"
                onClick={() => setChangelogOpen(true)}
                title={t("What's new")}
                className="block min-h-6 -mb-1 text-xs text-[var(--rf-text-dim)] hover:text-[var(--rf-accent-text)] hover:underline cursor-pointer focus-visible:outline-2 focus-visible:outline-[var(--rf-accent)] rounded"
              >
                v{bootstrap.health.version}
              </button>
            ) : (
              <div className="text-xs text-[var(--rf-text-dim)]">ComfyUI + Tauri</div>
            )}
          </div>
        </div>

        {/* On a phone only the open page shows its label, so all eight pages fit. */}
        <nav className="flex md:flex-col justify-between sm:justify-start gap-0.5 sm:gap-1 overflow-x-auto md:overflow-visible flex-1 md:mt-4">
          <div className="hidden nav-wide:block px-3 pb-1 text-xs font-medium text-[var(--rf-text-dim)]">
            {t("Workspaces")}
          </div>
          {workspaceNav.map((item) => (
            <NavItem
              key={item.id}
              icon={item.icon}
              label={t(item.label)}
              active={activeTab === item.id}
              onClick={() => openTab(item.id)}
              working={item.id === "images" && editorBusy ? t("The Editor is working") : undefined}
            />
          ))}

          {toolsNav.length > 0 && (
            <>
              <div className="hidden nav-wide:block px-3 pt-4 pb-1 text-xs font-medium text-[var(--rf-text-dim)]">
                {t("Library & Tools")}
              </div>
              <div className="hidden md:block nav-wide:hidden my-1.5 border-t border-[var(--rf-border)]" />
              {toolsNav.map((item) => (
                <NavItem
                  key={item.id}
                  icon={item.icon}
                  label={t(item.label)}
                  active={activeTab === item.id}
                  onClick={() => openTab(item.id)}
                />
              ))}
            </>
          )}
        </nav>

        {/* On a phone the footer is hidden: its two panels open from here. */}
        <div className="flex md:hidden items-center gap-1 shrink-0">
          {activeJob && isActive(activeJob) && (
            <button
              data-jobs-trigger
              type="button"
              onClick={() => setJobsOpen(!jobsOpen)}
              aria-expanded={jobsOpen}
              aria-haspopup="dialog"
              aria-label={t("Queue")}
              className="min-h-9 px-2 rounded-lg border border-[var(--rf-border)] text-xs font-semibold text-[var(--rf-accent-text)] cursor-pointer"
            >
              {activeJob.progress != null ? `${Math.round(activeJob.progress * 100)}%` : "..."}
            </button>
          )}
          {activeDownloadCount > 0 && (
            <button
              data-downloads-trigger
              type="button"
              onClick={() => setDownloadsOpen(!downloadsOpen)}
              aria-expanded={downloadsOpen}
              aria-haspopup="dialog"
              aria-label={t("Downloads")}
              className="flex items-center gap-1 min-h-9 px-2 rounded-lg border border-[var(--rf-border)] text-xs font-semibold text-[var(--rf-accent-text)] cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              {activeDownloadCount}
            </button>
          )}
        </div>

        {/* Status Footer */}
        <div className="hidden md:flex flex-col gap-2 pt-3 border-t border-[var(--rf-border)]">
          {activeJob && isActive(activeJob) && (
            <button
              data-jobs-trigger
              type="button"
              onClick={() => setJobsOpen(!jobsOpen)}
              aria-expanded={jobsOpen}
              aria-haspopup="dialog"
              title={t("Queue")}
              className="rf-panel rounded-lg p-2 text-left hover:border-[var(--rf-accent)] transition-colors cursor-pointer"
            >
              <div className="flex items-center justify-between text-xs mb-1">
                <span className="hidden nav-wide:inline font-medium truncate">
                  {t(JOB_WORDS[activeJob.status] ?? "Generating")}
                </span>
                <span className="text-[var(--rf-accent-text)] mx-auto nav-wide:mx-0">
                  {activeJob.progress != null ? `${Math.round(activeJob.progress * 100)}%` : "..."}
                </span>
              </div>
              <div className="w-full h-1.5 rounded-full bg-[var(--rf-bg-input)] overflow-hidden">
                <div
                  className="h-full bg-[var(--rf-accent)] transition-all duration-200"
                  style={{ width: `${Math.round((activeJob.progress || 0.05) * 100)}%` }}
                />
              </div>
            </button>
          )}

          {(activeDownloadCount > 0 || Object.keys(downloads).length > 0) && (
            <button
              data-downloads-trigger
              type="button"
              onClick={() => setDownloadsOpen(!downloadsOpen)}
              aria-expanded={downloadsOpen}
              aria-haspopup="dialog"
              title={
                liveDownloads.length > 0
                  ? `${t("Downloads")}: ${liveDownloads.map((d) => d.filename).join(", ")}`
                  : t("Downloads")
              }
              className={`relative flex items-center justify-center nav-wide:justify-between text-xs min-h-9 px-2 nav-wide:px-2.5 py-1.5 rounded-lg bg-[var(--rf-bg-input)] border transition-colors cursor-pointer ${
                downloadsOpen
                  ? "border-[var(--rf-accent)]"
                  : "border-[var(--rf-border)] hover:border-[var(--rf-accent)]"
              }`}
            >
              <span className="flex items-center gap-1.5 min-w-0">
                {allDownloadsPaused ? (
                  <Pause className="w-3.5 h-3.5 text-[var(--rf-warning)] shrink-0" />
                ) : (
                  <Download className="w-3.5 h-3.5 text-[var(--rf-accent-text)] shrink-0" />
                )}
                <span className="hidden nav-wide:inline truncate">
                  {liveDownloads.length === 1 ? liveDownloads[0].filename : t("Downloads")}
                </span>
              </span>
              {/* Only what still downloads: a finished item is not news. */}
              {activeDownloadCount > 0 && (
                <span className="absolute -right-1 -top-1 nav-wide:static min-w-4 px-1 rounded bg-[var(--rf-bg-elevated)] border border-[var(--rf-border)] text-xs nav-wide:text-xs text-[var(--rf-accent-text)] font-semibold leading-4 text-center">
                  {activeDownloadCount}
                </span>
              )}
            </button>
          )}
          <JobsPopover open={jobsOpen} onClose={() => setJobsOpen(false)} onOpenJob={openJob} />
          <DownloadsPopover open={downloadsOpen} onClose={() => setDownloadsOpen(false)} />

          {account && (
            <button
              type="button"
              onClick={() => void signOut()}
              title={t("Signed in as {name}. Sign out", { name: account })}
              className="flex items-center justify-center nav-wide:justify-between gap-1.5 text-xs min-h-8 px-2 nav-wide:px-2.5 rounded-lg border border-[var(--rf-border)] text-[var(--rf-text-muted)] hover:border-[var(--rf-accent)] hover:text-[var(--rf-text)] transition-colors cursor-pointer"
            >
              <span className="hidden nav-wide:inline truncate">{account}</span>
              <span className="flex items-center gap-1 shrink-0">
                <LogOut className="w-3.5 h-3.5" />
                <span className="hidden nav-wide:inline">{t("Sign out")}</span>
              </span>
            </button>
          )}

          <MemoryMeter />

          <div className="flex flex-col items-center gap-1.5 nav-wide:flex-row nav-wide:items-center nav-wide:justify-between text-xs nav-wide:px-1.5 text-[var(--rf-text-muted)]">
            <span className="flex items-center gap-1.5 truncate">
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  backend.status === "ready" && bootstrap
                    ? "bg-[var(--rf-success)]"
                    : backend.status === "error"
                      ? "bg-[var(--rf-danger)]"
                      : "bg-[var(--rf-warning)] animate-pulse"
                }`}
              />
              <span className="hidden nav-wide:inline truncate">
                {backend.is_remote
                  ? t("Remote")
                  : bootstrap?.health?.cpu
                    ? "CPU"
                    : (
                        bootstrap?.health?.installed_torch_kind || bootstrap?.health?.torch_platform
                      )?.toUpperCase() || t("Starting")}
              </span>
            </span>
            <div className="flex flex-col nav-wide:flex-row items-center gap-1 shrink-0">
              {bootstrap && !isGuest && (
                <button
                  onClick={toggleOffline}
                  title={
                    bootstrap.health?.offline
                      ? t("Offline mode (click to go Online)")
                      : t("Online mode (click to go Offline)")
                  }
                  className={`min-h-6 px-1.5 rounded-md flex items-center gap-1 text-xs border cursor-pointer ${
                    bootstrap.health?.offline
                      ? "bg-[var(--rf-bg-input)] border-[var(--rf-border)] text-[var(--rf-text-dim)]"
                      : "border-transparent bg-[color-mix(in_srgb,var(--rf-success)_14%,transparent)] text-[var(--rf-success)]"
                  }`}
                >
                  {bootstrap.health?.offline ? (
                    <>
                      <WifiOff className="w-3 h-3" />
                      <span className="hidden nav-wide:inline">{t("Offline")}</span>
                    </>
                  ) : (
                    <>
                      <Wifi className="w-3 h-3" />
                      <span className="hidden nav-wide:inline">{t("Online")}</span>
                    </>
                  )}
                </button>
              )}
              {!isGuest && (
                <button
                  onClick={() => setConsoleOpen(!consoleOpen)}
                  title={t("Backend console")}
                  aria-label={t("Backend console")}
                  className="grid h-6 w-6 place-items-center rounded-md hover:bg-[var(--rf-bg-hover)] text-[var(--rf-text-muted)] hover:text-[var(--rf-text)] cursor-pointer"
                >
                  <Terminal className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="flex-1 min-w-0 min-h-0 flex flex-col relative overflow-hidden">
        {/* The page; it shrinks when the console opens below it. */}
        <div className="flex-1 min-h-0 flex flex-col relative overflow-hidden">{children}</div>

        {/* Startup Overlay */}
        {showStartupOverlay && (
          <div className="absolute inset-0 z-40 bg-[var(--rf-bg)]/95 backdrop-blur-sm flex items-center justify-center p-6">
            <div className="rf-panel rounded-2xl max-w-3xl w-full p-6 shadow-2xl space-y-4">
              <div className="flex items-center gap-3">
                {backend.status === "error" ? (
                  <AlertCircle className="w-7 h-7 text-[var(--rf-danger)] shrink-0" />
                ) : (
                  <Loader2 className="w-7 h-7 text-[var(--rf-accent-text)] animate-spin shrink-0" />
                )}
                <div>
                  <h2 className="text-lg font-semibold">
                    {backend.is_remote
                      ? backend.status === "error"
                        ? t("The other PC could not be used")
                        : t("Connecting to the other PC...")
                      : backend.status === "error"
                        ? t("Backend failed to start")
                        : t("Starting RuinedFooocus backend...")}
                  </h2>
                  {backend.is_remote && (
                    <p className="text-xs break-all select-text">{backend.url}</p>
                  )}
                  <p className="text-xs text-[var(--rf-text-muted)]">
                    {backend.error
                      ? t(backend.error)
                      : !backend.is_remote && t(startupPhase(backend.logs))}
                  </p>
                </div>
              </div>

              {/* What happens now is said above; the log is for finding a problem. */}
              <details
                hidden={backend.is_remote}
                open={backend.status === "error" || undefined}
                className="space-y-2"
              >
                <summary className="rf-label cursor-pointer select-none">{t("Details")}</summary>
                {/* Resizable from its corner; it follows the newest line unless scrolled up. */}
                <div
                  ref={startupLogRef}
                  onScroll={(event) => {
                    const box = event.currentTarget;
                    followStartupLog.current =
                      box.scrollHeight - box.scrollTop - box.clientHeight < 24;
                  }}
                  className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-3 h-72 min-h-32 max-h-[70vh] resize-y overflow-y-auto font-mono text-xs leading-5 text-[var(--rf-text-muted)] space-y-0.5 select-text"
                >
                  {backend.logs.length === 0 ? (
                    <div>{t("Waiting for process output...")}</div>
                  ) : (
                    parseConsoleLogs(backend.logs)
                      .slice(-200)
                      .map((entry) => (
                        <div
                          key={entry.id}
                          className={`whitespace-pre-wrap break-words ${
                            entry.level === "error"
                              ? "text-[var(--rf-danger)]"
                              : entry.level === "warn"
                                ? "text-[var(--rf-warning)]"
                                : entry.level === "progress"
                                  ? "text-[var(--rf-accent-text)]"
                                  : ""
                          }`}
                        >
                          {entry.text}
                        </div>
                      ))
                  )}
                </div>
              </details>

              <div className="flex flex-wrap gap-2 justify-end">
                <button
                  onClick={openRemoteModal}
                  className="rf-btn-secondary px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
                >
                  <Plug className="w-3.5 h-3.5" />
                  {t("Connect to remote backend")}
                </button>
                {isTauri() && !backend.is_remote && backend.status === "error" && (
                  <button
                    onClick={() => void handleChooseFolder()}
                    className="rf-btn-secondary px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
                  >
                    <FolderOpen className="w-3.5 h-3.5" />
                    {t("Choose RuinedFooocus folder")}
                  </button>
                )}
                {isTauri() && !backend.is_remote && backend.status === "error" && (
                  <button
                    onClick={() => void handleRepairBackend()}
                    title={t(
                      "Reinstalls every package, then starts the backend. Takes several minutes.",
                    )}
                    className="rf-btn-secondary px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
                  >
                    <Wrench className="w-3.5 h-3.5" />
                    {t("Repair and restart")}
                  </button>
                )}
                {backend.is_remote && backend.status === "error" && (
                  <button
                    onClick={() => void retryRemote()}
                    className="rf-btn-secondary px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
                  >
                    <RefreshCw className="w-3.5 h-3.5" />
                    {t("Try again")}
                  </button>
                )}
                {isTauri() && (
                  <button
                    onClick={handleRestartBackend}
                    className="rf-btn-primary px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
                  >
                    {backend.is_remote ? (
                      <Monitor className="w-3.5 h-3.5" />
                    ) : (
                      <RefreshCw className="w-3.5 h-3.5" />
                    )}
                    {backend.is_remote ? t("Use this PC") : t("Restart backend")}
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Bootstrapping Indicator */}
        {!showStartupOverlay && bootstrapping && !bootstrap && (
          <div className="absolute inset-0 z-30 bg-[var(--rf-bg)]/80 flex items-center justify-center">
            <div className="flex items-center gap-2.5 text-sm text-[var(--rf-text-muted)]">
              <Loader2 className="w-5 h-5 animate-spin text-[var(--rf-accent-text)]" />
              <span>{t("Loading workspace...")}</span>
            </div>
          </div>
        )}

        {/* Console Drawer */}
        {consoleOpen && (
          <BackendConsole
            url={backend.url}
            logs={backend.logs}
            isTauriApp={isTauri()}
            onRestart={handleRestartBackend}
            onClear={clearBackendLogs}
            onClose={() => setConsoleOpen(false)}
          />
        )}

        {/* Login Modal */}
        {(loginRequired || appLocked) && (
          <div className="absolute inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
            <form
              onSubmit={handleLogin}
              className="rf-panel rounded-2xl w-full max-w-sm p-6 space-y-4"
            >
              <div className="flex items-center gap-2.5">
                <Lock className="w-5 h-5 text-[var(--rf-accent-text)]" />
                <h2 className="text-base font-semibold">
                  {loginRequired ? t("Sign in to RuinedFooocus") : t("Unlock RuinedFooocus")}
                </h2>
              </div>
              <div className="space-y-2">
                <input
                  type="text"
                  placeholder={t("Username")}
                  value={username}
                  onChange={(e) => setUsername(e.target.value)}
                  className="rf-input w-full px-3 py-2 text-sm"
                  required
                />
                <input
                  type="password"
                  placeholder={t("Password")}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  className="rf-input w-full px-3 py-2 text-sm"
                  required
                />
              </div>
              <button
                type="submit"
                disabled={loginBusy}
                className="rf-btn-primary w-full py-2 text-sm cursor-pointer"
              >
                {loginBusy ? t("Signing in...") : t("Sign in")}
              </button>
            </form>
          </div>
        )}

        {/* Remote Backend Modal */}
        {remoteModal && (
          <div className="absolute inset-0 z-50 bg-black/70 backdrop-blur-sm flex items-center justify-center p-4">
            <form
              onSubmit={handleConnectRemote}
              className="rf-panel rounded-2xl w-full max-w-md p-6 space-y-4"
            >
              <div className="flex items-center justify-between">
                <h2 className="text-base font-semibold">{t("Connect to remote backend")}</h2>
                <button
                  type="button"
                  onClick={() => setRemoteModal(false)}
                  aria-label={t("Close")}
                  title={t("Close")}
                  className="rf-btn-ghost grid h-8 w-8 place-items-center cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <div className="space-y-3">
                <div>
                  <label className="block text-xs text-[var(--rf-text-muted)] mb-1">
                    {t("Backend URL")}
                  </label>
                  <input
                    type="url"
                    value={remoteUrl}
                    onChange={(e) => setRemoteUrl(e.target.value)}
                    placeholder="http://192.168.1.50:7860"
                    className="rf-input w-full px-3 py-2 text-sm"
                    required
                  />
                </div>
                <div>
                  <label className="block text-xs text-[var(--rf-text-muted)] mb-1">
                    {t("Session / API Token")}
                  </label>
                  <input
                    type="password"
                    value={remoteToken}
                    onChange={(e) => setRemoteToken(e.target.value)}
                    className="rf-input w-full px-3 py-2 text-sm"
                  />
                </div>
                {isTauri() && (
                  <label className="flex cursor-pointer items-start gap-2 text-xs">
                    <input
                      type="checkbox"
                      checked={remoteAtStart}
                      onChange={(e) => setRemoteAtStart(e.target.checked)}
                      className="mt-0.5"
                    />
                    <span>
                      {t("Connect to this address when the app starts")}
                      <span className="rf-hint block">
                        {t(
                          "Only the address is kept on this PC. You enter the token or sign in again each time.",
                        )}
                      </span>
                    </span>
                  </label>
                )}
              </div>
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setRemoteModal(false)}
                  className="rf-btn-secondary px-3 py-1.5 text-xs cursor-pointer"
                >
                  {t("Cancel")}
                </button>
                <button type="submit" className="rf-btn-primary px-4 py-1.5 text-xs cursor-pointer">
                  {t("Connect")}
                </button>
              </div>
            </form>
          </div>
        )}

        {/* Toast Stack */}
        <div
          role="status"
          aria-live="polite"
          className="fixed top-20 right-4 z-50 flex flex-col gap-2 w-80 max-w-[calc(100vw-2rem)] pointer-events-none"
        >
          {toasts.map((toast) => (
            <div
              key={toast.id}
              role={toast.kind === "error" ? "alert" : undefined}
              className={`pointer-events-auto rf-elevated rounded-xl px-3.5 py-3 shadow-xl flex items-start gap-2.5 text-[0.8125rem] leading-snug border ${
                toast.kind === "error"
                  ? "border-[var(--rf-danger)]"
                  : "border-[var(--rf-border-strong)]"
              }`}
            >
              {toast.kind === "error" ? (
                <AlertCircle className="w-4 h-4 text-[var(--rf-danger)] shrink-0 mt-0.5" />
              ) : toast.kind === "success" ? (
                <CheckCircle2 className="w-4 h-4 text-[var(--rf-success)] shrink-0 mt-0.5" />
              ) : (
                <Info className="w-4 h-4 text-[var(--rf-accent-text)] shrink-0 mt-0.5" />
              )}
              <span className="flex-1 whitespace-pre-line break-words">
                {toast.kind === "error" ? errorWords(t, toast.message) : toast.message}
              </span>
              <button
                onClick={() => dismissToast(toast.id)}
                aria-label={t("Close")}
                className="-m-1 grid h-6 w-6 shrink-0 place-items-center rounded-md text-[var(--rf-text-dim)] hover:bg-[var(--rf-bg-hover)] hover:text-[var(--rf-text)] cursor-pointer"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>
      </main>
      <AskDialog />
      {changelogOpen && (
        <Suspense fallback={null}>
          <ChangelogDialog
            version={bootstrap?.health?.version}
            onClose={() => setChangelogOpen(false)}
          />
        </Suspense>
      )}
    </div>
  );
};
