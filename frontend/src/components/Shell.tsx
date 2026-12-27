import React, { lazy, Suspense, useEffect, useRef, useState } from "react";
import {
  Image as ImageIcon,
  Video,
  Box,
  Music,
  Images,
  Boxes,
  MessageSquare,
  Settings,
  Terminal,
  X,
  AlertCircle,
  CheckCircle2,
  Info,
  Loader2,
  Wifi,
  WifiOff,
  Download,
  Pause,
  LogOut,
} from "lucide-react";
import type { AppTab, GenerationJob } from "@/api/types";
import { AskDialog } from "@/components/ui/AskDialog";
import { useI18n } from "@/i18n/useI18n";
import { useWorkspaceStore } from "@/stores/useWorkspaceStore";
import { useAppStore } from "@/stores/useAppStore";
import { useImageDrop } from "@/hooks/useImageDrop";
import { followDrag } from "@/lib/followDrag";
import { jobPlaceOf } from "@/lib/jobPlace";
import { isActive, queueOrder } from "@/lib/jobs";
import { MemoryMeter } from "@/components/MemoryMeter";
import { DownloadsPopover } from "@/components/DownloadsPopover";
import { JobsPopover } from "@/components/JobsPopover";
import { SignInDialog } from "@/components/SignInDialog";
import { StartupOverlay } from "@/components/StartupOverlay";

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

const BackendConsole = lazy(() =>
  import("@/components/BackendConsole").then((file) => ({ default: file.BackendConsole })),
);
// The whole version history is read only by those who open it.
const ChangelogDialog = lazy(() =>
  import("@/components/ui/ChangelogDialog").then((file) => ({ default: file.ChangelogDialog })),
);

export const Shell: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const { t } = useI18n();
  const activeTab = useAppStore((s) => s.activeTab);
  const editorBusy = useAppStore((s) => s.editorBusy);
  const setTab = useAppStore((s) => s.setTab);
  // Not the whole backend: its log grows with every line of output.
  const status = useAppStore((s) => s.backend.status);
  const remote = useAppStore((s) => s.backend.is_remote);
  const bootstrap = useAppStore((s) => s.bootstrap);
  const bootstrapping = useAppStore((s) => s.bootstrapping);
  const activeJob = useAppStore((s) => s.activeJob);
  // The running one and those that wait.
  const queued = useAppStore((s) => queueOrder(s.jobs).length);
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
    followDrag(move, () => setNav(wide, width));
  };
  const setConsoleOpen = useAppStore((s) => s.setConsoleOpen);
  const loginRequired = useAppStore((s) => s.loginRequired);
  const appLocked = useAppStore((s) => s.appLocked);
  const toggleOffline = useAppStore((s) => s.toggleOffline);
  const toasts = useAppStore((s) => s.toasts);
  const dismissToast = useAppStore((s) => s.dismissToast);
  const pushToast = useAppStore((s) => s.pushToast);
  const reportDropError = React.useCallback(
    (message: string) => pushToast("error", message),
    [pushToast],
  );
  useImageDrop(reportDropError);

  const [changelogOpen, setChangelogOpen] = useState(false);

  const restartHere = useAppStore((s) => s.restartHere);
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

  const restartBackend = async () => {
    try {
      await restartHere();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : String(err));
    }
  };

  // Also when it ends later: without it nothing on the page works.
  const showStartupOverlay = status === "starting" || status === "error";
  // Nothing behind the sign-in can be read out, reached with Tab or clicked.
  const locked = loginRequired || appLocked;

  return (
    <div className="flex h-screen w-screen overflow-hidden flex-col md:flex-row">
      {/* Navigation Rail */}
      <aside
        inert={locked}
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
          tabIndex={0}
          aria-valuemin={64}
          aria-valuemax={NAV_MAX}
          aria-valuenow={navWide ? navWidth : 64}
          onKeyDown={(event) => {
            const step = { ArrowLeft: -16, ArrowRight: 16 }[event.key];
            if (event.key === "Enter") setNav(!navWide, navWidth);
            else if (step)
              setNav(
                navWide || step > 0,
                Math.min(NAV_MAX, Math.max(NAV_MIN, navWidth + (navWide ? step : 0))),
              );
            else return;
            event.preventDefault();
          }}
          onPointerDown={startNavResize}
          onDoubleClick={() => setNav(!navWide, navWidth)}
          className="hidden md:block absolute top-0 -right-1 bottom-0 w-2 cursor-col-resize z-30 hover:bg-[var(--rf-accent)]/30"
        />
        <div className="hidden sm:flex items-center justify-center nav-wide:justify-start gap-2.5 nav-wide:px-1.5">
          <img
            src="/logo-small.svg"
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
              title={queued > 1 ? `${t("Queue")} (${queued})` : t("Queue")}
              className="rf-panel rounded-lg p-2 text-left hover:border-[var(--rf-accent)] transition-colors cursor-pointer"
            >
              <div className="flex items-center justify-between text-xs mb-1">
                <span className="hidden nav-wide:inline font-medium truncate">
                  {t(JOB_WORDS[activeJob.status] ?? "Generating")}
                </span>
                {queued > 1 && (
                  <span className="rf-badge hidden nav-wide:inline-flex ml-1.5 mr-auto">
                    +{queued - 1}
                  </span>
                )}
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
          <JobsPopover
            open={jobsOpen && !locked}
            onClose={() => setJobsOpen(false)}
            onOpenJob={openJob}
          />
          <DownloadsPopover
            open={downloadsOpen && !locked}
            onClose={() => setDownloadsOpen(false)}
          />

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

          {bootstrap && !locked && <MemoryMeter />}

          <div className="flex flex-col items-center gap-1.5 nav-wide:flex-row nav-wide:items-center nav-wide:justify-between text-xs nav-wide:px-1.5 text-[var(--rf-text-muted)]">
            <span className="flex items-center gap-1.5 truncate">
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  status === "ready" && bootstrap
                    ? "bg-[var(--rf-success)]"
                    : status === "error"
                      ? "bg-[var(--rf-danger)]"
                      : "bg-[var(--rf-warning)] animate-pulse"
                }`}
              />
              <span className="hidden nav-wide:inline truncate">
                {remote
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
        <div inert={locked} className="flex-1 min-h-0 flex flex-col relative overflow-hidden">
          {children}
        </div>

        {showStartupOverlay && <StartupOverlay onRestart={() => void restartBackend()} />}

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
        {consoleOpen && !locked && (
          <Suspense fallback={null}>
            <BackendConsole
              onRestart={() => void restartBackend()}
              onClose={() => setConsoleOpen(false)}
            />
          </Suspense>
        )}

        {locked && <SignInDialog onUseThisPC={() => void restartBackend()} />}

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
              <span className="flex-1 whitespace-pre-line break-words">{toast.message}</span>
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
