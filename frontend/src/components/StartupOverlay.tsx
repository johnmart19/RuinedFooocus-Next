import { useEffect, useId, useMemo, useRef, useState, type FormEvent, type ReactNode } from "react";
import {
  AlertCircle,
  Copy,
  FolderOpen,
  Loader2,
  Monitor,
  Plug,
  RefreshCw,
  Wrench,
  type LucideIcon,
} from "lucide-react";
import { invokeTauri, isTauri } from "@/api/client";
import type { BackendInfo } from "@/api/types";
import { ModelDialog } from "@/components/models/ModelDialog";
import { useI18n } from "@/i18n/useI18n";
import { writeClipboard } from "@/lib/clipboard";
import { parseConsoleLogs, type ConsoleLevel } from "@/lib/consoleLogs";
import { startupPhase } from "@/lib/startupPhase";
import { useAppStore } from "@/stores/useAppStore";

const LINE_COLORS: Partial<Record<ConsoleLevel, string>> = {
  error: "text-[var(--rf-danger)]",
  warn: "text-[var(--rf-warning)]",
  progress: "text-[var(--rf-accent-text)]",
};

/** A start that takes longer than this is most likely installing something. */
const SLOW_START = 30_000;

/** Over the page while the backend starts, and when it ended: what happens, its output, and
 * the ways to go on. */
export function StartupOverlay({ onRestart }: { onRestart: () => void }) {
  const { t } = useI18n();
  const backend = useAppStore((s) => s.backend);
  const retryRemote = useAppStore((s) => s.retryRemote);
  const pushToast = useAppStore((s) => s.pushToast);
  const [connecting, setConnecting] = useState(false);
  const failed = backend.status === "error";
  const remote = backend.is_remote;
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    if (failed || remote) return;
    const timer = window.setTimeout(() => setSlow(true), SLOW_START);
    return () => {
      window.clearTimeout(timer);
      setSlow(false);
    };
  }, [failed, remote]);

  const run = async (work: () => Promise<BackendInfo | undefined>, fallback: string) => {
    try {
      const updated = await work();
      if (updated) useAppStore.setState({ backend: updated });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : String(err || fallback));
    }
  };
  // Reinstalls every package, then starts the backend (after a failed install).
  const repair = () => run(() => invokeTauri<BackendInfo>("repair_backend"), "Repair failed");
  const chooseFolder = () =>
    run(async () => {
      const { open } = await import("@tauri-apps/plugin-dialog");
      const path = await open({ directory: true, title: t("Choose RuinedFooocus folder") });
      if (typeof path === "string") return invokeTauri<BackendInfo>("set_app_root", { path });
    }, "Failed");

  return (
    <>
      <div className="absolute inset-0 z-40 bg-[var(--rf-bg)]/95 backdrop-blur-sm flex items-center justify-center p-6">
        <div className="rf-panel rounded-2xl max-w-3xl w-full p-6 shadow-2xl space-y-4">
          <div className="flex items-center gap-3" role="status">
            {failed ? (
              <AlertCircle className="w-7 h-7 text-[var(--rf-danger)] shrink-0" />
            ) : (
              <Loader2 className="w-7 h-7 text-[var(--rf-accent-text)] animate-spin shrink-0" />
            )}
            <div>
              <h2 className="text-lg font-semibold">
                {remote
                  ? failed
                    ? t("The other PC could not be used")
                    : t("Connecting to the other PC...")
                  : failed
                    ? t("RuinedFooocus could not start")
                    : t("Starting RuinedFooocus...")}
              </h2>
              {remote && <p className="text-xs break-all select-text">{backend.url}</p>}
              <p className="text-xs text-[var(--rf-text-muted)]">
                {backend.error
                  ? t(backend.error)
                  : !remote && !failed && t(startupPhase(backend.logs))}
              </p>
              {!remote && failed && (
                <p className="mt-1 text-xs">
                  {isTauri()
                    ? t(
                        "Restart first. If that does not help, Repair and restart installs everything again; your models and pictures stay.",
                      )
                    : t("Restart RuinedFooocus.")}
                </p>
              )}
              {!remote && slow && (
                <p className="mt-1 text-xs">
                  {t(
                    "The first start downloads several GB and can take a while. Leave this window open.",
                  )}
                </p>
              )}
            </div>
          </div>

          {!remote && <StartupLog logs={backend.logs} shown={failed} />}

          <div className="flex flex-wrap gap-2 justify-end">
            <Choice icon={Plug} onClick={() => setConnecting(true)}>
              {t("Connect to remote backend")}
            </Choice>
            {isTauri() && !remote && failed && (
              <>
                <Choice icon={FolderOpen} onClick={() => void chooseFolder()}>
                  {t("Choose RuinedFooocus folder")}
                </Choice>
                <Choice
                  icon={Wrench}
                  onClick={() => void repair()}
                  title={t(
                    "Reinstalls every package, then starts the backend. Takes several minutes.",
                  )}
                >
                  {t("Repair and restart")}
                </Choice>
              </>
            )}
            {remote && failed && (
              <Choice icon={RefreshCw} onClick={() => void retryRemote()}>
                {t("Try again")}
              </Choice>
            )}
            {isTauri() && (
              // While it still starts, a restart would only begin again from the start.
              <Choice
                main={remote || failed}
                icon={remote ? Monitor : RefreshCw}
                onClick={onRestart}
              >
                {remote ? t("Use this PC") : t("Restart backend")}
              </Choice>
            )}
          </div>
        </div>
      </div>
      {connecting && <RemoteDialog onClose={() => setConnecting(false)} />}
    </>
  );
}

function Choice({
  icon: Icon,
  main = false,
  title,
  onClick,
  children,
}: {
  icon: LucideIcon;
  main?: boolean;
  title?: string;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      title={title}
      className={`${main ? "rf-btn-primary" : "rf-btn-secondary"} px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer`}
    >
      <Icon className="w-3.5 h-3.5" />
      {children}
    </button>
  );
}

/** What happens now is said above; the log is for finding a problem. */
function StartupLog({ logs, shown }: { logs: string[]; shown: boolean }) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const box = useRef<HTMLDivElement>(null);
  const entries = useMemo(() => parseConsoleLogs(logs).slice(-200), [logs]);
  // It stays on its newest line unless the user scrolled up to read. Progress lines change
  // in place, so it follows every new list, not the line count.
  const follow = useRef(true);
  useEffect(() => {
    if (box.current && follow.current) box.current.scrollTop = box.current.scrollHeight;
  }, [entries]);
  const copy = async () => {
    try {
      await writeClipboard(entries.map((entry) => entry.text).join("\n"));
      pushToast("success", t("Copied"));
    } catch {
      pushToast("error", t("Could not copy to the clipboard."));
    }
  };
  return (
    <details open={shown || undefined} className="space-y-2">
      <summary className="rf-label cursor-pointer select-none">{t("Details")}</summary>
      {/* Resizable from its corner. */}
      <div
        ref={box}
        onScroll={({ currentTarget: at }) => {
          follow.current = at.scrollHeight - at.scrollTop - at.clientHeight < 24;
        }}
        className="bg-[var(--rf-bg-input)] border border-[var(--rf-border)] rounded-lg p-3 h-72 min-h-32 max-h-[70vh] resize-y overflow-y-auto font-mono text-xs leading-5 text-[var(--rf-text-muted)] space-y-0.5 select-text"
      >
        {entries.length === 0 && <div>{t("Waiting for process output...")}</div>}
        {entries.map((entry) => (
          <div
            key={entry.id}
            className={`whitespace-pre-wrap break-words ${LINE_COLORS[entry.level] ?? ""}`}
          >
            {entry.text}
          </div>
        ))}
      </div>
      {entries.length > 0 && (
        <Choice icon={Copy} onClick={() => void copy()}>
          {t("Copy")}
        </Choice>
      )}
    </details>
  );
}

/** The address and token of the RuinedFooocus on another PC. */
function RemoteDialog({ onClose }: { onClose: () => void }) {
  const { t } = useI18n();
  const connectRemote = useAppStore((s) => s.connectRemote);
  const pushToast = useAppStore((s) => s.pushToast);
  const [url, setUrl] = useState(() => {
    const { backend } = useAppStore.getState();
    return (backend.is_remote && backend.url) || "http://127.0.0.1:7860";
  });
  const [token, setToken] = useState("");
  const [atStart, setAtStart] = useState(() => Boolean(useAppStore.getState().startRemote));
  const [busy, setBusy] = useState(false);
  const id = useId();

  const connect = async (event: FormEvent) => {
    event.preventDefault();
    setBusy(true);
    try {
      await connectRemote(url, token, atStart);
      onClose();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : "Failed to connect.");
      setBusy(false);
    }
  };

  return (
    <ModelDialog
      title={t("Connect to remote backend")}
      onClose={onClose}
      footer={
        <>
          <button
            type="button"
            onClick={onClose}
            className="rf-btn-secondary px-3 py-1.5 text-xs cursor-pointer"
          >
            {t("Cancel")}
          </button>
          <button
            type="submit"
            form={id}
            disabled={busy}
            className="rf-btn-primary flex items-center gap-1.5 px-4 py-1.5 text-xs cursor-pointer"
          >
            {busy && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
            {t("Connect")}
          </button>
        </>
      }
    >
      <form id={id} onSubmit={connect} className="space-y-3">
        <label className="block text-xs text-[var(--rf-text-muted)]">
          {t("Backend URL")}
          <input
            type="url"
            data-autofocus
            value={url}
            onChange={(e) => setUrl(e.target.value)}
            placeholder="http://192.168.1.50:7860"
            className="rf-input mt-1 w-full px-3 py-2 text-sm"
            required
          />
        </label>
        <label className="block text-xs text-[var(--rf-text-muted)]">
          {t("Session / API Token")}
          <input
            type="password"
            autoComplete="off"
            value={token}
            onChange={(e) => setToken(e.target.value)}
            className="rf-input mt-1 w-full px-3 py-2 text-sm"
          />
        </label>
        {isTauri() && (
          <label className="flex cursor-pointer items-start gap-2 text-xs">
            <input
              type="checkbox"
              checked={atStart}
              onChange={(e) => setAtStart(e.target.checked)}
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
      </form>
    </ModelDialog>
  );
}
