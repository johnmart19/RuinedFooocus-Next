import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  Check,
  Copy,
  Maximize2,
  Minimize2,
  RefreshCw,
  Terminal,
  Trash2,
  WrapText,
  X,
} from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import {
  parseConsoleLogs,
  hasExplicitErrorPrefix,
  hasExplicitWarnPrefix,
  type ConsoleLevel,
} from "@/lib/consoleLogs";
import { useAppStore } from "@/stores/useAppStore";

const LEVEL_ROW_CLASS: Record<ConsoleLevel, string> = {
  error: "bg-[var(--rf-danger)]/10 text-[var(--rf-danger)]",
  warn: "bg-amber-500/10 text-[var(--rf-warning,#f59e0b)]",
  progress: "text-[var(--rf-accent)]",
  success: "text-[var(--rf-success,#4ade80)]",
  info: "text-[var(--rf-text)]/90",
};

export const BackendConsole: React.FC<{
  url: string;
  logs: string[];
  isTauriApp: boolean;
  onRestart: () => void;
  onClear: () => void;
  onClose: () => void;
}> = ({ url, logs, isTauriApp, onRestart, onClear, onClose }) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [wrap, setWrap] = useState(true);
  const [expanded, setExpanded] = useState(false);
  const [copied, setCopied] = useState(false);
  const [sticky, setSticky] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);

  const entries = useMemo(() => parseConsoleLogs(logs), [logs]);

  useEffect(() => {
    const el = scrollRef.current;
    if (el && sticky) {
      el.scrollTop = el.scrollHeight;
    }
  }, [entries, sticky, expanded]);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 28;
    if (atBottom !== sticky) setSticky(atBottom);
  };

  const scrollToLatest = () => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
    setSticky(true);
  };

  const handleCopy = async () => {
    const text = entries.map((e) => e.text).join("\n");
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      pushToast("success", t("Copied console output."));
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      pushToast("error", t("Could not copy console output."));
    }
  };

  return (
    <section
      aria-label={t("Backend Console")}
      className={`absolute bottom-0 left-0 right-0 ${
        expanded ? "h-[28rem]" : "h-72"
      } max-h-[75vh] z-30 rf-elevated border-t border-[var(--rf-border-strong)] flex flex-col shadow-2xl transition-[height] duration-150`}
    >
      <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2 border-b border-[var(--rf-border)] shrink-0">
        <div className="flex items-center gap-2 text-xs font-semibold min-w-0">
          <Terminal className="w-3.5 h-3.5 text-[var(--rf-accent)] shrink-0" />
          <span>{t("Backend Console")}</span>
          {url && <span className="text-[var(--rf-text-dim)] font-normal truncate">{url}</span>}
          <span className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)] border border-[var(--rf-border)] text-[0.625rem] font-normal text-[var(--rf-text-dim)] tabular-nums">
            {entries.length}
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setWrap((v) => !v)}
            aria-pressed={wrap}
            title={t("Wrap long lines")}
            className={`px-2 py-1 rounded text-[0.6875rem] flex items-center gap-1 border cursor-pointer ${
              wrap
                ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)]"
                : "rf-btn-secondary"
            }`}
          >
            <WrapText className="w-3 h-3" />
            <span>{t("Wrap")}</span>
          </button>
          <button
            type="button"
            disabled={entries.length === 0}
            onClick={() => void handleCopy()}
            title={t("Copy")}
            className="rf-btn-secondary px-2 py-1 text-[0.6875rem] flex items-center gap-1 cursor-pointer disabled:opacity-40"
          >
            {copied ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
            <span>{t("Copy")}</span>
          </button>
          <button
            type="button"
            disabled={entries.length === 0}
            onClick={onClear}
            title={t("Clear")}
            className="rf-btn-secondary px-2 py-1 text-[0.6875rem] flex items-center gap-1 cursor-pointer disabled:opacity-40"
          >
            <Trash2 className="w-3 h-3" />
            <span>{t("Clear")}</span>
          </button>
          <button
            type="button"
            onClick={() => setExpanded((v) => !v)}
            title={expanded ? t("Restore height") : t("Expand height")}
            aria-label={expanded ? t("Restore height") : t("Expand height")}
            className="p-1.5 rounded rf-btn-secondary cursor-pointer"
          >
            {expanded ? (
              <Minimize2 className="w-3.5 h-3.5" />
            ) : (
              <Maximize2 className="w-3.5 h-3.5" />
            )}
          </button>
          {isTauriApp && (
            <button
              type="button"
              onClick={onRestart}
              className="rf-btn-secondary px-2 py-1 text-[0.6875rem] flex items-center gap-1 cursor-pointer"
            >
              <RefreshCw className="w-3 h-3" />
              <span>{t("Restart")}</span>
            </button>
          )}
          <button
            type="button"
            onClick={onClose}
            aria-label={t("Close")}
            title={t("Close")}
            className="p-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
      </div>

      <div className="relative flex-1 min-h-0 bg-[var(--rf-bg-input)]">
        <div
          ref={scrollRef}
          onScroll={handleScroll}
          className={`h-full overflow-y-auto ${
            wrap ? "overflow-x-hidden" : "overflow-x-auto"
          } px-3 py-2.5 font-mono text-xs leading-5 space-y-0.5 select-text`}
        >
          {entries.length === 0 ? (
            <div className="text-[var(--rf-text-dim)] px-1 py-2">
              {isTauriApp
                ? t("No backend logs captured yet.")
                : t("Logs are shown in the server terminal in browser mode.")}
            </div>
          ) : (
            entries.map((entry) => (
              <div
                key={entry.id}
                className={`px-2 py-0.5 rounded ${
                  wrap ? "whitespace-pre-wrap break-words" : "whitespace-pre w-max min-w-full"
                } ${LEVEL_ROW_CLASS[entry.level]}`}
              >
                {entry.level === "error" && !hasExplicitErrorPrefix(entry.text) && (
                  <span
                    aria-hidden="true"
                    className="select-none inline-block mr-1.5 px-1 rounded bg-[var(--rf-danger)]/20 text-[0.625rem] font-semibold uppercase tracking-wide align-baseline"
                  >
                    ERR
                  </span>
                )}
                {entry.level === "warn" && !hasExplicitWarnPrefix(entry.text) && (
                  <span
                    aria-hidden="true"
                    className="select-none inline-block mr-1.5 px-1 rounded bg-amber-500/20 text-[0.625rem] font-semibold uppercase tracking-wide align-baseline"
                  >
                    WARN
                  </span>
                )}
                {entry.text}
              </div>
            ))
          )}
        </div>

        {!sticky && entries.length > 0 && (
          <button
            type="button"
            onClick={scrollToLatest}
            className="absolute bottom-3 right-4 rf-btn-secondary px-2.5 py-1 text-[0.6875rem] shadow-lg flex items-center gap-1 cursor-pointer"
          >
            <ArrowDown className="w-3 h-3" />
            <span>{t("Latest")}</span>
          </button>
        )}
      </div>
    </section>
  );
};
