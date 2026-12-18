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
  CONSOLE_SOURCES,
  parseConsoleLogs,
  hasExplicitErrorPrefix,
  hasExplicitWarnPrefix,
  type ConsoleLevel,
  type ConsoleSource,
} from "@/lib/consoleLogs";
import { RfSelect } from "@/components/RfSelect";
import { useAppStore } from "@/stores/useAppStore";

const LEVEL_ROW_CLASS: Record<ConsoleLevel, string> = {
  error: "bg-[var(--rf-danger)]/10 text-[var(--rf-danger)]",
  warn: "bg-amber-500/10 text-[var(--rf-warning,#f59e0b)]",
  progress: "text-[var(--rf-accent)]",
  success: "text-[var(--rf-success,#4ade80)]",
  info: "text-[var(--rf-text)]/90",
};

const SOURCE_LABELS: Record<ConsoleSource, string> = {
  downloads: "Downloads",
  generation: "Generations",
  comfy: "ComfyUI",
  llm: "LLMs (llama.cpp)",
  audiocpp: "audio.cpp",
  other: "Other integrations",
};

/** How much the console shows: nothing, errors, errors and warnings, or everything. */
type ShowLevel = "off" | "error" | "warn" | "all";
const SHOWN: Record<ShowLevel, (level: ConsoleLevel) => boolean> = {
  off: () => false,
  error: (level) => level === "error",
  warn: (level) => level === "error" || level === "warn",
  all: () => true,
};

function savedSources(): Set<ConsoleSource> {
  try {
    const saved = JSON.parse(localStorage.getItem("rf.console.sources") || "null");
    if (Array.isArray(saved)) return new Set(saved.filter((s) => CONSOLE_SOURCES.includes(s)));
  } catch {
    // A damaged setting shows everything.
  }
  return new Set(CONSOLE_SOURCES);
}

const MIN_HEIGHT = 120;
// The console never takes more than this share of the window.
const MAX_SHARE = 0.8;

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
  // Its height, dragged on the top edge and remembered; the page above shrinks to fit.
  const [height, setHeight] = useState(() => {
    const saved = Number(localStorage.getItem("rf.console.height"));
    return Number.isFinite(saved) && saved >= MIN_HEIGHT ? saved : 288;
  });
  const startResize = (event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    const startY = event.clientY;
    const startHeight = expanded ? window.innerHeight * 0.6 : height;
    setExpanded(false);
    let latest = startHeight;
    const move = (moveEvent: PointerEvent) => {
      latest = Math.round(
        Math.min(
          window.innerHeight * MAX_SHARE,
          Math.max(MIN_HEIGHT, startHeight + startY - moveEvent.clientY),
        ),
      );
      setHeight(latest);
    };
    const stop = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", stop);
      localStorage.setItem("rf.console.height", String(latest));
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", stop);
  };
  const [copied, setCopied] = useState(false);
  const [sticky, setSticky] = useState(true);
  const scrollRef = useRef<HTMLDivElement>(null);

  const allEntries = useMemo(() => parseConsoleLogs(logs), [logs]);
  // What to follow: sources and a level, both remembered.
  const [sources, setSources] = useState<Set<ConsoleSource>>(savedSources);
  const [showLevel, setShowLevel] = useState<ShowLevel>(
    () => (localStorage.getItem("rf.console.level") as ShowLevel | null) || "all",
  );
  const toggleSource = (source: ConsoleSource) => {
    const next = new Set(sources);
    if (next.has(source)) next.delete(source);
    else next.add(source);
    setSources(next);
    localStorage.setItem("rf.console.sources", JSON.stringify([...next]));
  };
  const counts = useMemo(() => {
    const result = Object.fromEntries(CONSOLE_SOURCES.map((s) => [s, 0])) as Record<
      ConsoleSource,
      number
    >;
    for (const entry of allEntries) result[entry.source] += 1;
    return result;
  }, [allEntries]);
  const entries = useMemo(
    () => allEntries.filter((entry) => sources.has(entry.source) && SHOWN[showLevel](entry.level)),
    [allEntries, sources, showLevel],
  );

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
      style={{ height: expanded ? `${MAX_SHARE * 100}vh` : height }}
      className="relative shrink-0 rf-elevated border-t border-[var(--rf-border-strong)] flex flex-col"
    >
      <div
        role="separator"
        aria-orientation="horizontal"
        aria-label={t("Resize the console")}
        onPointerDown={startResize}
        className="absolute -top-1 left-0 right-0 h-2 cursor-row-resize z-10 hover:bg-[var(--rf-accent)]/40"
      />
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

      {/* What to follow: sources, then how much. */}
      <div className="flex flex-wrap items-center gap-1.5 px-4 py-1.5 border-b border-[var(--rf-border)] text-[0.6875rem] shrink-0">
        {CONSOLE_SOURCES.map((source) => (
          <button
            key={source}
            type="button"
            aria-pressed={sources.has(source)}
            onClick={() => toggleSource(source)}
            className={`px-2 py-0.5 rounded-full border cursor-pointer ${
              sources.has(source)
                ? "bg-[var(--rf-accent-soft)] text-[var(--rf-accent)] border-[var(--rf-accent)]/40"
                : "border-[var(--rf-border)] text-[var(--rf-text-dim)]"
            }`}
          >
            {t(SOURCE_LABELS[source])}{" "}
            <span className="tabular-nums opacity-70">{counts[source]}</span>
          </button>
        ))}
        <span className="flex-1" />
        <span className="text-[var(--rf-text-dim)]">{t("Show")}</span>
        <RfSelect
          size="sm"
          value={showLevel}
          onChange={(value) => {
            setShowLevel(value as ShowLevel);
            localStorage.setItem("rf.console.level", value);
          }}
          options={[
            { value: "off", label: t("Nothing") },
            { value: "error", label: t("Errors") },
            { value: "warn", label: t("Errors and warnings") },
            { value: "all", label: t("Everything") },
          ]}
          className="min-w-[9rem]"
        />
      </div>

      <div className="relative flex-1 min-h-0 bg-[var(--rf-bg-input)]">
        <div
          ref={scrollRef}
          onScroll={handleScroll}
          className={`h-full overflow-y-auto ${
            wrap ? "overflow-x-hidden" : "overflow-x-auto"
          } px-3 py-2.5 font-mono text-xs leading-5 space-y-0.5 select-text`}
        >
          {entries.length === 0 && allEntries.length > 0 ? (
            <div className="text-[var(--rf-text-dim)] px-1 py-2">
              {t("No lines match the chosen sources and level.")}
            </div>
          ) : entries.length === 0 ? (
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
