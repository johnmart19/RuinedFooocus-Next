import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowDown,
  Check,
  Copy,
  Filter,
  PanelBottom,
  PictureInPicture2,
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
import { apiFetch } from "@/api/client";
import { writeClipboard } from "@/lib/clipboard";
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

const FONT_SIZES = [10, 11, 12, 13, 14, 16, 18];
// The floating window's smallest size.
const FLOAT_MIN_W = 360;
const FLOAT_MIN_H = 200;
// Its resize handles: edges, then 16 px corners (the small rounding clips only
// their outer tip).
const RESIZE_HANDLES: Array<[string, string]> = [
  ["n", "top-0 left-4 right-4 h-1.5 cursor-ns-resize"],
  ["s", "bottom-0 left-4 right-4 h-1.5 cursor-ns-resize"],
  ["w", "left-0 top-4 bottom-4 w-1.5 cursor-ew-resize"],
  ["e", "right-0 top-4 bottom-4 w-1.5 cursor-ew-resize"],
  ["nw", "top-0 left-0 w-4 h-4 cursor-nwse-resize"],
  ["ne", "top-0 right-0 w-4 h-4 cursor-nesw-resize"],
  ["sw", "bottom-0 left-0 w-4 h-4 cursor-nesw-resize"],
  [
    "se",
    "bottom-0 right-0 w-4 h-4 cursor-nwse-resize bg-[linear-gradient(135deg,transparent_50%,var(--rf-border-strong)_50%)]",
  ],
];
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
  const appendBackendLogs = useAppStore((s) => s.appendBackendLogs);
  // In a browser the page cannot read the server's output: it asks for the newest
  // lines while the console is open (the desktop app receives them as events).
  const lastLine = useRef(-1);
  useEffect(() => {
    if (isTauriApp) return;
    let stopped = false;
    const poll = async () => {
      try {
        const res = await apiFetch<{ lines: string[]; last: number }>(
          `/api/v1/console?after=${lastLine.current}`,
        );
        if (stopped) return;
        lastLine.current = res.last;
        if (res.lines.length) appendBackendLogs(res.lines);
      } catch {
        // The next poll tries again (a restart, a lost connection).
      }
    };
    void poll();
    const timer = window.setInterval(() => void poll(), 1500);
    return () => {
      stopped = true;
      window.clearInterval(timer);
    };
  }, [isTauriApp, appendBackendLogs]);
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
  const [filtersOpen, setFiltersOpen] = useState(false);
  const filtersRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!filtersOpen) return;
    const close = (event: PointerEvent) => {
      if (!filtersRef.current?.contains(event.target as Node)) setFiltersOpen(false);
    };
    document.addEventListener("pointerdown", close);
    return () => document.removeEventListener("pointerdown", close);
  }, [filtersOpen]);
  const setAllSources = (on: boolean) => {
    const next = new Set<ConsoleSource>(on ? CONSOLE_SOURCES : []);
    setSources(next);
    localStorage.setItem("rf.console.sources", JSON.stringify([...next]));
  };
  const chooseLevel = (value: ShowLevel) => {
    setShowLevel(value);
    localStorage.setItem("rf.console.level", value);
  };

  // Text size of the log lines, remembered.
  const [fontSize, setFontSize] = useState(() => {
    const saved = Number(localStorage.getItem("rf.console.fontSize"));
    return FONT_SIZES.includes(saved) ? saved : 12;
  });
  const stepFont = (step: number) => {
    const index = Math.min(FONT_SIZES.length - 1, Math.max(0, FONT_SIZES.indexOf(fontSize) + step));
    setFontSize(FONT_SIZES[index]);
    localStorage.setItem("rf.console.fontSize", String(FONT_SIZES[index]));
  };

  // Docked below the page, or a floating window over the app that is moved by its
  // title bar and resized from its corner; both remembered.
  const [floating, setFloating] = useState(
    () => localStorage.getItem("rf.console.floating") === "1",
  );
  const [box, setBox] = useState(() => {
    try {
      const saved = JSON.parse(localStorage.getItem("rf.console.box") || "null");
      if (saved && [saved.x, saved.y, saved.w, saved.h].every(Number.isFinite)) return saved;
    } catch {
      // A damaged setting uses the default place.
    }
    return {
      x: Math.max(16, window.innerWidth - 640),
      y: Math.max(16, window.innerHeight - 440),
      w: 600,
      h: 400,
    };
  });
  const setMode = (next: boolean) => {
    setFloating(next);
    localStorage.setItem("rf.console.floating", next ? "1" : "0");
  };
  // Always fully inside the app window, also after the app window shrinks.
  const [, setViewportTick] = useState(0);
  useEffect(() => {
    if (!floating) return;
    const refit = () => setViewportTick((n) => n + 1);
    window.addEventListener("resize", refit);
    return () => window.removeEventListener("resize", refit);
  }, [floating]);
  const fit = (next: { x: number; y: number; w: number; h: number }) => {
    const w = Math.min(Math.max(FLOAT_MIN_W, next.w), window.innerWidth);
    const h = Math.min(Math.max(FLOAT_MIN_H, next.h), window.innerHeight);
    return {
      w,
      h,
      x: Math.min(Math.max(0, next.x), window.innerWidth - w),
      y: Math.min(Math.max(0, next.y), window.innerHeight - h),
    };
  };
  const placed = fit(box);
  // "move" drags the title bar; an edge or corner ("n", "se"...) resizes from it.
  const dragWindow = (event: React.PointerEvent<HTMLElement>, mode: string) => {
    if (!floating) return;
    if (mode === "move" && (event.target as HTMLElement).closest("button, input, label")) return;
    event.preventDefault();
    event.stopPropagation();
    const start = { x: event.clientX, y: event.clientY, box: placed };
    let latest = placed;
    const move = (moveEvent: PointerEvent) => {
      const dx = moveEvent.clientX - start.x;
      const dy = moveEvent.clientY - start.y;
      const { x, y, w, h } = start.box;
      let next = { x, y, w, h };
      if (mode === "move") {
        next = { x: x + dx, y: y + dy, w, h };
      } else {
        // Each edge keeps the opposite one still, down to the smallest size.
        const right = x + w;
        const bottom = y + h;
        if (mode.includes("e")) next.w = Math.min(w + dx, window.innerWidth - x);
        if (mode.includes("s")) next.h = Math.min(h + dy, window.innerHeight - y);
        if (mode.includes("w")) {
          next.x = Math.min(Math.max(0, x + dx), right - FLOAT_MIN_W);
          next.w = right - next.x;
        }
        if (mode.includes("n")) {
          next.y = Math.min(Math.max(0, y + dy), bottom - FLOAT_MIN_H);
          next.h = bottom - next.y;
        }
      }
      latest = fit(next);
      setBox(latest);
    };
    const stop = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", stop);
      localStorage.setItem("rf.console.box", JSON.stringify(latest));
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", stop);
  };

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
      await writeClipboard(text);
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
      style={
        floating
          ? { left: placed.x, top: placed.y, width: placed.w, height: placed.h }
          : { height: expanded ? `${MAX_SHARE * 100}vh` : height }
      }
      className={
        floating
          ? "fixed z-50 rf-elevated rounded-md border border-[var(--rf-border-strong)] shadow-2xl flex flex-col overflow-hidden"
          : "relative shrink-0 rf-elevated border-t border-[var(--rf-border-strong)] flex flex-col"
      }
    >
      {!floating && (
        <div
          role="separator"
          aria-orientation="horizontal"
          aria-label={t("Resize the console")}
          onPointerDown={startResize}
          className="absolute -top-1 left-0 right-0 h-2 cursor-row-resize z-10 hover:bg-[var(--rf-accent)]/40"
        />
      )}
      <div
        onPointerDown={(event) => dragWindow(event, "move")}
        className={`flex flex-wrap items-center justify-between gap-2 px-4 py-2 border-b border-[var(--rf-border)] shrink-0 ${
          floating ? "cursor-move select-none" : ""
        }`}
      >
        <div className="flex items-center gap-2 text-xs font-semibold min-w-0">
          <Terminal className="w-3.5 h-3.5 text-[var(--rf-accent)] shrink-0" />
          <span>{t("Backend Console")}</span>
          {url && <span className="text-[var(--rf-text-dim)] font-normal truncate">{url}</span>}
          <span className="px-1.5 py-0.5 rounded bg-[var(--rf-bg-input)] border border-[var(--rf-border)] text-[0.625rem] font-normal text-[var(--rf-text-dim)] tabular-nums">
            {entries.length}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <div ref={filtersRef} className="relative">
            <button
              type="button"
              aria-haspopup="menu"
              aria-expanded={filtersOpen}
              onClick={() => setFiltersOpen((open) => !open)}
              title={t("Choose what the console shows")}
              className={`px-2 py-1 rounded text-[0.6875rem] flex items-center gap-1 border cursor-pointer ${
                sources.size < CONSOLE_SOURCES.length || showLevel !== "all"
                  ? "bg-[var(--rf-accent-soft)] border-[var(--rf-accent)] text-[var(--rf-accent)]"
                  : "rf-btn-secondary"
              }`}
            >
              <Filter className="w-3 h-3" />
              <span>{t("Filters")}</span>
            </button>
            {filtersOpen && (
              <div
                role="menu"
                className="absolute right-0 top-full mt-1 z-50 w-64 rf-elevated rounded-lg border border-[var(--rf-border-strong)] shadow-2xl p-2 text-xs space-y-2"
              >
                <div>
                  <div className="flex items-center justify-between px-1 pb-1 text-[0.625rem] font-semibold uppercase tracking-wider text-[var(--rf-text-dim)]">
                    <span>{t("Sources")}</span>
                    <span className="flex gap-2 normal-case tracking-normal font-normal">
                      <button
                        type="button"
                        onClick={() => setAllSources(true)}
                        className="hover:text-[var(--rf-accent)] cursor-pointer"
                      >
                        {t("All")}
                      </button>
                      <button
                        type="button"
                        onClick={() => setAllSources(false)}
                        className="hover:text-[var(--rf-accent)] cursor-pointer"
                      >
                        {t("None")}
                      </button>
                    </span>
                  </div>
                  {CONSOLE_SOURCES.map((source) => (
                    <label
                      key={source}
                      role="menuitemcheckbox"
                      aria-checked={sources.has(source)}
                      className="flex items-center gap-2 px-1 py-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
                    >
                      <input
                        type="checkbox"
                        checked={sources.has(source)}
                        onChange={() => toggleSource(source)}
                      />
                      <span className="flex-1">{t(SOURCE_LABELS[source])}</span>
                      <span className="tabular-nums text-[var(--rf-text-dim)]">
                        {counts[source]}
                      </span>
                    </label>
                  ))}
                </div>
                <div className="border-t border-[var(--rf-border)] pt-2">
                  <div className="px-1 pb-1 text-[0.625rem] font-semibold uppercase tracking-wider text-[var(--rf-text-dim)]">
                    {t("Show")}
                  </div>
                  {(
                    [
                      ["off", "Nothing"],
                      ["error", "Errors"],
                      ["warn", "Errors and warnings"],
                      ["all", "Everything"],
                    ] as const
                  ).map(([value, label]) => (
                    <label
                      key={value}
                      role="menuitemradio"
                      aria-checked={showLevel === value}
                      className="flex items-center gap-2 px-1 py-1 rounded hover:bg-[var(--rf-bg-hover)] cursor-pointer"
                    >
                      <input
                        type="radio"
                        name="rf-console-level"
                        checked={showLevel === value}
                        onChange={() => chooseLevel(value)}
                      />
                      <span>{t(label)}</span>
                    </label>
                  ))}
                </div>
              </div>
            )}
          </div>
          <div className="flex items-center rounded border border-[var(--rf-border)] overflow-hidden">
            <button
              type="button"
              onClick={() => stepFont(-1)}
              disabled={fontSize === FONT_SIZES[0]}
              title={t("Smaller text")}
              aria-label={t("Smaller text")}
              className="px-1.5 py-0.5 text-[0.625rem] hover:bg-[var(--rf-bg-hover)] cursor-pointer disabled:opacity-40"
            >
              A−
            </button>
            <span className="px-1 text-[0.625rem] tabular-nums text-[var(--rf-text-dim)]">
              {fontSize}
            </span>
            <button
              type="button"
              onClick={() => stepFont(1)}
              disabled={fontSize === FONT_SIZES[FONT_SIZES.length - 1]}
              title={t("Larger text")}
              aria-label={t("Larger text")}
              className="px-1.5 py-0.5 text-xs hover:bg-[var(--rf-bg-hover)] cursor-pointer disabled:opacity-40"
            >
              A+
            </button>
          </div>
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
            onClick={() => setMode(!floating)}
            title={floating ? t("Dock below the page") : t("Detach as a floating window")}
            aria-label={floating ? t("Dock below the page") : t("Detach as a floating window")}
            className="p-1.5 rounded rf-btn-secondary cursor-pointer"
          >
            {floating ? (
              <PanelBottom className="w-3.5 h-3.5" />
            ) : (
              <PictureInPicture2 className="w-3.5 h-3.5" />
            )}
          </button>
          <button
            type="button"
            hidden={floating}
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
          } px-3 py-2.5 font-mono space-y-0.5 select-text`}
          style={{ fontSize, lineHeight: 1.6 }}
        >
          {entries.length === 0 && allEntries.length > 0 ? (
            <div className="text-[var(--rf-text-dim)] px-1 py-2">
              {t("No lines match the chosen sources and level.")}
            </div>
          ) : entries.length === 0 ? (
            <div className="text-[var(--rf-text-dim)] px-1 py-2">
              {t("No backend logs captured yet.")}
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
                    {t("ERR")}
                  </span>
                )}
                {entry.level === "warn" && !hasExplicitWarnPrefix(entry.text) && (
                  <span
                    aria-hidden="true"
                    className="select-none inline-block mr-1.5 px-1 rounded bg-amber-500/20 text-[0.625rem] font-semibold uppercase tracking-wide align-baseline"
                  >
                    {t("WARN")}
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
      {floating &&
        RESIZE_HANDLES.map(([edge, place]) => (
          <div
            key={edge}
            role="separator"
            aria-label={t("Resize the console")}
            onPointerDown={(event) => dragWindow(event, edge)}
            className={`absolute z-20 hover:bg-[var(--rf-accent)]/30 ${place}`}
          />
        ))}
    </section>
  );
};
