import { useEffect, useRef, useState } from "react";
import { Gauge, Loader2 } from "lucide-react";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { formatTokens, type ContextUsage } from "@/lib/chatContext";

const PARTS: Array<[keyof ContextUsage["parts"], string, string]> = [
  ["system", "System prompt", "bg-sky-500"],
  ["memories", "Memories", "bg-violet-500"],
  ["summary", "Summary of earlier messages", "bg-teal-500"],
  ["tools", "Tools", "bg-amber-500"],
  ["messages", "Messages", "bg-[var(--rf-accent)]"],
];

const THRESHOLDS = [0, 50, 60, 70, 75, 80, 85, 90, 95];

/** How full the loaded model's context is, what fills it, and when Chat compacts. */
export function ContextMeter({
  usage,
  threshold,
  onThreshold,
  onCompact,
  compacting,
  canCompact,
}: {
  usage: ContextUsage | null;
  threshold: number;
  onThreshold: (value: number) => void;
  onCompact: () => void;
  compacting: boolean;
  canCompact: boolean;
}) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    if (!open) return;
    const close = (event: Event) => {
      if (
        event instanceof KeyboardEvent
          ? event.key === "Escape"
          : !box.current?.contains(event.target as Node)
      )
        setOpen(false);
    };
    document.addEventListener("pointerdown", close);
    document.addEventListener("keydown", close);
    return () => {
      document.removeEventListener("pointerdown", close);
      document.removeEventListener("keydown", close);
    };
  }, [open]);

  const context = usage?.context || 0;
  const used = usage ? usage.prompt + usage.reply : 0;
  const share = context ? Math.min(100, (used / context) * 100) : 0;
  const label = usage
    ? context
      ? `${formatTokens(used)} / ${formatTokens(context)}`
      : formatTokens(used)
    : t("Context");

  return (
    <div className="relative" ref={box}>
      <button
        type="button"
        aria-expanded={open}
        onClick={() => setOpen((value) => !value)}
        title={t("Context used by this chat")}
        className="rf-btn-secondary px-2.5 py-1.5 flex items-center gap-1.5 cursor-pointer"
      >
        {compacting ? (
          <Loader2 className="w-3.5 h-3.5 animate-spin" />
        ) : (
          <Gauge className="w-3.5 h-3.5" />
        )}
        <span className="text-[0.6875rem] tabular-nums">{label}</span>
        {context > 0 && (
          <span className="w-10 h-1.5 rounded-full bg-[var(--rf-border)] overflow-hidden">
            <span
              className={`block h-full ${share >= threshold && threshold ? "bg-amber-500" : "bg-[var(--rf-accent)]"}`}
              style={{ width: `${share}%` }}
            />
          </span>
        )}
      </button>
      {open && (
        <div className="fixed inset-x-4 sm:absolute sm:inset-x-auto z-30 mt-1 sm:w-80 rf-panel rounded-lg p-3 shadow-lg space-y-3 text-xs">
          <div className="flex items-baseline justify-between">
            <span className="font-semibold">{t("Context")}</span>
            <span className="font-mono text-[var(--rf-text-muted)]">
              {context
                ? t("{used} of {total} ({share}%)", {
                    used: formatTokens(used),
                    total: formatTokens(context),
                    share: Math.round(share),
                  })
                : t("Send a message to measure it.")}
            </span>
          </div>
          {usage && context > 0 && (
            <div className="flex h-2 rounded-full overflow-hidden bg-[var(--rf-border)]">
              {PARTS.map(([key, , color]) =>
                usage.parts[key] ? (
                  <span
                    key={key}
                    className={color}
                    style={{ width: `${((usage.parts[key] || 0) / context) * 100}%` }}
                  />
                ) : null,
              )}
              <span
                className="bg-slate-400"
                style={{ width: `${(usage.reply / context) * 100}%` }}
              />
            </div>
          )}
          {usage && (
            <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1">
              {PARTS.map(([key, name, color]) =>
                usage.parts[key] ? (
                  <div key={key} className="contents">
                    <dt className="flex items-center gap-1.5">
                      <span className={`w-2 h-2 rounded-sm ${color}`} />
                      {t(name)}
                    </dt>
                    <dd className="font-mono text-right">{formatTokens(usage.parts[key] || 0)}</dd>
                  </div>
                ) : null,
              )}
              <dt className="flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-sm bg-slate-400" />
                {t("Last reply")}
              </dt>
              <dd className="font-mono text-right">{formatTokens(usage.reply)}</dd>
              {context > 0 && (
                <>
                  <dt className="text-[var(--rf-text-muted)]">{t("Free")}</dt>
                  <dd className="font-mono text-right text-[var(--rf-text-muted)]">
                    {formatTokens(Math.max(0, context - used))}
                  </dd>
                </>
              )}
              {usage.cached > 0 && (
                <>
                  <dt className="text-[var(--rf-text-muted)]">{t("Reused from cache")}</dt>
                  <dd className="font-mono text-right text-[var(--rf-text-muted)]">
                    {formatTokens(usage.cached)}
                  </dd>
                </>
              )}
            </dl>
          )}
          <div className="flex items-center justify-between gap-2 pt-2 border-t border-[var(--rf-border)]">
            <span>{t("Compact automatically at")}</span>
            <RfSelect
              size="sm"
              value={String(threshold)}
              onChange={(value) => onThreshold(Number(value))}
              options={THRESHOLDS.map((value) => ({
                value: String(value),
                label: value ? `${value}%` : t("Off"),
              }))}
              className="min-w-[5.5rem]"
            />
          </div>
          <p className="text-[0.625rem] text-[var(--rf-text-dim)]">
            {threshold
              ? t(
                  "Older messages become a summary the model keeps reading; the latest exchange stays as written.",
                )
              : t("Off: only the latest messages are sent, older ones are dropped.")}
          </p>
          <button
            type="button"
            disabled={!canCompact || compacting}
            onClick={() => {
              setOpen(false);
              onCompact();
            }}
            className="rf-btn-secondary w-full px-2.5 py-1.5 disabled:opacity-50 cursor-pointer"
          >
            {t("Compact now")}
          </button>
        </div>
      )}
    </div>
  );
}
