import { Loader2 } from "lucide-react";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { formatTokens, type ContextUsage } from "@/lib/chatContext";

const shade = (percent: number) =>
  `color-mix(in srgb, var(--rf-accent) ${percent}%, var(--rf-bg-panel))`;
const PARTS: Array<[keyof ContextUsage["parts"], string, string]> = [
  ["messages", "Messages", shade(100)],
  ["tools", "Tools", shade(75)],
  ["summary", "Summary of earlier messages", shade(56)],
  ["memories", "Memories", shade(40)],
  ["system", "System prompt", shade(26)],
];
const REPLY = "var(--rf-text-dim)";

const THRESHOLDS = [0, 50, 60, 70, 75, 80, 85, 90, 95];

const usedShare = (usage: ContextUsage | null) =>
  usage?.context ? Math.min(100, ((usage.prompt + usage.reply) / usage.context) * 100) : 0;

/** How full the context is, in the message box; opens the details in Chat settings. */
export function ContextButton({
  usage,
  threshold,
  compacting,
  onOpen,
}: {
  usage: ContextUsage | null;
  threshold: number;
  compacting: boolean;
  onOpen: () => void;
}) {
  const { t } = useI18n();
  if (!usage?.context && !compacting) return null;
  const share = usedShare(usage);
  return (
    <button
      type="button"
      onClick={onOpen}
      title={t("Context used by this chat")}
      aria-label={`${t("Context used by this chat")}: ${Math.round(share)}%`}
      className="rf-btn-ghost flex h-8 shrink-0 cursor-pointer items-center gap-2 px-2 text-xs tabular-nums"
    >
      {compacting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
      <span className="h-1.5 w-10 overflow-hidden rounded-full bg-[var(--rf-border-strong)]">
        <span
          className="block h-full"
          style={{
            width: `${share}%`,
            background:
              threshold && share >= threshold ? "var(--rf-warning)" : "var(--rf-text-muted)",
          }}
        />
      </span>
      {Math.round(share)}%
    </button>
  );
}

/** What fills the loaded model's context, and when Chat compacts it. */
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
  const context = usage?.context || 0;
  const used = usage ? usage.prompt + usage.reply : 0;
  const row = (name: string, value: number, color?: string) => (
    <div key={name} className="contents">
      <dt className="flex items-center gap-2">
        <span
          className="h-2 w-2 shrink-0 rounded-sm"
          style={color ? { background: color } : undefined}
        />
        {name}
      </dt>
      <dd className="text-right tabular-nums text-[var(--rf-text-muted)]">{formatTokens(value)}</dd>
    </div>
  );

  return (
    <div className="space-y-3">
      <p className="text-[0.8125rem] tabular-nums text-[var(--rf-text-muted)]">
        {context
          ? t("{used} of {total} ({share}%)", {
              used: formatTokens(used),
              total: formatTokens(context),
              share: Math.round(usedShare(usage)),
            })
          : t("Send a message to measure it.")}
      </p>
      {usage && context > 0 && (
        <div className="flex h-2 gap-px overflow-hidden rounded-full bg-[var(--rf-bg-input)]">
          {PARTS.map(([key, , color]) =>
            usage.parts[key] ? (
              <span
                key={key}
                style={{
                  width: `${((usage.parts[key] || 0) / context) * 100}%`,
                  background: color,
                }}
              />
            ) : null,
          )}
          <span style={{ width: `${(usage.reply / context) * 100}%`, background: REPLY }} />
        </div>
      )}
      {usage && (
        <dl className="grid grid-cols-[1fr_auto] gap-x-3 gap-y-1 text-xs">
          {PARTS.map(([key, name, color]) =>
            usage.parts[key] ? row(t(name), usage.parts[key] || 0, color) : null,
          )}
          {row(t("Last reply"), usage.reply, REPLY)}
          {context > 0 && row(t("Free"), Math.max(0, context - used))}
          {usage.cached > 0 && row(t("Reused from cache"), usage.cached)}
        </dl>
      )}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="rf-label">{t("Compact automatically at")}</span>
          <RfSelect
            size="sm"
            ariaLabel={t("Compact automatically at")}
            value={String(threshold)}
            onChange={(value) => onThreshold(Number(value))}
            options={THRESHOLDS.map((value) => ({
              value: String(value),
              label: value ? `${value}%` : t("Off"),
            }))}
            className="min-w-[5.5rem]"
          />
        </div>
        <p className="rf-hint">
          {threshold
            ? t(
                "Older messages become a summary the model keeps reading; the latest exchange stays as written.",
              )
            : t("Off: only the latest messages are sent, older ones are dropped.")}
        </p>
      </div>
      <button
        type="button"
        disabled={!canCompact || compacting}
        onClick={onCompact}
        title={canCompact || compacting ? undefined : t("There are no older messages to shorten.")}
        className="rf-btn-secondary flex h-8 w-full cursor-pointer items-center justify-center gap-2 text-[0.8125rem]"
      >
        {compacting && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
        {t("Compact now")}
      </button>
    </div>
  );
}
