import type { ReactNode } from "react";
import type { ChatDiagnosticsPayload } from "@/components/settings/types";
import { useI18n } from "@/i18n/useI18n";

/** What Chat runs now, for a problem report. */
export function ChatDiagnostics({ data }: { data: ChatDiagnosticsPayload | null }) {
  const { t } = useI18n();
  if (!data) return <p className="rf-hint py-2">{t("Diagnostics unavailable.")}</p>;
  const state =
    typeof data.load_state === "string"
      ? data.load_state
      : data.load_state
        ? JSON.stringify(data.load_state)
        : t("Idle");
  const facts: Array<[string, ReactNode]> = [
    [t("Active model"), data.active_model || t("None loaded")],
    [t("Load state"), state],
    [t("Active projector"), data.vision_projector || t("None")],
    [t("Selected model"), data.selected || t("None")],
    [t("Selected projector"), data.selected_projector || t("Auto")],
    [t("Installed local models"), data.models.length],
  ];
  const json = (title: string, value?: Record<string, unknown> | null) =>
    value && Object.keys(value).length > 0 ? (
      <div className="space-y-1 py-3">
        <div className="rf-hint">{title}</div>
        <pre className="overflow-x-auto whitespace-pre-wrap font-mono text-xs [overflow-wrap:anywhere]">
          {JSON.stringify(value, null, 2)}
        </pre>
      </div>
    ) : null;
  return (
    <>
      <dl className="grid gap-x-4 gap-y-1.5 py-2 text-[0.8125rem] sm:grid-cols-[12rem_minmax(0,1fr)]">
        {facts.map(([name, value]) => (
          <div key={name} className="contents">
            <dt className="text-[var(--rf-text-muted)]">{name}</dt>
            <dd className="[overflow-wrap:anywhere]">{value}</dd>
          </div>
        ))}
      </dl>
      {data.runtime_info && (
        <p className="whitespace-pre-wrap py-3 font-mono text-xs [overflow-wrap:anywhere]">
          {/* The runtime summary marks names with **bold**. */}
          {data.runtime_info
            .split(/\*\*(.+?)\*\*/)
            .map((part, index) => (index % 2 ? <strong key={index}>{part}</strong> : part))}
        </p>
      )}
      {json(t("MoE cache state"), data.moe_cache)}
      {json(t("Runtime snapshot"), data.runtime_snapshot)}
    </>
  );
}
