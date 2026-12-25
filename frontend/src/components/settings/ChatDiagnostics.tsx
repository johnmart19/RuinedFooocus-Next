import type { ChatDiagnosticsPayload } from "@/components/settings/types";
import { useI18n } from "@/i18n/useI18n";
import { chatFacts } from "@/lib/chatDiagnostics";

/** What Chat runs now, in words. */
export function ChatDiagnostics({ data }: { data: ChatDiagnosticsPayload | null }) {
  const { t } = useI18n();
  if (!data) return <p className="rf-hint py-2">{t("Diagnostics unavailable.")}</p>;
  return (
    <dl className="grid gap-x-4 gap-y-1.5 py-2 text-[0.8125rem] sm:grid-cols-[12rem_minmax(0,1fr)]">
      {chatFacts(data, t).map(([name, value]) => (
        <div key={name} className="contents">
          <dt className="text-[var(--rf-text-muted)]">{name}</dt>
          <dd className="[overflow-wrap:anywhere]">{value}</dd>
        </div>
      ))}
    </dl>
  );
}
