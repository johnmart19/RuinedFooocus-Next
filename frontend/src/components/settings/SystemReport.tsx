import { CheckCircle2, Copy, TriangleAlert } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import { writeClipboard } from "@/lib/clipboard";
import { reportRows, reportText, type HardwareReport } from "@/lib/hardwareReport";
import { useAppStore } from "@/stores/useAppStore";

/** What RF runs on, what is wrong and what to do, with a copy for whoever helps. */
export function SystemReport({ report }: { report: HardwareReport }) {
  const { t } = useI18n();
  const locale = useAppStore((s) => s.locale);
  const pushToast = useAppStore((s) => s.pushToast);
  const copy = async () => {
    try {
      await writeClipboard(reportText(report));
      pushToast("success", t("Copied"));
    } catch {
      pushToast("error", t("Could not copy to the clipboard."));
    }
  };
  return (
    <>
      <div className="space-y-2 py-3">
        {report.problems.length ? (
          report.problems.map((item) => (
            <div key={item.text} className="flex items-start gap-2 text-[0.8125rem]">
              <TriangleAlert className="mt-0.5 h-4 w-4 shrink-0 text-[var(--rf-warning)]" />
              <div>
                <div className="font-medium">{t(item.text)}</div>
                <div className="rf-hint">{t(item.action)}</div>
              </div>
            </div>
          ))
        ) : (
          <div className="flex items-center gap-2 text-[0.8125rem]">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-[var(--rf-success)]" />
            {t("No problems found.")}
          </div>
        )}
      </div>
      <dl className="grid gap-x-4 gap-y-1.5 py-3 text-[0.8125rem] sm:grid-cols-[12rem_minmax(0,1fr)]">
        {reportRows(report, t, locale).map(([name, value], index) => (
          <div key={`${index}:${name}`} className="contents">
            <dt className="text-[var(--rf-text-muted)]">{name}</dt>
            <dd className="[overflow-wrap:anywhere]">{value}</dd>
          </div>
        ))}
      </dl>
      <div className="flex flex-wrap items-center gap-3 py-3">
        <button
          type="button"
          onClick={() => void copy()}
          className="rf-btn-secondary flex h-8 cursor-pointer items-center gap-1.5 px-3 text-[0.8125rem]"
        >
          <Copy className="h-4 w-4" />
          {t("Copy report for support")}
        </button>
        <span className="rf-hint">
          {t("Plain text in English, without folders, keys or names.")}
        </span>
      </div>
    </>
  );
}
