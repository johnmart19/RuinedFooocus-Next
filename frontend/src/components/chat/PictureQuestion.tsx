import { Download, ScanEye } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";

/** Asked once a picture is attached and the chat model's own reader is not on this PC. */
export function PictureQuestion({
  model,
  helper,
  bytes,
  percent,
  onInstall,
  onHelper,
}: {
  model: string;
  helper: string;
  bytes: number | null;
  /** While it downloads. */
  percent: number | null;
  onInstall: () => void;
  onHelper: () => void;
}) {
  const { t } = useI18n();
  if (percent !== null)
    return (
      <p role="status" className="rf-hint px-1">
        {t(
          "Downloading its picture reader: {percent}%. Until then {helper} describes the picture.",
          {
            percent,
            helper,
          },
        )}
      </p>
    );
  return (
    <div
      role="group"
      aria-label={t("How should {model} see the picture?", { model })}
      className="space-y-2 rounded-2xl bg-[var(--rf-accent-soft)] p-3 text-[0.8125rem]"
    >
      <p className="font-medium">{t("How should {model} see the picture?", { model })}</p>
      <p className="text-[var(--rf-text-muted)]">
        {t(
          "With its own picture reader it sees every detail itself. {helper} works at once, but only describes the picture to it.",
          { helper },
        )}
      </p>
      <div className="flex flex-wrap gap-2">
        <button
          type="button"
          onClick={onInstall}
          className="rf-btn-primary flex min-h-9 cursor-pointer items-center gap-1.5 px-3"
        >
          <Download className="h-4 w-4" />
          {t("Download its reader ({size})", { size: formatSize(bytes) })}
        </button>
        <button
          type="button"
          onClick={onHelper}
          className="rf-btn-secondary flex min-h-9 cursor-pointer items-center gap-1.5 px-3"
        >
          <ScanEye className="h-4 w-4" />
          {t("Let {helper} describe it", { helper })}
        </button>
      </div>
    </div>
  );
}
