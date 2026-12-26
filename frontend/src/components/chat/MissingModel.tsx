import { Download } from "lucide-react";
import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";

/** The tick to download a model's own picture reader with it. */
export function ReaderTick({
  bytes,
  wanted,
  onWanted,
}: {
  bytes: number | null;
  wanted: boolean;
  onWanted: (on: boolean) => void;
}) {
  const { t } = useI18n();
  return (
    <label className="flex cursor-pointer items-start gap-2 text-[0.8125rem]">
      <input
        type="checkbox"
        checked={wanted}
        onChange={(event) => onWanted(event.target.checked)}
        className="mt-0.5"
      />
      {t("With its vision projector ({size}): it can read pictures", { size: formatSize(bytes) })}
    </label>
  );
}

/** The chosen chat model is not on this PC: its download, with the size, above the message box. */
export function MissingModel({
  name,
  size,
  reader,
  onReader,
  percent,
  busy,
  onDownload,
}: {
  name: string;
  /** What the download takes, "" while that is not known. */
  size: string;
  reader: { bytes: number | null; wanted: boolean } | null;
  onReader: (on: boolean) => void;
  /** While it downloads. */
  percent: number | null;
  busy: boolean;
  onDownload: () => void;
}) {
  const { t } = useI18n();
  return (
    <div className="mx-auto max-w-3xl space-y-2 rounded-2xl bg-[var(--rf-accent-soft)] p-3 text-[0.8125rem]">
      <p className="font-medium [overflow-wrap:anywhere]">
        {t("{name} is not on this PC yet.", { name })}
      </p>
      {percent !== null ? (
        <p role="status" className="text-[var(--rf-text-muted)]">
          {t("Downloading: {percent}%. You can use it when it is done.", { percent })}
        </p>
      ) : (
        <>
          {reader && <ReaderTick bytes={reader.bytes} wanted={reader.wanted} onWanted={onReader} />}
          <button
            type="button"
            disabled={busy}
            onClick={onDownload}
            className="rf-btn-primary flex min-h-9 cursor-pointer items-center gap-1.5 px-3"
          >
            <Download className="h-4 w-4" />
            {busy ? t("Downloading...") : size ? t("Download ({size})", { size }) : t("Download")}
          </button>
        </>
      )}
    </div>
  );
}
