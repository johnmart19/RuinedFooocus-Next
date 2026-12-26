import { Download, Loader2, X } from "lucide-react";
import { useState } from "react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import { gigabytes, starterProgress, type Purpose, type Starters } from "@/lib/purposes";
import { useAppStore } from "@/stores/useAppStore";

/** A purpose without an installed model: what would be downloaded, how large it is and under
 * which licence. Nothing starts before the click on Download. */
export function StarterOffer({
  purpose,
  starters,
  onClose,
}: {
  purpose: Purpose;
  starters: Starters;
  /** Without it the offer stays: nothing else can be done here. */
  onClose?: () => void;
}) {
  const { t } = useI18n();
  const downloads = useAppStore((s) => s.downloads);
  const pushToast = useAppStore((s) => s.pushToast);
  const setDownloadsOpen = useAppStore((s) => s.setDownloadsOpen);
  const [starting, setStarting] = useState(false);
  const starter = starters.items[purpose];
  const running = starterProgress(starter, Object.values(downloads));
  const tooLittleSpace = starters.free_disk !== null && starters.free_disk < starter.bytes * 1.05;

  const start = async () => {
    setStarting(true);
    try {
      await apiFetch("/api/v1/models/starters/download", {
        method: "POST",
        body: JSON.stringify({ purpose }),
      });
      setDownloadsOpen(true);
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Download failed to start."));
    } finally {
      setStarting(false);
    }
  };

  return (
    <div className="rf-panel rounded-xl p-3 space-y-2 text-xs">
      <div className="flex items-start justify-between gap-2">
        <div className="font-semibold">{starter.name}</div>
        {onClose && (
          <button
            type="button"
            aria-label={t("Close")}
            onClick={onClose}
            className="cursor-pointer"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        )}
      </div>
      {running !== null ? (
        <p className="text-[var(--rf-text-muted)]">
          {t("Downloading: {percent}%. You can use it when it is done.", { percent: running })}
        </p>
      ) : (
        <>
          <p>
            {t("This needs a model that is not on this PC yet. Download: {size}.", {
              size: gigabytes(starter.bytes),
            })}
            {starters.free_disk !== null &&
              ` ${t("Free on this disk: {size}.", { size: gigabytes(starters.free_disk) })}`}
          </p>
          {starter.vram_bytes != null && (
            <p>
              {t("Graphics memory it needs: about {size}.", {
                size: gigabytes(starter.vram_bytes),
              })}
            </p>
          )}
          {starter.fits === false && (
            <p className="text-[var(--rf-text-muted)]">
              {t("It is larger than your graphics card's memory: it works, but slowly.")}
            </p>
          )}
          <p className="text-[var(--rf-text-muted)]">
            {t("Its licence applies to you:")}{" "}
            <a
              href={starter.license_url}
              target="_blank"
              rel="noreferrer"
              className="text-[var(--rf-accent-text)] hover:underline"
            >
              {starter.license}
            </a>
          </p>
          {starters.offline || tooLittleSpace ? (
            <p role="status">
              {t(
                starters.offline
                  ? "RuinedFooocus is offline. Go online to download a model."
                  : "There is not enough free space for it.",
              )}
            </p>
          ) : (
            <button
              type="button"
              disabled={starting}
              onClick={() => void start()}
              className="rf-btn-primary px-3 py-1.5 text-xs flex items-center gap-1.5 cursor-pointer"
            >
              {starting ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Download className="w-3.5 h-3.5" />
              )}
              {t("Download {size}", { size: gigabytes(starter.bytes) })}
            </button>
          )}
        </>
      )}
    </div>
  );
}
