import { useEffect, useRef, useState } from "react";
import { Loader2, Trash2 } from "lucide-react";
import { apiFetch } from "@/api/client";
import type { InstalledModelItem } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { removeModelFiles } from "@/lib/removeModelFiles";
import { useAppStore } from "@/stores/useAppStore";

interface Library {
  scan: { running: boolean; done: number; total: number; error: string | null; stopped?: boolean };
  result: object | null;
  outdated?: boolean;
}

const LIBRARY = "/api/v1/models/library";
const BUTTON =
  "rf-btn-secondary flex min-h-9 w-full cursor-pointer items-center justify-center gap-1.5 px-3";

/** Removes an installed model, as Settings > Model Library does: it asks first, and a file
 * another model uses stays. */
export function RemoveModel({
  model,
  onRemoved,
}: {
  model: InstalledModelItem;
  onRemoved: () => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const refreshBootstrap = useAppStore((s) => s.refreshBootstrap);
  const [busy, setBusy] = useState(false);
  /** How far the scan is; null while none runs. */
  const [scanned, setScanned] = useState<number | null>(null);
  const open = useRef(true);
  useEffect(() => {
    open.current = true;
    return () => {
      open.current = false;
    };
  }, []);

  /** What uses a file is known from a scan: runs one unless the last still holds. False
   * when it was stopped or the panel closed. */
  const knowsUses = async () => {
    let library = await apiFetch<Library>(LIBRARY);
    if (library.result && !library.outdated && !library.scan.running) return true;
    if (!library.scan.running) await apiFetch(`${LIBRARY}/scan`, { method: "POST" });
    do {
      setScanned(library.scan.running ? library.scan.done / (library.scan.total || 1) : 0);
      await new Promise((resolve) => setTimeout(resolve, 700));
      if (!open.current) return false;
      library = await apiFetch<Library>(LIBRARY);
    } while (library.scan.running);
    if (library.scan.error) throw new Error(library.scan.error);
    return !library.scan.stopped;
  };

  const remove = async () => {
    setBusy(true);
    try {
      if (!(await knowsUses())) return;
      setScanned(null);
      if (!open.current || !(await removeModelFiles([model.path], t, pushToast))) return;
      void refreshBootstrap();
      onRemoved();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Could not remove the files."));
    } finally {
      setBusy(false);
      setScanned(null);
    }
  };

  return (
    <div className="space-y-1.5">
      <button
        type="button"
        disabled={busy}
        onClick={() => void remove()}
        className={`${BUTTON} text-[var(--rf-danger)]!`}
      >
        {busy ? (
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
        ) : (
          <Trash2 className="h-3.5 w-3.5" />
        )}
        <span>{t("Remove model")}</span>
      </button>
      {scanned !== null && (
        <div className="flex items-center justify-between gap-2">
          <p role="status" className="rf-hint tabular-nums">
            {t("Checking which models use it...")} {Math.round(scanned * 100)}%
          </p>
          <button
            type="button"
            onClick={() =>
              void apiFetch(`${LIBRARY}/scan/cancel`, { method: "POST" }).catch(() => {})
            }
            className="rf-btn-ghost min-h-8 shrink-0 cursor-pointer px-2"
          >
            {t("Stop scan")}
          </button>
        </div>
      )}
    </div>
  );
}
