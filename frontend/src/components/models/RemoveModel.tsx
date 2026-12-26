import { useEffect, useRef, useState } from "react";
import { Loader2, Trash2 } from "lucide-react";
import { apiFetch } from "@/api/client";
import type { InstalledModelItem } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { ask } from "@/lib/ask";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

interface Row {
  name: string;
  bytes: number;
  /** Why it cannot go. */
  blocked: string[];
  parts_left_unused: string[];
}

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

  const reasonText = (reason: string) => {
    const [, users] = /^Used by (.+)$/.exec(reason) ?? [];
    if (users) return t("Used by {names}", { names: users });
    const [, error] = /^Could not delete it: (.+)$/.exec(reason) ?? [];
    return error ? t("Could not delete it: {error}", { error }) : t(reason);
  };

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
    const body = { paths: [model.path] };
    try {
      if (!(await knowsUses())) return;
      setScanned(null);
      const check = await apiFetch<{ rows: Row[]; reclaimable_bytes: number }>(
        `${LIBRARY}/cleanup/preview`,
        { method: "POST", body: JSON.stringify(body) },
      );
      if (!open.current) return;
      const free = check.rows.filter((row) => !row.blocked.length).length;
      const how = await ask({
        title: !free
          ? t("These files cannot be removed")
          : free === 1
            ? t("Remove 1 file?")
            : t("Remove {count} files?", { count: free }),
        text: free
          ? `${t("Delete now frees {size} at once and cannot be undone.", {
              size: formatSize(check.reclaimable_bytes),
            })}\n${t(
              "Set aside lets you put the files back later, but they keep taking up space.",
            )}`
          : undefined,
        items: check.rows.map((row) => ({
          name: row.name,
          detail: formatSize(row.bytes),
          problem: row.blocked.map(reasonText).join(" "),
          note: row.parts_left_unused.length
            ? t("Its parts stay and become unused: {names}", {
                names: row.parts_left_unused.join(", "),
              })
            : undefined,
        })),
        actions: free
          ? [
              { value: "aside", label: t("Set aside"), tone: "secondary" },
              { value: "delete", label: t("Delete now"), tone: "danger" },
            ]
          : [],
      });
      if (!how) return;
      const result = await apiFetch<{
        moved?: Array<{ bytes: number }>;
        deleted?: Array<{ bytes: number }>;
        rows: Row[];
      }>(`${LIBRARY}/cleanup`, {
        method: "POST",
        body: JSON.stringify({ ...body, permanent: how === "delete" }),
      });
      const { deleted = [], moved = [] } = result;
      if (deleted.length) {
        const size = formatSize(deleted.reduce((sum, row) => sum + row.bytes, 0));
        pushToast(
          "success",
          deleted.length === 1
            ? t("Deleted 1 file: {size} freed.", { size })
            : t("Deleted {count} files: {size} freed.", { count: deleted.length, size }),
        );
      }
      if (moved.length)
        pushToast(
          "success",
          moved.length === 1
            ? t("Set 1 file aside.")
            : t("Set {count} files aside.", { count: moved.length }),
        );
      // Those that turned out to be in use only now.
      result.rows.forEach((row, index) => {
        if (row.blocked.length > (check.rows[index]?.blocked.length ?? 0))
          pushToast("error", `${row.name}: ${reasonText(row.blocked.at(-1) ?? "")}`);
      });
      if (deleted.length || moved.length) {
        void refreshBootstrap();
        onRemoved();
      }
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
