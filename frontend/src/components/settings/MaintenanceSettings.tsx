import { Power, RefreshCw, Trash2 } from "lucide-react";
import { apiFetch } from "@/api/client";
import { SettingGroup, SettingRow } from "@/components/settings/SettingRow";
import { Badge } from "@/components/ui/Badge";
import { useI18n } from "@/i18n/useI18n";
import { confirmAction } from "@/lib/ask";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

export interface CacheCategoryItem {
  id: string;
  label: string;
  bytes: number;
  files: number;
  protected: boolean;
  reason: string;
}

const BUTTON = "h-8 cursor-pointer px-3 text-[0.8125rem]";

/** Settings > Maintenance. */
export function MaintenanceSettings({
  categories,
  busy,
  reinstallPending,
  reloadCache,
  reloadHardware,
}: {
  categories: CacheCategoryItem[] | null;
  busy: boolean;
  reinstallPending: boolean;
  reloadCache: () => Promise<void>;
  reloadHardware: () => Promise<unknown>;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const locale = useAppStore((s) => s.locale);
  const fail = (err: unknown) =>
    pushToast("error", err instanceof Error ? err.message : t("Failed"));

  // What RF must keep is not listed: there is nothing to do about it here.
  const clearable = (categories ?? []).filter((item) => !item.protected);
  const filled = clearable.filter((item) => item.files > 0).sort((a, b) => b.bytes - a.bytes);
  const empty = clearable.filter((item) => item.files === 0);
  const sum = (items: CacheCategoryItem[]) =>
    items.reduce((total, item) => total + (item.bytes || 0), 0);
  const kept = sum((categories ?? []).filter((item) => item.protected));

  const clear = async (item: CacheCategoryItem) => {
    try {
      const result = await apiFetch<{ removed: number; skipped: number; errors: string[] }>(
        "/api/v1/maintenance/clean-cache",
        { method: "POST", body: JSON.stringify({ category: item.id }) },
      );
      await reloadCache();
      if (result.errors.length) pushToast("error", result.errors[0]);
      else if (result.skipped || !result.removed)
        pushToast(
          "info",
          t("{removed} cleared, {skipped} kept", {
            removed: result.removed,
            skipped: result.skipped,
          }),
        );
      else pushToast("success", t("Cleared: {name}", { name: t(item.label) }));
    } catch (err) {
      fail(err);
    }
  };

  const unload = async () => {
    // Refused (409) while a job runs or waits: the reason is shown.
    try {
      const res = await apiFetch<{ unloaded: string[] }>("/api/v1/maintenance/unload-models", {
        method: "POST",
      });
      pushToast(
        "success",
        res.unloaded?.length
          ? t("Unloaded: {names}", { names: res.unloaded.join(", ") })
          : t("No models were loaded."),
      );
    } catch (err) {
      fail(err);
    }
  };

  const cleanUploads = async () => {
    if (
      !(await confirmAction(
        t("Delete uploaded files"),
        t(
          "Delete all files you uploaded to RuinedFooocus? Chats and unfinished work that use them can no longer open them. Your results, models and settings stay.",
        ),
        t("Delete"),
      ))
    )
      return;
    try {
      await apiFetch("/api/v1/maintenance/clean-cache", { method: "POST" });
      await reloadCache();
      pushToast("success", t("Cleared temporary upload and thumbnail caches."));
    } catch (err) {
      fail(err);
    }
  };

  const reinstall = async () => {
    try {
      const res = await apiFetch<{ pending: boolean }>("/api/v1/maintenance/reinstall-torch", {
        method: "POST",
        body: JSON.stringify({ pending: !reinstallPending }),
      });
      await reloadHardware();
      pushToast(
        "info",
        res.pending
          ? t("PyTorch reinstall scheduled for next online launch.")
          : t("Cancelled pending PyTorch reinstall."),
      );
    } catch (err) {
      fail(err);
    }
  };

  return (
    <>
      <SettingGroup title={t("Memory")}>
        <SettingRow
          fit
          label={t("Unload all models")}
          hint={t("Frees graphics memory and RAM now. The next job loads its model again.")}
          field="unload_models"
        >
          <button
            type="button"
            onClick={() => void unload()}
            className={`rf-btn-secondary flex items-center gap-1.5 ${BUTTON}`}
          >
            <Power className="h-4 w-4" />
            {t("Unload")}
          </button>
        </SettingRow>
      </SettingGroup>

      <SettingGroup
        title={t("Cache storage & actions")}
        description={t(
          "Files RF can make or download again. Clearing them never touches your results, models or settings.",
        )}
        action={
          <button
            type="button"
            disabled={busy}
            onClick={() => void reloadCache()}
            className={`rf-btn-ghost flex items-center gap-1.5 ${BUTTON}`}
          >
            <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />
            {t("Refresh cache sizes")}
          </button>
        }
      >
        {!categories && (
          <p className="rf-hint py-3" role="status">
            {busy ? t("Loading...") : t("Could not inspect cache.")}
          </p>
        )}
        {categories && filled.length === 0 && (
          <p className="rf-hint py-3">{t("Nothing to clear.")}</p>
        )}
        {filled.map((item) => (
          <SettingRow key={item.id} fit label={t(item.label)} hint={t(item.reason)}>
            <div className="flex items-center gap-4">
              <div className="text-right">
                <div className="text-[0.8125rem] font-medium tabular-nums">
                  {formatSize(item.bytes)}
                </div>
                <div className="rf-hint tabular-nums">
                  {item.files === 1
                    ? t("1 file")
                    : t("{count} files", { count: item.files.toLocaleString(locale) })}
                </div>
              </div>
              <button
                type="button"
                disabled={busy}
                aria-label={`${t("Clear")}: ${t(item.label)}`}
                onClick={() => void clear(item)}
                className={`rf-btn-secondary ${BUTTON}`}
              >
                {t("Clear")}
              </button>
            </div>
          </SettingRow>
        ))}
        {(empty.length > 0 || kept > 0) && (
          <div className="rf-hint space-y-1 py-3">
            {empty.length > 0 && (
              <p>
                {t("Empty: {names}.", { names: empty.map((item) => t(item.label)).join(", ") })}
              </p>
            )}
            {kept > 0 && (
              <p>
                {t(
                  "Not listed: {size} the app keeps in use (model artwork, active downloads, runtimes, uploads). Remove models in Model Library and stop downloads in Downloads.",
                  { size: formatSize(kept) },
                )}
              </p>
            )}
          </div>
        )}
      </SettingGroup>

      <SettingGroup title={t("Use with care")}>
        <SettingRow
          fit
          label={t("Delete uploaded files")}
          hint={t(
            "Deletes the files you uploaded, also those attached to chats, and the Gallery thumbnails. Your results, models and settings stay.",
          )}
          field="clean_uploads"
        >
          <button
            type="button"
            disabled={busy}
            onClick={() => void cleanUploads()}
            className={`rf-btn-danger flex items-center gap-1.5 ${BUTTON}`}
          >
            <Trash2 className="h-4 w-4" />
            {t("Delete")}
          </button>
        </SettingRow>
        <SettingRow
          fit
          label={t("Reinstall PyTorch on next online launch")}
          hint={t(
            "Downloads PyTorch again at the next start, which takes several minutes. For when pictures no longer start after an update.",
          )}
          aside={
            reinstallPending && <Badge tone="warning">{t("Planned for the next start")}</Badge>
          }
          field="reinstall_torch"
        >
          <button
            type="button"
            onClick={() => void reinstall()}
            className={`rf-btn-secondary ${BUTTON}`}
          >
            {reinstallPending ? t("Cancel") : t("Reinstall")}
          </button>
        </SettingRow>
      </SettingGroup>
    </>
  );
}
