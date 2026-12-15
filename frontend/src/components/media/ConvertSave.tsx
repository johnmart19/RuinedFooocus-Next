import { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
import { useI18n } from "@/i18n/useI18n";
import type { useResultActions } from "@/hooks/useResultActions";
import type { ResultFile } from "@/lib/resultActions";
import { useAppStore } from "@/stores/useAppStore";

/** Save a video or audio result as another format (MKV, WebM, MP3, FLAC...): the
 * backend converts a copy, then the usual Save As stores it. The result itself
 * stays as it is. Renders nothing for files that cannot be converted. */
export function ConvertSave({
  file,
  actions,
  className = "",
}: {
  file: ResultFile;
  actions: ReturnType<typeof useResultActions>;
  className?: string;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [formats, setFormats] = useState<{ path: string; list: string[] } | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    let cancelled = false;
    apiFetch<{ formats: string[] }>(
      `/api/v1/media/convert-formats?path=${encodeURIComponent(file.path)}`,
    )
      .then((res) => !cancelled && setFormats({ path: file.path, list: res.formats || [] }))
      .catch(() => !cancelled && setFormats({ path: file.path, list: [] }));
    return () => {
      cancelled = true;
    };
  }, [file.path]);

  const list = formats?.path === file.path ? formats.list : [];
  if (!list.length) return null;

  const convert = async (format: string) => {
    setBusy(true);
    try {
      const out = await apiFetch<ResultFile>("/api/v1/media/convert", {
        method: "POST",
        body: JSON.stringify({ path: file.path, format }),
      });
      await actions.save(out);
    } catch (err) {
      pushToast(
        "error",
        t("Could not convert to {format}: {reason}", {
          format: format.toUpperCase(),
          reason: err instanceof Error ? err.message : String(err),
        }),
      );
    } finally {
      setBusy(false);
    }
  };

  return (
    <select
      value=""
      disabled={busy}
      aria-label={t("Save as another format")}
      title={t("Save as another format")}
      onChange={(e) => {
        if (e.target.value) void convert(e.target.value);
      }}
      className={`rf-input h-7 px-1.5 text-[0.6875rem] cursor-pointer ${className}`}
    >
      <option value="">{busy ? t("Converting...") : t("Save as...")}</option>
      {list.map((format) => (
        <option key={format} value={format}>
          {format.toUpperCase()}
        </option>
      ))}
    </select>
  );
}
