import React, { useEffect, useRef, useState } from "react";
import { apiFetch } from "@/api/client";
import type { ToolDownload } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { downloadLabel } from "@/lib/toolDownloads";
import { useAppStore } from "@/stores/useAppStore";

const DOWNLOAD = "download:";
const NONE: ToolDownload[] = [];

/**
 * An image tool's model picker: installed models first, then the catalogue models it
 * could use, each with its size and estimated VRAM. Picking one starts its download
 * (shown under Downloads); onDownloaded runs when the file is in place.
 * With firstUse, a catalogue row is an ordinary choice that downloads when the tool
 * runs (upscalers).
 */
export const ToolModelSelect: React.FC<{
  /** Its name above the picker; without one the caller names it. */
  label?: string;
  value: string;
  onChange: (value: string) => void;
  installed: Array<{ value: string; label: string }>;
  downloads?: ToolDownload[];
  firstUse?: boolean;
  onDownloaded?: (filename: string) => void;
}> = ({ label, value, onChange, installed, downloads = NONE, firstUse = false, onDownloaded }) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [pending, setPending] = useState<ToolDownload | null>(null);
  const download = useAppStore((s) =>
    pending
      ? Object.values(s.downloads).find((d) => d.filename === pending.filename) || null
      : null,
  );
  const reported = useRef<string | null>(null);

  // The download is done (or ended): no longer pending, and the picker lists it.
  const active =
    pending && !(download && ["completed", "failed", "cancelled"].includes(download.status))
      ? pending
      : null;
  useEffect(() => {
    if (pending && download?.status === "completed" && reported.current !== download.id) {
      reported.current = download.id;
      onDownloaded?.(pending.filename);
    }
  }, [pending, download, onDownloaded]);

  const start = async (row: ToolDownload) => {
    try {
      await apiFetch("/api/v1/models/downloads", {
        method: "POST",
        body: JSON.stringify({ key: row.key }),
      });
      setPending(row);
      pushToast("info", t("Downloading {name}. Follow it under Downloads.", { name: row.label }));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
  };

  const options = [
    ...installed,
    ...downloads.map((row) => ({
      value: firstUse ? row.filename : DOWNLOAD + row.key,
      label: downloadLabel(row, t),
    })),
  ];
  const progress = active && download && download.total_bytes > 0 ? download.progress : null;

  return (
    <div className="space-y-1">
      {label && <span className="rf-label block">{label}</span>}
      <RfSelect
        size="sm"
        ariaLabel={label}
        value={value}
        placeholder={t("Choose a model to download")}
        onChange={(next) => {
          const row = next.startsWith(DOWNLOAD)
            ? downloads.find((d) => DOWNLOAD + d.key === next)
            : undefined;
          if (row) void start(row);
          else onChange(next);
        }}
        options={options}
        className="w-full"
      />
      {active ? (
        <p className="rf-hint" role="status">
          {progress == null
            ? t("Downloading {name}...", { name: active.label })
            : t("Downloading {name}: {percent}%", {
                name: active.label,
                percent: Math.round(progress * 100),
              })}
        </p>
      ) : (
        installed.length === 0 &&
        downloads.length > 0 &&
        !firstUse && (
          <p className="rf-hint">
            {t("No model for this tool is installed yet: pick one above to download it.")}
          </p>
        )
      )}
    </div>
  );
};
