import React, { useEffect, useState } from "react";
import { apiFetch } from "@/api/client";
import { RfSelect } from "@/components/RfSelect";
import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";
import { PART_LABELS, PARTS_TOGETHER, partChoices, partFile, partState } from "@/lib/modelKinds";
import { useAppStore } from "@/stores/useAppStore";

interface Candidate {
  name: string;
  compatibility?: "compatible" | "incompatible" | "unknown";
}

interface ComponentRow {
  key: string;
  category?: string;
  filename?: string;
  label?: string;
  status?: string;
  locked?: boolean;
  /** Another part has to be chosen with it. */
  incomplete?: boolean;
  download_available?: boolean;
  location?: string;
  bytes?: number;
  published_bytes?: number;
}

interface ComponentsPayload {
  choices: Record<string, string | null>;
  inventory?: { rows?: ComponentRow[] };
  candidates?: Record<string, Candidate[]>;
}

const partName = (row: ComponentRow) => row.label || PART_LABELS[row.category || ""] || row.key;

/**
 * The selected image model's VAE and text encoders: what each slot uses, its size when
 * it still has to download, and the other installed files that fit it. A choice is
 * kept per model (the same profile Models -> Components saves). A reused result brings its
 * own files (`reused`), which count for this draft until they are changed here.
 */
export const ComponentSlots: React.FC<{
  checkpoint: string;
  reused: Record<string, string | null>;
  onReused: (next: Record<string, string | null>) => void;
  onChanged: () => void;
}> = ({ checkpoint, reused, onReused, onChanged }) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [data, setData] = useState<ComponentsPayload | null>(null);
  const [reload, setReload] = useState(0);
  const url = `/api/v1/models/checkpoints/${encodeURIComponent(checkpoint)}/components`;

  useEffect(() => {
    let live = true;
    apiFetch<ComponentsPayload>(url)
      .then((next) => {
        if (live) setData(next);
      })
      .catch(() => {
        if (live) setData(null);
      });
    return () => {
      live = false;
    };
  }, [url, reload]);

  const save = async (key: string, value: string | null) => {
    if (!data) return;
    const choices = { ...data.choices, [key]: value };
    // At once, so that a second choice made before the reply keeps this one.
    setData({ ...data, choices });
    try {
      await apiFetch(url, { method: "PUT", body: JSON.stringify({ overrides: choices }) });
      if (Object.keys(reused).length > 0) onReused({ ...reused, [key]: value });
      onChanged();
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    }
    setReload((n) => n + 1);
  };

  const rows = data?.inventory?.rows || [];
  if (!data || rows.length === 0) return null;
  return (
    <div className="space-y-2">
      {rows.map((row) => {
        const chosen = row.key in reused ? reused[row.key] : data.choices?.[row.key];
        // The row tells of the saved choice; a reused one has its own.
        const file =
          row.key in reused && (chosen || null) !== (data.choices?.[row.key] || null)
            ? chosen
            : partFile(row);
        const options = partChoices(data.candidates?.[row.key] || [], chosen, t);
        const size = Number(row.published_bytes || row.bytes || 0);
        return (
          <div key={row.key} className="space-y-1 text-xs">
            <div className="flex justify-between gap-2">
              <span className="min-w-0">
                <span className="rf-label block">{t(partName(row))}</span>
                {file && <span className="rf-hint block break-all">{file}</span>}
              </span>
              <span className="text-[var(--rf-text-muted)] shrink-0">
                {t(partState(row.status))}
                {row.download_available && size > 0 ? ` · ${formatSize(size)}` : ""}
              </span>
            </div>
            {!row.locked && options.length > 1 && (
              <RfSelect
                size="sm"
                ariaLabel={t(partName(row))}
                value={chosen || ""}
                onChange={(value) => save(row.key, value || null)}
                options={options}
                className="w-full"
              />
            )}
            {row.incomplete && (
              <p role="status" className="rf-hint">
                {t(PARTS_TOGETHER)}
              </p>
            )}
          </div>
        );
      })}
    </div>
  );
};
