import React, { useEffect, useRef, useState } from "react";
import { Download, Zap } from "lucide-react";
import { apiFetch } from "@/api/client";
import type { ModelConfigPayload } from "@/api/types";
import { useI18n } from "@/i18n/useI18n";
import { formatSize } from "@/lib/formatSize";
import { useAppStore } from "@/stores/useAppStore";

/**
 * Turbo mode of a slow model (Wan 2.2 5B): on by default once its few-step LoRA is
 * installed; until then, one button downloads it. onInstalled runs when it is in place.
 */
export const SpeedPanel: React.FC<{
  speed: NonNullable<ModelConfigPayload["speed"]>;
  enabled: boolean;
  onChange: (enabled: boolean) => void;
  onInstalled: () => void;
}> = ({ speed, enabled, onChange, onInstalled }) => {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [asked, setAsked] = useState(false);
  const reported = useRef<string | null>(null);
  const filename = speed.download?.filename;
  const download = useAppStore((s) =>
    filename ? Object.values(s.downloads).find((d) => d.filename === filename) || null : null,
  );
  const running =
    download !== null && !["completed", "failed", "cancelled"].includes(download.status);
  useEffect(() => {
    if (download?.status === "completed" && reported.current !== download.id) {
      reported.current = download.id;
      onInstalled();
    }
  }, [download, onInstalled]);

  if (speed.lora) {
    return (
      <div className="rf-panel rounded-xl p-3" data-rf-field="turbo">
        <label className="flex items-start gap-2 cursor-pointer">
          <input
            type="checkbox"
            checked={enabled}
            onChange={(e) => onChange(e.target.checked)}
            className="mt-0.5 accent-[var(--rf-accent)]"
          />
          <span className="min-w-0">
            <span className="text-xs font-semibold flex items-center gap-1">
              <Zap className="w-3.5 h-3.5 text-[var(--rf-accent)]" />
              {t("Turbo mode")}
            </span>
            <span className="block text-[0.6875rem] text-[var(--rf-text-muted)] leading-snug">
              {t(
                "{steps} steps instead of the usual number, several times faster. Steps, CFG and the negative prompt don't apply.",
                { steps: speed.steps },
              )}
            </span>
          </span>
        </label>
      </div>
    );
  }
  if (!speed.download) return null;

  const start = async () => {
    const { size: _size, ...file } = speed.download!;
    setAsked(true);
    try {
      await apiFetch("/api/v1/models/downloads", { method: "POST", body: JSON.stringify(file) });
      pushToast("info", t("Downloading {name}. Follow it under Downloads.", { name: filename! }));
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Failed"));
    } finally {
      setAsked(false);
    }
  };
  return (
    <div className="rf-panel rounded-xl p-3 space-y-2" data-rf-field="turbo">
      <p className="text-[0.6875rem] text-[var(--rf-text-muted)] leading-snug">
        {t("This model has a speed add-on that makes videos several times faster.")}
      </p>
      <button
        type="button"
        onClick={start}
        disabled={asked || running}
        className="rf-btn-secondary w-full px-3 py-1.5 text-xs flex items-center justify-center gap-1.5 cursor-pointer disabled:opacity-60"
      >
        <Download className="w-3.5 h-3.5" />
        {running
          ? t("Downloading...")
          : t("Download the speed add-on ({size})", { size: formatSize(speed.download.size) })}
      </button>
    </div>
  );
};
