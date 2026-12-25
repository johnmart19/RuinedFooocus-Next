import { useI18n } from "@/i18n/useI18n";
import type { WorkspaceDraft } from "@/lib/workspaceCapabilities";

const PARTS: Array<[number, string]> = [
  [4, "Model, LoRAs and parts"],
  [2, "Sampling"],
  [1, "Size"],
];

/** Above the controls a saved PNG overrides: which ones, and the way back to them. */
export function SavedSettingsNotice({
  value,
  onStop,
}: {
  value: WorkspaceDraft["savedSettings"];
  onStop: () => void;
}) {
  const { t } = useI18n();
  if (!value) return null;
  const mode = value.mode ?? 7;
  const parts = PARTS.filter(([bit]) => mode & bit).map(([, label]) => t(label));
  return (
    <div role="status" className="space-y-1 rounded-lg bg-[var(--rf-accent-soft)] p-2.5 text-xs">
      <p>
        {t("These come from {name}, not from the settings here:", { name: value.name })}{" "}
        {parts.join(" · ")}
      </p>
      <button
        type="button"
        onClick={onStop}
        className="min-h-6 cursor-pointer text-[var(--rf-accent-text)] hover:underline"
      >
        {t("Use my own settings")}
      </button>
    </div>
  );
}
