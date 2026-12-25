import { useEffect, useState } from "react";
import { ImageUp, X } from "lucide-react";
import { apiFetch, mediaUrl, uploadMedia } from "@/api/client";
import { CollapsibleSection } from "@/components/ui/CollapsibleSection";
import { IconButton } from "@/components/ui/IconButton";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";
import { useFileDrop } from "@/hooks/useFileDrop";

interface PngPreset {
  name: string;
  path: string;
  thumbnail_url: string;
}

interface Selection {
  path: string;
  name: string;
  url: string;
  mode?: number;
}

/** What a PNG can give, and its bit in the request (png_preset.py). */
const GROUPS = [
  [4, "Model, LoRAs and parts"],
  [2, "Sampling"],
  [1, "Size"],
] as const;

/** Saved settings (PNG): reuse model, sampling and size from a RuinedFooocus PNG. */
export function SavedSettingsPanel({
  value,
  onChange,
}: {
  value: Selection | null;
  onChange: (value: Selection | null) => void;
}) {
  const { t } = useI18n();
  const pushToast = useAppStore((s) => s.pushToast);
  const [open, setOpen] = useState(Boolean(value));
  const [presets, setPresets] = useState<PngPreset[] | null>(null);

  useEffect(() => {
    if (!open || presets !== null) return;
    let cancelled = false;
    apiFetch<{ presets: PngPreset[] }>("/api/v1/generation/png-presets")
      .then((res) => {
        if (!cancelled) setPresets(res.presets);
      })
      .catch(() => {
        if (!cancelled) setPresets([]);
      });
    return () => {
      cancelled = true;
    };
  }, [open, presets]);

  const upload = async (file: File | undefined) => {
    if (!file) return;
    try {
      const res = await uploadMedia(file);
      onChange({ path: res.path, name: res.filename, url: res.url });
    } catch (err) {
      pushToast("error", err instanceof Error ? err.message : t("Upload failed"));
    }
  };

  const drop = useFileDrop({
    accept: "image/png,.png",
    onFile: (file) => void upload(file),
    onRefuse: (file) =>
      pushToast("error", t("{name} is not a PNG with saved settings.", { name: file.name })),
  });

  return (
    <CollapsibleSection
      title={t("Saved settings (PNG)")}
      subtitle={value ? t("Active") : undefined}
      open={open}
      onToggle={setOpen}
    >
      {value && (
        <div className="flex items-center gap-2 bg-[var(--rf-accent-soft)] border border-[var(--rf-accent)] rounded-lg p-1.5">
          <img src={mediaUrl(value.url)} alt="" className="w-10 h-10 rounded object-cover" />
          <div className="flex-1 min-w-0 text-xs">
            <div className="truncate">{value.name}</div>
            <div className="text-[var(--rf-text-muted)]">
              {t("Saved PNG settings are active. Clear the preset to use your current controls.")}
            </div>
          </div>
          <IconButton icon={X} label={t("Clear")} onClick={() => onChange(null)} />
        </div>
      )}

      {value && (
        <div className="flex flex-wrap gap-x-3 gap-y-1 text-xs">
          {GROUPS.map(([bit, label]) => {
            const mode = value.mode ?? 7;
            return (
              <label key={bit} className="flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={(mode & bit) > 0}
                  // Without any group the PNG would do nothing: the last one stays.
                  disabled={mode === bit}
                  onChange={() => onChange({ ...value, mode: mode ^ bit })}
                />
                <span>{t(label)}</span>
              </label>
            );
          })}
        </div>
      )}

      {open && (
        <>
          <p className="rf-hint">
            {t(
              "Reuse model/LoRAs, sampling and size from a saved RuinedFooocus PNG while writing new prompts. These settings stay active until cleared.",
            )}
          </p>
          <label
            {...drop.handlers}
            className={`relative focus-within:outline-2 focus-within:outline-offset-2 focus-within:outline-[var(--rf-accent)] rf-btn-secondary w-full min-h-8 py-1 text-[0.8125rem] flex items-center justify-center gap-1.5 cursor-pointer border border-dashed ${
              drop.dragging ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)]" : ""
            }`}
          >
            <ImageUp className="w-3.5 h-3.5" />
            {t("Select or drop preset image here")}
            <input
              type="file"
              accept="image/png"
              className="sr-only"
              onChange={(e) => {
                void upload(e.target.files?.[0]);
                e.target.value = "";
              }}
            />
          </label>
          {presets && presets.length > 0 && (
            <div className="grid grid-cols-3 gap-1.5">
              {presets.map((preset) => (
                <button
                  type="button"
                  key={preset.path}
                  onClick={() =>
                    onChange({ path: preset.path, name: preset.name, url: preset.thumbnail_url })
                  }
                  title={preset.name}
                  className={`aspect-square rounded-lg overflow-hidden border-2 cursor-pointer ${
                    value?.path === preset.path
                      ? "border-[var(--rf-accent)]"
                      : "border-[var(--rf-border)]"
                  }`}
                >
                  <img
                    src={mediaUrl(preset.thumbnail_url)}
                    alt={preset.name}
                    className="w-full h-full object-cover"
                  />
                </button>
              ))}
            </div>
          )}
        </>
      )}
    </CollapsibleSection>
  );
}
