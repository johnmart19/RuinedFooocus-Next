import { RfSelect } from "@/components/RfSelect";
import {
  COMPUTE_TEXT,
  COMPUTE_VALUE_LABELS,
  MATRIX_KEYS,
  MEMORY_KEYS,
} from "@/components/settings/computeFields";
import {
  NumberField,
  SettingFold,
  SettingGroup,
  SettingRow,
  SettingToggle,
  TextField,
} from "@/components/settings/SettingRow";
import type { SettingsPayload, UpdateSettings } from "@/components/settings/types";
import { useI18n } from "@/i18n/useI18n";

/** Settings > Hardware & Runtime > Images: how ComfyUI uses memory and the card. */
export function ComputeSettings({
  settings,
  update,
}: {
  settings: SettingsPayload;
  update: UpdateSettings;
}) {
  const { t } = useI18n();
  const vals = settings.values;
  const choices = settings.compute_choices || {};

  const row = (key: string) => {
    const options = choices[key];
    if (!options) return null;
    const own = COMPUTE_TEXT[key];
    const server = settings.compute_fields?.[key];
    const label = own ? t(own.label) : server ? t(server.label) : key;
    return (
      <SettingRow
        key={key}
        field={key}
        label={label}
        hint={own ? t(own.hint) : server ? t(server.description) : undefined}
        applies={
          key === "image_preview_method"
            ? "restart"
            : key === "image_text_encoder_residency"
              ? "image"
              : undefined
        }
      >
        <RfSelect
          size="sm"
          ariaLabel={label}
          value={String(vals[key] ?? options[0] ?? "Auto")}
          onChange={(value) => void update({ [key]: value })}
          options={options.map((value) => ({
            value,
            label: COMPUTE_VALUE_LABELS[value] ?? value,
          }))}
          className="w-full"
        />
      </SettingRow>
    );
  };
  const gigabytes = (key: string, label: string, hint: string) => (
    <SettingRow label={label} hint={hint} field={key}>
      <TextField
        label={label}
        value={String(vals[key] ?? "Auto")}
        placeholder={t("Auto or 1.5 GB")}
        onCommit={(value) => void update({ [key]: value || "Auto" })}
      />
    </SettingRow>
  );
  // Everything the server offers that has no place above.
  const others = Object.keys(choices).filter(
    (key) => ![...MATRIX_KEYS, ...MEMORY_KEYS, "image_preview_method"].includes(key),
  );
  const idle = t("Free idle models after (minutes, 0 = never)");

  return (
    <>
      <SettingGroup title={t("ComfyUI Compute & Memory Settings")}>
        <SettingRow
          label={idle}
          hint={t(
            "RF also frees its models at once when it is idle and other programs, such as a game, need the GPU or RAM.",
          )}
          field="unload_idle_minutes"
        >
          <NumberField
            label={idle}
            min={0}
            max={1440}
            value={Number(vals.unload_idle_minutes ?? 15)}
            onCommit={(value) => void update({ unload_idle_minutes: value })}
          />
        </SettingRow>
        <SettingToggle
          label={t("Preload image model")}
          hint={t(
            "Reads the start model into free RAM when RF starts, so the first picture begins sooner. Uses no graphics memory.",
          )}
          applies="start"
          field="preload_image_model"
          checked={Boolean(vals.preload_image_model)}
          onChange={(next) => void update({ preload_image_model: next })}
        />
        {row("image_preview_method")}
      </SettingGroup>
      <SettingFold
        title={t("Memory (reserved VRAM, offloading, loading models)")}
        description={t("Leave these on Auto unless RF runs out of memory.")}
        applies="restart"
        fields={["image_reserve_vram", "image_vram_headroom", ...MEMORY_KEYS]}
      >
        {gigabytes(
          "image_reserve_vram",
          t("Reserved VRAM for other programs (GB, Auto)"),
          t("Graphics memory RF leaves alone. Auto measures what other programs use."),
        )}
        {gigabytes(
          "image_vram_headroom",
          t("VRAM headroom while loading (GB, Auto)"),
          t("Extra graphics memory kept free when Dynamic VRAM loads a model. Auto adds none."),
        )}
        {MEMORY_KEYS.map(row)}
      </SettingFold>
      <SettingFold
        title={t("Precision and speed (attention, compiler)")}
        description={t("For testing. Auto follows the model and your graphics card.")}
        applies="restart"
        fields={others}
      >
        {others.map(row)}
      </SettingFold>
    </>
  );
}
