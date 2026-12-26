import { RfSelect } from "@/components/RfSelect";
import {
  COMPUTE_SWITCHES,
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
    const states = COMPUTE_SWITCHES[key];
    if (states)
      return (
        <SettingToggle
          key={key}
          field={key}
          label={label}
          hint={own ? t(own.hint) : undefined}
          checked={String(vals[key] ?? "Auto") === states.on}
          onChange={(next) => void update({ [key]: next ? states.on : states.off })}
        />
      );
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
  const gigabytes = (key: string, label: string, hint: string, empty = t("Auto")) => (
    <SettingRow label={label} hint={hint} field={key}>
      <NumberField
        label={label}
        min={0}
        step={0.5}
        unit="GB"
        value={vals[key] == null || vals[key] === "" ? null : Number(vals[key])}
        placeholder={empty}
        onCommit={(value) => void update({ [key]: value })}
        onClear={() => void update({ [key]: null })}
      />
    </SettingRow>
  );
  // Everything the server offers that has no place above.
  const others = Object.keys(choices).filter(
    (key) => ![...MATRIX_KEYS, ...MEMORY_KEYS, "image_preview_method"].includes(key),
  );
  // Seen on a closed fold: what is not on Auto.
  const changed = (keys: string[]) =>
    keys
      .filter((key) => choices[key] && String(vals[key] ?? "Auto").toLowerCase() !== "auto")
      .map((key) => {
        const own = COMPUTE_TEXT[key];
        const states = COMPUTE_SWITCHES[key];
        const value = String(vals[key]);
        const label = t(own?.label ?? settings.compute_fields?.[key]?.label ?? key);
        return `${label}: ${
          states ? t(value === states.on ? "On" : "Off") : t(COMPUTE_VALUE_LABELS[value] ?? value)
        }`;
      });
  const reserved = [
    ["image_reserve_vram", t("Graphics memory left for other programs")],
    ["image_vram_headroom", t("Extra graphics memory kept free while loading")],
  ].flatMap(([key, label]) =>
    vals[key] == null || vals[key] === "" ? [] : [`${label}: ${Number(vals[key])} GB`],
  );
  const summary = (items: string[]) => items.join(" · ") || t("Auto");
  const idle = t("Free idle models after (minutes, 0 = never)");

  return (
    <>
      <SettingGroup title={t("ComfyUI compute & memory settings")}>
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
        summary={summary([...reserved, ...changed(MEMORY_KEYS)])}
        description={t("Leave these on Auto unless RF runs out of memory.")}
        applies="restart"
        fields={["image_reserve_vram", "image_vram_headroom", ...MEMORY_KEYS]}
      >
        {gigabytes(
          "image_reserve_vram",
          t("Graphics memory left for other programs"),
          t("RF does not use this much. Empty: RF measures what other programs need."),
        )}
        {gigabytes(
          "image_vram_headroom",
          t("Extra graphics memory kept free while loading"),
          t("Raise it if a model runs out of memory while it loads. Empty: none."),
          t("None"),
        )}
        {MEMORY_KEYS.map(row)}
      </SettingFold>
      <SettingFold
        title={t("Precision and speed (attention, compiler)")}
        summary={summary(changed(others))}
        description={t("For testing. Auto follows the model and your graphics card.")}
        applies="restart"
        fields={others}
      >
        {others.map(row)}
      </SettingFold>
    </>
  );
}
