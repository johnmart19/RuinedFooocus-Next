import { useState } from "react";
import { RfSelect } from "@/components/RfSelect";
import { SettingGroup, SettingRow, SettingToggle } from "@/components/settings/SettingRow";
import { ThemePicker } from "@/components/settings/ThemePicker";
import type { SettingsPayload } from "@/components/settings/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** Settings > Appearance & Language. */
export function AppearanceSettings({ settings }: { settings: SettingsPayload | null }) {
  const { t } = useI18n();
  const fontScale = useAppStore((s) => s.fontScale);
  const setFontScale = useAppStore((s) => s.setFontScale);
  const showMature = useAppStore((s) => s.showMature);
  const setShowMature = useAppStore((s) => s.setShowMature);
  const locale = useAppStore((s) => s.locale);
  const changeLocale = useAppStore((s) => s.changeLocale);
  // The page grows under the pointer, so the size changes when the slider is let go.
  const [scaleDraft, setScaleDraft] = useState<number | null>(null);
  const scale = scaleDraft ?? fontScale;
  const saveScale = () => {
    if (scaleDraft !== null && scaleDraft !== fontScale) setFontScale(scaleDraft);
    setScaleDraft(null);
  };

  return (
    <>
      {/* First: whoever cannot read the page looks for it here. */}
      <SettingGroup>
        <SettingRow label={t("Language")} field="locale">
          <RfSelect
            size="sm"
            ariaLabel={t("Language")}
            value={locale}
            onChange={(value) => void changeLocale(value)}
            searchable
            options={(settings?.locales || [{ code: "en", name: "English" }]).map((item) => ({
              value: item.code,
              label: item.name,
            }))}
            className="w-full"
          />
        </SettingRow>
        <SettingRow label={t("Text scale")} field="font_scale">
          <div className="flex items-center gap-3">
            <input
              type="range"
              aria-label={t("Text scale")}
              aria-valuetext={`${Math.round(scale * 100)}%`}
              min={0.85}
              max={1.25}
              step={0.05}
              value={scale}
              onChange={(event) => setScaleDraft(Number(event.target.value))}
              onPointerUp={saveScale}
              onKeyUp={saveScale}
              onBlur={saveScale}
              className="w-full min-w-0"
            />
            <span className="w-11 shrink-0 text-right text-[0.8125rem] tabular-nums">
              {Math.round(scale * 100)}%
            </span>
          </div>
        </SettingRow>
        <SettingToggle
          label={t("Show mature content")}
          hint={t("Lists mature models and shows mature previews without blur.")}
          field="show_mature"
          checked={showMature}
          onChange={setShowMature}
        />
      </SettingGroup>

      <ThemePicker />
    </>
  );
}
