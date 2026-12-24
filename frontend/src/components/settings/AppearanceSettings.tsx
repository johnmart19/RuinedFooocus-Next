import { useMemo, useState } from "react";
import type { CSSProperties } from "react";
import { Check } from "lucide-react";
import type { ThemeId } from "@/api/types";
import { RfSelect } from "@/components/RfSelect";
import { SettingGroup, SettingRow, SettingToggle } from "@/components/settings/SettingRow";
import type { SettingsPayload, UpdateSettings } from "@/components/settings/types";
import { useI18n } from "@/i18n/useI18n";
import { useAppStore } from "@/stores/useAppStore";

/** Each theme's own colors, read from the stylesheet so a sample can never be out of date. */
function themeColors(): Record<string, CSSProperties> {
  const found: Record<string, Record<string, string>> = {};
  for (const sheet of Array.from(document.styleSheets)) {
    let rules: CSSRule[] = [];
    try {
      rules = Array.from(sheet.cssRules);
    } catch {
      continue; // A stylesheet from another address can't be read.
    }
    for (const rule of rules) {
      if (!(rule instanceof CSSStyleRule)) continue;
      const id = /^(?::root,\s*)?html\[data-theme=["']?(\w+)["']?\]$/.exec(rule.selectorText)?.[1];
      if (!id) continue;
      const colors = (found[id] ??= {});
      for (const name of Array.from(rule.style)) {
        if (name.startsWith("--rf-") && !/radius|scale/.test(name))
          colors[name] = rule.style.getPropertyValue(name);
      }
    }
  }
  return found as Record<string, CSSProperties>;
}

/** A small picture of the app in one theme. */
function ThemeSample({ colors }: { colors: CSSProperties }) {
  const line = "h-1 rounded-full";
  return (
    <span
      aria-hidden
      style={colors}
      className="flex h-20 w-full overflow-hidden rounded-lg border border-[var(--rf-border-strong)] bg-[var(--rf-bg)]"
    >
      <span className="flex w-1/4 flex-col gap-1.5 border-r border-[var(--rf-border)] bg-[var(--rf-bg-sidebar)] p-2">
        <span className={`${line} w-full bg-[var(--rf-text)]`} />
        <span className={`${line} w-3/4 bg-[var(--rf-text-dim)]`} />
        <span className={`${line} w-3/4 bg-[var(--rf-text-dim)]`} />
      </span>
      <span className="flex flex-1 flex-col justify-between p-2">
        <span className="flex flex-col gap-1.5 rounded border border-[var(--rf-border)] bg-[var(--rf-bg-panel)] p-1.5">
          <span className={`${line} w-2/3 bg-[var(--rf-text)]`} />
          <span className={`${line} w-full bg-[var(--rf-text-muted)]`} />
        </span>
        <span className="h-3 w-1/2 self-end rounded bg-[var(--rf-accent-fill)]" />
      </span>
    </span>
  );
}

/** Settings > Appearance & Language. */
export function AppearanceSettings({
  settings,
  update,
}: {
  settings: SettingsPayload | null;
  update: UpdateSettings;
}) {
  const { t } = useI18n();
  const theme = useAppStore((s) => s.theme);
  const setTheme = useAppStore((s) => s.setTheme);
  const fontScale = useAppStore((s) => s.fontScale);
  const setFontScale = useAppStore((s) => s.setFontScale);
  const showMature = useAppStore((s) => s.showMature);
  const setShowMature = useAppStore((s) => s.setShowMature);
  const locale = useAppStore((s) => s.locale);
  const changeLocale = useAppStore((s) => s.changeLocale);
  const colors = useMemo(() => themeColors(), []);
  // The page grows under the pointer, so the size changes when the slider is let go.
  const [scaleDraft, setScaleDraft] = useState<number | null>(null);
  const scale = scaleDraft ?? fontScale;
  const saveScale = () => {
    if (scaleDraft !== null && scaleDraft !== fontScale) setFontScale(scaleDraft);
    setScaleDraft(null);
  };
  const themes = settings?.themes ?? [];

  const choose = (id: string) => {
    if (id === theme) return;
    setTheme(id as ThemeId);
    void update({ theme: id });
  };

  return (
    <>
      <SettingGroup title={t("Theme")}>
        <div
          role="radiogroup"
          aria-label={t("Theme")}
          data-rf-field="theme"
          className="grid grid-cols-2 gap-3 pb-3 pt-2 lg:grid-cols-4"
        >
          {themes.map((item, index) => {
            const selected = item.id === theme;
            return (
              <button
                key={item.id}
                type="button"
                role="radio"
                aria-checked={selected}
                tabIndex={selected || (index === 0 && !themes.some((x) => x.id === theme)) ? 0 : -1}
                onClick={() => choose(item.id)}
                onKeyDown={(event) => {
                  const step =
                    event.key === "ArrowRight" || event.key === "ArrowDown"
                      ? 1
                      : event.key === "ArrowLeft" || event.key === "ArrowUp"
                        ? -1
                        : 0;
                  if (!step) return;
                  event.preventDefault();
                  const next = (index + step + themes.length) % themes.length;
                  (
                    event.currentTarget.parentElement?.children[next] as HTMLElement | undefined
                  )?.focus();
                  choose(themes[next].id);
                }}
                className={`cursor-pointer space-y-2 rounded-xl border p-2 text-left transition-colors ${
                  selected
                    ? "border-[var(--rf-accent)] bg-[var(--rf-accent-soft)]"
                    : "border-[var(--rf-border)] hover:bg-[var(--rf-bg-hover)]"
                }`}
              >
                <ThemeSample colors={colors[item.id] ?? {}} />
                <span className="flex items-center justify-between gap-2 px-1 text-[0.8125rem] font-medium">
                  {t(item.name)}
                  {selected && <Check className="h-4 w-4 text-[var(--rf-accent-text)]" />}
                </span>
              </button>
            );
          })}
        </div>
      </SettingGroup>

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
    </>
  );
}
